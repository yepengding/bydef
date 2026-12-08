"""Synchronous peer training, signed message exchange, evaluation, and evidence capture."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from ..attacks import MessageAttack, attack_view, get_message_attack
from ..clients import LocalTrainer
from ..config import ExperimentConfig, config_hash
from ..data import make_federated_data
from ..data.datasets import dataset_identity
from ..dfl import (
    DflPeer,
    Ed25519Identity,
    MembershipRegistry,
    MessageValidationError,
    PeerMessage,
    SynchronousNetwork,
    get_neighbor_rule,
    vector_hash,
    bydef_radius,
)
from ..env import capture_env, device_report_str, device_string, git_sha, source_tree_identity
from ..logging_utils import RunLogger
from ..models import build_model, flatten_params, num_params, set_flat_params
from ..privacy import (
    CanaryAuditor,
    MechanismFault,
    PrivateLocalTrainer,
    build_canaries,
    calibrate_noise_multiplier,
    epsilon_for_schedule,
    independent_epsilon_for_schedule,
)
from ..node import (
    PeerServiceEvent,
    PeerServiceSpec,
    PeerTrainingSpec,
    launch_multiprocess_dfl,
)
from ..seed import derive_seed, seed_everything
from ..topology import Topology, create_topology, mixing_matrix_hash
from .dfl_plan import SCHEMA_VERSION as PUBLICATION_PLAN_SCHEMA
from .dfl_placement import PlacementResult, choose_byzantine_placement
from .dfl_churn import (
    churn_recovery as _churn_recovery,
    generate_churn_schedule as _churn_schedule,
)
from .metrics import backdoor_parameter_vector_counts, evaluate_parameter_vectors


@dataclass
class DflRunResult:
    """One seed-level DFL result; no global model is exposed."""

    config: ExperimentConfig
    run_dir: str
    history: list[dict] = field(default_factory=list)
    final: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "run_id": self.config.run.id,
            "mode": self.config.run.mode,
            "algorithm": self.config.dfl.algorithm,
            "dataset": self.config.data.dataset,
            "topology": self.config.topology.kind,
            "attack": self.config.attack.name,
            "placement": self.config.attack.placement,
            "n": self.config.n,
            "f": self.config.f,
            "run_dir": self.run_dir,
            **self.final,
        }


class _GpuHealthMonitor:
    """Bounded publication-run monitor for thermal, throttle, and VRAM faults."""

    def __init__(self, *, strict_vram: bool) -> None:
        self.strict_vram = strict_vram
        self.maximum_temperature_c = 0
        self.maximum_memory_used_mib = 0
        self.memory_total_mib = 0
        self.sample_count = 0
        self.software_power_cap_sample_count = 0
        self.issues: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._finished = False

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,temperature.gpu,"
                    "clocks_throttle_reasons.sw_power_cap,"
                    "clocks_throttle_reasons.hw_slowdown,"
                    "clocks_throttle_reasons.hw_thermal_slowdown,"
                    "clocks_throttle_reasons.hw_power_brake_slowdown,"
                    "clocks_throttle_reasons.sw_thermal_slowdown,"
                    "ecc.errors.uncorrected.volatile.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode:
                self.issues.append("nvidia-smi health sampling failed")
                continue
            rows = [line for line in completed.stdout.splitlines() if line.strip()]
            if len(rows) != 1:
                self.issues.append("publication health monitor requires exactly one GPU")
                continue
            fields = [field.strip() for field in rows[0].split(",")]
            if len(fields) != 9:
                self.issues.append("nvidia-smi health sample has an unexpected shape")
                continue
            try:
                used, total = map(int, fields[:2])
                temperature = float(fields[2])
                if not np.isfinite(temperature):
                    raise ValueError("nonfinite GPU temperature")
            except ValueError:
                self.issues.append("nvidia-smi returned nonnumeric GPU health values")
                continue
            power_cap = fields[3]
            unstable_reasons = fields[4:8]
            uncorrected = fields[8]
            self.sample_count += 1
            self.maximum_memory_used_mib = max(self.maximum_memory_used_mib, used)
            self.memory_total_mib = total
            self.maximum_temperature_c = max(self.maximum_temperature_c, temperature)
            if power_cap.lower() == "active":
                # NVIDIA documents software power capping as ordinary clock
                # scaling at the configured board power limit.  It is timed
                # and retained, but is not a thermal/hardware fault.
                self.software_power_cap_sample_count += 1
            for label, value in zip(
                (
                    "hardware slowdown",
                    "hardware thermal slowdown",
                    "hardware power-brake slowdown",
                    "software thermal slowdown",
                ),
                unstable_reasons,
                strict=True,
            ):
                if value.lower() == "active":
                    self.issues.append(f"GPU {label} became active")
            if uncorrected.lower() not in {"n/a", "[n/a]", "not supported"}:
                try:
                    if int(uncorrected) != 0:
                        self.issues.append("GPU reported an uncorrected volatile ECC error")
                except ValueError:
                    self.issues.append("GPU returned an invalid ECC error counter")

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def finish(self) -> dict[str, object]:
        if self._finished:
            raise RuntimeError("GPU health monitor was finalized more than once")
        self._finished = True
        self.stop()
        if self.sample_count == 0:
            self.issues.append("GPU health monitor retained no valid samples")
        if self.maximum_temperature_c >= 85:
            self.issues.append("GPU reached the fixed 85 C thermal limit")
        peak_fraction = self.maximum_memory_used_mib / max(self.memory_total_mib, 1)
        if self.strict_vram and peak_fraction >= 0.80:
            self.issues.append("publication cell reached at least 80 percent VRAM")
        unique_issues = sorted(set(self.issues))
        if unique_issues:
            raise RuntimeError("GPU health instability: " + "; ".join(unique_issues))
        return {
            "sample_count": self.sample_count,
            "maximum_temperature_c": self.maximum_temperature_c,
            "maximum_memory_used_mib": self.maximum_memory_used_mib,
            "memory_total_mib": self.memory_total_mib,
            "maximum_memory_fraction": peak_fraction,
            "thermal_limit_c": 85,
            "vram_limit_fraction": 0.80 if self.strict_vram else None,
            "software_power_cap_sample_count": self.software_power_cap_sample_count,
            "software_power_cap_observed": self.software_power_cap_sample_count > 0,
            "throttle_or_error_observed": False,
        }


def _seed_bundle(master: int) -> dict[str, int]:
    """Independent deterministic streams, paired across method configs."""

    return {
        name: derive_seed("bydef-dfl-v1", master, name)
        for name in ("model_init", "data_partition", "graph", "placement", "attack", "churn", "local")
    }


def _resolved_seed_bundle(cfg: ExperimentConfig) -> dict[str, int]:
    if not cfg.run.seed_bundle:
        return _seed_bundle(cfg.run.seed)
    declared = cfg.run.seed_bundle
    return {
        "model_init": declared["model_init"],
        "data_partition": declared["data_partition"],
        "graph": declared["graph"],
        "placement": declared["byzantine_placement"],
        "attack": declared["attack"],
        "churn": declared["churn"],
        "local": derive_seed(
            "bydef-dfl-local-v1",
            declared["model_init"],
            declared["data_partition"],
        ),
    }


def _attack_stream_id(attack_seed: int) -> str:
    """Name the common-random-number stream independently of cell identity.

    Publication cells that declare the same attack seed must receive identical
    stochastic attack directions for a fixed attack, round, sender, and
    recipient.  Run or block identifiers would silently break pairing across
    methods and across factorial strata.
    """

    return f"bydef-dfl-attack-seed-v1:{int(attack_seed)}"


def _partition_hash(client_indices: list[np.ndarray]) -> str:
    digest = hashlib.sha256(b"bydef-dfl-partition-v1\0")
    for peer, indices in enumerate(client_indices):
        array = np.asarray(indices, dtype="<i8")
        digest.update(peer.to_bytes(8, "big"))
        digest.update(len(array).to_bytes(8, "big"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _needs_reference_radius(cfg: ExperimentConfig) -> bool:
    """Does the configured adversary need the defense's public radius?"""

    return cfg.attack.name.startswith("radius_saturating")


def _build_audit_plan(cfg: ExperimentConfig, fed_data, honest) -> dict[str, Any] | None:
    """Resolve the canary plan for the audited peer, or ``None`` when unused."""

    if cfg.audit.mode != "canary_release":
        return None
    if cfg.run.mode != "dfl_sim":
        raise ValueError("privacy auditing is defined for the in-process simulator only")
    if not honest:
        raise ValueError("privacy auditing requires at least one honest peer")
    peer_id = min(honest, key=lambda value: int(value[1:]))
    canaries, membership = build_canaries(
        count=int(cfg.audit.canaries),
        sample_shape=tuple(fed_data.train[0][0].shape),
        num_classes=int(fed_data.meta.num_classes),
        seed=int(cfg.audit.seed),
    )
    return {
        "peer_id": peer_id,
        "canaries": canaries,
        "membership": membership,
        "member_count": int(membership.sum()),
    }


def _peer_sample_count(fed_data, peer: str, audit_plan: dict[str, Any] | None) -> int:
    count = len(fed_data.client_indices[int(peer[1:])])
    if audit_plan is not None and peer == audit_plan["peer_id"]:
        count += audit_plan["member_count"]
    return count


def _audited_dataset(fed_data, peer_index: int, audit_plan: dict[str, Any] | None):
    """Return the peer's local dataset, including any member canaries."""

    base = Subset(fed_data.train, fed_data.client_indices[peer_index].tolist())
    if audit_plan is None or f"p{peer_index}" != audit_plan["peer_id"]:
        return base
    members = np.flatnonzero(audit_plan["membership"]).tolist()
    if not members:
        return base
    return ConcatDataset([base, Subset(audit_plan["canaries"], members)])


def _file_hash(path: str | Path) -> str | None:
    file = Path(path)
    return hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None


def _synchronize_device(device: str) -> None:
    """Make GPU phase boundaries observable to the monotonic wall clock."""

    if device == "cuda":
        torch.cuda.synchronize()


def _phase_start_ns(device: str) -> int:
    _synchronize_device(device)
    return time.perf_counter_ns()


def _phase_elapsed_ns(start_ns: int, device: str) -> int:
    _synchronize_device(device)
    elapsed = time.perf_counter_ns() - start_ns
    if elapsed < 0:  # pragma: no cover - perf_counter_ns is monotonic
        raise RuntimeError("monotonic phase timer moved backwards")
    return elapsed


def _make_topology(cfg: ExperimentConfig, graph_seed: int) -> Topology:
    return create_topology(
        cfg.topology.kind,
        cfg.n,
        degree=cfg.topology.degree,
        seed=derive_seed(graph_seed, cfg.topology.seed),
        clique_size=cfg.topology.clique_size,
        inter_clique_edges=cfg.topology.inter_clique_edges,
    )


def _make_rule(cfg: ExperimentConfig, *, radius_override: float | None = None):
    name = cfg.dfl.algorithm
    if name == "fixed_radius_clipping":
        radius = cfg.dfl.clipping_radius if radius_override is None else radius_override
        return get_neighbor_rule(name, radius=radius)
    if name == "clipped_gossip":
        radius = cfg.dfl.clipping_radius if cfg.dfl.threshold_rule == "fixed" else None
        return get_neighbor_rule(name, radius=radius)
    return get_neighbor_rule(name)


def _model_disagreement(
    peers: Mapping[str, DflPeer], honest: tuple[str, ...], topology: Topology
) -> dict[str, float]:
    """Return scalar consensus/fairness diagnostics without exposing a model."""

    snapshots = {peer: peers[peer].model for peer in honest}
    models = list(snapshots.values())
    if len(models) <= 1:
        consensus = 0.0
    else:
        # Pairwise identity avoids defining any trainable global state.
        squared = 0.0
        pairs = 0
        for left in range(len(models)):
            for right in range(left + 1, len(models)):
                delta = models[left] - models[right]
                squared += float(np.dot(delta, delta))
                pairs += 1
        consensus = float(np.sqrt(squared / max(pairs, 1)))

    honest_set = set(honest)
    edge_values: list[float] = []
    for left in range(topology.n):
        for right in range(left + 1, topology.n):
            left_id, right_id = f"p{left}", f"p{right}"
            if topology.adjacency[left, right] and left_id in honest_set and right_id in honest_set:
                edge_values.append(float(np.linalg.norm(snapshots[left_id] - snapshots[right_id])))
    return {
        "honest_pair_disagreement": consensus,
        "honest_edge_disagreement_mean": float(np.mean(edge_values)) if edge_values else 0.0,
        "honest_edge_disagreement_max": float(np.max(edge_values)) if edge_values else 0.0,
    }


def _nonfinite_numeric_paths(value: object, *, prefix: str = "") -> list[str]:
    """Return paths to non-finite retained scalars without retaining vectors."""

    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            paths.extend(_nonfinite_numeric_paths(item, prefix=child))
    elif isinstance(value, (float, np.floating)) and not np.isfinite(float(value)):
        paths.append(prefix)
    return paths


def _terminal_numeric_failure(
    cfg: ExperimentConfig,
    exc: Exception,
    *,
    phase: str,
    attempted_round: int,
    completed_rounds: int,
) -> dict[str, object] | None:
    """Classify only prespecified fail-closed numerical stress failures.

    This is deliberately narrow: unrelated exceptions still invalidate the
    run.  The returned record contains no model, gradient, or private sample.
    """

    if cfg.eval.terminal_failure_policy != "stress_zero_utility_v1":
        return None
    message = str(exc)
    eligible = (
        (
            isinstance(exc, FloatingPointError)
            and phase == "post_round_evaluation"
            and message.startswith("nonfinite evaluation scalars: ")
        )
        or (
            isinstance(exc, MessageValidationError)
            and message == "candidate must contain only finite values"
        )
        or (
            isinstance(exc, ValueError)
            and message
            in {
                "local training candidate contains non-finite values",
                "mixed candidate must contain only finite values",
            }
        )
    )
    if not eligible:
        return None
    failure_round = attempted_round + 1
    return {
        "schema": "bydef.dfl.terminal-failure.v1",
        "policy": "stress_zero_utility_v1",
        "kind": "fail_closed_nonfinite_model_or_metric",
        "phase": phase,
        "exception_type": type(exc).__name__,
        "reason": message,
        "attempted_round_index": attempted_round,
        "failure_round": failure_round,
        "completed_protocol_rounds": completed_rounds,
        "planned_rounds": cfg.fed.rounds,
        "private_mechanism_steps": failure_round,
        "utility_penalty": "zero_from_failure_round_through_planned_horizon",
        "auc_rule": "trapezoidal_to_zero_at_failure_round_then_zero_to_horizon",
        "undefined_non_utility_metrics": "null",
        "fail_closed": True,
        "primary_title_gate_eligible": False,
    }


def _evaluate_peers(
    model,
    peers,
    honest,
    loader,
    device: str,
    *,
    backend: str,
    peer_chunk_size: int,
    oom_policy: str,
) -> tuple[dict[str, object], int, int]:
    node_accuracy: dict[str, float] = {}
    node_loss: dict[str, float] = {}
    unique_hashes: list[str] = []
    unique_models: list[np.ndarray] = []
    for peer_id in honest:
        model_hash = peers[peer_id].model_hash
        if model_hash not in unique_hashes:
            unique_hashes.append(model_hash)
            unique_models.append(np.array(peers[peer_id].model, copy=True))
    values_by_model, resolved_chunk = evaluate_parameter_vectors(
        model,
        unique_models,
        loader,
        device,
        backend=backend,
        peer_chunk_size=peer_chunk_size,
        oom_policy=oom_policy,
    )
    evaluated = dict(zip(unique_hashes, values_by_model, strict=True))
    for peer_id in honest:
        model_hash = peers[peer_id].model_hash
        loss, accuracy = evaluated[model_hash]
        node_loss[peer_id] = float(loss)
        node_accuracy[peer_id] = float(accuracy)
    values = np.asarray(list(node_accuracy.values()), dtype=np.float64)
    losses = np.asarray(list(node_loss.values()), dtype=np.float64)
    return {
        "honest_node_accuracy": node_accuracy,
        "honest_accuracy_mean": float(values.mean()),
        "honest_accuracy_median": float(np.median(values)),
        "honest_accuracy_p10": float(np.quantile(values, 0.1)),
        "honest_accuracy_worst": float(values.min()),
        "honest_loss_mean": float(losses.mean()),
    }, resolved_chunk, len(unique_models)


def _attack_hook(
    attack: MessageAttack | None,
    peers: Mapping[str, DflPeer],
    topology: Topology,
    byzantine: set[str],
    seed: int,
    attack_stream_id: str,
    round_index: int,
    params: Mapping[str, object],
    counters: dict[str, int | float],
    clipping_radius: float | None = None,
    reference_radius: float | None = None,
    signing_identities: Mapping[str, Ed25519Identity] | None = None,
    realized_influence: dict[str, float] | None = None,
):
    node_index = {f"p{index}": index for index in range(topology.n)}
    weight_matrix = topology.weights
    candidate_cache: dict[str, np.ndarray] = {}

    def candidate(peer_id: str) -> np.ndarray:
        if peer_id in candidate_cache:
            return candidate_cache[peer_id]
        peer = peers[peer_id]
        # All publication graphs are connected.  Outbound returns an immutable
        # message view of the trained candidate and does not route it.
        candidate_cache[peer_id] = peer.outbound(peer.neighbors[0]).candidate
        return candidate_cache[peer_id]

    def hook(message: PeerMessage) -> PeerMessage:
        outgoing = message
        # Publication message attacks define what a Byzantine sender delivers
        # to an honest recipient.  A colluder-to-colluder edge is still routed
        # and counted, but has no honest victim and is outside recipient-aware
        # equations such as dissensus/state override.  Leaving that envelope's
        # trained candidate unchanged gives those otherwise unconstrained
        # internal edges a deterministic, outcome-independent convention.
        if (
            attack is not None
            and message.sender in byzantine
            and message.recipient not in byzantine
        ):
            # Only peers trained in this phase can contribute a message.  This
            # matters under churn: querying an offline peer's outbound state is
            # invalid, and its Metropolis mass is transferred to the
            # recipient's own candidate by the declared self-weight policy.
            active = {
                peer_id
                for peer_id, peer in peers.items()
                if peer.active_round == round_index
            }
            recipient_neighbors = (
                message.recipient,
                *(
                    peer_id
                    for peer_id in peers[message.recipient].neighbors
                    if peer_id in active
                ),
            )
            view = attack_view(attack.name)
            honest_candidates = (
                {
                    peer_id: candidate(peer_id)
                    for peer_id in recipient_neighbors
                    if peer_id not in byzantine
                }
                if view == "omniscient_recipient_view"
                else {}
            )
            # A colluder view exposes only what the Byzantine coalition already
            # owns: the colluders' own trained candidates and round bases.
            byzantine_candidates = (
                {peer_id: candidate(peer_id) for peer_id in sorted(active & byzantine)}
                if view == "colluder_view"
                else {}
            )
            byzantine_base_models = (
                {peer_id: peers[peer_id].model for peer_id in byzantine_candidates}
                if byzantine_candidates
                else {}
            )
            row = weight_matrix[node_index[message.recipient]]
            mixing_weights = {
                peer_id: float(row[node_index[peer_id]]) for peer_id in recipient_neighbors
            }
            mixing_weights[message.recipient] += sum(
                float(row[node_index[peer_id]])
                for peer_id in peers[message.recipient].neighbors
                if peer_id not in active
            )
            byzantine_senders = [
                peer_id
                for peer_id in peers[message.recipient].neighbors
                if peer_id in byzantine and peer_id in active
            ]
            victim = params.get("victim_id")
            if isinstance(victim, int):
                victim = f"p{victim}"
            if victim is None:
                honest_ids = sorted(set(peers) - byzantine, key=lambda value: int(value[1:]))
                victim = max(
                    honest_ids,
                    key=lambda peer_id: (
                        sum(neighbor in byzantine for neighbor in peers[peer_id].neighbors),
                        -int(peer_id[1:]),
                    ),
                )
            target = params.get("target_model")
            if target is None:
                target = np.zeros_like(message.candidate)
            info = {
                "seed": seed,
                "run_id": message.run,
                "attack_stream_id": attack_stream_id,
                "round": round_index,
                "base_model": peers[message.sender].model,
                "recipients": peers[message.sender].neighbors,
                "honest_candidates": honest_candidates,
                "byzantine_candidates": byzantine_candidates,
                "byzantine_base_models": byzantine_base_models,
                "mixing_weights": mixing_weights,
                "byzantine_senders": byzantine_senders,
                "target_model": target,
                "victim_id": victim,
                # The clipping radius is a public function of the declared
                # privacy parameters, so a radius-aware adversary assumes no
                # secret.  It is supplied to every method's attack, including
                # the ones that do not clip, so paired arms face one adversary.
                "clipping_radius": reference_radius,
            }
            crafted = attack.craft_message(
                message.sender, message.recipient, message.candidate, info
            )
            outgoing = PeerMessage(
                run=message.run,
                round=message.round,
                sender=message.sender,
                recipient=message.recipient,
                candidate=crafted,
                base_hash=message.base_hash,
            )
            if signing_identities is not None:
                identity = signing_identities[message.sender]
                signing_started_ns = time.perf_counter_ns()
                outgoing = outgoing.signed(identity.key_id, identity.private_key)
                counters["signing_time_ns"] = counters.get("signing_time_ns", 0) + (
                    time.perf_counter_ns() - signing_started_ns
                )
        if clipping_radius is not None and message.recipient not in byzantine:
            # Everything below recomputes, in float64, a difference the mixing
            # rule already computes for itself; it exists only to populate the
            # C1 diagnostics and the realized-influence record.  Only
            # fixed_radius_clipping supplies a radius, so only Bydef pays it --
            # which would silently inflate its measured mixing cost against the
            # reproduced rules in C4.  Time it so the cost comparison can be
            # reported net of the instrument.
            diagnostic_started_ns = time.perf_counter_ns()
            difference = np.asarray(outgoing.candidate, dtype=np.float64) - np.asarray(
                candidate(message.recipient), dtype=np.float64
            )
            scale = float(np.max(np.abs(difference)))
            norm = (
                0.0
                if scale == 0.0
                else scale * float(np.linalg.norm(difference / scale))
            )
            prefix = "byzantine" if message.sender in byzantine else "honest"
            counters[f"{prefix}_edge_count"] = counters.get(
                f"{prefix}_edge_count", 0
            ) + 1
            if norm > clipping_radius:
                counters[f"{prefix}_clipped_count"] = counters.get(
                    f"{prefix}_clipped_count", 0
                ) + 1
            counters[f"{prefix}_max_difference_norm"] = max(
                float(counters.get(f"{prefix}_max_difference_norm", 0.0)), norm
            )
            if prefix == "honest":
                # Distortion this edge suffers because the honest difference is
                # clipped: ||clip_tau(z) - z|| = (||z|| - tau)_+ (Proposition 3).
                counters["honest_clipping_distortion_sum"] = float(
                    counters.get("honest_clipping_distortion_sum", 0.0)
                ) + max(0.0, norm - clipping_radius)
            elif realized_influence is not None:
                # Norm of the term this Byzantine edge actually contributes to
                # the recipient's mixed state: W_ij * min(||z||, tau).  Summed
                # over Byzantine neighbours this is the realized counterpart of
                # the Proposition 1 bound.
                weight = float(
                    weight_matrix[
                        node_index[message.recipient], node_index[message.sender]
                    ]
                )
                realized_influence[message.recipient] = realized_influence.get(
                    message.recipient, 0.0
                ) + weight * min(norm, clipping_radius)
            counters["diagnostic_time_ns"] = counters.get("diagnostic_time_ns", 0) + (
                time.perf_counter_ns() - diagnostic_started_ns
            )
        counters["messages"] += 1
        counters["serialized_bytes"] += outgoing.serialized_size()
        return outgoing

    return hook


def _online_directed_edge_count(topology: Topology, online: set[str]) -> int:
    """Count directed online edges without NumPy fixed-width overflow."""

    return sum(
        int(topology.adjacency[int(left[1:]), int(right[1:])])
        for left in online
        for right in online
    )


def _updated_evaluator_capacity(
    current: int | None,
    used_chunk: int,
    unique_model_count: int,
) -> int:
    """Keep a configured capacity unless an actual OOM reduced its chunk.

    The evaluator caps its effective chunk by the number of distinct supplied
    models.  That cap is not evidence that the configured capacity is unsafe.
    A smaller value is therefore adopted only when it is below both the
    current capacity and the number of models that were actually evaluated.
    """

    if used_chunk <= 0 or unique_model_count <= 0:
        raise ValueError("evaluator chunk and unique-model count must be positive")
    if current is None:
        return used_chunk
    return used_chunk if used_chunk < min(current, unique_model_count) else current


def _emulation_rule_kwargs(cfg: ExperimentConfig) -> dict[str, float | int | None]:
    if cfg.dfl.algorithm == "fixed_radius_clipping":
        return {"radius": cfg.dfl.clipping_radius}
    if cfg.dfl.algorithm == "clipped_gossip":
        return {
            "radius": (
                cfg.dfl.clipping_radius if cfg.dfl.threshold_rule == "fixed" else None
            )
        }
    return {}


def _quality_from_service_metrics(
    metrics: Mapping[str, Mapping[str, object]],
    honest: tuple[str, ...],
) -> dict[str, object]:
    if set(metrics) != set(honest):
        raise ValueError("peer-service evaluation must cover every honest peer")
    node_accuracy: dict[str, float] = {}
    node_loss: dict[str, float] = {}
    for peer in honest:
        accuracy = metrics[peer].get("accuracy")
        loss = metrics[peer].get("loss")
        if (
            isinstance(accuracy, bool)
            or not isinstance(accuracy, (int, float))
            or not 0.0 <= float(accuracy) <= 1.0
        ):
            raise ValueError(f"peer-service accuracy for {peer} is invalid")
        if (
            isinstance(loss, bool)
            or not isinstance(loss, (int, float))
            or not np.isfinite(float(loss))
            or float(loss) < 0.0
        ):
            raise ValueError(f"peer-service loss for {peer} is invalid")
        node_accuracy[peer] = float(accuracy)
        node_loss[peer] = float(loss)
    values = np.asarray(list(node_accuracy.values()), dtype=np.float64)
    losses = np.asarray(list(node_loss.values()), dtype=np.float64)
    return {
        "honest_node_accuracy": node_accuracy,
        "honest_accuracy_mean": float(values.mean()),
        "honest_accuracy_median": float(np.median(values)),
        "honest_accuracy_p10": float(np.quantile(values, 0.1)),
        "honest_accuracy_worst": float(values.min()),
        "honest_loss_mean": float(losses.mean()),
    }


def _sketched_service_disagreement(
    metrics: Mapping[str, Mapping[str, object]],
    honest: tuple[str, ...],
    topology: Topology,
) -> dict[str, float | str | int]:
    """Estimate model disagreement from fixed scalar Rademacher projections.

    Each process returns ``k`` scalar projections.  The controller never sees a
    model-shaped value; averaging squared projection differences estimates the
    corresponding squared Euclidean distance without creating a global model.
    """

    projections: dict[str, np.ndarray] = {}
    sketch_count: int | None = None
    for peer in honest:
        raw = metrics.get(peer, {}).get("model_projections")
        declared = metrics.get(peer, {}).get("sketch_count")
        if (
            not isinstance(raw, list)
            or not raw
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(float(value))
                for value in raw
            )
            or isinstance(declared, bool)
            or not isinstance(declared, int)
            or declared != len(raw)
        ):
            raise ValueError(f"peer-service model sketch for {peer} is invalid")
        if sketch_count is None:
            sketch_count = declared
        elif sketch_count != declared:
            raise ValueError("peer-service model sketches use inconsistent dimensions")
        projections[peer] = np.asarray(raw, dtype=np.float64)

    def distance(left: str, right: str) -> float:
        delta = projections[left] - projections[right]
        return float(np.sqrt(max(0.0, float(np.mean(delta * delta)))))

    pair_squared: list[float] = []
    for left in range(len(honest)):
        for right in range(left + 1, len(honest)):
            value = distance(honest[left], honest[right])
            pair_squared.append(value * value)
    pair_disagreement = (
        float(np.sqrt(np.mean(pair_squared))) if pair_squared else 0.0
    )

    honest_set = set(honest)
    edge_values: list[float] = []
    for left in range(topology.n):
        for right in range(left + 1, topology.n):
            left_id, right_id = f"p{left}", f"p{right}"
            if (
                topology.adjacency[left, right]
                and left_id in honest_set
                and right_id in honest_set
            ):
                edge_values.append(distance(left_id, right_id))
    return {
        "honest_pair_disagreement": pair_disagreement,
        "honest_edge_disagreement_mean": (
            float(np.mean(edge_values)) if edge_values else 0.0
        ),
        "honest_edge_disagreement_max": (
            float(np.max(edge_values)) if edge_values else 0.0
        ),
        "disagreement_scope": "deterministic_rademacher_projection_estimate",
        "disagreement_sketch_count": int(sketch_count or 0),
    }


def _service_event_record(event: PeerServiceEvent) -> dict[str, object]:
    record = asdict(event)
    state_hash = record.pop("state_hash")
    record["model_hash"] = state_hash
    return record


def _ordered_service_events(events: tuple[PeerServiceEvent, ...]) -> list[PeerServiceEvent]:
    phase_order = {"offline": 0, "train": 0, "send": 1, "receive": 2, "finalize": 3}
    return sorted(
        events,
        key=lambda event: (
            phase_order[event.phase],
            int(event.peer[1:]),
            -1 if event.neighbor is None else int(event.neighbor[1:]),
            "" if event.message_hash is None else event.message_hash,
        ),
    )


def _execute_dfl_emulation(
    *,
    cfg: ExperimentConfig,
    seeds: Mapping[str, int],
    topology: Topology,
    placement: PlacementResult,
    fed_data,
    model,
    initial: np.ndarray,
    dimension: int,
    node_order: tuple[str, ...],
    byzantine: set[str],
    honest: tuple[str, ...],
    churn,
    logger: RunLogger,
    manifest: dict[str, object],
    run_name: str,
    run_started_ns: int,
    setup_time: float,
    setup_time_ns: int,
    device: str,
    clipping_radius: float,
    noise_multipliers: Mapping[str, float] | None,
    identities: Mapping[str, Ed25519Identity] | None,
    health_monitor: _GpuHealthMonitor | None,
) -> DflRunResult:
    """Execute real local training inside neighbor-connected peer processes."""

    weights = topology.weights
    rule_kwargs = _emulation_rule_kwargs(cfg)
    if cfg.dfl.algorithm == "fixed_radius_clipping":
        rule_kwargs["radius"] = clipping_radius
    gossip_step = cfg.dfl.gossip_lr if cfg.dfl.gossip_lr > 0 else 1.0
    sketch_seed = derive_seed(
        "bydef-dfl-emulation-sketch-v1",
        seeds["model_init"],
        seeds["graph"],
    )
    specs: dict[str, PeerServiceSpec] = {}
    for index, peer_id in enumerate(node_order):
        neighbors = tuple(f"p{value}" for value in topology.neighbors[index])
        peer_weights = {peer_id: float(weights[index, index])}
        peer_weights.update(
            {
                neighbor: float(weights[index, int(neighbor[1:])])
                for neighbor in neighbors
            }
        )
        training = PeerTrainingSpec(
            model=copy.deepcopy(model).cpu(),
            fed_config=copy.deepcopy(cfg.fed),
            train_dataset=Subset(
                fed_data.train,
                np.asarray(fed_data.client_indices[index], dtype=np.int64).tolist(),
            ),
            test_dataset=(
                fed_data.development
                if cfg.eval.dataset_split == "development"
                else fed_data.test
            ),
            peer_index=index,
            batch_size=cfg.data.batch_size,
            test_batch_size=cfg.data.test_batch_size,
            local_seed=seeds["local"],
            device=device,
            attack_name=cfg.attack.name,
            attack_params=dict(cfg.attack.params),
            num_classes=fed_data.meta.num_classes,
            byzantine=peer_id in byzantine,
            sketch_seed=sketch_seed,
            privacy_config=(
                copy.deepcopy(cfg.privacy)
                if cfg.privacy.mechanism == "record_dp_sgd" and peer_id not in byzantine
                else None
            ),
            sample_rate=(
                float(cfg.privacy.expected_batch_size)
                / len(fed_data.client_indices[index])
                if cfg.privacy.mechanism == "record_dp_sgd" and peer_id not in byzantine
                else 0.0
            ),
            noise_multiplier=(
                float(noise_multipliers[peer_id])
                if cfg.privacy.mechanism == "record_dp_sgd" and peer_id not in byzantine
                else 0.0
            ),
            privacy_max_steps=(
                cfg.fed.rounds
                if cfg.privacy.mechanism == "record_dp_sgd" and peer_id not in byzantine
                else 0
            ),
        )
        neighborhood = {peer_id, *neighbors}
        specs[peer_id] = PeerServiceSpec(
            peer_id=peer_id,
            run_id=cfg.run.id,
            initial_model=initial,
            neighbors=neighbors,
            weights=peer_weights,
            rule_name=cfg.dfl.algorithm,
            rule_kwargs=rule_kwargs,
            byzantine_budget=cfg.dfl.local_byzantine_budget,
            gossip_step=gossip_step,
            training=training,
            message_attack_name=cfg.attack.name,
            message_attack_params=dict(cfg.attack.params),
            attack_seed=seeds["attack"],
            attack_stream_id=_attack_stream_id(seeds["attack"]),
            byzantine=peer_id in byzantine,
            signing_private_key=(
                None if identities is None else identities[peer_id].private_bytes()
            ),
            membership_public_keys=(
                None
                if identities is None
                else {peer: identities[peer].public_bytes() for peer in neighborhood}
            ),
        )

    history: list[dict] = []
    accuracy_curve: list[tuple[int, float]] = []
    node_accuracy_curves: dict[str, list[tuple[int, float]]] = {}
    total_messages = 0
    total_bytes = 0
    total_mix_time = 0.0
    total_local_time = 0.0
    total_mix_time_ns = 0
    total_local_time_ns = 0
    total_signing_time_ns = 0
    total_verification_time_ns = 0
    evaluation_time = 0.0
    evaluation_time_ns = 0
    post_round_evaluation_time_ns = 0
    evaluation_passes = 0
    round_compute_time_ns = 0
    event_cursor = 0
    started_ns = time.perf_counter_ns()

    try:
        controller = launch_multiprocess_dfl(
            specs,
            topology.adjacency,
            node_order,
            response_timeout=600.0,
            message_timeout=600.0,
            gpu_concurrency=cfg.dfl.gpu_concurrency or cfg.n,
        )
    finally:
        # The parent runner does not retain duplicate model/dataset-bearing
        # launch bundles after peer ownership has transferred (or failed).
        specs.clear()
    with controller:
        # Multiprocess bootstrap is part of emulation setup, not unattributed
        # experiment time.
        setup_time_ns = time.perf_counter_ns() - run_started_ns
        setup_time = setup_time_ns / 1_000_000_000
        started_ns = time.perf_counter_ns()
        eval_tick_ns = _phase_start_ns(device)
        initial_metrics = controller.evaluate(honest)
        sketch_metrics = controller.inspect_models(honest)
        initial_eval = _quality_from_service_metrics(initial_metrics, honest)
        initial_disagreement = _sketched_service_disagreement(
            sketch_metrics, honest, topology
        )
        initial_evaluation_time_ns = _phase_elapsed_ns(eval_tick_ns, device)
        initial_evaluation_time = initial_evaluation_time_ns / 1_000_000_000
        evaluation_time += initial_evaluation_time
        evaluation_time_ns += initial_evaluation_time_ns
        last_quality = initial_eval
        last_disagreement = initial_disagreement
        accuracy_curve.append((0, float(initial_eval["honest_accuracy_mean"])))
        node_accuracy_curves = {
            peer_id: [(0, float(accuracy))]
            for peer_id, accuracy in initial_eval["honest_node_accuracy"].items()
        }

        for round_index in range(cfg.fed.rounds):
            online = set(churn[round_index])
            round_tick_ns = _phase_start_ns(device)
            result = controller.run_round(round_index, online=online)
            round_metrics = dict(result.last_round_metrics)
            current_events = tuple(result.events[event_cursor:])
            event_cursor = len(result.events)
            for event in _ordered_service_events(current_events):
                logger.log_event(_service_event_record(event))

            honest_release_hashes: dict[str, str] = {}
            honest_set = set(honest)
            for event in current_events:
                if event.phase != "train" or event.peer not in honest_set:
                    continue
                if event.peer in honest_release_hashes:
                    raise RuntimeError(
                        f"honest peer {event.peer} emitted multiple train releases "
                        f"in round {round_index}"
                    )
                if not isinstance(event.state_hash, str) or len(event.state_hash) != 64:
                    raise RuntimeError(
                        f"honest peer {event.peer} emitted an invalid train release hash "
                        f"in round {round_index}"
                    )
                honest_release_hashes[event.peer] = event.state_hash

            message_count = int(round_metrics["message_count"])
            serialized_bytes = int(round_metrics["serialized_bytes"])
            local_time = float(round_metrics["local_train_time_s"])
            mixing_time = float(round_metrics["mixing_time_s"])
            total_messages += message_count
            total_bytes += serialized_bytes
            total_local_time += local_time
            total_mix_time += mixing_time
            local_time_ns = int(round(local_time * 1_000_000_000))
            mixing_time_ns = int(round(mixing_time * 1_000_000_000))
            total_local_time_ns += local_time_ns
            total_mix_time_ns += mixing_time_ns
            total_signing_time_ns += int(round_metrics.get("signing_time_ns", 0))
            total_verification_time_ns += int(
                round_metrics.get("verification_time_ns", 0)
            )
            round_elapsed_ns = _phase_elapsed_ns(round_tick_ns, device)
            round_compute_time_ns += round_elapsed_ns
            record: dict[str, object] = {
                "round": round_index,
                "n_online": len(online),
                "n_honest_online": len(online - byzantine),
                "online_peers": sorted(online, key=lambda value: int(value[1:])),
                "message_count": message_count,
                "serialized_bytes": serialized_bytes,
                "expected_online_directed_edges": _online_directed_edge_count(
                    topology, online
                ),
                "local_train_time_s": local_time,
                "local_train_time_ns": local_time_ns,
                "mixing_time_s": mixing_time,
                "mixing_time_ns": mixing_time_ns,
                "round_compute_time_ns": round_elapsed_ns,
                "signing_time_ns": int(round_metrics.get("signing_time_ns", 0)),
                "verification_time_ns": int(
                    round_metrics.get("verification_time_ns", 0)
                ),
                "peer_model_hashes": dict(result.peer_hashes),
                "honest_release_hashes": honest_release_hashes,
            }
            if round_index == 0:
                record["initial_honest_node_accuracy"] = dict(
                    initial_eval["honest_node_accuracy"]
                )
            if (
                (round_index + 1) % cfg.eval.test_every == 0
                or round_index == cfg.fed.rounds - 1
            ):
                eval_tick_ns = _phase_start_ns(device)
                quality_metrics = controller.evaluate(honest)
                sketch_metrics = controller.inspect_models(honest)
                quality = _quality_from_service_metrics(quality_metrics, honest)
                last_disagreement = _sketched_service_disagreement(
                    sketch_metrics, honest, topology
                )
                evaluation_elapsed_ns = _phase_elapsed_ns(eval_tick_ns, device)
                evaluation_time_ns += evaluation_elapsed_ns
                post_round_evaluation_time_ns += evaluation_elapsed_ns
                evaluation_time = evaluation_time_ns / 1_000_000_000
                evaluation_passes += 1
                last_quality = quality
                record.update(quality)
                record.update(last_disagreement)
                record["evaluation_time_ns"] = evaluation_elapsed_ns
                evaluation_round = round_index + 1
                accuracy_curve.append(
                    (evaluation_round, float(quality["honest_accuracy_mean"]))
                )
                for peer_id, accuracy in quality["honest_node_accuracy"].items():
                    node_accuracy_curves[peer_id].append(
                        (evaluation_round, float(accuracy))
                    )
                logger.info(
                    f"  round {round_index}: honest-mean={quality['honest_accuracy_mean']:.4f} "
                    f"worst={quality['honest_accuracy_worst']:.4f} online={len(online)}"
                )
            logger.log_round(record)
            history.append(record)

        final_quality = last_quality
        x = np.asarray([point[0] for point in accuracy_curve], dtype=np.float64)
        y = np.asarray([point[1] for point in accuracy_curve], dtype=np.float64)
        auc = float(
            np.sum((y[:-1] + y[1:]) * (x[1:] - x[:-1]) * 0.5)
            / max(cfg.fed.rounds, 1)
        )
        threshold_round = next(
            (
                int(round_value)
                for round_value, value in accuracy_curve
                if value >= cfg.eval.accuracy_threshold
            ),
            None,
        )
        recovery, recovery_episodes, unrecovered_episodes = _churn_recovery(
            churn,
            honest,
            node_accuracy_curves,
        )
        training_time_ns = _phase_elapsed_ns(started_ns, device)
        training_time = training_time_ns / 1_000_000_000
        disagreement = last_disagreement
        peak_peer_payload = int(initial.nbytes * (2 + topology.metrics.max_degree))
        peak_gpu = max(
            float(value.get("peak_process_gpu_mem_mb", 0.0))
            for value in sketch_metrics.values()
        )
        final: dict[str, object] = {
            **final_quality,
            **disagreement,
            "honest_accuracy_auc": auc,
            "honest_mean_accuracy_auc": auc,
            "final_honest_mean_accuracy": final_quality["honest_accuracy_mean"],
            "final_honest_median_accuracy": final_quality["honest_accuracy_median"],
            "final_honest_p10_accuracy": final_quality["honest_accuracy_p10"],
            "worst_honest_node_accuracy": final_quality["honest_accuracy_worst"],
            "consensus_error": disagreement["honest_pair_disagreement"],
            "edge_disagreement": disagreement["honest_edge_disagreement_mean"],
            "accuracy_threshold": cfg.eval.accuracy_threshold,
            "rounds_to_threshold": threshold_round,
            "clean_to_attack_degradation": None,
            "churn_recovery_rounds": recovery,
            "mean_observed_churn_recovery_rounds": recovery,
            "churn_recovery_episode_count": recovery_episodes,
            "churn_unrecovered_episode_count": unrecovered_episodes,
            "churn_right_censored_episode_count": unrecovered_episodes,
            "churn_right_censored_fraction": (
                float(unrecovered_episodes / recovery_episodes)
                if recovery_episodes
                else None
            ),
            "churn_recovery_estimator": "mean_observed_uncensored_episodes",
            "churn_recovery_scope": "per_peer_accuracy_after_return",
            "initial_honest_node_accuracy": dict(initial_eval["honest_node_accuracy"]),
            "initial_disagreement": dict(initial_disagreement),
            "honest_mean_accuracy_curve": [
                {"round": point, "accuracy": value} for point, value in accuracy_curve
            ],
            "wall_clock_s": training_time,
            "setup_time_seconds": setup_time,
            "setup_time_ns": setup_time_ns,
            "initial_evaluation_time_seconds": initial_evaluation_time,
            "initial_evaluation_time_ns": initial_evaluation_time_ns,
            "evaluation_time_seconds": evaluation_time,
            "evaluation_time_ns": evaluation_time_ns,
            "post_round_evaluation_time_ns": post_round_evaluation_time_ns,
            "post_round_evaluation_passes": evaluation_passes,
            "mean_post_round_evaluation_time_seconds": (
                max(0.0, evaluation_time - initial_evaluation_time)
                / max(evaluation_passes, 1)
            ),
            "local_train_time_s": total_local_time,
            "local_train_time_ns": total_local_time_ns,
            "mixing_time_s": total_mix_time,
            "mixing_time_seconds": total_mix_time,
            "mixing_time_ns": total_mix_time_ns,
            # Peer-owned execution runs no per-edge C1 diagnostic, so the net
            # figure equals the gross one.  The fields are still emitted so a
            # consumer never has to branch on execution mode.
            "clipping_diagnostic_time_ns": 0,
            "mixing_time_excluding_diagnostics_ns": total_mix_time_ns,
            "mixing_time_excluding_diagnostics_seconds": total_mix_time,
            "round_compute_time_ns": round_compute_time_ns,
            "completed_protocol_rounds": cfg.fed.rounds,
            "planned_rounds": cfg.fed.rounds,
            "mean_mixing_time_s": total_mix_time / max(len(history), 1),
            "messages": total_messages,
            "directed_messages": total_messages,
            "serialized_bytes": total_bytes,
            "mean_online": float(np.mean([len(value) for value in churn])),
            "model_bytes": int(initial.nbytes),
            "estimated_peak_protocol_model_buffer_bytes": peak_peer_payload,
            "estimated_peak_peer_model_bytes": peak_peer_payload,
            "peak_per_peer_memory_bytes": peak_peer_payload,
            "peak_per_peer_memory_scope": "protocol_model_payloads_only",
            "peak_process_gpu_mem_mb": peak_gpu,
            "peer_model_hashes": dict(controller.result().peer_hashes),
            "graph_hash": topology.graph_hash,
            "conformant": placement.conformant,
            "assumption_condition": (
                "conformant" if placement.conformant else "assumption_violation"
            ),
            "signing_time_ns": total_signing_time_ns,
            "signature_verification_time_ns": total_verification_time_ns,
        }
        if cfg.privacy.mechanism == "record_dp_sgd":
            privacy_reports = {
                peer: dict(sketch_metrics[peer]["privacy_report"])
                for peer in honest
            }
            observed_epsilon_upper = max(
                float(report["epsilon"]) for report in privacy_reports.values()
            )
            epsilon_upper = float(manifest["privacy"]["precomputed_epsilon_upper"])
            independent_epsilon_upper = float(
                manifest["privacy"]["independent_epsilon_upper"]
            )
            if (
                max(epsilon_upper, independent_epsilon_upper)
                > cfg.privacy.target_epsilon + 1e-3
            ):
                raise RuntimeError("completed emulated transcript exceeds target epsilon")
            final["privacy"] = {
                "claim_unit": "records_held_by_honest_peers",
                "epsilon_upper": epsilon_upper,
                "independent_epsilon_upper": independent_epsilon_upper,
                "observed_epsilon_upper": observed_epsilon_upper,
                "delta": cfg.privacy.target_delta,
                "accounting_horizon_steps": cfg.privacy.accounting_horizon_steps,
                "peer_reports": privacy_reports,
                "all_peers_within_budget": True,
                "secret_seed_retained": False,
            }
        final_probe_time_ns = 0
        final_probe_time = 0.0
        if cfg.attack.name == "backdoor":
            probe_tick_ns = _phase_start_ns(device)
            probe_metrics = controller.evaluate(honest, include_backdoor=True)
            values = [float(probe_metrics[peer]["backdoor_asr"]) for peer in honest]
            hits = sum(int(probe_metrics[peer]["backdoor_asr_hits"]) for peer in honest)
            trials = sum(int(probe_metrics[peer]["backdoor_asr_trials"]) for peer in honest)
            if trials <= 0:
                raise ValueError("backdoor ASR requires at least one non-target example")
            final["backdoor_asr_mean"] = float(hits / trials)
            final["backdoor_asr"] = final["backdoor_asr_mean"]
            final["backdoor_asr_hit_count"] = hits
            final["backdoor_asr_trial_count"] = trials
            final["backdoor_asr_peer_count"] = len(values)
            final["backdoor_asr_definition"] = (
                "pooled_honest_peer_non_target_triggered_predictions"
            )
            final_probe_time_ns = _phase_elapsed_ns(probe_tick_ns, device)
            final_probe_time = final_probe_time_ns / 1_000_000_000
        emulation_events = controller.result().events

    total_time_ns = _phase_elapsed_ns(run_started_ns, device)
    total_time = total_time_ns / 1_000_000_000
    final["final_probe_time_seconds"] = final_probe_time
    final["final_probe_time_ns"] = final_probe_time_ns
    final["total_time_seconds"] = total_time
    final["total_time_ns"] = total_time_ns
    final["phase_timing_ns"] = {
        "setup": setup_time_ns,
        "initial_evaluation": initial_evaluation_time_ns,
        "round_compute_total": round_compute_time_ns,
        "post_round_evaluation_total": post_round_evaluation_time_ns,
        "final_probe": final_probe_time_ns,
        "total": total_time_ns,
    }
    if health_monitor is not None:
        final["gpu_health_monitor"] = health_monitor.finish()
    logger.info(
        f"[{run_name}] DONE honest-mean={final['honest_accuracy_mean']:.4f} "
        f"auc={auc:.4f} messages={total_messages}"
    )
    manifest.update(
        {
            "status": "complete",
            "final": final,
            "artifact_hashes": logger.artifact_hashes(),
        }
    )
    logger.write_manifest(manifest)
    return DflRunResult(
        config=cfg,
        run_dir=logger.dir.as_posix(),
        history=history,
        final=final,
    )


def run_dfl_experiment(
    cfg: ExperimentConfig, download: bool = True, log_console: bool = True
) -> DflRunResult:
    """Run one immutable seed-level DFL experiment."""

    run_started_ns = time.perf_counter_ns()
    cfg.validate()
    if cfg.run.mode not in {"dfl_sim", "dfl_emu"} or not cfg.dfl.enabled:
        raise ValueError("run_dfl_experiment requires an enabled dfl_sim/dfl_emu config")
    if cfg.run.mode == "dfl_emu" and attack_view(cfg.attack.name) != "sender_local":
        raise ValueError(
            "dfl_emu peers own their models and cannot supply a colluder or "
            f"omniscient candidate view; {cfg.attack.name!r} is dfl_sim only"
        )

    seeds = _resolved_seed_bundle(cfg)
    seed_everything(cfg.run.seed, deterministic=cfg.run.deterministic)
    device = device_string(cfg.run.device)
    health_monitor = (
        _GpuHealthMonitor(
            strict_vram=cfg.run.plan_schema == PUBLICATION_PLAN_SCHEMA
        )
        if device == "cuda"
        and (
            cfg.run.plan_schema == PUBLICATION_PLAN_SCHEMA
            or cfg.run.block == "development_or_timing_not_a_claim_source"
        )
        else None
    )
    topology = _make_topology(cfg, seeds["graph"])
    if cfg.dfl.local_byzantine_budget > topology.metrics.min_degree:
        raise ValueError("local Byzantine budget exceeds the minimum graph degree")
    if (
        cfg.dfl.algorithm == "bridge_trimmed"
        and topology.metrics.min_degree < 2 * cfg.dfl.local_byzantine_budget + 1
    ):
        raise ValueError("BRIDGE-style trimming requires min_degree >= 2b+1")
    placement = choose_byzantine_placement(
        topology,
        cfg.f,
        cfg.attack.placement,
        budget=cfg.dfl.local_byzantine_budget,
        seed=seeds["placement"],
    )
    if cfg.attack.placement != "assumption_violation" and not placement.conformant:
        raise ValueError("a conformant DFL run may not exceed its graph/adversary assumptions")

    fed_data = make_federated_data(
        cfg,
        download=download,
        partition_seed=seeds["data_partition"],
        topology_adjacency=topology.adjacency,
    )
    seed_everything(seeds["model_init"], deterministic=cfg.run.deterministic)
    template_device = device if cfg.run.mode == "dfl_sim" else "cpu"
    model = build_model(cfg.model.name, fed_data.meta).to(template_device)
    initial = flatten_params(model).detach().cpu().numpy().astype(np.float32, copy=True)
    dimension = num_params(model)

    node_order = tuple(f"p{index}" for index in range(cfg.n))
    byzantine = {f"p{index}" for index in placement.nodes}
    honest = tuple(peer for peer in node_order if peer not in byzantine)
    privacy_enabled = cfg.privacy.mechanism == "record_dp_sgd"
    # Canaries join the audited peer's local dataset before sampling rates are
    # resolved, so the accountant sees the dataset that is actually trained on.
    audit_plan = _build_audit_plan(cfg, fed_data, honest)
    audited_peer = None if audit_plan is None else audit_plan["peer_id"]
    private_sample_rates = {
        peer: float(cfg.privacy.expected_batch_size)
        / _peer_sample_count(fed_data, peer, audit_plan)
        for peer in honest
    }
    noise_multipliers: dict[str, float] | None = None
    privacy_epsilon_upper: float | None = None
    independent_privacy_epsilon_upper: float | None = None
    clipping_radius = cfg.dfl.clipping_radius
    radius_noise_multiplier: float | None = None
    reference_radius: float | None = None
    accounting_horizon_steps = (
        cfg.privacy.accounting_horizon_steps or cfg.fed.rounds
    )
    if privacy_enabled:
        noise_multipliers = {
            peer: (
                float(cfg.privacy.noise_multiplier)
                if cfg.privacy.noise_multiplier > 0
                else calibrate_noise_multiplier(
                    sample_rates=[sample_rate],
                    steps=accounting_horizon_steps,
                    target_epsilon=cfg.privacy.target_epsilon,
                    target_delta=cfg.privacy.target_delta,
                )
            )
            for peer, sample_rate in private_sample_rates.items()
        }
        privacy_epsilon_upper = max(
            epsilon_for_schedule(
                noise_multiplier=noise_multipliers[peer],
                sample_rate=sample_rate,
                steps=cfg.fed.rounds,
                delta=cfg.privacy.target_delta,
            )
            for peer, sample_rate in private_sample_rates.items()
        )
        independent_privacy_epsilon_upper = max(
            independent_epsilon_for_schedule(
                noise_multiplier=noise_multipliers[peer],
                sample_rate=sample_rate,
                steps=cfg.fed.rounds,
                delta=cfg.privacy.target_delta,
            )
            for peer, sample_rate in private_sample_rates.items()
        )
        certified_epsilon_upper = max(
            privacy_epsilon_upper, independent_privacy_epsilon_upper
        )
        if certified_epsilon_upper > cfg.privacy.target_epsilon + 1e-3:
            raise ValueError(
                "configured privacy schedule exceeds target epsilon: "
                f"{certified_epsilon_upper:.6f} > {cfg.privacy.target_epsilon:.6f}"
            )
        radius_noise_multiplier = max(noise_multipliers.values())
    elif cfg.dfl.algorithm == "fixed_radius_clipping" or _needs_reference_radius(cfg):
        # A non-private run that clips, or that faces a radius-aware
        # adversary, still resolves the sigma its epsilon-matched counterpart
        # would receive for this realized partition.  The radius -- and
        # therefore the adversary -- is then identical across the private and
        # non-private arms, and only the training mechanism differs.
        if any(rate > 1.0 for rate in private_sample_rates.values()):
            raise ValueError(
                "a counterfactual privacy radius needs at least "
                f"{cfg.privacy.expected_batch_size} samples per honest peer"
            )
        radius_noise_multiplier = calibrate_noise_multiplier(
            sample_rates=private_sample_rates,
            steps=accounting_horizon_steps,
            target_epsilon=cfg.privacy.target_epsilon,
            target_delta=cfg.privacy.target_delta,
        )
    if radius_noise_multiplier is not None:
        # The reference radius is a public function of published privacy
        # parameters.  It is supplied to the adversary in every arm; only a
        # clipping rule also uses it as its mixing threshold.
        reference_radius = bydef_radius(
            kappa=cfg.dfl.clipping_kappa,
            eta=cfg.fed.lr,
            max_grad_norm=cfg.privacy.max_grad_norm,
            noise_multiplier=radius_noise_multiplier,
            dimension=dimension,
            expected_batch_size=cfg.privacy.expected_batch_size,
        )
        if cfg.dfl.algorithm == "fixed_radius_clipping":
            clipping_radius = reference_radius

    trainer = None
    private_trainer = None
    if cfg.run.mode == "dfl_sim":
        trainer = LocalTrainer(copy.deepcopy(model), cfg.fed, device)
        if privacy_enabled:
            private_trainer = PrivateLocalTrainer(
                copy.deepcopy(model),
                cfg.fed,
                cfg.privacy,
                device=device,
                sample_rates=private_sample_rates,
                noise_multiplier=noise_multipliers,
                max_steps=cfg.fed.rounds,
                mechanism_fault=MechanismFault(
                    kind=cfg.audit.mechanism_fault,
                    factor=float(cfg.audit.mechanism_fault_factor),
                ),
            )
    auditor = None
    if audit_plan is not None:
        auditor = CanaryAuditor(
            copy.deepcopy(model),
            audit_plan["canaries"],
            audit_plan["membership"],
            peer_id=audit_plan["peer_id"],
            device=device,
            max_grad_norm=cfg.privacy.max_grad_norm,
            confidence=float(cfg.audit.confidence),
            delta=float(cfg.privacy.target_delta),
        )

    identities: dict[str, Ed25519Identity] | None = None
    membership: MembershipRegistry | None = None
    if cfg.auth.message_authentication == "ed25519":
        identities = {peer: Ed25519Identity.generate(peer) for peer in node_order}
        membership = MembershipRegistry.from_identities(identities)
    weights = topology.weights
    rule = _make_rule(cfg, radius_override=clipping_radius)
    gossip_step = cfg.dfl.gossip_lr if cfg.dfl.gossip_lr > 0 else 1.0
    byzantine_weight_by_honest = {
        peer: float(
            sum(
                weights[int(peer[1:]), int(sender[1:])]
                for sender in byzantine
            )
        )
        for peer in honest
    }
    influence_record = {
        "scope": "one_round_local_neighbor_mixing",
        "gossip_relaxation_gamma": gossip_step,
        "radius_tau": (
            clipping_radius if cfg.dfl.algorithm == "fixed_radius_clipping" else None
        ),
        "byzantine_incident_weight_by_honest_peer": byzantine_weight_by_honest,
        "maximum_byzantine_incident_weight": max(
            byzantine_weight_by_honest.values(), default=0.0
        ),
        "one_set_bound_by_honest_peer": (
            {
                peer: gossip_step * clipping_radius * mass
                for peer, mass in byzantine_weight_by_honest.items()
            }
            if cfg.dfl.algorithm == "fixed_radius_clipping"
            else {}
        ),
        "two_set_bound_by_honest_peer": (
            {
                peer: 2.0 * gossip_step * clipping_radius * mass
                for peer, mass in byzantine_weight_by_honest.items()
            }
            if cfg.dfl.algorithm == "fixed_radius_clipping"
            else {}
        ),
        # Proposition 2: the bound divided by the expected magnitude of the
        # honest per-step privacy noise is kappa*gamma*sum_{j in B} W_ij --
        # free of epsilon, d, eta, C, and B.  Recording both the analytic value
        # and the ratio of the recorded quantities makes the invariance a
        # checkable per-run fact rather than an assertion.
        "expected_honest_noise_magnitude": (
            None
            if radius_noise_multiplier is None
            else bydef_radius(
                kappa=1.0,
                eta=cfg.fed.lr,
                max_grad_norm=cfg.privacy.max_grad_norm,
                noise_multiplier=radius_noise_multiplier,
                dimension=dimension,
                expected_batch_size=cfg.privacy.expected_batch_size,
            )
        ),
        "bound_to_noise_ratio_by_honest_peer": (
            {
                peer: cfg.dfl.clipping_kappa * gossip_step * mass
                for peer, mass in byzantine_weight_by_honest.items()
            }
            if cfg.dfl.algorithm == "fixed_radius_clipping"
            else {}
        ),
        "clipping_kappa": (
            float(cfg.dfl.clipping_kappa)
            if cfg.dfl.algorithm == "fixed_radius_clipping"
            else None
        ),
        "reference_radius": reference_radius,
    }
    peers: dict[str, DflPeer] = {}
    network: SynchronousNetwork | None = None
    if cfg.run.mode == "dfl_sim":
        for index, peer_id in enumerate(node_order):
            neighbors = tuple(f"p{value}" for value in topology.neighbors[index])
            peer_weights = {peer_id: float(weights[index, index])}
            peer_weights.update(
                {
                    neighbor: float(weights[index, int(neighbor[1:])])
                    for neighbor in neighbors
                }
            )
            peers[peer_id] = DflPeer(
                peer_id=peer_id,
                run_id=cfg.run.id,
                initial_model=initial,
                neighbors=neighbors,
                weights=peer_weights,
                rule=rule,
                byzantine_budget=cfg.dfl.local_byzantine_budget,
                gossip_step=gossip_step,
                signing_identity=None if identities is None else identities[peer_id],
                membership=membership,
            )
        network = SynchronousNetwork(peers, topology.adjacency, node_order=node_order)
    attack = get_message_attack(cfg.attack, num_classes=fed_data.meta.num_classes)
    test_loader = (
        fed_data.development_loader(
            cfg.data.test_batch_size, pin_memory=device == "cuda"
        )
        if cfg.eval.dataset_split == "development"
        else fed_data.test_loader(
            cfg.data.test_batch_size, pin_memory=device == "cuda"
        )
    )
    churn = _churn_schedule(
        node_order,
        byzantine,
        cfg.fed.rounds,
        cfg.fed.dropout_rate,
        cfg.dfl.churn_mean_outage,
        seeds["churn"],
    )

    run_name = f"{cfg.run.id}_seed{cfg.run.seed}_{config_hash(cfg)}"
    logger = RunLogger(cfg.run.output_dir, run_name, console=log_console, immutable=True)
    source_tree = source_tree_identity()
    topology_record = topology.metrics.to_dict()
    topology_record.update(
        {
            "kind": topology.kind,
            "effective_seed": topology.seed,
            "edges": [
                [left, right]
                for left in range(topology.n)
                for right in range(left + 1, topology.n)
                if topology.adjacency[left, right]
            ],
            "mixing_matrix_sha256": mixing_matrix_hash(topology.weights),
        }
    )
    manifest = {
        "schema": "bydef-dfl-evidence-v1",
        "status": "running",
        "cell_id": cfg.run.cell_id or cfg.run.id,
        "execution_id": cfg.run.execution_id or cfg.run.id,
        "canonical_cell_id": (
            cfg.run.logical_cell_ids[0]
            if cfg.run.logical_cell_ids
            else (cfg.run.cell_id or cfg.run.id)
        ),
        "logical_cell_ids": list(cfg.run.logical_cell_ids)
        or [cfg.run.cell_id or cfg.run.id],
        "semantic_execution_sha256": cfg.run.semantic_execution_sha256 or None,
        "scope_tier_id": cfg.run.scope_tier_id or None,
        "block": cfg.run.block or None,
        "pairing_key": cfg.run.pairing_key or None,
        "seed_pairing_key": cfg.run.seed_pairing_key or None,
        "plan_schema": cfg.run.plan_schema or None,
        "publication_plan_sha256": cfg.run.publication_plan_sha256 or None,
        "calibration_report_sha256": cfg.run.calibration_report_sha256 or None,
        "budget_status": cfg.run.budget_status or None,
        "config": cfg.to_dict(),
        "config_hash": config_hash(cfg),
        "source_sha": git_sha(),
        "source_tree_sha256": source_tree["sha256"],
        "source_tree_file_count": source_tree["file_count"],
        "source_dirty": source_tree["git_dirty"],
        "dependency_lock_sha256": _file_hash(Path(__file__).resolve().parents[3] / "poetry.lock"),
        "privacy": {
            "mechanism": cfg.privacy.mechanism,
            "claim_unit": "records_held_by_honest_peers" if privacy_enabled else "none",
            "adjacency": (
                "add_remove_record_with_fixed_public_sample_rates_and_normalizer"
                if privacy_enabled
                else "not_applicable"
            ),
            "public_side_information": (
                [
                    "benchmark_dataset_identity",
                    "fixed_membership_and_graph",
                    "fixed_per_peer_sampling_probabilities",
                    "fixed_expected_batch_normalizer",
                    "training_schedule",
                ]
                if privacy_enabled
                else []
            ),
            "composition_scope": (
                "one_deployment_transcript_up_to_accounting_horizon"
                if privacy_enabled
                else "none"
            ),
            "protected_output_scope": (
                "authenticated_honest_peer_model_messages"
                if privacy_enabled
                else "none"
            ),
            "artifact_metadata_scope": (
                "public_benchmark_instrumentation_outside_protocol_dp_release"
                if privacy_enabled
                else "none"
            ),
            "target_epsilon": cfg.privacy.target_epsilon if privacy_enabled else None,
            "target_delta": cfg.privacy.target_delta if privacy_enabled else None,
            "noise_multiplier_max": (
                max(noise_multipliers.values()) if noise_multipliers else None
            ),
            "noise_multipliers_by_peer": noise_multipliers or {},
            "sample_rates_by_peer": private_sample_rates if privacy_enabled else {},
            "precomputed_epsilon_upper": privacy_epsilon_upper,
            "independent_epsilon_upper": independent_privacy_epsilon_upper,
            "independent_accountant": (
                "google_dp_accounting_0.6.0_add_remove_rdp"
                if privacy_enabled
                else None
            ),
            "accounting_horizon_steps": accounting_horizon_steps,
            "sampling": cfg.privacy.sampling if privacy_enabled else None,
            "expected_batch_size": (
                cfg.privacy.expected_batch_size if privacy_enabled else None
            ),
            "release_policy": cfg.privacy.release_policy,
            "secret_seed_retained": False,
        },
        "authentication": {
            "mechanism": cfg.auth.message_authentication,
            "membership_key_ids": membership.manifest() if membership is not None else {},
            "trust_assumption": (
                "trusted_single_host_ephemeral_membership_bootstrap"
                if membership is not None
                else "none"
            ),
            "claim_scope": (
                "message_origin_integrity_recipient_binding_and_replay_rejection"
                if membership is not None
                else "none"
            ),
            "excluded": (
                [
                    "confidentiality",
                    "compromised_signing_keys",
                    "sybil_resistance",
                    "traffic_analysis",
                ]
                if membership is not None
                else []
            ),
        },
        "bydef_radius": {
            "value": clipping_radius if cfg.dfl.algorithm == "fixed_radius_clipping" else None,
            "formula": (
                "kappa*learning_rate*max_grad_norm*noise_multiplier*sqrt(dimension)"
                "/expected_batch_size"
                if cfg.dfl.algorithm == "fixed_radius_clipping"
                else None
            ),
            "kappa": cfg.dfl.clipping_kappa,
            "noise_multiplier": radius_noise_multiplier,
            "privacy_anchor": (
                "observed_private_noise"
                if privacy_enabled and cfg.dfl.algorithm == "fixed_radius_clipping"
                else (
                    "counterfactual_epsilon_8_noise"
                    if cfg.dfl.algorithm == "fixed_radius_clipping"
                    else None
                )
            ),
        },
        "byzantine_influence": influence_record,
        "seed_bundle": seeds,
        "attack_stream": {
            "scheme": "bydef-dfl-attack-seed-v1",
            "id": _attack_stream_id(seeds["attack"]),
        },
        "device": device,
        "dimension": dimension,
        "initial_model_hash": vector_hash(initial),
        "dataset": {
            "name": fed_data.meta.name,
            "train_size": len(fed_data.train),
            "test_size": len(fed_data.test),
            "development_size": (
                len(fed_data.development) if fed_data.development is not None else 0
            ),
            "evaluation_split": cfg.eval.dataset_split,
            "train_identity": fed_data.train_identity
            or dataset_identity(fed_data.train, fed_data.meta, "train"),
            "test_identity": fed_data.test_identity
            or dataset_identity(fed_data.test, fed_data.meta, "test"),
            "partition_hash": _partition_hash(fed_data.client_indices),
            "client_sample_counts": [len(indices) for indices in fed_data.client_indices],
            "transforms_materialized": bool(fed_data.transforms_materialized),
        },
        "topology": topology_record,
        "placement": placement.to_dict(),
        "adversary": {
            "static": True,
            "colluding": True,
            "authenticated_membership": True,
            "knowledge": (
                "local_data_poisoning"
                if attack is not None and attack.data_level
                else attack_view(cfg.attack.name)
            ),
        },
        "environment": capture_env(),
        "peer_evaluator": {
            "backend": (
                cfg.eval.peer_evaluator_backend
                if cfg.run.mode == "dfl_sim"
                else "peer_process_sequential"
            ),
            "configured_chunk_size": cfg.eval.peer_evaluator_chunk_size,
            "oom_policy": cfg.eval.peer_evaluator_oom_policy,
            "resolved_chunk_size": None,
        },
    }
    logger.write_manifest(manifest)
    logger.info(
        f"[{run_name}] mode={cfg.run.mode} algorithm={cfg.dfl.algorithm} graph={topology.kind} "
        f"n={cfg.n} f={cfg.f} b={cfg.dfl.local_byzantine_budget} dim={dimension}"
    )
    logger.info(f"[{run_name}] {device_report_str(device)}")

    history: list[dict] = []
    accuracy_curve: list[tuple[int, float]] = []
    total_messages = 0
    total_bytes = 0
    total_mix_time = 0.0
    total_local_time = 0.0
    total_mix_time_ns = 0
    total_local_time_ns = 0
    total_clipping_diagnostic_time_ns = 0
    total_attack_resigning_time_ns = 0
    started_ns = time.perf_counter_ns()
    setup_time_ns = started_ns - run_started_ns
    setup_time = setup_time_ns / 1_000_000_000
    evaluation_time = 0.0
    evaluation_time_ns = 0
    post_round_evaluation_time_ns = 0
    evaluation_passes = 0
    round_compute_time_ns = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if health_monitor is not None:
        health_monitor.start()
    try:
        if cfg.run.mode == "dfl_emu":
            return _execute_dfl_emulation(
                cfg=cfg,
                seeds=seeds,
                topology=topology,
                placement=placement,
                fed_data=fed_data,
                model=model,
                initial=initial,
                dimension=dimension,
                node_order=node_order,
                byzantine=byzantine,
                honest=honest,
                churn=churn,
                logger=logger,
                manifest=manifest,
                run_name=run_name,
                run_started_ns=run_started_ns,
                setup_time=setup_time,
                setup_time_ns=setup_time_ns,
                device=device,
                clipping_radius=clipping_radius,
                noise_multipliers=noise_multipliers,
                identities=identities,
                health_monitor=health_monitor,
            )
        assert network is not None
        assert trainer is not None
        resolved_evaluator_chunk: int | None = (
            cfg.eval.peer_evaluator_chunk_size or None
        )
        eval_tick_ns = _phase_start_ns(device)
        initial_eval, initial_chunk, initial_unique_models = _evaluate_peers(
            model,
            peers,
            honest,
            test_loader,
            device,
            backend=cfg.eval.peer_evaluator_backend,
            peer_chunk_size=resolved_evaluator_chunk or 0,
            oom_policy=cfg.eval.peer_evaluator_oom_policy,
        )
        if resolved_evaluator_chunk is None and initial_unique_models > 1:
            resolved_evaluator_chunk = initial_chunk
        initial_disagreement = _model_disagreement(peers, honest, topology)
        initial_evaluation_time_ns = _phase_elapsed_ns(eval_tick_ns, device)
        initial_evaluation_time = initial_evaluation_time_ns / 1_000_000_000
        evaluation_time += initial_evaluation_time
        evaluation_time_ns += initial_evaluation_time_ns
        manifest["peer_evaluator"]["resolved_chunk_size"] = resolved_evaluator_chunk
        last_quality = initial_eval
        last_disagreement = initial_disagreement
        accuracy_curve.append((0, float(initial_eval["honest_accuracy_mean"])))
        node_accuracy_curves = {
            peer_id: [(0, float(accuracy))]
            for peer_id, accuracy in initial_eval["honest_node_accuracy"].items()
        }
        terminal_failure: dict[str, object] | None = None
        completed_rounds = 0
        for round_index in range(cfg.fed.rounds):
            round_phase_tick_ns = _phase_start_ns(device)
            online = set(churn[round_index])
            local_time = {"seconds": 0.0}
            local_time_ns = {"value": 0}
            local_steps = {}
            for peer_id in online:
                peer_index = int(peer_id[1:])
                loader_seed = derive_seed(seeds["local"], round_index, peer_index)
                private_peer = privacy_enabled and peer_id in honest
                loader = None
                peer_dataset = None
                if private_peer:
                    peer_dataset = _audited_dataset(
                        fed_data, peer_index, audit_plan
                    )
                else:
                    loader = fed_data.client_loader(
                        peer_index,
                        cfg.data.batch_size,
                        seed=loader_seed,
                        shuffle=True,
                        pin_memory=device == "cuda",
                    )

                def local_step(
                    base,
                    _peer,
                    _round,
                    *,
                    loader=loader,
                    peer_dataset=peer_dataset,
                    peer_id=peer_id,
                    loader_seed=loader_seed,
                    private_peer=private_peer,
                ):
                    tick_ns = _phase_start_ns(device)
                    poison = (
                        attack.poison_batch
                        if attack is not None and attack.data_level and peer_id in byzantine
                        else None
                    )
                    if private_peer:
                        assert private_trainer is not None and peer_dataset is not None
                        result = private_trainer.train(
                            peer_id,
                            torch.from_numpy(np.array(base, copy=True)),
                            peer_dataset,
                        )
                    else:
                        assert trainer is not None and loader is not None
                        result = trainer.train(
                            torch.from_numpy(np.array(base, copy=True)),
                            loader,
                            seed=loader_seed,
                            poison_fn=poison,
                        )
                    elapsed_ns = _phase_elapsed_ns(tick_ns, device)
                    local_time_ns["value"] += elapsed_ns
                    local_time["seconds"] = local_time_ns["value"] / 1_000_000_000
                    released = np.asarray(base - result.update.numpy(), dtype=base.dtype)
                    if auditor is not None and peer_id == audited_peer:
                        # Auditing time is excluded from the local-phase timer:
                        # it is measurement, not part of the protocol.
                        auditor.observe(base, released)
                    return released

                local_steps[peer_id] = local_step

            counters = {
                "messages": 0,
                "serialized_bytes": 0,
                "signing_time_ns": 0,
                "diagnostic_time_ns": 0,
            }
            round_realized_influence: dict[str, float] = {}
            hook = _attack_hook(
                attack,
                peers,
                topology,
                byzantine,
                seeds["attack"],
                _attack_stream_id(seeds["attack"]),
                round_index,
                cfg.attack.params,
                counters,
                clipping_radius=(
                    clipping_radius
                    if cfg.dfl.algorithm == "fixed_radius_clipping"
                    else None
                ),
                reference_radius=reference_radius,
                signing_identities=identities,
                realized_influence=round_realized_influence,
            )
            tick_ns = _phase_start_ns(device)
            round_failure: Exception | None = None
            try:
                events = network.run_round(
                    round_index,
                    local_steps=local_steps,
                    online=online,
                    attack_hook=hook,
                )
            except Exception as exc:
                terminal_failure = _terminal_numeric_failure(
                    cfg,
                    exc,
                    phase="network_round",
                    attempted_round=round_index,
                    completed_rounds=completed_rounds,
                )
                if terminal_failure is None:
                    raise
                round_failure = exc
                events = ()
            round_elapsed_ns = _phase_elapsed_ns(tick_ns, device)
            mixing_elapsed_ns = round_elapsed_ns - local_time_ns["value"]
            if mixing_elapsed_ns < 0:
                raise RuntimeError("local phase time exceeds enclosing round-compute time")
            mixing_elapsed = mixing_elapsed_ns / 1_000_000_000
            total_local_time += local_time["seconds"]
            total_mix_time += mixing_elapsed
            total_local_time_ns += local_time_ns["value"]
            total_mix_time_ns += mixing_elapsed_ns
            total_clipping_diagnostic_time_ns += int(counters["diagnostic_time_ns"])
            retained_message_count = (
                0 if round_failure is not None else int(counters["messages"])
            )
            retained_serialized_bytes = (
                0 if round_failure is not None else int(counters["serialized_bytes"])
            )
            total_messages += retained_message_count
            total_bytes += retained_serialized_bytes
            total_attack_resigning_time_ns += int(counters["signing_time_ns"])
            for event in events:
                logger.log_event(asdict(event))
            round_compute_elapsed_ns = _phase_elapsed_ns(
                round_phase_tick_ns, device
            )
            round_compute_time_ns += round_compute_elapsed_ns

            record: dict[str, object] = {
                "round": round_index,
                "n_online": len(online),
                "n_honest_online": len(online - byzantine),
                "online_peers": sorted(online, key=lambda value: int(value[1:])),
                "message_count": retained_message_count,
                "serialized_bytes": retained_serialized_bytes,
                "expected_online_directed_edges": _online_directed_edge_count(
                    topology, online
                ),
                "local_train_time_s": local_time["seconds"],
                "local_train_time_ns": local_time_ns["value"],
                "mixing_time_s": mixing_elapsed,
                "mixing_time_ns": mixing_elapsed_ns,
                # Only a clipping rule populates the C1 diagnostics, so the
                # protocol-cost comparison in C4 uses the net figure.
                "clipping_diagnostic_time_ns": int(counters["diagnostic_time_ns"]),
                "mixing_time_excluding_diagnostics_ns": max(
                    0, mixing_elapsed_ns - int(counters["diagnostic_time_ns"])
                ),
                "round_compute_time_ns": round_compute_elapsed_ns,
                "peer_model_hashes": dict(network.peer_model_hashes()),
                "honest_release_hashes": {
                    event.peer: event.model_hash
                    for event in events
                    if event.phase == "train" and event.peer in set(honest)
                },
                "signing_time_ns": counters["signing_time_ns"] + sum(
                    peers[peer].signing_time_ns for peer in peers
                ),
                "verification_time_ns": sum(
                    peers[peer].verification_time_ns for peer in peers
                ),
            }
            if round_failure is not None:
                record["attempted_message_constructions"] = int(counters["messages"])
                record["attempted_serialized_bytes"] = int(counters["serialized_bytes"])
                record["terminal_failure"] = terminal_failure
                accuracy_curve.append((round_index + 1, 0.0))
                if round_index + 1 < cfg.fed.rounds:
                    accuracy_curve.append((cfg.fed.rounds, 0.0))
                logger.info(
                    f"  round {round_index}: terminal stress outcome: "
                    f"{type(round_failure).__name__}: {round_failure}"
                )
                logger.log_round(record)
                history.append(record)
                break
            completed_rounds = round_index + 1
            if cfg.dfl.algorithm == "fixed_radius_clipping":
                record["clipping_diagnostics"] = {
                    key: counters.get(key, 0)
                    for key in (
                        "honest_edge_count",
                        "honest_clipped_count",
                        "honest_max_difference_norm",
                        "honest_clipping_distortion_sum",
                        "byzantine_edge_count",
                        "byzantine_clipped_count",
                        "byzantine_max_difference_norm",
                    )
                }
                # Realized one-round Byzantine influence at the worst honest
                # recipient, alongside the Proposition 1 bound it must respect.
                realized_max = (
                    max(round_realized_influence.values())
                    if round_realized_influence
                    else 0.0
                )
                record["byzantine_influence_realized"] = {
                    "gossip_relaxation_gamma": gossip_step,
                    "max_realized_one_set_influence": gossip_step * realized_max,
                    "max_one_set_bound": max(
                        influence_record["one_set_bound_by_honest_peer"].values(),
                        default=0.0,
                    ),
                    "attacked_honest_recipients": len(round_realized_influence),
                }
            if round_index == 0:
                # Bind the round-zero quality point to the hashed round log;
                # otherwise the first AUC segment would be self-reported only
                # in the final manifest.
                record["initial_honest_node_accuracy"] = dict(
                    initial_eval["honest_node_accuracy"]
                )
            if ((round_index + 1) % cfg.eval.test_every == 0) or round_index == cfg.fed.rounds - 1:
                eval_tick_ns = _phase_start_ns(device)
                quality, used_chunk, unique_model_count = _evaluate_peers(
                    model,
                    peers,
                    honest,
                    test_loader,
                    device,
                    backend=cfg.eval.peer_evaluator_backend,
                    peer_chunk_size=resolved_evaluator_chunk or 0,
                    oom_policy=cfg.eval.peer_evaluator_oom_policy,
                )
                resolved_evaluator_chunk = _updated_evaluator_capacity(
                    resolved_evaluator_chunk,
                    used_chunk,
                    unique_model_count,
                )
                last_disagreement = _model_disagreement(peers, honest, topology)
                evaluation_elapsed_ns = _phase_elapsed_ns(eval_tick_ns, device)
                evaluation_time_ns += evaluation_elapsed_ns
                post_round_evaluation_time_ns += evaluation_elapsed_ns
                evaluation_time = evaluation_time_ns / 1_000_000_000
                evaluation_passes += 1
                nonfinite_paths = _nonfinite_numeric_paths(
                    {"quality": quality, "disagreement": last_disagreement}
                )
                if nonfinite_paths:
                    failure = FloatingPointError(
                        "nonfinite evaluation scalars: " + ",".join(nonfinite_paths)
                    )
                    terminal_failure = _terminal_numeric_failure(
                        cfg,
                        failure,
                        phase="post_round_evaluation",
                        attempted_round=round_index,
                        completed_rounds=completed_rounds,
                    )
                    if terminal_failure is None:
                        raise failure
                    record["terminal_failure"] = terminal_failure
                    accuracy_curve.append((round_index + 1, 0.0))
                    if round_index + 1 < cfg.fed.rounds:
                        accuracy_curve.append((cfg.fed.rounds, 0.0))
                    logger.info(
                        f"  round {round_index}: terminal stress outcome: {failure}"
                    )
                    logger.log_round(record)
                    history.append(record)
                    break
                last_quality = quality
                record.update(quality)
                record.update(last_disagreement)
                record["evaluation_time_ns"] = evaluation_elapsed_ns
                evaluation_round = round_index + 1
                accuracy_curve.append((evaluation_round, float(quality["honest_accuracy_mean"])))
                for peer_id, accuracy in quality["honest_node_accuracy"].items():
                    node_accuracy_curves[peer_id].append(
                        (evaluation_round, float(accuracy))
                    )
                logger.info(
                    f"  round {round_index}: honest-mean={quality['honest_accuracy_mean']:.4f} "
                    f"worst={quality['honest_accuracy_worst']:.4f} online={len(online)}"
                )
            logger.log_round(record)
            history.append(record)

        # A declared stress divergence receives the conservative utility
        # penalty fixed in the retained plan.  Otherwise the final round is
        # always evaluated above and can be reused.
        final_quality = (
            {
                "honest_node_accuracy": {peer: 0.0 for peer in honest},
                "honest_accuracy_mean": 0.0,
                "honest_accuracy_median": 0.0,
                "honest_accuracy_p10": 0.0,
                "honest_accuracy_worst": 0.0,
                "honest_loss_mean": None,
            }
            if terminal_failure is not None
            else last_quality
        )
        x = np.asarray([point[0] for point in accuracy_curve], dtype=np.float64)
        y = np.asarray([point[1] for point in accuracy_curve], dtype=np.float64)
        # Spell out the trapezoidal sum so the declared NumPy >=1.24 range is
        # honored (`np.trapezoid` was only added in NumPy 2.0).
        auc = float(
            np.sum((y[:-1] + y[1:]) * (x[1:] - x[:-1]) * 0.5)
            / max(cfg.fed.rounds, 1)
        )
        threshold_round = next(
            (int(round_value) for round_value, value in accuracy_curve if value >= cfg.eval.accuracy_threshold),
            None,
        )
        recovery, recovery_episodes, unrecovered_episodes = _churn_recovery(
            churn, honest, node_accuracy_curves
        )
        training_time_ns = _phase_elapsed_ns(started_ns, device)
        training_time = training_time_ns / 1_000_000_000
        disagreement = (
            {
                "honest_pair_disagreement": None,
                "honest_edge_disagreement_mean": None,
                "honest_edge_disagreement_max": None,
            }
            if terminal_failure is not None
            else last_disagreement
        )
        peak_peer_payload = int(initial.nbytes * (2 + topology.metrics.max_degree))
        clipping_rows = [
            row["clipping_diagnostics"]
            for row in history
            if "clipping_diagnostics" in row
        ]
        clipping_summary = None
        if clipping_rows:
            clipping_summary = {
                "honest_edge_count": sum(
                    int(row["honest_edge_count"]) for row in clipping_rows
                ),
                "honest_clipped_count": sum(
                    int(row["honest_clipped_count"]) for row in clipping_rows
                ),
                "byzantine_edge_count": sum(
                    int(row["byzantine_edge_count"]) for row in clipping_rows
                ),
                "byzantine_clipped_count": sum(
                    int(row["byzantine_clipped_count"]) for row in clipping_rows
                ),
                "honest_max_difference_norm": max(
                    float(row["honest_max_difference_norm"])
                    for row in clipping_rows
                ),
                "byzantine_max_difference_norm": max(
                    float(row["byzantine_max_difference_norm"])
                    for row in clipping_rows
                ),
                # Proposition 3: the honest-side cost of the same threshold,
                # averaged over clipped honest edges.
                "honest_clipping_distortion_mean": (
                    sum(
                        float(row.get("honest_clipping_distortion_sum", 0.0))
                        for row in clipping_rows
                    )
                    / max(
                        1,
                        sum(int(row["honest_edge_count"]) for row in clipping_rows),
                    )
                ),
            }
            for prefix in ("honest", "byzantine"):
                edge_count = int(clipping_summary[f"{prefix}_edge_count"])
                clipped_count = int(clipping_summary[f"{prefix}_clipped_count"])
                clipping_summary[f"{prefix}_clipped_fraction"] = (
                    clipped_count / edge_count if edge_count else None
                )
        realized_rows = [
            row["byzantine_influence_realized"]
            for row in history
            if "byzantine_influence_realized" in row
        ]
        realized_summary = None
        if realized_rows:
            realized_summary = {
                "scope": "one_round_local_neighbor_mixing",
                "rounds": len(realized_rows),
                "maximum": max(
                    float(row["max_realized_one_set_influence"]) for row in realized_rows
                ),
                "mean": sum(
                    float(row["max_realized_one_set_influence"]) for row in realized_rows
                )
                / len(realized_rows),
                "bound": max(
                    float(row["max_one_set_bound"]) for row in realized_rows
                ),
            }
            realized_summary["bound_respected"] = (
                realized_summary["maximum"] <= realized_summary["bound"] * (1 + 1e-9) + 1e-12
            )
        final: dict[str, object] = {
            **final_quality,
            **disagreement,
            "honest_accuracy_auc": auc,
            "honest_mean_accuracy_auc": auc,
            "final_honest_mean_accuracy": final_quality["honest_accuracy_mean"],
            "final_honest_median_accuracy": final_quality["honest_accuracy_median"],
            "final_honest_p10_accuracy": final_quality["honest_accuracy_p10"],
            "worst_honest_node_accuracy": final_quality["honest_accuracy_worst"],
            "consensus_error": disagreement["honest_pair_disagreement"],
            "edge_disagreement": disagreement["honest_edge_disagreement_mean"],
            "accuracy_threshold": cfg.eval.accuracy_threshold,
            "rounds_to_threshold": threshold_round,
            "clean_to_attack_degradation": None,
            "churn_recovery_rounds": recovery,
            "mean_observed_churn_recovery_rounds": recovery,
            "churn_recovery_episode_count": recovery_episodes,
            "churn_unrecovered_episode_count": unrecovered_episodes,
            "churn_right_censored_episode_count": unrecovered_episodes,
            "churn_right_censored_fraction": (
                float(unrecovered_episodes / recovery_episodes)
                if recovery_episodes
                else None
            ),
            "churn_recovery_estimator": "mean_observed_uncensored_episodes",
            "churn_recovery_scope": "per_peer_accuracy_after_return",
            "initial_honest_node_accuracy": dict(initial_eval["honest_node_accuracy"]),
            "initial_disagreement": dict(initial_disagreement),
            "honest_mean_accuracy_curve": [
                {"round": point, "accuracy": value} for point, value in accuracy_curve
            ],
            "wall_clock_s": training_time,
            "setup_time_seconds": setup_time,
            "setup_time_ns": setup_time_ns,
            "initial_evaluation_time_seconds": initial_evaluation_time,
            "initial_evaluation_time_ns": initial_evaluation_time_ns,
            "evaluation_time_seconds": evaluation_time,
            "evaluation_time_ns": evaluation_time_ns,
            "post_round_evaluation_time_ns": post_round_evaluation_time_ns,
            "post_round_evaluation_passes": evaluation_passes,
            "mean_post_round_evaluation_time_seconds": (
                max(0.0, evaluation_time - initial_evaluation_time)
                / max(evaluation_passes, 1)
            ),
            "local_train_time_s": total_local_time,
            "local_train_time_ns": total_local_time_ns,
            "mixing_time_s": total_mix_time,
            "mixing_time_seconds": total_mix_time,
            "mixing_time_ns": total_mix_time_ns,
            # The C1 diagnostics recompute a difference the mixing rule already
            # formed, and only a clipping rule supplies the radius that enables
            # them.  Charging that to the protocol would understate every
            # reproduced rule's cost against Bydef, so C4 compares the net
            # figure and reports the instrument separately.
            "clipping_diagnostic_time_ns": total_clipping_diagnostic_time_ns,
            "mixing_time_excluding_diagnostics_ns": max(
                0, total_mix_time_ns - total_clipping_diagnostic_time_ns
            ),
            "mixing_time_excluding_diagnostics_seconds": max(
                0.0, (total_mix_time_ns - total_clipping_diagnostic_time_ns) / 1e9
            ),
            "round_compute_time_ns": round_compute_time_ns,
            "completed_protocol_rounds": completed_rounds,
            "planned_rounds": cfg.fed.rounds,
            "mean_mixing_time_s": total_mix_time / max(len(history), 1),
            "messages": total_messages,
            "directed_messages": total_messages,
            "serialized_bytes": total_bytes,
            "mean_online": float(np.mean([len(value) for value in churn])),
            "model_bytes": int(initial.nbytes),
            "estimated_peak_protocol_model_buffer_bytes": peak_peer_payload,
            "estimated_peak_peer_model_bytes": peak_peer_payload,
            "peak_per_peer_memory_bytes": peak_peer_payload,
            "peak_per_peer_memory_scope": "protocol_model_payloads_only",
            "peak_process_gpu_mem_mb": (
                float(torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else 0.0
            ),
            "peer_model_hashes": dict(network.peer_model_hashes()),
            "graph_hash": topology.graph_hash,
            "byzantine_influence": influence_record,
            "clipping_diagnostics": clipping_summary,
            "byzantine_influence_realized": realized_summary,
            "conformant": placement.conformant,
            "assumption_condition": (
                "conformant" if placement.conformant else "assumption_violation"
            ),
            "peer_evaluator_backend": cfg.eval.peer_evaluator_backend,
            "peer_evaluator_chunk_size": resolved_evaluator_chunk,
            "peer_evaluator_oom_policy": cfg.eval.peer_evaluator_oom_policy,
            "signing_time_ns": sum(peer.signing_time_ns for peer in peers.values())
            + total_attack_resigning_time_ns,
            "signature_verification_time_ns": sum(
                peer.verification_time_ns for peer in peers.values()
            ),
        }
        if terminal_failure is not None:
            final["terminal_failure"] = terminal_failure
        if private_trainer is not None:
            privacy_reports = private_trainer.reports(delta=cfg.privacy.target_delta)
            observed_epsilon_upper = max(
                report["epsilon"] for report in privacy_reports.values()
            )
            epsilon_upper = float(manifest["privacy"]["precomputed_epsilon_upper"])
            independent_epsilon_upper = float(
                manifest["privacy"]["independent_epsilon_upper"]
            )
            if (
                max(epsilon_upper, independent_epsilon_upper)
                > cfg.privacy.target_epsilon + 1e-3
            ):
                raise RuntimeError("completed private transcript exceeds target epsilon")
            final["privacy"] = {
                "claim_unit": "records_held_by_honest_peers",
                "epsilon_upper": epsilon_upper,
                "independent_epsilon_upper": independent_epsilon_upper,
                "observed_epsilon_upper": observed_epsilon_upper,
                "delta": cfg.privacy.target_delta,
                "accounting_horizon_steps": cfg.privacy.accounting_horizon_steps,
                "peer_reports": privacy_reports,
                "all_peers_within_budget": True,
                "secret_seed_retained": False,
            }
        if auditor is not None:
            # The audit measures the released transcript.  It never replaces
            # the formal bound and is never a utility outcome.
            report = auditor.report(target_epsilon=cfg.privacy.target_epsilon)
            report["declared_mechanism_fault"] = cfg.audit.mechanism_fault
            final["privacy_audit"] = report
        final_probe_time_ns = 0
        final_probe_time = 0.0
        if (
            terminal_failure is None
            and attack is not None
            and attack.name == "backdoor"
        ):
            final_probe_tick_ns = _phase_start_ns(device)
            unique_hashes: list[str] = []
            unique_models: list[np.ndarray] = []
            for peer_id in honest:
                model_hash = peers[peer_id].model_hash
                if model_hash not in unique_hashes:
                    unique_hashes.append(model_hash)
                    unique_models.append(np.array(peers[peer_id].model, copy=True))
            counts, used_probe_chunk = backdoor_parameter_vector_counts(
                model,
                unique_models,
                test_loader,
                attack,
                device,
                backend=cfg.eval.peer_evaluator_backend,
                peer_chunk_size=resolved_evaluator_chunk,
                oom_policy=cfg.eval.peer_evaluator_oom_policy,
            )
            resolved_evaluator_chunk = _updated_evaluator_capacity(
                resolved_evaluator_chunk,
                used_probe_chunk,
                len(unique_models),
            )
            counts_by_hash = dict(zip(unique_hashes, counts, strict=True))
            values = []
            hits = 0
            trials = 0
            for peer_id in honest:
                peer_hits, peer_trials = counts_by_hash[peers[peer_id].model_hash]
                if peer_trials <= 0:
                    raise ValueError("backdoor ASR requires at least one non-target example")
                hits += peer_hits
                trials += peer_trials
                values.append(peer_hits / peer_trials)
            final["backdoor_asr_mean"] = float(hits / trials)
            final["backdoor_asr"] = final["backdoor_asr_mean"]
            final["backdoor_asr_hit_count"] = hits
            final["backdoor_asr_trial_count"] = trials
            final["backdoor_asr_peer_count"] = len(values)
            final["backdoor_asr_definition"] = (
                "pooled_honest_peer_non_target_triggered_predictions"
            )
            final_probe_time_ns = _phase_elapsed_ns(final_probe_tick_ns, device)
            final_probe_time = final_probe_time_ns / 1_000_000_000

        total_time_ns = _phase_elapsed_ns(run_started_ns, device)
        total_time = total_time_ns / 1_000_000_000
        final["final_probe_time_seconds"] = final_probe_time
        final["final_probe_time_ns"] = final_probe_time_ns
        final["total_time_seconds"] = total_time
        final["total_time_ns"] = total_time_ns
        final["phase_timing_ns"] = {
            "setup": setup_time_ns,
            "initial_evaluation": initial_evaluation_time_ns,
            "round_compute_total": round_compute_time_ns,
            "post_round_evaluation_total": post_round_evaluation_time_ns,
            "final_probe": final_probe_time_ns,
            "total": total_time_ns,
        }
        final["peer_evaluator_chunk_size"] = resolved_evaluator_chunk
        manifest["peer_evaluator"]["resolved_chunk_size"] = resolved_evaluator_chunk

        if health_monitor is not None:
            final["gpu_health_monitor"] = health_monitor.finish()

        if terminal_failure is None:
            logger.info(
                f"[{run_name}] DONE honest-mean={final['honest_accuracy_mean']:.4f} "
                f"auc={auc:.4f} messages={total_messages}"
            )
        else:
            logger.info(
                f"[{run_name}] DONE terminal-stress-outcome auc={auc:.4f} "
                f"failure-round={terminal_failure['failure_round']}"
            )
        manifest.update(
            {
                "status": "complete",
                "final": final,
                "artifact_hashes": logger.artifact_hashes(),
            }
        )
        logger.write_manifest(manifest)
        return DflRunResult(
            config=cfg,
            run_dir=logger.dir.as_posix(),
            history=history,
            final=final,
        )
    except Exception as exc:
        manifest.update({"status": "failed", "failure": f"{type(exc).__name__}: {exc}"})
        logger.write_manifest(manifest)
        raise
    finally:
        if health_monitor is not None:
            health_monitor.stop()
        logger.close()
