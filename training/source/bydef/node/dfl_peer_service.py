"""Multiprocess, neighbor-to-neighbor transport for synchronous DFL.

Each worker process owns exactly one :class:`~bydef.dfl.DflPeer`.  Model
messages travel directly over a queue dedicated to one directed graph edge;
the controller only issues phase barriers and receives scalar/hash events.
The receiving worker binds the message envelope's sender to that immutable
channel identity.  In particular, no model candidate is returned through a
controller response queue.

The implementation deliberately uses the ``spawn`` multiprocessing context.
Unlike ``fork``, spawn does not inherit a possibly initialized CUDA/PyTorch
runtime and therefore gives the peer service a portable, explicit ownership
boundary.  The launch factory serializes initial vectors and datasets directly
to workers before constructing the controller; all runtime model state remains
inside the peer process.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
import multiprocessing as mp
from queue import Empty
import time
import traceback
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from bydef.attacks import get_message_attack
from bydef.clients import LocalTrainer
from bydef.dfl import (
    DflPeer,
    Ed25519Identity,
    MembershipRegistry,
    MessageValidationError,
    PeerMessage,
    get_neighbor_rule,
)
from bydef.models import num_params, set_flat_params
from bydef.privacy import PrivateLocalTrainer
from bydef.seed import derive_seed


_EVENT_PHASES = frozenset({"offline", "train", "send", "receive", "finalize"})
_PHASE_ORDER = {"offline": 0, "train": 0, "send": 1, "receive": 2, "finalize": 3}
_CONTROLLER_LAUNCH_KEY = object()


class PeerServiceError(RuntimeError):
    """Raised when a peer process fails or violates the barrier protocol."""


@dataclass(frozen=True, slots=True)
class LocalStepSpec:
    """Serializable local-step definition used by both simulator and service.

    ``noop`` returns the peer's current model unchanged. ``affine`` applies
    ``scale * x + bias + round_bias * round`` coordinate-wise.  A caller can
    configure different specs per peer to model deterministic heterogeneous
    local updates without passing callbacks between processes.
    """

    kind: str = "noop"
    scale: float = 1.0
    bias: float = 0.0
    round_bias: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {"noop", "affine"}:
            raise ValueError("local step kind must be 'noop' or 'affine'")
        if not all(math.isfinite(float(value)) for value in (self.scale, self.bias, self.round_bias)):
            raise ValueError("local step coefficients must be finite")


@dataclass(frozen=True, slots=True)
class PeerTrainingSpec:
    """Serializable real-training state owned by one peer process.

    The datasets and CPU model are process-start inputs.  Once spawned, the
    worker alone moves the model to its device, creates loaders and optimizers,
    applies data poisoning, and evaluates its persistent model.  The
    controller never receives a parameter vector.
    """

    model: Any
    fed_config: Any
    train_dataset: Any
    test_dataset: Any
    peer_index: int
    batch_size: int
    test_batch_size: int
    local_seed: int
    device: str = "cpu"
    attack_name: str = "none"
    attack_params: Mapping[str, Any] | None = None
    num_classes: int = 10
    byzantine: bool = False
    sketch_seed: int = 0
    sketch_count: int = 16
    privacy_config: Any | None = None
    sample_rate: float = 0.0
    noise_multiplier: float = 0.0
    privacy_max_steps: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.peer_index, bool) or not isinstance(self.peer_index, int) or self.peer_index < 0:
            raise ValueError("peer_index must be a non-negative integer")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("peer training device must be cpu or cuda")
        if self.batch_size <= 0 or self.test_batch_size <= 0:
            raise ValueError("peer training batch sizes must be positive")
        if isinstance(self.local_seed, bool) or not isinstance(self.local_seed, int) or self.local_seed < 0:
            raise ValueError("local_seed must be a non-negative integer")
        if isinstance(self.sketch_seed, bool) or not isinstance(self.sketch_seed, int) or self.sketch_seed < 0:
            raise ValueError("sketch_seed must be a non-negative integer")
        if (
            isinstance(self.sketch_count, bool)
            or not isinstance(self.sketch_count, int)
            or self.sketch_count <= 0
        ):
            raise ValueError("sketch_count must be a positive integer")
        if not isinstance(self.attack_name, str) or not self.attack_name:
            raise ValueError("attack_name must be a non-empty string")
        if self.attack_params is not None and not isinstance(self.attack_params, Mapping):
            raise TypeError("attack_params must be a mapping")
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int) or self.num_classes <= 1:
            raise ValueError("num_classes must be an integer greater than one")
        if not hasattr(self.train_dataset, "__len__") or len(self.train_dataset) <= 0:
            raise ValueError("train_dataset must be a non-empty dataset")
        if not hasattr(self.test_dataset, "__len__") or len(self.test_dataset) <= 0:
            raise ValueError("test_dataset must be a non-empty dataset")
        if not hasattr(self.model, "parameters"):
            raise TypeError("model must be a torch module")
        if self.privacy_config is not None:
            if getattr(self.privacy_config, "mechanism", None) != "record_dp_sgd":
                raise ValueError("peer privacy_config must select record_dp_sgd")
            if self.byzantine:
                raise ValueError("Byzantine peer workers must use the ordinary trainer")
            if not math.isfinite(self.sample_rate) or not 0 < self.sample_rate <= 1:
                raise ValueError("private peer sample_rate must be a fixed public value in (0, 1]")
            if not math.isfinite(self.noise_multiplier) or self.noise_multiplier <= 0:
                raise ValueError("private peer noise_multiplier must be finite and positive")
            if self.privacy_max_steps <= 0:
                raise ValueError("private peer privacy_max_steps must be positive")
        object.__setattr__(
            self,
            "attack_params",
            {} if self.attack_params is None else dict(self.attack_params),
        )


def apply_local_step(
    model: np.ndarray,
    peer_id: str,
    round_index: int,
    spec: LocalStepSpec,
) -> np.ndarray:
    """Apply a deterministic service-compatible local step.

    ``peer_id`` is intentionally accepted to match :class:`DflPeer`'s local
    callback contract.  Peer-specific behavior is configured by assigning a
    distinct ``LocalStepSpec`` to that peer, rather than parsing its identity.
    """

    del peer_id
    source = np.asarray(model)
    if spec.kind == "noop":
        return np.array(source, copy=True)
    result = spec.scale * source + spec.bias + spec.round_bias * round_index
    return np.asarray(result, dtype=source.dtype)


@dataclass(frozen=True, slots=True)
class PeerServiceSpec:
    """Defensively copied process-start configuration for one DFL peer service."""

    peer_id: str
    run_id: str
    initial_model: np.ndarray
    neighbors: tuple[str, ...]
    weights: Mapping[str, float]
    rule_name: str = "dpsgd"
    rule_kwargs: Mapping[str, float | int | None] | None = None
    byzantine_budget: int = 0
    gossip_step: float = 1.0
    local_step: LocalStepSpec = LocalStepSpec()
    training: PeerTrainingSpec | None = None
    message_attack_name: str = "none"
    message_attack_params: Mapping[str, Any] | None = None
    attack_seed: int = 0
    attack_stream_id: str = ""
    byzantine: bool = False
    signing_private_key: bytes | None = None
    membership_public_keys: Mapping[str, bytes] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.peer_id, str) or not self.peer_id:
            raise ValueError("peer_id must be a non-empty string")
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("run_id must be a non-empty string")
        neighbors = tuple(sorted(self.neighbors))
        if len(neighbors) != len(set(neighbors)) or self.peer_id in neighbors:
            raise ValueError("neighbors must be unique and exclude the local peer")
        if any(not isinstance(peer, str) or not peer for peer in neighbors):
            raise ValueError("neighbor identities must be non-empty strings")
        expected = {self.peer_id, *neighbors}
        if set(self.weights) != expected:
            raise ValueError("weights must contain exactly self and configured neighbors")
        weights = {peer: float(weight) for peer, weight in self.weights.items()}
        if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
            raise ValueError("weights must be finite and non-negative")
        if not math.isclose(sum(weights.values()), 1.0, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("weights must sum to one")
        if isinstance(self.byzantine_budget, bool) or not isinstance(self.byzantine_budget, int):
            raise ValueError("byzantine_budget must be an integer")
        if not 0 <= self.byzantine_budget <= len(neighbors):
            raise ValueError("byzantine_budget must be between zero and degree")
        if not math.isfinite(self.gossip_step) or not 0 < self.gossip_step <= 1:
            raise ValueError("gossip_step must be in (0, 1]")
        if not isinstance(self.local_step, LocalStepSpec):
            raise TypeError("local_step must be a LocalStepSpec")
        if self.training is not None and not isinstance(self.training, PeerTrainingSpec):
            raise TypeError("training must be a PeerTrainingSpec or None")
        if not isinstance(self.message_attack_name, str) or not self.message_attack_name:
            raise ValueError("message_attack_name must be a non-empty string")
        supported_attacks = {
            "none",
            "sign_reversal",
            "model_replacement",
            "equivocation",
            "antipodal_split",
            "antipodal_update_split",
            "backdoor",
        }
        if self.message_attack_name not in supported_attacks:
            raise ValueError(
                "multiprocess DFL supports only attacks whose view is local to the sender; "
                f"got {self.message_attack_name!r}"
            )
        if self.message_attack_params is not None and not isinstance(
            self.message_attack_params, Mapping
        ):
            raise TypeError("message_attack_params must be a mapping")
        if isinstance(self.attack_seed, bool) or not isinstance(self.attack_seed, int) or self.attack_seed < 0:
            raise ValueError("attack_seed must be a non-negative integer")
        if not isinstance(self.attack_stream_id, str):
            raise TypeError("attack_stream_id must be a string")
        if self.training is not None and self.training.byzantine != self.byzantine:
            raise ValueError("training and service Byzantine flags must agree")
        if (self.signing_private_key is None) != (self.membership_public_keys is None):
            raise ValueError("signing key and membership keys must be configured together")
        if self.signing_private_key is not None:
            if not isinstance(self.signing_private_key, bytes) or len(self.signing_private_key) != 32:
                raise ValueError("Ed25519 signing key must contain 32 bytes")
            if set(self.membership_public_keys or {}) != expected:
                raise ValueError("peer-service membership must cover self and all graph neighbors")
            if any(
                not isinstance(value, bytes) or len(value) != 32
                for value in (self.membership_public_keys or {}).values()
            ):
                raise ValueError("Ed25519 membership public keys must contain 32 bytes")

        initial = np.asarray(self.initial_model)
        if initial.ndim != 1 or initial.size == 0:
            raise ValueError("initial_model must be a non-empty one-dimensional vector")
        if initial.dtype.kind != "f" or initial.dtype.itemsize not in (4, 8):
            raise ValueError("initial_model dtype must be float32 or float64")
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_model must contain only finite values")
        dtype = np.dtype(f"<f{initial.dtype.itemsize}")
        snapshot = np.frombuffer(np.ascontiguousarray(initial, dtype=dtype).tobytes(), dtype=dtype)

        kwargs = {} if self.rule_kwargs is None else dict(self.rule_kwargs)
        if any(not isinstance(key, str) for key in kwargs):
            raise ValueError("rule_kwargs keys must be strings")
        if any(
            value is not None
            and (isinstance(value, bool) or not isinstance(value, (int, float)))
            for value in kwargs.values()
        ):
            raise ValueError("rule_kwargs values must be numeric or None")
        if any(
            isinstance(value, (int, float)) and not math.isfinite(float(value))
            for value in kwargs.values()
        ):
            raise ValueError("rule_kwargs values must be finite")

        object.__setattr__(self, "neighbors", neighbors)
        # Plain dictionaries are required here because ``mappingproxy`` is not
        # picklable under the deliberately selected spawn context.  Every
        # trust boundary consumes a fresh copy and DflPeer freezes its weights.
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "initial_model", snapshot)
        object.__setattr__(self, "rule_kwargs", kwargs)
        object.__setattr__(
            self,
            "message_attack_params",
            {} if self.message_attack_params is None else dict(self.message_attack_params),
        )
        object.__setattr__(
            self,
            "membership_public_keys",
            None
            if self.membership_public_keys is None
            else dict(self.membership_public_keys),
        )


@dataclass(frozen=True, slots=True)
class PeerServiceEvent:
    """Vector-free event emitted across the process trust boundary."""

    run: str
    round: int
    phase: str
    peer: str
    neighbor: str | None = None
    state_hash: str | None = None
    message_hash: str | None = None
    payload_hash: str | None = None
    accepted: bool = True
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in _EVENT_PHASES:
            raise ValueError(f"unknown peer-service event phase '{self.phase}'")


@dataclass(frozen=True, slots=True)
class EmulationResult:
    """Controller-visible conformance result containing hashes and scalars only."""

    peer_hashes: Mapping[str, str]
    events: tuple[PeerServiceEvent, ...]
    rounds: int
    directed_messages: int
    serialized_bytes: int = 0
    last_round_metrics: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "peer_hashes", MappingProxyType(dict(self.peer_hashes)))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(
            self,
            "last_round_metrics",
            MappingProxyType(dict(self.last_round_metrics or {})),
        )


def _event_payload(event: PeerServiceEvent) -> dict[str, Any]:
    return {field.name: getattr(event, field.name) for field in fields(PeerServiceEvent)}


def _event_from_payload(value: Mapping[str, Any]) -> PeerServiceEvent:
    if set(value) != {field.name for field in fields(PeerServiceEvent)}:
        raise PeerServiceError("peer returned a malformed event")
    return PeerServiceEvent(**dict(value))


_FORBIDDEN_CONTROL_KEYS = frozenset(
    {
        "candidate",
        "dataset",
        "global_model",
        "initial_model",
        "model",
        "models",
        "spec",
        "specs",
        "test_dataset",
        "train_dataset",
        "training",
    }
)


def _validate_control_payload(value: Any, *, path: str = "response") -> None:
    """Reject model-bearing or non-scalar worker/controller payloads.

    Direct-neighbor queues deliberately carry serialized ``PeerMessage``
    candidates.  The separate controller response queues may contain only
    JSON-like scalars, scalar sequences, hashes, counters, and vector-free
    event mappings.  Keeping this check at the receiving boundary prevents a
    future worker change from accidentally returning an ndarray or model
    object to the controller.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PeerServiceError(f"{path} contains a non-finite scalar")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PeerServiceError(f"{path} contains a non-string key")
            if key in _FORBIDDEN_CONTROL_KEYS:
                raise PeerServiceError(
                    f"{path} contains forbidden model-bearing field {key!r}"
                )
            _validate_control_payload(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_control_payload(item, path=f"{path}[{index}]")
        return
    raise PeerServiceError(
        f"{path} contains non-scalar controller payload type "
        f"{type(value).__name__}"
    )


def normalize_event_trace(events: Iterable[Any]) -> tuple[tuple[Any, ...], ...]:
    """Normalize simulator or service events for transport conformance checks."""

    normalized: list[tuple[Any, ...]] = []
    for event in events:
        phase = getattr(event, "phase")
        if phase not in _EVENT_PHASES:
            continue
        # The in-process DflEvent calls this a model hash; the service uses the
        # transport-neutral name state_hash.  Both contain the same digest.
        state_hash = getattr(event, "state_hash", None)
        if state_hash is None:
            state_hash = getattr(event, "model_hash", None)
        normalized.append(
            (
                getattr(event, "run"),
                int(getattr(event, "round")),
                phase,
                getattr(event, "peer"),
                getattr(event, "neighbor", None),
                state_hash,
                getattr(event, "message_hash", None),
                getattr(event, "payload_hash", None),
                bool(getattr(event, "accepted", True)),
                getattr(event, "reason", None),
            )
        )
    return tuple(
        sorted(
            normalized,
            key=lambda item: (
                item[1],
                _PHASE_ORDER[item[2]],
                item[3],
                "" if item[4] is None else item[4],
                "" if item[6] is None else item[6],
            ),
        )
    )


class _PeerTrainingRuntime:
    """Worker-local PyTorch runtime; no instance crosses a process boundary."""

    def __init__(self, spec: PeerTrainingSpec) -> None:
        import torch
        from torch.utils.data import DataLoader

        if spec.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("peer training requested CUDA but this worker cannot access it")
        # Avoid n peers each creating a large CPU thread pool.  GPU kernels are
        # unaffected; CPU emulation remains bounded and reproducible.
        torch.set_num_threads(1)
        self.spec = spec
        self.model = spec.model.to(spec.device)
        if num_params(self.model) <= 0:
            raise ValueError("peer training model must have trainable parameters")
        self.private_trainer = None
        self.trainer = None
        if spec.privacy_config is not None:
            peer_id = f"p{spec.peer_index}"
            self.private_trainer = PrivateLocalTrainer(
                self.model,
                spec.fed_config,
                spec.privacy_config,
                device=spec.device,
                sample_rates={peer_id: spec.sample_rate},
                noise_multiplier=spec.noise_multiplier,
                max_steps=spec.privacy_max_steps,
            )
        else:
            self.trainer = LocalTrainer(self.model, spec.fed_config, spec.device)
        self.test_loader = DataLoader(
            spec.test_dataset,
            batch_size=spec.test_batch_size,
            shuffle=False,
            drop_last=False,
        )
        self.attack = get_message_attack(
            {"name": spec.attack_name, "params": dict(spec.attack_params or {})},
            num_classes=spec.num_classes,
        )

    def local_step(self, value: np.ndarray, round_index: int) -> tuple[np.ndarray, Mapping[str, Any]]:
        import torch
        from torch.utils.data import DataLoader

        loader_seed = derive_seed(self.spec.local_seed, round_index, self.spec.peer_index)
        generator = torch.Generator().manual_seed(int(loader_seed))
        loader = DataLoader(
            self.spec.train_dataset,
            batch_size=self.spec.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )
        poison = (
            self.attack.poison_batch
            if self.attack is not None and self.attack.data_level and self.spec.byzantine
            else None
        )
        started = time.perf_counter()
        if self.private_trainer is not None:
            result = self.private_trainer.train(
                f"p{self.spec.peer_index}",
                torch.from_numpy(np.array(value, copy=True)),
                self.spec.train_dataset,
            )
        else:
            assert self.trainer is not None
            result = self.trainer.train(
                torch.from_numpy(np.array(value, copy=True)),
                loader,
                seed=loader_seed,
                poison_fn=poison,
            )
        elapsed = time.perf_counter() - started
        candidate = np.asarray(value - result.update.numpy(), dtype=value.dtype)
        return candidate, {
            "local_loss": float(result.loss),
            "local_samples": int(result.n_samples),
            "local_update_norm": float(result.raw_norm),
            "worker_local_train_time_s": float(elapsed),
        }

    def _projections(self, value: np.ndarray) -> list[float]:
        projections: list[float] = []
        vector = np.asarray(value, dtype=np.float64)
        for index in range(self.spec.sketch_count):
            seed = derive_seed(
                "bydef-dfl-emulation-sketch-v1",
                self.spec.sketch_seed,
                index,
                vector.size,
            )
            rng = np.random.default_rng(seed)
            signs = rng.integers(0, 2, size=vector.size, dtype=np.int8)
            signs = signs.astype(np.float64) * 2.0 - 1.0
            projections.append(float(np.dot(vector, signs)))
        return projections

    def evaluate(self, value: np.ndarray, *, include_backdoor: bool) -> Mapping[str, Any]:
        import torch
        from bydef.harness.metrics import backdoor_success_counts, evaluate

        set_flat_params(
            self.model,
            torch.from_numpy(np.array(value, copy=True)).to(self.spec.device),
        )
        loss, accuracy = evaluate(self.model, self.test_loader, self.spec.device)
        metrics: dict[str, Any] = {
            "loss": float(loss),
            "accuracy": float(accuracy),
            **self.inspect(value),
        }
        if include_backdoor:
            if self.attack is None or self.attack.name != "backdoor":
                raise ValueError("backdoor evaluation requires the configured backdoor attack")
            hits, trials = backdoor_success_counts(
                self.model,
                self.test_loader,
                self.attack,
                self.spec.device,
            )
            if trials <= 0:
                raise ValueError("backdoor ASR requires at least one non-target example")
            metrics["backdoor_asr_hits"] = hits
            metrics["backdoor_asr_trials"] = trials
            metrics["backdoor_asr"] = float(hits / trials)
        return metrics

    def inspect(self, value: np.ndarray) -> Mapping[str, Any]:
        import torch

        report = {
            "model_norm": float(np.linalg.norm(value)),
            "model_projections": self._projections(value),
            "sketch_count": self.spec.sketch_count,
            "peak_process_gpu_mem_mb": (
                float(torch.cuda.max_memory_allocated() / 1e6)
                if self.spec.device == "cuda"
                else 0.0
            ),
        }
        if self.private_trainer is not None:
            report["privacy_report"] = self.private_trainer.report(
                f"p{self.spec.peer_index}",
                delta=float(self.spec.privacy_config.target_delta),
            ).as_dict()
        return report


def _worker_main(
    spec: PeerServiceSpec,
    inbound_queues: Mapping[str, Any],
    outbound_queues: Mapping[str, Any],
    command_queue: Any,
    response_queue: Any,
    message_timeout: float,
) -> None:
    """Own one peer and execute controller-issued phase commands."""

    try:
        if set(inbound_queues) != set(spec.neighbors):
            raise ValueError("inbound queues must match the configured neighbor set")
        if set(outbound_queues) != set(spec.neighbors):
            raise ValueError("outbound queues must match the configured neighbor set")
        rule = get_neighbor_rule(spec.rule_name, **dict(spec.rule_kwargs or {}))
        signing_identity = (
            None
            if spec.signing_private_key is None
            else Ed25519Identity.from_private_bytes(spec.peer_id, spec.signing_private_key)
        )
        membership = (
            None
            if spec.membership_public_keys is None
            else MembershipRegistry.from_public_bytes(spec.membership_public_keys)
        )
        peer = DflPeer(
            peer_id=spec.peer_id,
            run_id=spec.run_id,
            initial_model=spec.initial_model,
            neighbors=spec.neighbors,
            weights=spec.weights,
            rule=rule,
            byzantine_budget=spec.byzantine_budget,
            gossip_step=spec.gossip_step,
            signing_identity=signing_identity,
            membership=membership,
        )
        training = None if spec.training is None else _PeerTrainingRuntime(spec.training)
        message_attack = get_message_attack(
            {
                "name": spec.message_attack_name,
                "params": dict(spec.message_attack_params or {}),
            },
            num_classes=(10 if spec.training is None else spec.training.num_classes),
        )
        response_queue.put({"ok": True, "phase": "started", "peer": spec.peer_id})

        while True:
            command = command_queue.get()
            if not isinstance(command, dict) or not isinstance(command.get("command"), str):
                raise ValueError("peer command must be a command mapping")
            action = command["command"]
            if action == "stop":
                response_queue.put({"ok": True, "phase": "stopped", "peer": spec.peer_id})
                return

            round_index = command.get("round")
            if isinstance(round_index, bool) or not isinstance(round_index, int):
                raise ValueError("phase command round must be an integer")

            if action == "train":
                online = command.get("online", True)
                if not isinstance(online, bool):
                    raise ValueError("train online flag must be boolean")
                if not online:
                    event = PeerServiceEvent(
                        spec.run_id,
                        round_index,
                        "offline",
                        spec.peer_id,
                        state_hash=peer.model_hash,
                    )
                    response_queue.put(
                        {
                            "ok": True,
                            "phase": "train",
                            "round": round_index,
                            "peer": spec.peer_id,
                            "online": False,
                            "base_hash": peer.model_hash,
                            "metrics": {},
                            "events": [_event_payload(event)],
                        }
                    )
                    continue

                train_metrics: dict[str, Any] = {}

                def local_step(value: np.ndarray, identity: str, current_round: int) -> np.ndarray:
                    if training is None:
                        return apply_local_step(value, identity, current_round, spec.local_step)
                    candidate, metrics = training.local_step(value, current_round)
                    train_metrics.update(metrics)
                    return candidate

                candidate_hash = peer.train(round_index, local_step)
                event = PeerServiceEvent(
                    spec.run_id,
                    round_index,
                    "train",
                    spec.peer_id,
                    state_hash=candidate_hash,
                )
                response_queue.put(
                    {
                        "ok": True,
                        "phase": "train",
                        "round": round_index,
                        "peer": spec.peer_id,
                        "online": True,
                        "base_hash": peer.base_hash,
                        "metrics": train_metrics,
                        "events": [_event_payload(event)],
                    }
                )
                continue

            if action == "broadcast":
                online = command.get("online", True)
                if not isinstance(online, bool):
                    raise ValueError("broadcast online flag must be boolean")
                expected = command.get("expected_base_hashes")
                if not isinstance(expected, dict) or not set(expected) <= set(spec.neighbors):
                    raise ValueError("expected_base_hashes must be a configured-neighbor subset")
                if not online:
                    if expected:
                        raise ValueError("offline peer cannot have active neighbor base hashes")
                    response_queue.put(
                        {
                            "ok": True,
                            "phase": "broadcast",
                            "round": round_index,
                            "peer": spec.peer_id,
                            "messages": 0,
                            "serialized_bytes": 0,
                            "events": [],
                        }
                    )
                    continue
                events: list[PeerServiceEvent] = []
                serialized_bytes = 0
                attack_resigning_time_ns = 0
                signing_before_ns = peer.signing_time_ns
                verification_before_ns = peer.verification_time_ns
                active_neighbors = tuple(sorted(expected))
                for recipient in active_neighbors:
                    original = peer.outbound(recipient)
                    message = original
                    if message_attack is not None and spec.byzantine and not message_attack.data_level:
                        crafted = message_attack.craft_message(
                            spec.peer_id,
                            recipient,
                            original.candidate,
                            {
                                "seed": spec.attack_seed,
                                "run_id": spec.run_id,
                                "attack_stream_id": spec.attack_stream_id or spec.run_id,
                                "round": round_index,
                                "base_model": peer.model,
                                # Recipient ranks are defined over the static
                                # graph, matching the simulator even when a
                                # configured neighbor is offline this round.
                                "recipients": spec.neighbors,
                            },
                        )
                        message = PeerMessage(
                            run=original.run,
                            round=original.round,
                            sender=original.sender,
                            recipient=original.recipient,
                            candidate=crafted,
                            base_hash=original.base_hash,
                        )
                        if signing_identity is not None:
                            resign_started_ns = time.perf_counter_ns()
                            message = message.signed(
                                signing_identity.key_id,
                                signing_identity.private_key,
                            )
                            attack_resigning_time_ns += (
                                time.perf_counter_ns() - resign_started_ns
                            )
                    # This is the only runtime path carrying a model vector,
                    # and it connects the sender directly to its neighbor.
                    outbound_queues[recipient].put(message.to_wire())
                    serialized_bytes += message.serialized_size()
                    events.append(
                        PeerServiceEvent(
                            spec.run_id,
                            round_index,
                            "send",
                            spec.peer_id,
                            neighbor=recipient,
                            message_hash=message.message_hash,
                            payload_hash=message.payload_hash,
                        )
                    )

                for channel_sender in active_neighbors:
                    try:
                        wire = inbound_queues[channel_sender].get(timeout=message_timeout)
                    except Empty as exc:
                        raise TimeoutError(
                            f"timed out waiting for model message on channel "
                            f"{channel_sender}->{spec.peer_id}"
                        ) from exc
                    message = PeerMessage.from_wire(wire)
                    if message.sender != channel_sender:
                        raise MessageValidationError(
                            "inbound message sender does not match immutable directed-channel "
                            f"sender identity {channel_sender!r}"
                        )
                    peer.receive(message, expected_base_hash=expected[channel_sender])
                    events.append(
                        PeerServiceEvent(
                            spec.run_id,
                            round_index,
                            "receive",
                            spec.peer_id,
                            neighbor=message.sender,
                            message_hash=message.message_hash,
                            payload_hash=message.payload_hash,
                        )
                    )
                response_queue.put(
                    {
                        "ok": True,
                        "phase": "broadcast",
                        "round": round_index,
                        "peer": spec.peer_id,
                        "messages": len(active_neighbors),
                        "serialized_bytes": serialized_bytes,
                        "signing_time_ns": (
                            peer.signing_time_ns
                            - signing_before_ns
                            + attack_resigning_time_ns
                        ),
                        "verification_time_ns": (
                            peer.verification_time_ns - verification_before_ns
                        ),
                        "events": [_event_payload(event) for event in events],
                    }
                )
                continue

            if action == "finalize":
                online = command.get("online", True)
                if not isinstance(online, bool):
                    raise ValueError("finalize online flag must be boolean")
                if not online:
                    response_queue.put(
                        {
                            "ok": True,
                            "phase": "finalize",
                            "round": round_index,
                            "peer": spec.peer_id,
                            "state_hash": peer.model_hash,
                            "metrics": {},
                            "events": [],
                        }
                    )
                    continue
                result = peer.finalize()
                event = PeerServiceEvent(
                    spec.run_id,
                    round_index,
                    "finalize",
                    spec.peer_id,
                    state_hash=result.candidate_hash,
                )
                response_queue.put(
                    {
                        "ok": True,
                        "phase": "finalize",
                        "round": round_index,
                        "peer": spec.peer_id,
                        "state_hash": result.candidate_hash,
                        "metrics": {
                            "used_sender_count": len(result.used_senders),
                            "dropped_sender_count": len(result.dropped_senders),
                            "missing_sender_count": len(result.missing_senders),
                            **dict(result.metadata),
                        },
                        "events": [_event_payload(event)],
                    }
                )
                continue

            if action == "evaluate":
                if training is None:
                    raise ValueError("evaluate requires a real peer training specification")
                include_backdoor = command.get("include_backdoor", False)
                if not isinstance(include_backdoor, bool):
                    raise ValueError("include_backdoor must be boolean")
                response_queue.put(
                    {
                        "ok": True,
                        "phase": "evaluate",
                        "round": round_index,
                        "peer": spec.peer_id,
                        "metrics": dict(
                            training.evaluate(
                                peer.model,
                                include_backdoor=include_backdoor,
                            )
                        ),
                    }
                )
                continue

            if action == "inspect":
                if training is None:
                    raise ValueError("inspect requires a real peer training specification")
                response_queue.put(
                    {
                        "ok": True,
                        "phase": "inspect",
                        "round": round_index,
                        "peer": spec.peer_id,
                        "metrics": dict(training.inspect(peer.model)),
                    }
                )
                continue

            raise ValueError(f"unknown peer command '{action}'")
    except BaseException as exc:  # process boundary: propagate every service failure
        response_queue.put(
            {
                "ok": False,
                "peer": spec.peer_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _validate_peer_service_launch(
    specs: Mapping[str, PeerServiceSpec],
    adjacency: np.ndarray,
    node_order: Sequence[str] | None,
    *,
    start_method: str,
    response_timeout: float,
    message_timeout: float,
) -> tuple[tuple[str, ...], np.ndarray, Mapping[str, tuple[str, ...]]]:
    """Validate model-bearing bootstrap inputs before any process is spawned."""

    if not specs:
        raise ValueError("multiprocess DFL requires at least one peer")
    if start_method != "spawn":
        raise ValueError("peer services require the explicit 'spawn' start method")
    if not math.isfinite(response_timeout) or response_timeout <= 0:
        raise ValueError("response_timeout must be positive and finite")
    if not math.isfinite(message_timeout) or message_timeout <= 0:
        raise ValueError("message_timeout must be positive and finite")

    order = tuple(sorted(specs) if node_order is None else node_order)
    if len(order) != len(set(order)) or set(order) != set(specs):
        raise ValueError("node_order must contain every peer exactly once")
    matrix = np.asarray(adjacency)
    if matrix.shape != (len(order), len(order)):
        raise ValueError("adjacency must be square and match the peer count")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(matrix) != 0):
        raise ValueError("adjacency must have a zero diagonal")
    if not np.all(np.isin(matrix, (0, 1, False, True))):
        raise ValueError("adjacency entries must be binary")
    matrix = np.array(matrix, dtype=np.uint8, copy=True)

    run_ids = {spec.run_id for spec in specs.values()}
    dimensions = {
        (spec.initial_model.size, spec.initial_model.dtype.str)
        for spec in specs.values()
    }
    if len(run_ids) != 1:
        raise ValueError("all peer services must share one run_id")
    if len(dimensions) != 1:
        raise ValueError("all peer services must share model dimension and dtype")

    neighbors: dict[str, tuple[str, ...]] = {}
    for index, peer_id in enumerate(order):
        spec = specs[peer_id]
        if spec.peer_id != peer_id:
            raise ValueError("peer-service mapping key must match spec.peer_id")
        expected = tuple(order[j] for j in np.flatnonzero(matrix[index]))
        if tuple(sorted(expected)) != spec.neighbors:
            raise ValueError(f"peer '{peer_id}' neighbors do not match adjacency")
        neighbors[peer_id] = spec.neighbors
    return order, matrix, MappingProxyType(neighbors)


def _terminate_launched_processes(
    processes: Mapping[str, mp.Process],
    queues: Iterable[Any],
) -> None:
    """Terminate a failed bootstrap and release its queue resources."""

    for process in processes.values():
        if process.is_alive():
            process.terminate()
    for process in processes.values():
        process.join(timeout=2.0)
    for queue in queues:
        try:
            queue.close()
            queue.join_thread()
        except (AttributeError, OSError, ValueError):
            pass


def launch_multiprocess_dfl(
    specs: Mapping[str, PeerServiceSpec],
    adjacency: np.ndarray,
    node_order: Sequence[str] | None = None,
    *,
    start_method: str = "spawn",
    response_timeout: float = 10.0,
    message_timeout: float = 10.0,
    gpu_concurrency: int | None = None,
) -> "MultiprocessDflController":
    """Validate and launch peer owners, then return a vector-free controller.

    Model arrays, training modules, and datasets are used only as spawn-time
    worker inputs.  All processes are started before the controller is
    constructed; ``multiprocessing.Process.start`` removes its target and
    argument references after spawn serialization.  The controller therefore
    never owns a :class:`PeerServiceSpec` or another trainable object.
    """

    order, matrix, neighbors = _validate_peer_service_launch(
        specs,
        adjacency,
        node_order,
        start_method=start_method,
        response_timeout=response_timeout,
        message_timeout=message_timeout,
    )
    if gpu_concurrency is None:
        gpu_concurrency = len(order)
    if (
        isinstance(gpu_concurrency, bool)
        or not isinstance(gpu_concurrency, int)
        or not 1 <= gpu_concurrency <= len(order)
    ):
        raise ValueError("gpu_concurrency must lie between one and the peer count")
    context = mp.get_context(start_method)
    channels = {
        (sender, recipient): context.Queue()
        for sender in order
        for recipient in neighbors[sender]
    }
    commands = {peer: context.Queue() for peer in order}
    responses = {peer: context.Queue() for peer in order}
    processes: dict[str, mp.Process] = {}
    try:
        for peer in order:
            inbound = {
                neighbor: channels[(neighbor, peer)]
                for neighbor in neighbors[peer]
            }
            outbound = {
                neighbor: channels[(peer, neighbor)]
                for neighbor in neighbors[peer]
            }
            process = context.Process(
                name=f"bydef-dfl-{peer}",
                target=_worker_main,
                args=(
                    specs[peer],
                    inbound,
                    outbound,
                    commands[peer],
                    responses[peer],
                    float(message_timeout),
                ),
            )
            process.start()
            processes[peer] = process

        # ``Process.start`` has completed spawn serialization and removed the
        # target arguments from each process handle.  Discard every remaining
        # bootstrap reference before constructing the controller.
        del process, inbound, outbound, specs, matrix, context

        controller = MultiprocessDflController(
            _launch_key=_CONTROLLER_LAUNCH_KEY,
            node_order=order,
            neighbors=neighbors,
            response_timeout=response_timeout,
            commands=commands,
            responses=responses,
            channels=channels,
            processes=processes,
            gpu_concurrency=gpu_concurrency,
        )
        for peer in order:
            response = controller._get_response(peer)
            controller._require_response(response, peer, "started", None)
        return controller
    except BaseException:
        controller = locals().get("controller")
        if isinstance(controller, MultiprocessDflController):
            controller._abort()
        else:
            _terminate_launched_processes(
                processes,
                (*commands.values(), *responses.values(), *channels.values()),
            )
        raise


class MultiprocessDflController:
    """Coordinate barriers for an already-launched set of peer services.

    Construct controllers with :func:`launch_multiprocess_dfl`.  This class
    intentionally has no launch-specification field and cannot be constructed
    from model arrays, datasets, or training modules.  Its state is limited to
    graph identities, direct-edge/command/response channels, process handles,
    hashes, events, and scalar measurements.
    """

    __slots__ = (
        "_channels",
        "_closed",
        "_commands",
        "_directed_messages",
        "_events",
        "_gpu_concurrency",
        "_last_round_metrics",
        "_neighbors",
        "_order",
        "_peer_hashes",
        "_processes",
        "_response_timeout",
        "_responses",
        "_rounds",
        "_serialized_bytes",
        "_started",
    )

    def __init__(
        self,
        *,
        _launch_key: object,
        node_order: tuple[str, ...],
        neighbors: Mapping[str, tuple[str, ...]],
        response_timeout: float,
        commands: Mapping[str, Any],
        responses: Mapping[str, Any],
        channels: Mapping[tuple[str, str], Any],
        processes: Mapping[str, mp.Process],
        gpu_concurrency: int,
    ) -> None:
        if _launch_key is not _CONTROLLER_LAUNCH_KEY:
            raise TypeError("construct controllers with launch_multiprocess_dfl")
        # Input validation and process spawning have already happened in the
        # launcher.  Copy only vector-free orchestration metadata and handles.
        self._neighbors = MappingProxyType(
            {peer: tuple(neighbors[peer]) for peer in node_order}
        )
        self._order = tuple(node_order)
        self._response_timeout = float(response_timeout)
        self._commands = dict(commands)
        self._responses = dict(responses)
        self._channels = dict(channels)
        self._processes = dict(processes)
        self._gpu_concurrency = int(gpu_concurrency)
        self._events: list[PeerServiceEvent] = []
        self._peer_hashes: dict[str, str] = {}
        self._rounds = 0
        self._directed_messages = 0
        self._serialized_bytes = 0
        self._last_round_metrics: dict[str, Any] = {}
        self._started = True
        self._closed = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def worker_exitcodes(self) -> Mapping[str, int | None]:
        return {peer: process.exitcode for peer, process in self._processes.items()}

    def __enter__(self) -> "MultiprocessDflController":
        if self._closed:
            raise PeerServiceError("cannot enter a closed peer controller")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _get_response(self, peer: str) -> Mapping[str, Any]:
        try:
            response = self._responses[peer].get(timeout=self._response_timeout)
        except Empty as exc:
            process = self._processes.get(peer)
            exitcode = None if process is None else process.exitcode
            raise PeerServiceError(
                f"timed out waiting for peer '{peer}' (exitcode={exitcode})"
            ) from exc
        if not isinstance(response, dict):
            raise PeerServiceError(f"peer '{peer}' returned a non-mapping response")
        _validate_control_payload(response, path=f"response[{peer}]")
        if not response.get("ok", False):
            detail = response.get("traceback") or response.get("error") or "unknown service failure"
            raise PeerServiceError(f"peer '{peer}' failed:\n{detail}")
        return response

    @staticmethod
    def _require_response(
        response: Mapping[str, Any],
        peer: str,
        phase: str,
        round_index: int | None,
    ) -> None:
        if response.get("peer") != peer or response.get("phase") != phase:
            raise PeerServiceError(f"peer '{peer}' violated the {phase} response contract")
        if round_index is not None and response.get("round") != round_index:
            raise PeerServiceError(f"peer '{peer}' responded for the wrong round")

    def _phase(
        self,
        phase: str,
        round_index: int,
        additions: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        if not self._started or self._closed:
            raise PeerServiceError("peer controller is not running")
        additions = {} if additions is None else additions
        try:
            responses: dict[str, Mapping[str, Any]] = {}
            width = self._gpu_concurrency if phase in {"train", "evaluate", "inspect"} else len(self._order)
            for offset in range(0, len(self._order), width):
                batch = self._order[offset : offset + width]
                for peer in batch:
                    command = {"command": phase, "round": round_index}
                    command.update(additions.get(peer, {}))
                    self._commands[peer].put(command)
                for peer in batch:
                    response = self._get_response(peer)
                    self._require_response(response, peer, phase, round_index)
                    raw_events = response.get("events")
                    if not isinstance(raw_events, list):
                        raise PeerServiceError(f"peer '{peer}' omitted vector-free events")
                    self._events.extend(_event_from_payload(event) for event in raw_events)
                    responses[peer] = response
            return responses
        except BaseException:
            self._abort()
            raise

    def run_round(
        self,
        round_index: int,
        *,
        online: set[str] | frozenset[str] | None = None,
    ) -> EmulationResult:
        """Execute one train -> direct broadcast -> finalize barrier sequence."""

        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
            raise ValueError("round_index must be a non-negative integer")
        if round_index != self._rounds:
            raise ValueError("round_index must equal the next sequential controller round")
        if not self._started or self._closed:
            raise PeerServiceError("peer controller is not running")
        online_ids = set(self._order if online is None else online)
        if not online_ids <= set(self._order):
            raise ValueError("online contains an unknown peer")

        train_started = time.perf_counter()
        trained = self._phase(
            "train",
            round_index,
            {peer: {"online": peer in online_ids} for peer in self._order},
        )
        train_elapsed = time.perf_counter() - train_started
        base_hashes = {
            peer: response.get("base_hash")
            for peer, response in trained.items()
            if peer in online_ids
        }
        if any(not isinstance(digest, str) for digest in base_hashes.values()):
            self._abort()
            raise PeerServiceError("train barrier returned a malformed base hash")
        additions = {
            peer: {
                "online": peer in online_ids,
                "expected_base_hashes": {
                    neighbor: base_hashes[neighbor]
                    for neighbor in self._neighbors[peer]
                    if peer in online_ids and neighbor in online_ids
                }
            }
            for peer in self._order
        }
        mixing_started = time.perf_counter()
        broadcast = self._phase("broadcast", round_index, additions)
        message_count = sum(int(response.get("messages", -1)) for response in broadcast.values())
        serialized_bytes = sum(
            int(response.get("serialized_bytes", -1)) for response in broadcast.values()
        )
        expected_messages = sum(
            1
            for sender, recipient in self._channels
            if sender in online_ids and recipient in online_ids
        )
        if message_count != expected_messages:
            self._abort()
            raise PeerServiceError(
                f"broadcast emitted {message_count} messages; expected {expected_messages}"
            )
        if serialized_bytes < 0:
            self._abort()
            raise PeerServiceError("broadcast returned a malformed serialized-byte count")

        finalized = self._phase(
            "finalize",
            round_index,
            {peer: {"online": peer in online_ids} for peer in self._order},
        )
        mixing_elapsed = time.perf_counter() - mixing_started
        hashes = {peer: response.get("state_hash") for peer, response in finalized.items()}
        if any(not isinstance(digest, str) for digest in hashes.values()):
            self._abort()
            raise PeerServiceError("finalize barrier returned a malformed state hash")
        self._peer_hashes = {peer: str(hashes[peer]) for peer in self._order}
        self._directed_messages += message_count
        self._serialized_bytes += serialized_bytes
        self._last_round_metrics = {
            "n_online": len(online_ids),
            "online_peers": tuple(peer for peer in self._order if peer in online_ids),
            "message_count": message_count,
            "serialized_bytes": serialized_bytes,
            "signing_time_ns": sum(
                int(response.get("signing_time_ns", 0)) for response in broadcast.values()
            ),
            "verification_time_ns": sum(
                int(response.get("verification_time_ns", 0))
                for response in broadcast.values()
            ),
            "local_train_time_s": float(train_elapsed),
            "mixing_time_s": float(mixing_elapsed),
            "peer_train_metrics": {
                peer: dict(response.get("metrics", {}))
                for peer, response in trained.items()
                if peer in online_ids
            },
            "peer_mix_metrics": {
                peer: dict(response.get("metrics", {}))
                for peer, response in finalized.items()
                if peer in online_ids
            },
        }
        self._rounds += 1
        return self.result()

    def run(self, rounds: int) -> EmulationResult:
        """Execute ``rounds`` additional synchronous rounds."""

        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
            raise ValueError("rounds must be a non-negative integer")
        if not self._started or self._closed:
            raise PeerServiceError("peer controller is not running")
        for _ in range(rounds):
            self.run_round(self._rounds)
        return self.result()

    def result(self) -> EmulationResult:
        return EmulationResult(
            peer_hashes=self._peer_hashes,
            events=tuple(self._events),
            rounds=self._rounds,
            directed_messages=self._directed_messages,
            serialized_bytes=self._serialized_bytes,
            last_round_metrics=self._last_round_metrics,
        )

    def _scalar_query(
        self,
        action: str,
        peers: Iterable[str] | None,
        *,
        include_backdoor: bool = False,
    ) -> Mapping[str, Mapping[str, Any]]:
        if not self._started or self._closed:
            raise PeerServiceError("peer controller is not running")
        selected = set(self._order if peers is None else peers)
        if not selected <= set(self._order):
            raise ValueError("evaluate contains an unknown peer")
        round_index = max(self._rounds - 1, 0)
        try:
            for peer in self._order:
                if peer in selected:
                    command = {"command": action, "round": round_index}
                    if action == "evaluate":
                        command["include_backdoor"] = include_backdoor
                    self._commands[peer].put(command)
            result: dict[str, Mapping[str, Any]] = {}
            for peer in self._order:
                if peer not in selected:
                    continue
                response = self._get_response(peer)
                self._require_response(response, peer, action, round_index)
                metrics = response.get("metrics")
                if not isinstance(metrics, dict):
                    raise PeerServiceError(f"peer '{peer}' returned malformed evaluation metrics")
                result[peer] = dict(metrics)
            return MappingProxyType(result)
        except BaseException:
            self._abort()
            raise

    def evaluate(
        self,
        peers: Iterable[str] | None = None,
        *,
        include_backdoor: bool = False,
    ) -> Mapping[str, Mapping[str, Any]]:
        """Return worker-computed scalar quality/sketch metrics, never models."""

        return self._scalar_query(
            "evaluate",
            peers,
            include_backdoor=include_backdoor,
        )

    def inspect_models(
        self,
        peers: Iterable[str] | None = None,
    ) -> Mapping[str, Mapping[str, Any]]:
        """Return deterministic scalar model sketches without inference."""

        return self._scalar_query("inspect", peers)

    def _abort(self) -> None:
        for process in self._processes.values():
            if process.is_alive():
                process.terminate()
        for process in self._processes.values():
            process.join(timeout=2.0)
        for queue in (
            *self._commands.values(),
            *self._responses.values(),
            *self._channels.values(),
        ):
            try:
                queue.close()
                queue.join_thread()
            except (AttributeError, OSError, ValueError):
                pass
        self._started = False
        self._closed = True

    def close(self) -> None:
        if self._closed:
            return
        if self._started:
            for peer, process in self._processes.items():
                if process.is_alive():
                    self._commands[peer].put({"command": "stop"})
            for process in self._processes.values():
                process.join(timeout=2.0)
            for process in self._processes.values():
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2.0)
        for queue in (
            *self._commands.values(),
            *self._responses.values(),
            *self._channels.values(),
        ):
            try:
                queue.close()
                queue.join_thread()
            except (AttributeError, OSError, ValueError):
                pass
        self._started = False
        self._closed = True
