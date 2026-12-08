"""Execution plumbing for the frozen private-robust publication plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..config import ExperimentConfig, load_config
from .dfl_plan import (
    AUDIT_POWER_REGIME,
    SCHEMA_VERSION,
    SCOPE_TIER_STATUS,
    PublicationCell,
)


PUBLICATION_ROUNDS = 200
PUBLICATION_TEST_EVERY = 10
REQUIRED_HYPERPARAMETERS = frozenset({"max_grad_norm", "learning_rate"})


def _semantic_sha256(
    cell: PublicationCell, hyperparameters: Mapping[str, float]
) -> str:
    value = {"cell": cell.as_dict(), "hyperparameters": dict(hyperparameters)}
    return hashlib.sha256(
        b"bydef-semantic-execution\x00"
        + json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _attack_parameters(name: str) -> dict[str, Any]:
    return {
        "none": {},
        "sign_reversal": {"scale": 10.0},
        "model_replacement": {"scale": 10.0},
        "antipodal_update_split": {"scale": 10.0},
        # The overshoot only has to push the recipient's self-centered
        # difference outside the radius-tau ball; the direction is what the
        # attack controls.  64 keeps the residual direction error below 2%.
        "radius_saturating_collusion": {"overshoot": 64.0},
        "radius_saturating_targeted": {},
        "dissensus": {"epsilon": 1.5},
        "model_steering": {},
        "backdoor": {"poison_frac": 0.5, "target": 0, "trigger": 4},
    }[name]


def config_for_cell(
    cell: PublicationCell,
    raw_dir: Path,
    *,
    hyperparameters: Mapping[str, float],
    publication_plan_sha256: str,
    calibration_report_sha256: str,
    tier: str,
    gpu_concurrency: int,
    rounds: int = PUBLICATION_ROUNDS,
    test_every: int = PUBLICATION_TEST_EVERY,
) -> ExperimentConfig:
    """Resolve one publication cell without reading an outcome.

    ``kappa`` is deliberately absent from ``hyperparameters``: the radius
    multiple is a design constant fixed at one noise magnitude, and the
    ``kappa_frontier`` block measures the consequences of other choices.
    """

    if set(hyperparameters) != set(REQUIRED_HYPERPARAMETERS):
        raise ValueError(
            f"hyperparameters must contain exactly {sorted(REQUIRED_HYPERPARAMETERS)}"
        )
    if tier not in SCOPE_TIER_STATUS:
        raise ValueError(f"unknown scope tier {tier!r}")
    topology = {
        "random_regular": {"kind": "random_regular", "degree": 6},
        "ring": {"kind": "ring", "degree": 6},
        "dcliques": {"kind": "dcliques", "degree": 6},
    }[cell.topology]
    threshold_rule = "fixed" if cell.algorithm == "clipped_gossip" else "weighted_csplus"
    bundle = cell.seed_bundle
    semantic = _semantic_sha256(cell, hyperparameters)
    # A deployment-rate audit is dominated by the other sampled records rather
    # than by the privacy noise, so the power regime shrinks the expected batch
    # and the local dataset until the mechanism is the dominant signal.
    power = cell.audit_regime == "high_rate"
    batch = AUDIT_POWER_REGIME["expected_batch_size"] if power else 64
    subset = AUDIT_POWER_REGIME["subset_per_client"] if power else 0
    minimum = AUDIT_POWER_REGIME["minimum_samples_per_peer"] if power else 512
    return load_config(
        raw={
            "run": {
                "id": cell.cell_id,
                "seed": bundle.bundle_index,
                "seeds": list(range(10)),
                "mode": cell.execution_mode,
                "output_dir": str(raw_dir),
                "device": "cuda",
                "precision": "fp32",
                "deterministic": True,
                "seed_bundle": {
                    "model_init": bundle.model_init,
                    "data_partition": bundle.data_partition,
                    "graph": bundle.graph,
                    "byzantine_placement": bundle.byzantine_placement,
                    "attack": bundle.attack,
                    "churn": bundle.churn,
                },
                "cell_id": cell.cell_id,
                "execution_id": cell.cell_id,
                "logical_cell_ids": [cell.cell_id],
                "semantic_execution_sha256": semantic,
                "scope_tier_id": tier,
                "block": cell.block,
                "pairing_key": cell.pairing_key,
                "seed_pairing_key": f"{cell.pairing_key}:bundle",
                "plan_schema": SCHEMA_VERSION,
                "publication_plan_sha256": publication_plan_sha256,
                "calibration_report_sha256": calibration_report_sha256,
                "budget_status": SCOPE_TIER_STATUS[tier],
                "notes": "frozen private-robust confirmatory cell",
            },
            "data": {
                "dataset": cell.dataset,
                "data_root": "./data",
                "partition": cell.partition,
                "alpha": cell.dirichlet_alpha,
                # natural_user only; ignored by every label-driven partition.
                "writers_per_peer": 10,
                "n_clients": 20,
                "batch_size": batch,
                "test_batch_size": 256,
                "subset_per_client": subset,
                "development_fraction": 0.10,
                "min_samples_per_client": minimum,
            },
            "model": {"name": "dp_linear"},
            "fed": {
                "rounds": rounds,
                "local_epochs": 1,
                "local_steps": 1,
                "lr": float(hyperparameters["learning_rate"]),
                "momentum": 0.0,
                "weight_decay": 0.0,
                "optimizer": "sgd",
                "dropout_rate": cell.churn_rate,
            },
            "topology": {
                "kind": topology["kind"],
                "degree": topology["degree"],
                "seed": 0,
                "require_connected": True,
                "clique_size": 5,
                "inter_clique_edges": 5,
            },
            "dfl": {
                "enabled": True,
                "algorithm": cell.algorithm,
                "schedule": "synchronous",
                "exchange": "model",
                "local_steps": 1,
                "gossip_steps": 1,
                "local_byzantine_budget": cell.local_byzantine_budget,
                "clipping_radius": 1.0,
                "clipping_kappa": cell.clipping_kappa,
                "trim_count": 2,
                # Local optimization already applies fed.lr.  Canonical
                # Metropolis gossip uses an independent relaxation gamma=1.
                "gossip_lr": 1.0,
                "threshold_rule": threshold_rule,
                "missing_neighbor_policy": "self_weight",
                "churn_mean_outage": 3,
                "gpu_concurrency": (
                    gpu_concurrency if cell.execution_mode == "dfl_emu" else 0
                ),
            },
            "privacy": {
                "mechanism": "record_dp_sgd" if cell.private else "none",
                "target_epsilon": cell.target_epsilon or 8.0,
                "target_delta": 1e-5,
                "sampling": "poisson",
                "expected_batch_size": batch,
                "accountant": "rdp",
                "accounting_horizon_steps": PUBLICATION_ROUNDS,
                "max_grad_norm": float(hyperparameters["max_grad_norm"]),
                "noise_multiplier": 0.0,
                "rng": "chacha20",
                "secure_noise_draws": 4,
                "release_policy": "one_candidate_per_peer_round",
            },
            "auth": {"message_authentication": "ed25519"},
            "audit": {
                "mode": cell.audit_mode,
                "regime": cell.audit_regime,
                "canaries": 64,
                "confidence": 0.95,
                "seed": bundle.bundle_index,
                "mechanism_fault": cell.audit_fault,
                "mechanism_fault_factor": 8.0,
            },
            "attack": {
                "name": cell.attack,
                "num_byzantine": cell.num_byzantine,
                "placement": cell.placement,
                "params": _attack_parameters(cell.attack),
            },
            "eval": {
                "dataset_split": "test",
                "test_every": test_every,
                # FEMNIST is 62-way, so its threshold is set relative to what a
                # compact private head can reach, not to the 10-class datasets.
                "accuracy_threshold": {
                    "cifar10": 0.70,
                    "fmnist": 0.80,
                    # Measured: a 200-round private run reaches ~0.36 honest mean
                    # on 62-way FEMNIST, so 0.30 marks a useful level rather
                    # than an unreachable one.
                    "femnist": 0.30,
                }[cell.dataset],
                "peer_evaluator_backend": "vmap",
                "peer_evaluator_chunk_size": 20,
                "peer_evaluator_oom_policy": "fail",
                "terminal_failure_policy": cell.terminal_failure_policy,
            },
        }
    )
