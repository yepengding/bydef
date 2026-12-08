"""Config resolution and run bookkeeping for the revision study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig, config_hash, load_config
from .dfl_revision_plan import (
    PUBLIC_FLOOR_SAMPLES,
    ROUNDS,
    TEST_EVERY,
    RevisionCell,
)


def revision_config(cell: RevisionCell, raw_dir: Path, *, plan_sha256: str) -> ExperimentConfig:
    """Resolve one revision cell without reading any outcome.

    The publication constants are kept (20 peers, six-regular random graph,
    Dirichlet 0.5, B=64, 512-sample floor, 200 rounds, epsilon=8).  Every
    cell anchors the adversary's public radius at the admission floor, so all
    methods in a bundle face one adversary, and records the counterfactual
    instrumentation.
    """

    settings = dict(cell.settings)
    bundle = cell.seed_bundle
    algorithm = settings["algorithm"]
    threshold_rule = settings.get("threshold_rule", "weighted_csplus")
    if algorithm == "clipped_gossip" and threshold_rule == "weighted_csplus":
        threshold_rule = "fixed"
    test_split = cell.split == "test"
    raw = {
        "run": {
            "id": cell.cell_id,
            "seed": cell.seed,
            "seeds": list(range(30)),
            "mode": "dfl_sim",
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
            "block": cell.block,
            "pairing_key": f"{cell.pairing_group}:{cell.condition}:s{cell.seed:02d}",
            "seed_pairing_key": f"{cell.pairing_group}:s{cell.seed:02d}:bundle",
            "notes": f"revision study; revision plan sha256={plan_sha256}",
        },
        "data": {
            "dataset": cell.dataset,
            "data_root": "./data",
            "partition": "dirichlet",
            "alpha": 0.5,
            "writers_per_peer": 10,
            "n_clients": 20,
            "batch_size": 64,
            "test_batch_size": 256,
            "subset_per_client": 0,
            "development_fraction": 0.10,
            "min_samples_per_client": PUBLIC_FLOOR_SAMPLES,
        },
        "model": {"name": cell.model_name, "pool_size": cell.pool_size},
        "fed": {
            "rounds": ROUNDS,
            "local_epochs": 1,
            "local_steps": 1,
            "lr": float(cell.learning_rate),
            "momentum": 0.0,
            "weight_decay": 0.0,
            "optimizer": "sgd",
            "dropout_rate": 0.0,
        },
        "topology": {
            "kind": "random_regular",
            "degree": 6,
            "seed": 0,
            "require_connected": True,
            "clique_size": 5,
            "inter_clique_edges": 5,
        },
        "dfl": {
            "enabled": True,
            "algorithm": algorithm,
            "schedule": "synchronous",
            "exchange": "model",
            "local_steps": 1,
            "gossip_steps": 1,
            "local_byzantine_budget": 2,
            "clipping_radius": 1.0,
            "clipping_kappa": float(cell.clipping_kappa),
            "trim_count": 2,
            "gossip_lr": 1.0,
            "threshold_rule": threshold_rule,
            "missing_neighbor_policy": "self_weight",
            "churn_mean_outage": 3,
            "gpu_concurrency": 0,
            "radius_anchor": settings.get("radius_anchor", "max_honest"),
            "radius_floor_samples": PUBLIC_FLOOR_SAMPLES,
            "attack_radius_anchor": "public_floor",
            "exclude_byzantine_messages": bool(
                settings.get("exclude_byzantine_messages", False)
            ),
            "balance_gamma": float(cell.balance_gamma),
            "balance_kappa": 1.0,
            "balance_alpha": 0.5,
            "instrumentation": "counterfactual_v1",
        },
        "privacy": {
            "mechanism": "record_dp_sgd",
            "target_epsilon": 8.0,
            "target_delta": 1e-5,
            "sampling": "poisson",
            "expected_batch_size": 64,
            "accountant": "rdp",
            "accounting_horizon_steps": ROUNDS,
            "max_grad_norm": float(cell.max_grad_norm),
            "noise_multiplier": 0.0,
            "rng": "chacha20",
            "secure_noise_draws": 4,
            "release_policy": "one_candidate_per_peer_round",
        },
        "auth": {"message_authentication": "ed25519"},
        "audit": {
            "mode": "none",
            "regime": "none",
            "canaries": 64,
            "confidence": 0.95,
            "seed": cell.seed,
            "mechanism_fault": "none",
            "mechanism_fault_factor": 8.0,
        },
        "attack": {
            "name": cell.attack,
            "num_byzantine": cell.num_byzantine,
            "placement": "dispersed",
            "params": cell.attack_params,
        },
        "eval": {
            "dataset_split": cell.split,
            "test_every": TEST_EVERY,
            "accuracy_threshold": 0.70,
            "peer_evaluator_backend": "vmap",
            "peer_evaluator_chunk_size": 20,
            "peer_evaluator_oom_policy": "fail",
            # The publication's fail-closed stress policy: a numerical
            # divergence is a measured zero-utility outcome, not a crash.
            "terminal_failure_policy": "stress_zero_utility_v1",
            "backdoor_baseline_probe": test_split,
        },
    }
    return load_config(raw=raw)


def run_directory(raw_dir: Path, cfg: ExperimentConfig) -> Path:
    return raw_dir / f"{cfg.run.id}_seed{cfg.run.seed}_{config_hash(cfg)}"


def completed_manifest(raw_dir: Path, cfg: ExperimentConfig) -> dict[str, Any] | None:
    path = run_directory(raw_dir, cfg) / "manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return manifest if manifest.get("status") == "complete" else None
