"""Read the scoped run evidence and reconstruct the two original seed-level tables."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OMISSION_NEUTRAL = {"fixed_radius_clipping", "dpsgd", "local_sgd", "balance"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def value_digest(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return digest(canonical.encode())


def _optional_float(value):
    return None if value is None else float(value)


def _factor_row(cell, manifest):
    final = manifest["final"]
    terminal = final.get("terminal_failure") or {}
    influence = manifest.get("byzantine_influence") or {}
    clipping = final.get("clipping_diagnostics") or {}
    one_set = influence.get("one_set_bound_by_honest_peer") or {}
    two_set = influence.get("two_set_bound_by_honest_peer") or {}
    bound_ratio = influence.get("bound_to_noise_ratio_by_honest_peer") or {}
    realized = final.get("byzantine_influence_realized") or {}
    distortion = clipping.get("honest_clipping_distortion_mean")

    return {
        "cell_id": manifest["cell_id"],
        "block": cell["block"],
        "method": cell["method"],
        "condition": cell["condition"],
        "attack": cell["attack"],
        "dataset": cell["dataset"],
        "topology": cell["topology"],
        "dirichlet_alpha": cell["dirichlet_alpha"],
        "num_byzantine": cell["num_byzantine"],
        "local_byzantine_budget": cell["local_byzantine_budget"],
        "placement": cell["placement"],
        "execution_mode": cell["execution_mode"],
        "target_epsilon": cell["target_epsilon"],
        "private": bool(cell["private"]),
        "seed_bundle": int(cell["seed_bundle"]),
        "auc": float(final["honest_mean_accuracy_auc"]),
        "final_accuracy": float(final["final_honest_mean_accuracy"]),
        "worst_accuracy": float(final["worst_honest_node_accuracy"]),
        "consensus_error": _optional_float(final["consensus_error"]),
        "edge_disagreement": _optional_float(final["edge_disagreement"]),
        "terminal_failure_kind": terminal.get("kind"),
        "terminal_failure_round": terminal.get("failure_round"),
        "completed_protocol_rounds": int(
            final.get("completed_protocol_rounds", 200)
        ),
        "runtime_s": float(final["total_time_seconds"]),
        "peak_gpu_mem_mb": float(final["peak_process_gpu_mem_mb"]),
        "serialized_bytes": int(final["serialized_bytes"]),
        "mixing_time_ns": int(final.get("mixing_time_ns", 0)),
        "mixing_time_excluding_diagnostics_ns": int(
            final.get(
                "mixing_time_excluding_diagnostics_ns",
                final.get("mixing_time_ns", 0),
            )
        ),
        "clipping_diagnostic_time_ns": int(
            final.get("clipping_diagnostic_time_ns", 0)
        ),
        "signing_time_ns": int(final.get("signing_time_ns", 0)),
        "signature_verification_time_ns": int(
            final.get("signature_verification_time_ns", 0)
        ),
        "epsilon": (
            float(final["privacy"]["epsilon_upper"])
            if bool(cell["private"])
            else None
        ),
        "independent_epsilon": (
            _optional_float(
                final["privacy"].get("independent_epsilon_upper")
            )
            if bool(cell["private"])
            else None
        ),
        "radius_tau": influence.get("radius_tau"),
        "gossip_relaxation_gamma": influence.get(
            "gossip_relaxation_gamma"
        ),
        "maximum_byzantine_incident_weight": influence.get(
            "maximum_byzantine_incident_weight"
        ),
        "maximum_one_set_influence_bound": (
            max(float(value) for value in one_set.values())
            if one_set
            else None
        ),
        "maximum_two_set_influence_bound": (
            max(float(value) for value in two_set.values())
            if two_set
            else None
        ),
        "honest_edge_clipped_fraction": clipping.get(
            "honest_clipped_fraction"
        ),
        "byzantine_edge_clipped_fraction": clipping.get(
            "byzantine_clipped_fraction"
        ),
        "backdoor_asr": final.get("backdoor_asr"),
        "clipping_kappa": cell.get("clipping_kappa"),
        "bound_to_noise_ratio": (
            max(float(value) for value in bound_ratio.values())
            if bound_ratio
            else None
        ),
        "expected_honest_noise_magnitude": influence.get(
            "expected_honest_noise_magnitude"
        ),
        "max_realized_one_set_influence": realized.get("maximum"),
        "honest_clipping_distortion_mean": distortion,
        "churn_rate": cell.get("churn_rate"),
        "partition": cell.get("partition"),
        "churn_recovery_rounds": final.get("mean_observed_churn_recovery_rounds"),
        "churn_recovery_episodes": final.get("churn_recovery_episode_count"),
        "churn_right_censored_episodes": final.get(
            "churn_right_censored_episode_count"
        ),
        "churn_right_censored_fraction": final.get(
            "churn_right_censored_fraction"
        ),
    }


def _comparison_row(cell, manifest):
    final = manifest["final"]
    radius = manifest["bydef_radius"]
    influence = manifest["byzantine_influence"]
    betas = list(influence["byzantine_incident_weight_by_honest_peer"].values())
    summary = final.get("revision_instrumentation", {})
    scale = float(radius["public_noise_scale"])
    reference = float(radius["attack_reference_radius"])

    neutral = manifest["config"]["dfl"]["algorithm"] in OMISSION_NEUTRAL

    def normalized(key: str, *, omission: bool = False) -> float | None:
        item = summary.get(key)
        if item is None or (omission and not neutral):
            return None
        return float(item) / scale

    offset = summary.get("collusion_offset_max_max")
    return {
        "cell_id": cell["cell_id"],
        "block": cell["block"],
        "method": cell["method"],
        "condition": cell["condition"],
        "seed": cell["seed"],
        "model": cell["model"],
        "pool_size": cell["pool_size"],
        "dimension": int(manifest["dimension"]),
        "taa": float(final["honest_accuracy_auc"]),
        "final_accuracy": float(final["final_honest_mean_accuracy"]),
        "worst_accuracy": float(final["worst_honest_node_accuracy"]),
        "consensus_error": final.get("consensus_error"),
        "terminal_failure": final.get("terminal_failure") is not None,
        "radius_tau": radius["value"],
        "public_noise_multiplier": radius["public_noise_multiplier"],
        "honest_max_noise_multiplier": radius["honest_max_noise_multiplier"],
        "kappa_effective": (
            None
            if radius["value"] is None
            else float(radius["kappa"])
            * float(radius["noise_multiplier"])
            / float(radius["honest_max_noise_multiplier"])
        ),
        "reference_radius": reference,
        "noise_scale": scale,
        "mean_beta": float(np.mean(betas)) if betas else 0.0,
        "max_beta": float(max(betas)) if betas else 0.0,
        "displacement_max_mean_units": normalized("byzantine_displacement_max_mean", omission=True),
        "displacement_mean_mean_units": normalized("byzantine_displacement_mean_mean", omission=True),
        "drift_mean_units": normalized("honest_average_byzantine_drift_mean", omission=True),
        "drift_max_units": normalized("honest_average_byzantine_drift_max", omission=True),
        "self_drift_max_units": normalized("honest_average_self_drift_max", omission=True),
        "self_drift_mean_units": normalized("honest_average_self_drift_mean", omission=True),
        "protocol_displacement_max_mean_units": normalized("protocol_displacement_max_mean"),
        "protocol_displacement_mean_mean_units": normalized("protocol_displacement_mean_mean"),
        "protocol_drift_mean_units": normalized("protocol_average_drift_mean"),
        "average_shift_mean_units": normalized("honest_average_shift_mean"),
        "dispersion_mean_units": normalized("honest_dispersion_mean"),
        "drift_budget_ratio_mean": summary.get("drift_budget_ratio_mean"),
        "drift_budget_ratio_max": summary.get("drift_budget_ratio_max"),
        "cumulative_drift_bound_ratio": summary.get("cumulative_drift_bound_ratio"),
        "peer_bound_ratio_max": summary.get("peer_bound_ratio_max_max"),
        "threshold_collapsed_share_mean": summary.get(
            "effective_threshold_below_tenth_noise_scale_mean"
        ),
        "effective_threshold_mean_units": normalized("effective_threshold_mean_mean"),
        "collusion_offset_max_over_reference": (
            None if offset is None else float(offset) / reference
        ),
        "backdoor_baseline_rate": final.get("backdoor_baseline_rate"),
        "runtime_s": float(final["total_time_seconds"]),
    }


def planned_cells(study, provenance):
    files = {
        "factor": ("retained_publication_plan.json", "factor_plan"),
        "comparison": ("revision_cells.json", "comparison_cells"),
    }
    filename, reference = files[study]
    data = (ROOT / "training/configs" / study / filename).read_bytes()
    if digest(data) != provenance["inputs"][reference]:
        raise ValueError(f"The {study} plan differs from the archived inventory")
    cells = {}
    for cell in json.loads(data)["cells"]:
        if study == "factor" and cell["block"] in {"privacy_audit", "privacy_audit_power"}:
            continue
        if cell["cell_id"] in cells:
            raise ValueError(f"Duplicate planned cell {cell['cell_id']}")
        settings = cell.copy()
        if study == "factor":
            settings["seed_bundle"] = cell["seed_bundle"]["bundle_index"]
        else:
            settings["model"] = cell["model_name"]
        cells[cell["cell_id"]] = settings
    return cells


def validate_curve(manifest, row):
    curve = manifest["final"]["honest_mean_accuracy_curve"]
    steps = [point["round"] for point in curve]
    if any(not 0.0 <= point["accuracy"] <= 1.0 for point in curve):
        raise ValueError(f"Invalid accuracy for {row['cell_id']}")
    failure = manifest["final"].get("terminal_failure")
    expected = list(range(0, 201, 10))
    if failure:
        t = failure["failure_round"]
        if not isinstance(t, int) or not 0 <= t <= 200:
            raise ValueError(f"Invalid failure round for {row['cell_id']}")
        expected = sorted(set(range(0, t, 10)) | {t, 200})
        if not all(point["accuracy"] == 0 for point in curve if point["round"] >= t):
            raise ValueError(f"Invalid failure penalty for {row['cell_id']}")
    if steps != expected:
        raise ValueError(f"Incomplete outcome curve for {row['cell_id']}")
    taa = sum((a["accuracy"] + b["accuracy"]) * (b["round"] - a["round"]) / 2
              for a, b in zip(curve, curve[1:])) / 200
    if not math.isclose(taa, row.get("taa", row.get("auc")), abs_tol=1e-12):
        raise ValueError(f"Reintegrated accuracy differs for {row['cell_id']}")


def load_records(study: str, base: Path | None = None) -> list[dict]:
    """Load measurements and check their archived, typed seed-row hashes."""
    if study not in {"factor", "comparison", "development"}:
        raise ValueError(f"Unknown study {study}")
    evidence = base if base is not None else ROOT / "evidence"
    provenance = json.loads((evidence / "provenance.json").read_bytes())
    path = evidence / f"{study}.jsonl.gz"
    data = path.read_bytes()
    if digest(data) != provenance["inputs"][path.name]:
        raise ValueError(f"Evidence digest mismatch for {path.name}")
    records = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    if study == "development":
        expected = {"factor": 12, "comparison": 36}
        if Counter(record["study"] for record in records) != expected:
            raise ValueError("Incomplete development studies")
        if len({(r["study"], r["cell_id"]) for r in records}) != len(records):
            raise ValueError("Duplicate development cells")
        return records
    project = _factor_row if study == "factor" else _comparison_row
    planned = planned_cells(study, provenance)
    if {record["row"]["cell_id"] for record in records} != set(planned):
        raise ValueError(f"Missing or unexpected {study} cells")
    for record in records:
        design = record["row"]
        if any(planned[design["cell_id"]][field] != value for field, value in design.items()):
            raise ValueError(f"Frozen design mismatch for {design['cell_id']}")
        manifest = record["manifest"]
        row = project(record["row"], manifest)
        if row["cell_id"] != manifest["cell_id"] or manifest["status"] != "complete":
            raise ValueError(f"Invalid manifest for {row['cell_id']}")
        if value_digest(row) != record["seed_row_sha256"]:
            raise ValueError(f"Seed row differs from original report for {row['cell_id']}")
        validate_curve(manifest, row)
        record["row"] = row
    if len({r["row"]["cell_id"] for r in records}) != len(records):
        raise ValueError("Duplicate evaluation cells")
    counts = Counter(r["row"]["block"] for r in records)
    if counts != provenance["inventories"][study]:
        raise ValueError(f"Incorrect {study} block counts")
    return records
