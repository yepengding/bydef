"""Paired analyses for the factor study and reference comparison."""

from __future__ import annotations

from collections import defaultdict
import itertools
import math
from typing import Any, Iterable

import numpy as np
from scipy import stats

ATTACK_FAMILY = ("sign_reversal", "antipodal_update_split", "radius_saturating_collusion")
PRIMARY_CONDITIONS = ("clean", *ATTACK_FAMILY)
STRESS_CONDITIONS = ("radius_saturating_targeted", "dissensus", "model_steering", "backdoor")
PRIMARY_ATTACKS = ATTACK_FAMILY
R2_ATTACKS = ("echo", "ipm", "alie")
REFERENCES = ("NNA", "CS+-RG", "BRIDGE", "AdaptiveCG", "BALANCE")
COMPARATORS = ("Bydef-oracle", "NoisyGossip", *REFERENCES)
BLOCK_R1 = "revision_r1_confirmatory"
BLOCK_R2 = "revision_r2_threshold_attacks"
BLOCK_R3 = "revision_r3_bracketing"
BLOCK_R4 = "revision_r4_dimension"


def _exact_sign_flip(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    statistics = [
        abs(float(np.mean(values * np.asarray(signs))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    ]
    return sum(value >= observed - 1e-15 for value in statistics) / len(statistics)


def _holm_adjust(contrasts: list[dict[str, Any]]) -> None:
    def adjusted(field: str) -> tuple[dict[int, float], dict[int, int]]:
        ordered = sorted(enumerate(contrasts), key=lambda pair: pair[1][field])
        running = 0.0
        values: dict[int, float] = {}
        ranks: dict[int, int] = {}
        for rank, (index, contrast) in enumerate(ordered, 1):
            divisor = len(contrasts) - rank + 1
            running = max(running, min(1.0, divisor * contrast[field]))
            values[index] = running
            ranks[index] = rank
        return values, ranks

    family_size = len(contrasts)
    adjusted_t, ranks_t = adjusted("paired_t_p_value")
    adjusted_sign, ranks_sign = adjusted("exact_sign_flip_p_value")
    for index, contrast in enumerate(contrasts):
        contrast["holm_t_rank"] = ranks_t[index]
        contrast["holm_sign_flip_rank"] = ranks_sign[index]
        contrast["holm_adjusted_t_p_value"] = adjusted_t[index]
        contrast["holm_adjusted_sign_flip_p_value"] = adjusted_sign[index]
        critical = float(
            stats.t.ppf(1 - 0.05 / family_size, contrast["n"] - 1)
        )
        contrast["simultaneous_one_sided_95_lower_bound"] = (
            contrast["mean_difference"] - critical * contrast["standard_error"]
        )


def _contrast(contrast_id: str, values: Iterable[float]) -> dict[str, Any]:
    """Paired t interval and exact sign-flip test."""

    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 3:
        raise ValueError(f"{contrast_id} needs at least three paired bundles")
    if array.size > 20:
        raise ValueError(f"{contrast_id} exceeds the exact sign-flip limit")
    mean = float(array.mean())
    standard_deviation = float(array.std(ddof=1))
    standard_error = standard_deviation / math.sqrt(array.size)
    critical = float(stats.t.ppf(0.975, array.size - 1))
    statistic = mean / standard_error if standard_error else math.copysign(math.inf, mean)
    return {
        "contrast_id": contrast_id,
        "replication_unit": "seed_bundle",
        "n": int(array.size),
        "paired_differences": array.tolist(),
        "mean_difference": mean,
        "standard_deviation": standard_deviation,
        "standard_error": standard_error,
        "standardized_paired_effect": (
            mean / standard_deviation if standard_deviation else None
        ),
        "paired_t_ci95_low": mean - critical * standard_error,
        "paired_t_ci95_high": mean + critical * standard_error,
        "paired_t_p_value": float(2 * stats.t.sf(abs(statistic), array.size - 1)),
        "exact_sign_flip_p_value": _exact_sign_flip(array),
    }


def _stratum_persistence(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair Bydef and noisy gossip within each condition and seed bundle."""

    grouped: dict[tuple[Any, ...], dict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        if row["method"] not in {"Bydef", "DP-DPSGD"} or not row["private"]:
            continue
        stratum = (
            row["block"],
            row.get("dataset"),
            row.get("topology"),
            row.get("dirichlet_alpha"),
            row.get("num_byzantine"),
            row.get("local_byzantine_budget"),
            row.get("placement"),
            row.get("churn_rate") or 0.0,
            row["condition"],
            row.get("target_epsilon"),
        )
        grouped[stratum][row["method"]][int(row["seed_bundle"])] = float(row["auc"])

    records: list[dict[str, Any]] = []
    for stratum, methods in grouped.items():
        bydef = methods.get("Bydef", {})
        baseline = methods.get("DP-DPSGD", {})
        shared = sorted(set(bydef) & set(baseline))
        if len(shared) < 3:
            continue
        differences = np.asarray(
            [bydef[seed] - baseline[seed] for seed in shared], dtype=np.float64
        )
        mean = float(differences.mean())
        condition = stratum[8]
        holds = mean > 0.0 if condition != "clean" else mean > -0.02
        family = (
            "primary"
            if condition in PRIMARY_CONDITIONS
            else "stress"
            if condition in STRESS_CONDITIONS
            else "other"
        )
        records.append(
            {
                "condition_family": family,
                "block": stratum[0],
                "dataset": stratum[1],
                "topology": stratum[2],
                "dirichlet_alpha": stratum[3],
                "num_byzantine": stratum[4],
                "local_byzantine_budget": stratum[5],
                "placement": stratum[6],
                "churn_rate": stratum[7],
                "condition": condition,
                "target_epsilon": stratum[9],
                "n": len(shared),
                "mean_difference": mean,
                "ordering_holds": holds,
            }
        )
    records.sort(
        key=lambda record: (
            record["block"],
            record["dataset"],
            record["condition"],
            str(record["topology"]),
            record["churn_rate"],
            record["target_epsilon"] or 0.0,
        )
    )
    return records

def factor_statistics(rows):
    core = [row for row in rows if row["block"] == "title_core"]
    auc = {(r["method"], r["condition"], r["seed_bundle"]): r["auc"] for r in core}
    bundles = sorted({r["seed_bundle"] for r in core})
    family = []
    for attack in ATTACK_FAMILY:
        attacked = [auc["Bydef", attack, s] - auc["DP-DPSGD", attack, s] for s in bundles]
        degradation = [(auc["DP-DPSGD", "clean", s] - auc["DP-DPSGD", attack, s])
                       - (auc["Bydef", "clean", s] - auc["Bydef", attack, s]) for s in bundles]
        family.extend([_contrast(f"attacked_auc.{attack}", attacked),
                       _contrast(f"degradation_improvement.{attack}", degradation)])
    _holm_adjust(family)
    clean = np.asarray([auc["Bydef", "clean", s] - auc["DP-DPSGD", "clean", s] for s in bundles])
    critical = stats.t.ppf(1 - 0.05 / 6, len(bundles) - 1)
    lower = float(clean.mean() - critical * clean.std(ddof=1) / math.sqrt(len(bundles)))
    return {"family": family, "clean_noninferiority": {"margin": 0.02,
            "paired_differences": clean.tolist(), "mean_difference": float(clean.mean()),
            "simultaneous_one_sided_95_lower_bound": lower, "passed": lower > -0.02},
            "strata": _stratum_persistence(rows)}


def _sign_flip(values: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value for the mean (vectorized)."""

    n = values.size
    observed = abs(float(values.mean()))
    total = 1 << n
    count = 0
    chunk = 1 << min(n, 16)
    columns = np.arange(n, dtype=np.int64)
    for start in range(0, total, chunk):
        masks = np.arange(start, min(total, start + chunk), dtype=np.int64)[:, None]
        signs = 1.0 - 2.0 * ((masks >> columns) & 1)
        statistics = np.abs(signs @ values) / n
        count += int(np.count_nonzero(statistics >= observed - 1e-15))
    return count / total


def contrast(contrast_id: str, values: Iterable[float], *, margin: float | None = None) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 3:
        raise SystemExit(f"{contrast_id} needs at least three paired bundles")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    se = sd / math.sqrt(array.size)
    critical = float(stats.t.ppf(0.975, array.size - 1))
    statistic = mean / se if se else math.copysign(math.inf, mean)
    value = {
        "contrast_id": contrast_id,
        "n": int(array.size),
        "paired_differences": [round(float(x), 10) for x in array],
        "mean_difference": mean,
        "standard_deviation": sd,
        "standard_error": se,
        "ci95_low": mean - critical * se,
        "ci95_high": mean + critical * se,
        "paired_t_p_value": float(2 * stats.t.sf(abs(statistic), array.size - 1)),
        "exact_sign_flip_p_value": _sign_flip(array),
        "positive_bundles": int(np.count_nonzero(array > 0)),
    }
    if margin is not None:
        value["margin"] = margin
        value["noninferior"] = bool(value["ci95_low"] > -margin)
        value["slack"] = value["ci95_low"] + margin
    return value


def holm(contrasts: list[dict[str, Any]], field: str, label: str) -> None:
    ordered = sorted(range(len(contrasts)), key=lambda i: contrasts[i][field])
    running = 0.0
    for rank, index in enumerate(ordered, 1):
        running = max(running, min(1.0, (len(contrasts) - rank + 1) * contrasts[index][field]))
        contrasts[index][label] = running


def _mean(values: list[float]) -> float | None:
    clean = [value for value in values if value is not None and math.isfinite(value)]
    return float(np.mean(clean)) if clean else None


def _index(rows: list[dict[str, Any]]) -> dict[tuple, dict[int, dict[str, Any]]]:
    table: dict[tuple, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        table[(row["block"], row["method"], row["condition"], row["model"], row["pool_size"])][row["seed"]] = row
    return table


def _paired(table, left: tuple, right: tuple, field: str = "taa") -> list[float]:
    a, b = table.get(left, {}), table.get(right, {})
    seeds = sorted(set(a) & set(b))
    return [a[s][field] - b[s][field] for s in seeds]


def comparison_statistics(rows, plan_sha256, margin=0.02) -> dict[str, Any]:
    table = _index(rows)
    linear = ("dp_linear", 8)

    def key(block: str, method: str, condition: str, model=linear) -> tuple:
        return (block, method, condition, *model)

    result: dict[str, Any] = {
        "schema": "bydef.dfl.revision-statistics.v1",
        "plan_sha256": plan_sha256,
        "completed_runs": len(rows),
    }

    # P1: non-inferiority of Bydef (public floor) vs each reference, R1.
    p1 = []
    for reference in REFERENCES:
        members = []
        for condition in PRIMARY_ATTACKS:
            values = _paired(table, key(BLOCK_R1, "Bydef", condition), key(BLOCK_R1, reference, condition))
            if len(values) >= 3:
                members.append(contrast(f"P1:{reference}:{condition}", values, margin=margin))
        p1.append(
            {
                "reference": reference,
                "contrasts": members,
                "noninferior_all_attacks": bool(members) and all(m["noninferior"] for m in members)
                and len(members) == len(PRIMARY_ATTACKS),
            }
        )
    result["P1_noninferiority_vs_references"] = p1

    clean = _paired(table, key(BLOCK_R1, "Bydef", "clean"), key(BLOCK_R1, "NoisyGossip", "clean"))
    result["P2_clean_noninferiority"] = (
        contrast("P2:NoisyGossip:clean", clean, margin=margin) if len(clean) >= 3 else None
    )

    p3 = []
    for reference in REFERENCES:
        values = _paired(table, key(BLOCK_R2, "Bydef", "echo"), key(BLOCK_R2, reference, "echo"))
        if len(values) >= 3:
            p3.append(contrast(f"P3:{reference}:echo", values))
    if p3:
        holm(p3, "paired_t_p_value", "holm_t_p_value")
        holm(p3, "exact_sign_flip_p_value", "holm_sign_flip_p_value")
    result["P3_echo_superiority"] = p3

    # Descriptive: Bydef minus every comparator, every condition, R1 and R2.
    descriptive = []
    for block, conditions in (
        (BLOCK_R1, ("clean", *PRIMARY_ATTACKS)),
        (BLOCK_R2, R2_ATTACKS),
    ):
        for condition in conditions:
            for comparator in COMPARATORS:
                values = _paired(table, key(block, "Bydef", condition), key(block, comparator, condition))
                if len(values) >= 3:
                    descriptive.append(contrast(f"{block}:{comparator}:{condition}", values, margin=margin))
    for condition in R2_ATTACKS + PRIMARY_ATTACKS + ("clean",):
        block = BLOCK_R2 if condition in R2_ATTACKS else BLOCK_R1
        for reference in REFERENCES + ("NoisyGossip",):
            values = _paired(
                table, key(block, "Bydef-oracle", condition), key(block, reference, condition)
            )
            if len(values) >= 3:
                descriptive.append(
                    contrast(f"{block}:oracle-vs-{reference}:{condition}", values, margin=margin)
                )
    result["descriptive_contrasts"] = descriptive

    # Absolute TAA by method and condition.
    absolute = []
    for (block, method, condition, model, pool), runs in sorted(table.items()):
        values = [run["taa"] for run in runs.values()]
        absolute.append(
            {
                "block": block,
                "method": method,
                "condition": condition,
                "model": model,
                "pool_size": pool,
                "n": len(values),
                "taa_mean": float(np.mean(values)),
                "taa_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "worst_mean": float(np.mean([run["worst_accuracy"] for run in runs.values()])),
                "final_mean": float(np.mean([run["final_accuracy"] for run in runs.values()])),
                "consensus_mean": _mean([run["consensus_error"] for run in runs.values()]),
                "displacement_max_mean_units": _mean([run["displacement_max_mean_units"] for run in runs.values()]),
                "displacement_mean_mean_units": _mean([run["displacement_mean_mean_units"] for run in runs.values()]),
                "drift_mean_units": _mean([run["drift_mean_units"] for run in runs.values()]),
                "protocol_displacement_max_mean_units": _mean(
                    [run["protocol_displacement_max_mean_units"] for run in runs.values()]
                ),
                "protocol_displacement_mean_mean_units": _mean(
                    [run["protocol_displacement_mean_mean_units"] for run in runs.values()]
                ),
                "protocol_drift_mean_units": _mean([run["protocol_drift_mean_units"] for run in runs.values()]),
                "average_shift_mean_units": _mean([run["average_shift_mean_units"] for run in runs.values()]),
                "self_drift_mean_units": _mean([run["self_drift_mean_units"] for run in runs.values()]),
                "self_drift_max_units": (
                    max((run["self_drift_max_units"] or 0.0) for run in runs.values())
                    if any(run["self_drift_max_units"] is not None for run in runs.values())
                    else None
                ),
                "dispersion_mean_units": _mean([run["dispersion_mean_units"] for run in runs.values()]),
                "drift_budget_ratio_mean": _mean([run["drift_budget_ratio_mean"] for run in runs.values()]),
                "drift_budget_ratio_max": max(
                    (run["drift_budget_ratio_max"] or 0.0) for run in runs.values()
                ),
                "cumulative_drift_bound_ratio": _mean(
                    [run["cumulative_drift_bound_ratio"] for run in runs.values()]
                ),
                "threshold_collapsed_share_mean": _mean(
                    [run["threshold_collapsed_share_mean"] for run in runs.values()]
                ),
                "collusion_offset_max_over_reference": max(
                    (run["collusion_offset_max_over_reference"] or 0.0) for run in runs.values()
                ),
                "backdoor_baseline_rate": _mean([run["backdoor_baseline_rate"] for run in runs.values()]),
                "radius_tau_mean": _mean([run["radius_tau"] for run in runs.values()]),
                "mean_beta": _mean([run["mean_beta"] for run in runs.values()]),
                "terminal_failures": sum(run["terminal_failure"] for run in runs.values()),
                "runtime_s_mean": float(np.mean([run["runtime_s"] for run in runs.values()])),
            }
        )
    result["absolute"] = absolute

    # Bracketing references (attack-independent) against Bydef under each attack.
    bracketing = []
    for condition in PRIMARY_ATTACKS:
        for reference in ("LocalOnly", "OracleGossip"):
            values = _paired(table, key(BLOCK_R1, "Bydef", condition), key(BLOCK_R3, reference, "clean_f4"))
            if len(values) >= 3:
                bracketing.append(contrast(f"bracket:{reference}:{condition}", values))
    result["bracketing"] = bracketing

    # Drift law: relative SC loss against tau * mean(beta) per bundle.
    drift_law = []
    for block, model in ((BLOCK_R1, linear), (BLOCK_R4, ("dp_linear", 16)), (BLOCK_R4, ("dp_linear", 32))):
        for method in ("Bydef", "Bydef-oracle"):
            clean_runs = table.get((block if block != BLOCK_R1 else BLOCK_R1, method, "clean_f4", *model), {})
            sc_runs = table.get((block, method, "radius_saturating_collusion", *model), {})
            for seed in sorted(set(clean_runs) & set(sc_runs)):
                sc = sc_runs[seed]
                drift_law.append(
                    {
                        "block": block,
                        "method": method,
                        "model": model[0],
                        "pool_size": model[1],
                        "seed": seed,
                        "dimension": sc["dimension"],
                        "tau": sc["radius_tau"],
                        "mean_beta": sc["mean_beta"],
                        "budget": sc["radius_tau"] * sc["mean_beta"],
                        "relative_loss": 1.0 - sc["taa"] / clean_runs[seed]["taa"],
                        "absolute_loss": clean_runs[seed]["taa"] - sc["taa"],
                    }
                )
    result["drift_law_points"] = drift_law

    # Dimension scaling and CNN comparisons.
    scaling = []
    for pool in (16, 32):
        model = ("dp_linear", pool)
        for condition in ("clean_f4", "radius_saturating_collusion"):
            values = _paired(table, key(BLOCK_R4, "Bydef", condition, model), key(BLOCK_R4, "NoisyGossip", condition, model))
            if len(values) >= 3:
                scaling.append(contrast(f"R4:pool{pool}:{condition}", values))
    result["dimension_contrasts"] = scaling
    result["cnn_contrasts"] = []
    return result
