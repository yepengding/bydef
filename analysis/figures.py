"""Plot the five manuscript figures from per-run measurements."""

from __future__ import annotations

import io
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, PngImagePlugin
from scipy import special, stats


COLUMN_IN = 3.487  # IEEEtran journal \columnwidth (252 pt)
TEXT_IN = 7.14  # IEEEtran journal \textwidth (516 pt)
DPI = 600

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_WASH, ORANGE_WASH, CAL_WASH = "#e3eefb", "#fde6dc", "#fff2d5"

PRIMARY = (
    "clean",
    "sign_reversal",
    "radius_saturating_collusion",
    "antipodal_update_split",
)
PANEL_TITLE = {
    "clean": "Clean",
    "sign_reversal": "Sign reversal (SR)",
    "radius_saturating_collusion": "Saturating collusion (SC)",
    "antipodal_update_split": "Antipodal split (AS)",
}
KAPPA_CONDITIONS = (
    ("clean", "Clean", BLUE, "o", "-"),
    ("sign_reversal", "SR", ORANGE, "^", "--"),
    ("radius_saturating_collusion", "SC", AQUA, "s", "-."),
)
ATTACK_STYLE = {
    "sign_reversal": ("SR", ORANGE, "^"),
    "radius_saturating_collusion": ("SC", AQUA, "s"),
    "antipodal_update_split": ("AS", BLUE, "D"),
}
STRESS_LABEL = {
    "dissensus": "Dissensus",
    "model_steering": "State override",
    "backdoor": "Trigger backdoor",
    "radius_saturating_targeted": "Saturating targeted",
}
EXCLUDED_BLOCKS = {"privacy_audit", "privacy_audit_power"}
DIMENSION_CIFAR = 1930


# --------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------


def paired_ci(differences: list[float]) -> tuple[float, float, float]:
    values = np.asarray(differences, dtype=float)
    mean = float(values.mean())
    half = float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return mean, mean - half, mean + half


def _matches(row: dict, stratum: dict) -> bool:
    for key in ("block", "condition", "dataset", "topology", "placement"):
        if row[key] != str(stratum[key]):
            return False
    for key in ("dirichlet_alpha", "target_epsilon", "churn_rate"):
        if not math.isclose(float(row[key] or 0.0), float(stratum[key] or 0.0), abs_tol=1e-12):
            return False
    for key in ("num_byzantine", "local_byzantine_budget"):
        if int(float(row[key])) != int(stratum[key]):
            return False
    return True


def setting_label(stratum: dict) -> str:
    block = stratum["block"]
    if block == "title_core":
        return "Core (CIFAR-10, random)"
    if block == "topology_ring":
        return "Ring"
    if block == "topology_dcliques":
        return "D-Cliques"
    if block == "femnist_confirmation":
        return "FEMNIST"
    if block == "fashion_confirmation":
        return "Fashion-MNIST"
    if block == "privacy_budget":
        return rf"$\varepsilon={int(float(stratum['target_epsilon']))}$"
    if block == "heterogeneity_adversary_sensitivity":
        if not math.isclose(float(stratum["dirichlet_alpha"]), 0.5):
            return f"Dirichlet {float(stratum['dirichlet_alpha']):.1f}"
        if int(stratum["num_byzantine"]) != 4:
            return r"$|\mathcal{B}|=2$, $b=1$"
        if stratum["placement"] != "dispersed":
            return "Targeted placement"
        if float(stratum["churn_rate"] or 0.0) > 0:
            return f"Churn {float(stratum['churn_rate']):.1f}"
    if block == "oracle_backdoor_stress":
        return STRESS_LABEL[stratum["condition"]]
    raise ValueError(f"Unlabelled stratum: {stratum}")


SETTING_ORDER = (
    "Core (CIFAR-10, random)",
    "Ring",
    "D-Cliques",
    "FEMNIST",
    "Fashion-MNIST",
    "Dirichlet 0.1",
    "Dirichlet 1.0",
    r"$|\mathcal{B}|=2$, $b=1$",
    "Targeted placement",
    "Churn 0.1",
    "Churn 0.3",
    r"$\varepsilon=2$",
    r"$\varepsilon=4$",
)
STRESS_ORDER = ("Dissensus", "State override", "Trigger backdoor", "Saturating targeted")


def strata_values(strata: list[dict], rows: list[dict]) -> list[dict]:
    """Paired Bydef - noisy gossip AUC differences with paired-t 95% CIs per stratum."""
    result = []
    for stratum in strata:
        if stratum["block"] in EXCLUDED_BLOCKS:
            continue
        selected = [r for r in rows if _matches(r, stratum)]
        bydef = {int(r["seed_bundle"]): float(r["auc"]) for r in selected if r["method"] == "Bydef"}
        gossip = {int(r["seed_bundle"]): float(r["auc"]) for r in selected if r["method"] == "DP-DPSGD"}
        bundles = sorted(set(bydef) & set(gossip))
        if len(bundles) != stratum["n"] or len(bydef) != len(gossip):
            raise ValueError(f"Stratum pairing disagrees with stored count: {stratum}")
        differences = [bydef[b] - gossip[b] for b in bundles]
        mean, low, high = paired_ci(differences)
        if not math.isclose(mean, stratum["mean_difference"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Stratum mean disagrees with stored statistics: {stratum}")
        result.append({
            "label": setting_label(stratum),
            "block": stratum["block"],
            "condition": stratum["condition"],
            "family": stratum["condition_family"],
            "n": len(differences),
            "mean": mean,
            "ci95_low": low,
            "ci95_high": high,
        })
    families = defaultdict(int)
    for entry in result:
        families["clean" if entry["condition"] == "clean" else entry["family"]] += 1
    if dict(families) != {"clean": 13, "primary": 19, "stress": 4}:
        raise ValueError(f"Unexpected stratum composition: {dict(families)}")
    return result


def noise_ratio_by_epsilon(records: list[dict], rows: list[dict]) -> dict:
    """Spread of honest multipliers below sigmabar and the share of honest edges
    with noise ratio omega_ij > 1, per calibrator input, on bundles 0-4."""
    clean_cells = {r["cell_id"]: r for r in rows if r["method"] == "Bydef"
                   and r["condition"] == "clean" and int(r["seed_bundle"]) < 5
                   and ((r["block"] == "kappa_frontier" and math.isclose(float(r["clipping_kappa"]), 1.0))
                        or r["block"] == "privacy_budget")}
    result = {}
    for epsilon in (8.0, 4.0, 2.0):
        ratios, shares = [], []
        for record in records:
            manifest = record["manifest"]
            row = clean_cells.get(manifest["cell_id"])
            if row is None or not math.isclose(float(row["target_epsilon"]), epsilon):
                continue
            multipliers = manifest["privacy"]["noise_multipliers_by_peer"]
            sigma_bar = max(multipliers.values())
            if not math.isclose(sigma_bar, manifest["bydef_radius"]["noise_multiplier"], rel_tol=1e-12):
                raise ValueError(f"Radius multiplier disagrees with honest maximum: {manifest['cell_id']}")
            ratio = {int(peer[1:]): value / sigma_bar for peer, value in multipliers.items()}
            honest_edges = [(a, b) for a, b in manifest["topology"]["edges"] if a in ratio and b in ratio]
            shares.append(float(np.mean([math.hypot(ratio[a], ratio[b]) > 1 for a, b in honest_edges])))
            ratios.extend(ratio.values())
        if len(shares) != 5:
            raise ValueError(f"Expected five clean bundles at epsilon={epsilon}")
        result[str(int(epsilon))] = {"median_sigma_ratio": float(np.median(ratios)),
                                     "share_honest_edges_omega_gt_1": float(np.mean(shares)),
                                     "per_bundle_share": shares}
    return result


# --------------------------------------------------------------------------
# Fresh-noise analysis (Proposition 3(c) and Corollary 2)
# --------------------------------------------------------------------------


def chi_mean(d: int) -> float:
    return math.sqrt(2.0) * math.exp(special.gammaln((d + 1) / 2) - special.gammaln(d / 2))


def clip_probability(d: int, omega: float, kappa: float) -> float:
    """P(omega * chi_d / sqrt(d) > kappa) for a fresh-noise honest difference."""
    c = kappa * math.sqrt(d) / omega
    return float(special.gammaincc(d / 2, c * c / 2))


def expected_excess(d: int, omega: float, kappa: float) -> float:
    """E(omega * chi_d / sqrt(d) - kappa)_+ in units of sbar * sqrt(d)."""
    c = kappa * math.sqrt(d) / omega
    tail = float(special.gammaincc(d / 2, c * c / 2))
    partial = chi_mean(d) * float(special.gammaincc((d + 1) / 2, c * c / 2))
    return omega / math.sqrt(d) * partial - kappa * tail


def analysis_values() -> dict:
    d = DIMENSION_CIFAR
    phi_1 = expected_excess(d, math.sqrt(2), 1.0)
    phi_half = expected_excess(d, math.sqrt(2), 0.5) / 0.5
    # Independent high-precision values (mpmath) for d = 1930.
    if not (math.isclose(phi_1, 0.41403038596, abs_tol=1e-8)
            and math.isclose(phi_half, 1.82806077192, abs_tol=1e-8)):
        raise ValueError("Fresh-noise ceiling disagrees with its reference values")
    grid = np.exp(np.linspace(math.log(0.35), math.log(5.0), 600)).tolist()
    probability = {
        "1": [clip_probability(d, 1.0, k) for k in grid],
        "sqrt2": [clip_probability(d, math.sqrt(2), k) for k in grid],
    }
    beta, honest_weight, honest_count = 2 / 7, 1 / 7, 4
    byzantine = [k * beta for k in grid]
    honest = [honest_count * honest_weight * expected_excess(d, math.sqrt(2), k) for k in grid]
    total = [b + h for b, h in zip(byzantine, honest)]
    minimizer = grid[int(np.argmin(total))]
    return {
        "dimension": d, "kappa_grid": grid, "clip_probability": probability,
        "bound_byzantine": byzantine, "bound_honest": honest, "bound_total": total,
        "bound_minimizer": minimizer, "beta": beta, "honest_weight": honest_weight,
        "honest_neighbors": honest_count, "phi_d_1": phi_1, "phi_d_half": phi_half,
    }


# --------------------------------------------------------------------------
# Empirical checks on the oracle-radius simulator runs
# --------------------------------------------------------------------------


def _honest_edge_omegas(manifest: dict) -> list[float]:
    sigma = manifest["privacy"]["noise_multipliers_by_peer"]
    sigma_bar = float(manifest["bydef_radius"]["noise_multiplier"])
    if not math.isclose(sigma_bar, max(sigma.values()), rel_tol=1e-12):
        raise ValueError(f"Radius is not anchored at the honest maximum: {manifest['cell_id']}")
    return [math.hypot(sigma[f"p{a}"], sigma[f"p{b}"]) / sigma_bar
            for a, b in manifest["topology"]["edges"]
            if f"p{a}" in sigma and f"p{b}" in sigma]


def fresh_noise_check(runs: list[tuple[dict, dict, str]]) -> dict:
    """Per-run fresh-noise prediction (Proposition 2) against measured clipping."""
    points = []
    for row, manifest, digest in runs:
        d = int(manifest["dimension"])
        kappa = float(manifest["bydef_radius"]["kappa"])
        omegas = _honest_edge_omegas(manifest)
        predicted_clip = float(np.mean([clip_probability(d, w, kappa) for w in omegas]))
        predicted_phi = float(np.mean([expected_excess(d, w, kappa) / kappa for w in omegas]))
        measured_clip = float(row["honest_edge_clipped_fraction"])
        measured_phi = float(row["honest_clipping_distortion_mean"]) / float(row["radius_tau"])
        points.append({
            "cell_id": row["cell_id"], "manifest_sha256": digest, "dataset": row["dataset"],
            "kappa": kappa, "epsilon": float(row["target_epsilon"]),
            "predicted_clip": predicted_clip, "measured_clip": measured_clip,
            "predicted_phi": predicted_phi, "measured_phi": measured_phi,
        })
    worst_clip = min(p["measured_clip"] - p["predicted_clip"] for p in points)
    worst_phi = min(p["measured_phi"] - p["predicted_phi"] for p in points)
    nontrivial = [p for p in points if p["measured_phi"] > 1e-6]
    shares = [p["predicted_phi"] / p["measured_phi"] for p in nontrivial]
    cifar = [p["predicted_phi"] / p["measured_phi"] for p in nontrivial
             if p["dataset"] == "cifar10" and p["kappa"] == 1.0 and p["epsilon"] == 8.0]
    return {"points": points, "runs": len(points),
            "min_clip_excess": worst_clip, "min_phi_excess": worst_phi,
            "median_fresh_share": float(np.median(shares)),
            "median_fresh_share_cifar_k1_e8": float(np.median(cifar))}


def kappa_bound_curves(runs: list[tuple[dict, dict, str]]) -> dict:
    """Expected one-round bound (Corollary 1, gamma = 1) for the most exposed
    peers of the original core bundles, from their recorded multipliers."""
    grid = np.round(np.linspace(0.5, 2.0, 151), 4).tolist()
    curves, minimizers = [], []
    for row, manifest, _ in runs:
        if row["block"] != "title_core" or row["condition"] != "clean":
            continue
        d = int(manifest["dimension"])
        sigma = manifest["privacy"]["noise_multipliers_by_peer"]
        sigma_bar = float(manifest["bydef_radius"]["noise_multiplier"])
        beta = manifest["byzantine_influence"]["byzantine_incident_weight_by_honest_peer"]
        neighbors: dict[str, list[str]] = defaultdict(list)
        for a, b in manifest["topology"]["edges"]:
            neighbors[f"p{a}"].append(f"p{b}")
            neighbors[f"p{b}"].append(f"p{a}")
        for peer, weight in beta.items():
            if not math.isclose(weight, 2 / 7, rel_tol=1e-9):
                continue
            omegas = [math.hypot(sigma[peer], sigma[j]) / sigma_bar
                      for j in neighbors[peer] if j in sigma]
            curve = [k * weight + sum(expected_excess(d, w, k) / 7 for w in omegas) for k in grid]
            curves.append(curve)
            minimizers.append(grid[int(np.argmin(curve))])
    reference = [k * 2 / 7 + 4 * expected_excess(DIMENSION_CIFAR, math.sqrt(2), k) / 7 for k in grid]
    if len(curves) != 18:
        raise ValueError(f"Expected 18 doubly exposed peers, found {len(curves)}")
    return {"kappa_grid": grid, "curves": curves, "minimizers": minimizers,
            "equal_multiplier_curve": reference,
            "equal_multiplier_minimizer": grid[int(np.argmin(reference))],
            "minimizer_range": [min(minimizers), max(minimizers)],
            "minimizer_median": float(np.median(minimizers))}


DRIFT_STRATA = (
    # label, block, filter
    ("core", "title_core", {}),
    (r"$\kappa=0.5$", "kappa_frontier", {"clipping_kappa": 0.5}),
    (r"$\kappa=1$", "kappa_frontier", {"clipping_kappa": 1.0}),
    (r"$\kappa=2$", "kappa_frontier", {"clipping_kappa": 2.0}),
    (r"$\kappa=4$", "kappa_frontier", {"clipping_kappa": 4.0}),
    (r"$\varepsilon=4$", "privacy_budget", {"target_epsilon": 4.0}),
    (r"$\varepsilon=2$", "privacy_budget", {"target_epsilon": 2.0}),
    ("ring", "topology_ring", {}),
    ("D-Cliques", "topology_dcliques", {}),
    (r"$\alpha=0.1$", "heterogeneity_adversary_sensitivity", {"dirichlet_alpha": 0.1}),
    (r"$\alpha=1$", "heterogeneity_adversary_sensitivity", {"dirichlet_alpha": 1.0}),
    (r"$|\mathcal{B}|=2$", "heterogeneity_adversary_sensitivity", {"num_byzantine": 2}),
    ("targeted", "heterogeneity_adversary_sensitivity", {"placement": "topology_targeted"}),
    ("churn 0.1", "heterogeneity_adversary_sensitivity", {"churn_rate": 0.1}),
    ("churn 0.3", "heterogeneity_adversary_sensitivity", {"churn_rate": 0.3}),
    ("Fashion-MNIST", "fashion_confirmation", {}),
    ("FEMNIST", "femnist_confirmation", {}),
)
SENSITIVITY_DEFAULTS = {"dirichlet_alpha": 0.5, "num_byzantine": 4, "placement": "dispersed",
                        "churn_rate": 0.0}


def drift_law_original(runs: list[tuple[dict, dict, str]]) -> dict:
    """Relative SC loss of Bydef against the per-round drift budget tau*mean(beta)."""
    strata = []
    for label, block, filters in DRIFT_STRATA:
        wanted = dict(filters)
        if block == "heterogeneity_adversary_sensitivity":
            wanted = {**SENSITIVITY_DEFAULTS, **filters}
        by_condition: dict[str, dict[int, tuple[dict, dict]]] = defaultdict(dict)
        for row, manifest, _ in runs:
            if row["block"] != block:
                continue
            if any(not _field_equals(row[key], value) for key, value in wanted.items()):
                continue
            by_condition[row["condition"]][int(row["seed_bundle"])] = (row, manifest)
        clean, attacked = by_condition.get("clean", {}), by_condition.get("radius_saturating_collusion", {})
        bundles = sorted(set(clean) & set(attacked))
        if len(bundles) < 5:
            raise ValueError(f"Drift-law stratum {label} has {len(bundles)} paired bundles")
        losses, budgets = [], []
        for bundle in bundles:
            row_sc, manifest_sc = attacked[bundle]
            beta = list(manifest_sc["byzantine_influence"]["byzantine_incident_weight_by_honest_peer"].values())
            budgets.append(float(row_sc["radius_tau"]) * float(np.mean(beta)))
            losses.append(1.0 - float(row_sc["auc"]) / float(clean[bundle][0]["auc"]))
        strata.append({"label": label, "block": block,
                       "dataset": attacked[bundles[0]][0]["dataset"], "bundles": bundles,
                       "budget": float(np.mean(budgets)), "relative_loss": float(np.mean(losses)),
                       "per_bundle_budget": budgets, "per_bundle_loss": losses})
    cifar = [s for s in strata if s["dataset"] == "cifar10"]
    x = np.asarray([s["budget"] for s in cifar])
    y = np.asarray([s["relative_loss"] for s in cifar])
    slope, intercept = np.polyfit(x, y, 1)
    return {"strata": strata, "fit": {"slope": float(slope), "intercept": float(intercept),
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(stats.spearmanr(x, y).statistic), "strata": len(cifar)}}


def _field_equals(text: str, value) -> bool:
    if isinstance(value, float):
        return math.isclose(float(text), value)
    if isinstance(value, int):
        return int(float(text)) == value
    return text == value


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------


def style() -> None:
    matplotlib.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.3,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)


def panel_label(ax, text: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8, fontweight="bold",
            ha="left", va="bottom", color=INK)


def save(figure, destination: Path) -> None:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI, facecolor="white")
    plt.close(figure)
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "Bydef manuscript figure renderer")
    Image.open(buffer).convert("RGB").save(destination, dpi=(DPI, DPI), pnginfo=info)


def draw_strata(values: list[dict], destination: Path) -> None:
    rows = list(SETTING_ORDER) + list(STRESS_ORDER)
    y_of = {label: len(rows) - 1 - i for i, label in enumerate(rows)}
    fig, (pa, pb) = plt.subplots(1, 2, figsize=(COLUMN_IN, 3.25), sharey=True,
                                 gridspec_kw={"width_ratios": [1.0, 1.55]})
    fig.subplots_adjust(left=0.335, right=0.985, bottom=0.12, top=0.915, wspace=0.08)
    for ax in (pa, pb):
        ax.axhspan(-0.5, len(STRESS_ORDER) - 0.5, color="#f4f4f1", zorder=0)
        ax.axvline(0, color=INK2, linewidth=0.6)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    pa.axvline(-0.02, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    pa.text(-0.023, 1.5, "$-0.02$\nmargin", fontsize=7, color=INK2, ha="right", va="center")
    offsets = {"sign_reversal": 0.17, "radius_saturating_collusion": -0.17, "antipodal_update_split": 0.0}
    seen = set()
    for entry in values:
        y = y_of[entry["label"]]
        err = [[entry["mean"] - entry["ci95_low"]], [entry["ci95_high"] - entry["mean"]]]
        if entry["condition"] == "clean":
            pa.errorbar(entry["mean"], y, xerr=err, fmt="o", color=INK, markersize=3.2,
                        elinewidth=0.8, capsize=1.5, zorder=3)
        elif entry["family"] == "stress":
            pb.errorbar(entry["mean"], y, xerr=err, fmt="X", color=INK2, markersize=3.6,
                        elinewidth=0.8, capsize=1.5, zorder=3)
        else:
            tag, color, marker = ATTACK_STYLE[entry["condition"]]
            if entry["block"] == "title_core" and entry["condition"] == "antipodal_update_split":
                y_plot = y
            else:
                y_plot = y + offsets[entry["condition"]]
            label = tag if tag not in seen else None
            seen.add(tag)
            pb.errorbar(entry["mean"], y_plot, xerr=err, fmt=marker, color=color, markersize=3.2,
                        elinewidth=0.8, capsize=1.5, zorder=3, label=label)
    pa.set_yticks([y_of[label] for label in rows], labels=rows)
    pa.set_ylim(-0.6, len(rows) - 0.4)
    clean = [entry for entry in values if entry["condition"] == "clean"]
    attacked = [entry for entry in values if entry["condition"] != "clean"]
    pa.set_xlim(min(-0.075, min(e["ci95_low"] for e in clean)),
                max(0.05, max(e["ci95_high"] for e in clean)))
    pa.set_xticks([-0.04, 0.0, 0.04], labels=["$-0.04$", "0", "0.04"])
    pb.set_xlim(min(-0.05, min(e["ci95_low"] for e in attacked)),
                max(0.62, max(e["ci95_high"] for e in attacked)))
    pb.set_xticks([0, 0.2, 0.4, 0.6])
    pa.set_title("(a) Clean", pad=3, loc="left", fontsize=8)
    pb.set_title("(b) Under attack", pad=3, loc="left", fontsize=8)
    fig.text(0.66, 0.025, "Paired TAA difference (Bydef-oracle $-$ noisy gossip)", ha="center", fontsize=8)
    handles, labels = pb.get_legend_handles_labels()
    order = [labels.index(t) for t in ("SR", "SC", "AS")]
    pb.legend([handles[i] for i in order], [labels[i] for i in order], loc="center right",
              handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1.0, 0.62))
    pb.text(0.6, 1.45, "stress", fontsize=7, color=INK2, ha="right", va="center")
    save(fig, destination)


def draw_geometry(destination: Path) -> None:
    """Single-column schematic of self-centered clipping at a public radius."""
    fig = plt.figure(figsize=(COLUMN_IN, 1.95))
    gx = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    gx.set_xlim(-3.1, 3.1)
    gx.set_ylim(-1.75, 1.75)
    gx.set_aspect("equal")
    gx.axis("off")
    gx.add_patch(Circle((0, 0), 1.0, facecolor=BLUE_WASH, edgecolor=BLUE, linewidth=1.0, zorder=1))
    gx.add_patch(Circle((0, 0), math.sqrt(2), facecolor="none", edgecolor=MUTED,
                        linewidth=0.7, linestyle=(0, (3, 2)), zorder=1))
    gx.plot([0], [0], marker="o", color=INK, markersize=3, zorder=5)
    gx.text(0.08, -0.16, r"$y_i$", fontsize=8, color=INK)
    gx.plot([0, math.cos(math.radians(172))], [0, math.sin(math.radians(172))], color=BLUE,
            linewidth=0.8, zorder=2)
    gx.text(-0.52, 0.12, r"$\tau$", fontsize=8, color=INK)
    gx.text(-1.05, 1.18, r"$\sqrt{2}\,\bar{s}\sqrt{d}$", fontsize=7.5, color=INK2, ha="right")
    honest = [(110, 1.22), (150, 1.12), (200, 0.86), (250, 1.27), (300, 1.16), (75, 0.93)]
    for angle, radius in honest:
        x, y = radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle))
        if radius > 1:
            px, py = x / radius, y / radius
            gx.plot([px, x], [py, y], color=INK2, linewidth=0.7, zorder=2)
            gx.plot([px], [py], marker="o", markersize=3.2, markerfacecolor="white",
                    markeredgecolor=BLUE, markeredgewidth=0.8, zorder=4)
        gx.plot([x], [y], marker="o", markersize=3.6, color=BLUE, markeredgecolor="white",
                markeredgewidth=0.5, zorder=4)
    gx.text(-3.05, -1.6, "honest: loses\n" r"$(\|z_{ij}\|-\tau)_+$", fontsize=7, color=INK2,
            ha="left", va="bottom")
    for x, y in ((2.15, 0.95), (2.3, -0.55)):
        radius = math.hypot(x, y)
        px, py = x / radius, y / radius
        gx.add_patch(FancyArrowPatch((x, y), (px, py), arrowstyle="-|>", mutation_scale=7,
                                     linewidth=0.8, color=ORANGE, linestyle=(0, (3, 1.5)),
                                     shrinkA=2, shrinkB=1, zorder=3))
        gx.plot([x], [y], marker="s", markersize=3.6, color=ORANGE, markeredgecolor="white",
                markeredgewidth=0.5, zorder=4)
        gx.plot([px], [py], marker="s", markersize=3.2, markerfacecolor="white",
                markeredgecolor=ORANGE, markeredgewidth=0.8, zorder=4)
    gx.text(3.05, -1.6, "Byzantine: projected,\n" r"adds $\leq\gamma W_{ij}\tau$",
            fontsize=7, color=INK2, ha="right", va="bottom")
    save(fig, destination)


def draw_theory_check(check: dict, bound: dict, destination: Path) -> None:
    fig, (pa, pb) = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.85))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.90, wspace=0.40)
    colors = {"cifar10": BLUE, "fmnist": ORANGE, "femnist": AQUA}
    names = {"cifar10": "CIFAR-10", "fmnist": "Fashion-MNIST", "femnist": "FEMNIST"}
    markers = {"cifar10": "o", "fmnist": "s", "femnist": "^"}
    for dataset in ("cifar10", "fmnist", "femnist"):
        points = [p for p in check["points"] if p["dataset"] == dataset]
        pa.plot([p["predicted_clip"] for p in points], [p["measured_clip"] for p in points],
                linestyle="none", marker=markers[dataset], markersize=2.4, color=colors[dataset],
                alpha=0.75, markeredgewidth=0, label=names[dataset])
    pa.plot([0, 1], [0, 1], color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    pa.set_xlim(-0.03, 1.03)
    pa.set_ylim(-0.03, 1.03)
    pa.set_xticks([0, 0.5, 1])
    pa.set_yticks([0, 0.5, 1])
    pa.set_xlabel("Fresh-noise prediction")
    pa.set_ylabel("Measured clip fraction")
    pa.legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1, markerscale=1.5,
              fontsize=6.5)
    tidy(pa)
    panel_label(pa, "(a)", x=-0.30, y=1.02)
    grid = bound["kappa_grid"]
    for curve in bound["curves"]:
        pb.plot(grid, curve, color=BLUE, alpha=0.35, linewidth=0.6)
    pb.plot(grid, bound["equal_multiplier_curve"], color=INK, linestyle="--", linewidth=1.0,
            label=r"equal $\sigma_i$")
    low, high = bound["minimizer_range"]
    pb.axvspan(low, high, color=BLUE_WASH, zorder=0)
    pb.axvline(bound["equal_multiplier_minimizer"], color=INK2, linewidth=0.6)
    pb.set_xlim(0.5, 2.0)
    pb.set_xticks([0.5, 1.0, 1.5, 2.0])
    pb.set_xlabel(r"Clipping multiple $\kappa$")
    pb.set_ylabel("Expected bound\n(oracle noise norms)")
    pb.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1, fontsize=6.5)
    tidy(pb)
    panel_label(pb, "(b)", x=-0.30, y=1.02)
    save(fig, destination)


def draw_drift_law(law: dict, revision: list[dict] | None, destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.15))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.18, top=0.97)
    fit = law["fit"]
    xs = np.linspace(0.0, 0.46, 50)
    ax.plot(xs, fit["intercept"] + fit["slope"] * xs, color=MUTED, linewidth=0.8,
            linestyle=(0, (3, 2)), zorder=1)
    # The printed panel labels non-CIFAR strata above the frame with an arrow.
    cap = max(0.52, *(s["relative_loss"] for s in law["strata"] if s["dataset"] == "cifar10"))
    lower = min(0.0, *(s["relative_loss"] for s in law["strata"]))
    if revision:
        cap = max(cap, *(p["relative_loss"] + p["loss_half_width"] for p in revision))
        lower = min(lower, *(p["relative_loss"] - p["loss_half_width"] for p in revision))
    for stratum in law["strata"]:
        x, y = stratum["budget"], stratum["relative_loss"]
        if stratum["dataset"] == "cifar10":
            ax.plot(x, y, marker="o", markersize=3.6, color=BLUE, markeredgecolor="white",
                    markeredgewidth=0.4, linestyle="none", zorder=3)
        else:
            marker = "s" if stratum["dataset"] == "fmnist" else "^"
            if y > cap:
                ax.annotate(f"{stratum['label']} ({y:.2f})", xy=(x, cap - 0.005),
                            xytext=(x + 0.02, cap - 0.06), fontsize=6.5, color=INK2,
                            arrowprops={"arrowstyle": "-|>", "color": INK2, "linewidth": 0.6,
                                        "mutation_scale": 6})
            else:
                ax.plot(x, y, marker=marker, markersize=3.6, markerfacecolor="white",
                        markeredgecolor=ORANGE, markeredgewidth=0.9, linestyle="none", zorder=3)
    labels = {r"$\kappa=4$": (-0.042, 0.004), "targeted": (-0.046, 0.004),
              r"$\kappa=2$": (0.006, -0.014)}
    # Crowded strata get a leader line so no label touches another marker.
    leaders = {"core": (0.022, 0.168), r"$\varepsilon=2$": (0.205, 0.168),
               "Fashion-MNIST": (0.060, 0.028)}
    for stratum in law["strata"]:
        x, y = stratum["budget"], stratum["relative_loss"]
        if stratum["label"] in labels:
            dx, dy = labels[stratum["label"]]
            ax.text(x + dx, y + dy, stratum["label"], fontsize=6.5, color=INK2)
        elif stratum["label"] in leaders:
            ax.annotate(stratum["label"], xy=(x, y), xytext=leaders[stratum["label"]],
                        fontsize=6.5, color=INK2,
                        arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.5,
                                    "shrinkA": 1, "shrinkB": 3})
    if revision:
        styles = {"Bydef": ("D", AQUA, "Bydef, held out"),
                  "Bydef-oracle": ("v", INK, "Bydef-oracle, held out")}
        seen = set()
        for point in revision:
            marker, color, label = styles[point["method"]]
            if point["model"] == "dp_linear" and point["pool_size"] != 8:
                label = "Bydef, held out, larger $d$"
                marker, color = "*", AQUA
                ax.text(point["budget"] - 0.008, point["relative_loss"] + 0.004,
                        f"$d={point['dimension']}$", fontsize=6.5, color=INK2, ha="right")
            ax.errorbar(point["budget"], point["relative_loss"], yerr=point["loss_half_width"],
                        fmt=marker, markersize=4.2, color=color, markeredgecolor="white",
                        markeredgewidth=0.4, elinewidth=0.7, capsize=1.2, zorder=4,
                        label=None if label in seen else label)
            seen.add(label)
        ax.legend(loc="lower right", fontsize=6.5, handletextpad=0.2, borderaxespad=0.3)
    ax.set_xlim(0, 0.46)
    ax.set_ylim(lower, cap)
    ax.set_xlabel(r"Per-round drift budget $\gamma\tau\bar\beta/(\eta C)$")
    ax.set_ylabel(r"Relative loss under SC")
    tidy(ax)
    save(fig, destination)


# --------------------------------------------------------------------------
# Revision study (prespecified plan, fresh bundles)
# --------------------------------------------------------------------------

REVISION_ATTACKS = (
    ("sign_reversal", "SR"),
    ("antipodal_update_split", "AS"),
    ("radius_saturating_collusion", "SC"),
    ("echo", "Echo"),
    ("ipm", "IPM"),
    ("alie", "ALIE"),
)
REVISION_METHODS = (
    ("Bydef", "Bydef"),
    ("Bydef-oracle", "Bydef-oracle"),
    ("NNA", "NNA"),
    ("CS+-RG", "CS+-RG"),
    ("BRIDGE", "BRIDGE"),
    ("AdaptiveCG", "Adaptive CG"),
    ("BALANCE", "BALANCE"),
    ("NoisyGossip", "Noisy gossip"),
)


def revision_drift_points(statistics: dict) -> list[dict]:
    """Out-of-sample drift-law points: revision Bydef radii and dimensions."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for point in statistics["drift_law_points"]:
        if point["model"] != "dp_linear":
            continue
        groups[(point["block"], point["method"], point["pool_size"])].append(point)
    result = []
    for (block, method, pool), points in sorted(groups.items()):
        losses = np.asarray([p["relative_loss"] for p in points])
        half = float(stats.t.ppf(0.975, len(losses) - 1) * losses.std(ddof=1) / math.sqrt(len(losses)))
        result.append({"block": block, "method": method, "model": "dp_linear", "pool_size": pool,
                       "dimension": points[0]["dimension"], "bundles": len(points),
                       "budget": float(np.mean([p["budget"] for p in points])),
                       "relative_loss": float(losses.mean()), "loss_half_width": half})
    return result


def revision_exposure(records: list[dict]) -> dict:
    """Per-peer final-accuracy change under SC against clean_f4 (same bundle and
    peer), grouped by the peer's Byzantine neighbor count b_i, for Bydef and
    Bydef-oracle in the confirmatory block."""
    block = "revision_r1_confirmatory"
    result, hashes = {}, {}
    for method in ("Bydef", "Bydef-oracle"):
        runs: dict[str, dict[int, dict]] = defaultdict(dict)
        for record in records:
            row, manifest = record["row"], record["manifest"]
            if (row["block"], row["method"], row["model"], row["pool_size"]) != (
                block, method, "dp_linear", 8
            ):
                continue
            if row["condition"] not in ("radius_saturating_collusion", "clean_f4"):
                continue
            hashes[record["run_id"]] = record["source_sha256"]
            runs[row["condition"]][int(row["seed"])] = manifest
        groups: dict[int, list[float]] = defaultdict(list)
        attacked, clean = runs["radius_saturating_collusion"], runs["clean_f4"]
        for seed in sorted(set(attacked) & set(clean)):
            beta = attacked[seed]["byzantine_influence"]["byzantine_incident_weight_by_honest_peer"]
            acc_a = attacked[seed]["final"]["honest_node_accuracy"]
            acc_c = clean[seed]["final"]["honest_node_accuracy"]
            for peer, weight in beta.items():
                groups[int(round(weight * 7))].append(acc_a[peer] - acc_c[peer])
        result[method] = {str(b): {"peer_runs": len(v), "mean_change": float(np.mean(v)),
                                   "standard_error": float(np.std(v, ddof=1) / math.sqrt(len(v)))}
                          for b, v in sorted(groups.items())}
    return {"by_exposure": result, "manifest_sha256": hashes}


REPLICATION_REFERENCES = (("DP-NNA", "NNA"), ("DP-CS+-RG", "CS+-RG"), ("DP-BRIDGE", "BRIDGE"))
REPLICATION_CONDITIONS = ("sign_reversal", "antipodal_update_split", "radius_saturating_collusion")


def reference_replication(rows: list[dict], revision: dict) -> dict:
    """Five-core-bundle comparison of Bydef-oracle with BRIDGE, NNA, and CS+-RG
    (oracle radius) against the same contrasts on the 20 comparison bundles.

    Report sign agreement wherever either 95% interval excludes zero."""
    contrasts = {c["contrast_id"]: c for c in revision["descriptive_contrasts"]}
    cells = []
    for e1_name, name in REPLICATION_REFERENCES:
        for condition in REPLICATION_CONDITIONS:
            oracle = {r["seed_bundle"]: float(r["auc"]) for r in rows
                      if r["block"] == "title_core" and r["method"] == "Bydef"
                      and r["condition"] == condition}
            reference = {r["seed_bundle"]: float(r["auc"]) for r in rows
                         if r["block"] == "privacy_matched_robust_baselines"
                         and r["method"] == e1_name and r["condition"] == condition}
            bundles = sorted(set(oracle) & set(reference))
            if len(bundles) != 5:
                raise ValueError(f"Expected five paired core bundles for {name} {condition}")
            mean, low, high = paired_ci([oracle[b] - reference[b] for b in bundles])
            other = contrasts[f"revision_r1_confirmatory:oracle-vs-{name}:{condition}"]
            excludes = (low > 0 or high < 0,
                        other["ci95_low"] > 0 or other["ci95_high"] < 0)
            agree = math.copysign(1.0, mean) == math.copysign(1.0, other["mean_difference"])
            cells.append({"reference": name, "condition": condition, "core_bundles": [str(b) for b in bundles],
                          "core_mean": mean, "core_ci95": [low, high],
                          "comparison_mean": other["mean_difference"],
                          "comparison_ci95": [other["ci95_low"], other["ci95_high"]],
                          "comparison_n": other["n"], "either_excludes_zero": any(excludes),
                          "signs_agree": agree})
    agree = all(c["signs_agree"] for c in cells if c["either_excludes_zero"])
    return {"cells": cells, "signs_agree_where_either_excludes_zero": agree}


def revision_mechanism(statistics: dict) -> dict:
    """Drift ratio of Bydef per attack and threshold collapse per rule under echo."""
    absolute = {(a["block"], a["method"], a["condition"]): a for a in statistics["absolute"]
                if a["model"] == "dp_linear" and a["pool_size"] == 8}
    drift = []
    for condition, label in REVISION_ATTACKS:
        block = "revision_r2_threshold_attacks" if condition in ("echo", "ipm", "alie") else \
            "revision_r1_confirmatory"
        entry = absolute[(block, "Bydef", condition)]
        drift.append({"condition": condition, "label": label,
                      "drift_ratio_mean": entry["drift_budget_ratio_mean"],
                      "drift_ratio_max": entry["drift_budget_ratio_max"]})
    displacement = []
    for method, label in REVISION_METHODS:
        row = {"method": method, "label": label}
        for condition, tag in REVISION_ATTACKS:
            block = "revision_r2_threshold_attacks" if condition in ("echo", "ipm", "alie") else \
                "revision_r1_confirmatory"
            entry = absolute.get((block, method, condition))
            row[tag] = None if entry is None else entry["protocol_displacement_mean_mean_units"]
            if condition == "echo" and entry is not None:
                row["collapse_share"] = entry["threshold_collapsed_share_mean"]
        displacement.append(row)
    return {"drift": drift, "displacement": displacement}


def draw_mechanism(mechanism: dict, destination: Path) -> None:
    fig, (pa, pb) = plt.subplots(1, 2, figsize=(COLUMN_IN, 2.2),
                                 gridspec_kw={"width_ratios": [0.85, 1.25]})
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.25, top=0.92, wspace=0.62)
    labels = [d["label"] for d in mechanism["drift"]]
    xs = np.arange(len(labels))
    means = [d["drift_ratio_mean"] for d in mechanism["drift"]]
    maxima = [d["drift_ratio_max"] for d in mechanism["drift"]]
    pa.bar(xs, means, color=BLUE, width=0.62, zorder=2)
    pa.plot(xs, maxima, linestyle="none", marker="_", markersize=7, color=INK, zorder=3)
    pa.axhline(1.0, color=ORANGE, linewidth=0.9, linestyle="--", zorder=1)
    pa.text(len(labels) - 0.5, 1.03, "budget", color=ORANGE, fontsize=6.5, ha="right",
            va="bottom")
    pa.set_xticks(xs, labels=labels, rotation=45, ha="right", rotation_mode="anchor")
    pa.set_ylim(0, max(1.15, max(maxima)))
    pa.set_ylabel(r"$\|\bar e\|/(\gamma\tau\bar\beta)$, Bydef")
    tidy(pa)
    pa.grid(axis="x", visible=False)
    panel_label(pa, "(a)", x=-0.42, y=1.0)
    rows = [r for r in mechanism["displacement"]]
    tags = [("SC", "s", AQUA), ("Echo", "o", ORANGE), ("IPM", "^", BLUE)]
    ys = np.arange(len(rows))[::-1]
    floor = 1e-3
    for (tag, marker, color), offset in zip(tags, (0.2, 0.0, -0.2)):
        values = [r[tag] for r in rows]
        shown = [(y + offset, v) for y, v in zip(ys, values) if v is not None and v >= floor]
        below = [y + offset for y, v in zip(ys, values) if v is not None and v < floor]
        pb.plot([v for _, v in shown], [y for y, _ in shown], linestyle="none", marker=marker,
                markersize=3.4, color=color, markeredgecolor="white", markeredgewidth=0.4,
                label=tag)
        pb.plot([floor] * len(below), below, linestyle="none", marker=marker, markersize=3.4,
                markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.8)
    pb.set_yticks(ys, labels=[r["label"] for r in rows])
    pb.set_xscale("log")
    largest = max(r[tag] for r in rows for tag, _, _ in tags if r[tag] is not None)
    pb.set_xlim(floor / 1.6, max(20, largest * 1.05))
    pb.set_xlabel("Byzantine displacement\n(protocol baseline, noise norms)")
    pb.legend(loc="upper right", fontsize=6.5, handletextpad=0.1, borderaxespad=0.1)
    tidy(pb)
    panel_label(pb, "(b)", x=-0.62, y=1.0)
    save(fig, destination)
