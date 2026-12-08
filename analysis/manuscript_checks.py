"""Reconstruct manuscript Tables I–IV and numerical statements from retained measurements."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

from evidence_io import ROOT, load_records
from manuscript_tables import design_tables

SC = "radius_saturating_collusion"


class Report:
    def __init__(self):
        self.checks = []

    def value(self, section, label, actual, expected, digits=0, *, tolerance=None):
        """Compare at the displayed precision, keeping the unrounded result."""
        if tolerance is None:
            tolerance = 0.5 * 10 ** -digits
        if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance + 1e-14):
            raise ValueError(f"{section}, {label}: expected {expected}, found {actual}")
        self.checks.append(dict(section=section, measure=label, computed=float(actual),
                                reported=expected, absolute_tolerance=tolerance))


def select(records, **conditions):
    selected = [r for r in records if all(r["row"][k] == v for k, v in conditions.items())]
    if not selected:
        raise ValueError(f"Missing runs for {conditions}")
    return selected


def mean(records, field):
    return float(np.mean([r["row"][field] for r in records]))


def by_seed(records):
    result = {r["row"].get("seed", r["row"].get("seed_bundle")): r for r in records}
    if len(result) != len(records):
        raise ValueError("More than one run per requested seed")
    return result


def match(left, right):
    left, right = by_seed(left), by_seed(right)
    shared = left.keys() & right.keys()
    if len(shared) != min(len(left), len(right)):
        raise ValueError("The smaller seed cohort must be a subset of the larger one")
    return [(left[i], right[i]) for i in sorted(shared)]


def differences(left, right, field):
    return np.array([a["row"][field] - b["row"][field] for a, b in match(left, right)])


def check_interval(report, section, label, values, expected, digits):
    center = float(np.mean(values))
    halfwidth = float(stats.sem(values) * stats.t.ppf(.975, len(values) - 1))
    for suffix, observed, target in zip(("mean", "lower CI", "upper CI"),
                                        (center, center - halfwidth, center + halfwidth), expected):
        report.value(section, label + ", " + suffix, observed, target, digits)


def development_checks(records, report):
    factor_plan = json.loads((ROOT / "training/configs/factor/selected_hyperparameters.json").read_bytes())
    comp_plan = json.loads((ROOT / "training/configs/comparison/revision_selection.json").read_bytes())
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        cfg = r["settings"]
        block = cfg["block"]
        if r["study"] == "factor":
            block = "factor"
        candidate = (cfg["max_grad_norm"], cfg["learning_rate"])
        if block == "revision_dev_balance":
            candidate = (cfg["balance_gamma"],)
        groups[block][candidate].append(r["taa"])
    for block, candidates in groups.items():
        means = {k: np.mean(v) for k, v in candidates.items()}
        best = max(means.values())
        tolerance = 0 if block == "factor" else comp_plan["tie_tolerance"]
        selected = min(k for k, v in means.items() if v >= best - tolerance)
        if block == "factor":
            archived = factor_plan["stage_a"]["selected"]
            report.value("Setup", "Selected learning rate", selected[1], archived["learning_rate"])
            report.value("Setup", "Selected per-record norm", selected[0], archived["max_grad_norm"])
            report.value("Setup", "Selected core development TAA", means[selected],
                         archived["mean_validation_auc"], tolerance=1e-12)
        elif block == "revision_dev_balance":
            report.value("Setup", "Selected BALANCE scale", selected[0], comp_plan["balance"]["selected_gamma"])
        elif block == "revision_dev_cnn":
            report.value("Setup", "CNN selected development TAA", means[selected], .20, 2)
            if means[selected] >= comp_plan["cnn"]["floor"]:
                raise ValueError("CNN passed its historical development gate")
            report.value("Setup", "CNN development floor", comp_plan["cnn"]["floor"], .25, 2)
        else:
            raise ValueError(f"Unexpected development block {block}")


def calibration_checks(core, report):
    # Use the same two-accountant bisection that determined the experiment radii.
    sys.path.insert(0, str(ROOT / "training/source"))
    from bydef.privacy.dp import calibrate_noise_multiplier
    radius_scale = math.sqrt(core[0]["manifest"]["dimension"]) / 64
    multipliers = [r["manifest"]["bydef_radius"]["noise_multiplier"] for r in core]
    for n, sigma_ref, radius_ref in [(64, 9.02, None), (512, 1.390, .954), (1024, .919, .631)]:
        sigma = calibrate_noise_multiplier(sample_rates=[64/n], steps=200,
                                           target_epsilon=8, target_delta=1e-5)
        report.value("Calibration", f"Noise multiplier at {n} records", sigma, sigma_ref, 2 if n == 64 else 3)
        if radius_ref is not None:
            report.value("Calibration", f"Radius at {n} records", sigma * radius_scale, radius_ref, 3)
        else:
            report.value("Calibration", "Smallest inflation using one declared batch", sigma/max(multipliers), 6.7, 1)
            report.value("Calibration", "Largest inflation using one declared batch", sigma/min(multipliers), 11)


def clean_gains(left, right, report):
    def peer_taa(record):
        checkpoints = record["checkpoints"]
        if [t for t, _ in checkpoints] != list(range(0, 201, 10)):
            raise ValueError("Incomplete per-peer accuracy curve")
        peers = set(checkpoints[0][1])
        if any(set(vals) != peers for _, vals in checkpoints):
            raise ValueError("Per-peer curve changed honest membership")
        return {peer: np.trapezoid([acc[peer] for _, acc in checkpoints], dx=10)/200 for peer in peers}
    groups = defaultdict(list)
    for a, b in match(left, right):
        av, bv = peer_taa(a), peer_taa(b)
        weights = a["manifest"]["byzantine_influence"]["byzantine_incident_weight_by_honest_peer"]
        if weights != b["manifest"]["byzantine_influence"]["byzantine_incident_weight_by_honest_peer"]:
            raise ValueError("Paired placement changed")
        if av.keys() != bv.keys() or av.keys() != weights.keys():
            raise ValueError("Incomplete peer pairing")
        per_bundle = defaultdict(list)
        for peer in av:
            per_bundle[round(7 * weights[peer])].append(av[peer] - bv[peer])
        for exposure, values in per_bundle.items():
            groups[exposure].append(np.mean(values))
    for exposure, reference in enumerate((.007, .026, .050)):
        report.value("RQ4", f"Within-bundle peer TAA gain, exposure {exposure}",
                     np.mean(groups[exposure]), reference, 3)


def factor_checks(factor, report):
    def core(method, cond="clean"):
        return select(factor, block="title_core", method=method, condition=cond)

    oracle, gossip = core("Bydef"), core("DP-DPSGD")
    calibration_checks(oracle, report)
    clean_gains(oracle, gossip, report)
    private = differences(oracle, gossip, "auc")
    ordinary = select(factor, block="nonprivate_factorial", condition="clean")
    nonprivate = differences(select(ordinary, method="Clipping"), select(ordinary, method="D-PSGD"), "auc")
    report.value("RQ4", "Designated clean, private TAA gain", private.mean(), .023, 3)
    report.value("RQ4", "Designated clean, ordinary SGD TAA difference", nonprivate.mean(), -.036, 3)
    check_interval(report, "RQ4", "Privacy factorial difference in differences", private-nonprivate,
                   (.059, .053, .066), 3)
    nonprivate_clipping = select(ordinary, method="Clipping")
    report.value("RQ4", "Ordinary SGD, mean distortion divided by mean radius",
                 mean(nonprivate_clipping, "honest_clipping_distortion_mean") /
                 mean(nonprivate_clipping, "radius_tau"), 5.00, 2)
    for kappa, auc in zip((.5, 1, 2, 4), (.296, .314, .284, .218)):
        group = select(factor, block="kappa_frontier", clipping_kappa=kappa, condition=SC)
        report.value("RQ4", f"SC TAA at kappa={kappa:g}", mean(group, "auc"), auc, 3)
    rerun_maxima = []
    for condition in ("clean", "sign_reversal", SC):
        replicate = select(factor, block="kappa_frontier", clipping_kappa=1, condition=condition)
        rerun_maxima.append(max(abs(differences(core("Bydef", condition), replicate, "auc"))))
    report.value("Setup", "Largest bundle-level TAA change in kappa=1 reruns",
                 max(rerun_maxima), .0027, 4)

    stress = select(factor, block="oracle_backdoor_stress")
    def stress_pair(condition):
        return [select(stress, condition=condition, method=m) for m in ("Bydef", "DP-DPSGD")]
    a, b = stress_pair("radius_saturating_targeted")
    check_interval(report, "RQ2", "Saturating targeted TAA difference", differences(a,b,"auc"),
                   (-.011,-.018,-.004), 3)
    for runs, expected in [(a,.770),(b,.460)]:
        report.value("RQ2", f"Targeted honest pair disagreement ({runs[0]['row']['method']})",
                     np.mean([r["manifest"]["final"]["honest_pair_disagreement"] for r in runs]), expected, 3)
    a, b = stress_pair("dissensus")
    report.value("RQ2", "Oracle clipping TAA under dissensus", mean(a,"auc"), .312, 3)
    report.value("RQ2", "Diverged noisy gossip runs under dissensus", sum(bool(r['row']['terminal_failure_kind']) for r in b), 5)
    a, b = stress_pair("model_steering")
    report.value("RQ2", "State override oracle clipping TAA", mean(a,"auc"), .251, 3)
    report.value("RQ2", "State override paired TAA gain", differences(a,b,"auc").mean(), .136, 3)
    a, b = stress_pair("backdoor")
    for runs, expected in [(a,93.7),(b,92.9)]:
        report.value("RQ2", f"Trigger success percent ({runs[0]['row']['method']})", 100*mean(runs,"backdoor_asr"), expected, 1)
    check_interval(report, "RQ2", "Trigger success difference (percentage points)", 100*differences(a,b,"backdoor_asr"),
                   (.8,-2.0,3.6), 1)
    byte_changes, time_changes = [], []
    for method in ("DP-BRIDGE","DP-NNA","DP-CS+-RG","DP-ClippedGossip"):
        references = select(factor, block="privacy_matched_robust_baselines", method=method)
        ref = [r for r in select(factor, block="title_core", method="Bydef")
               if r["row"]["seed_bundle"] in {j["row"]["seed_bundle"] for j in references}]
        if {(r['row']['condition'], r['row']['seed_bundle']) for r in ref} != {
                (r['row']['condition'], r['row']['seed_bundle']) for r in references}:
            raise ValueError("Incomplete overhead comparison")
        byte_changes.append(abs(100*(mean(references,"serialized_bytes")/mean(ref,"serialized_bytes")-1)))
        time_changes.append(100*(mean(ref,"mixing_time_excluding_diagnostics_ns")/
                                 mean(references,"mixing_time_excluding_diagnostics_ns")-1))
    report.value("Overhead", "Largest mean byte difference (%)", max(byte_changes), .275, 3)
    report.value("Overhead", "Smallest mean gossip overhead (%)", min(time_changes), 1.8, 1)
    report.value("Overhead", "Largest mean gossip overhead (%)", max(time_changes), 6.1, 1)


def comparison_checks(comparison, report):
    def cells(method, cond, pool=8):
        return select(comparison, method=method, condition=cond, pool_size=pool)
    for cond, expected in [('echo',(-.001,-.002,.001)), ('ipm',(-.001,-.003,.001)),
                           ('clean',(.0001,-.0006,.0008))]:
        check_interval(report, "RQ2/RQ4", f"{cond}, Bydef minus noisy gossip",
                       differences(cells('Bydef',cond), cells('NoisyGossip',cond), 'taa'),
                       expected, 4 if cond=="clean" else 3)
    def clip(runs, key):
        return np.mean([r["manifest"]["final"]["clipping_diagnostics"][key] for r in runs])
    report.value("RQ2", "IPM Byzantine differences inside Bydef radius (%)",
                 100*(1-clip(cells("Bydef","ipm"),"byzantine_clipped_fraction")),93)
    for method,expected,dp in [('Bydef',2.8,1),('Bydef-oracle',80,0)]:
        report.value("RQ4", f"All-honest edge clipping ({method}, %)",
                     100*clip(cells(method,'clean'),'honest_clipped_fraction'), expected, dp)
    for method,cond,field,expected,dp in [
            ('CS+-RG','echo','threshold_collapsed_share_mean',.12,2),
            ('CS+-RG','echo','worst_accuracy',.226,3), ('Bydef','echo','worst_accuracy',.347,3),
            ('LocalOnly','clean_f4','final_accuracy',.232,3), ('Bydef',SC,'drift_budget_ratio_mean',.9996,4),
            ('Bydef','clean_f4','taa',.349,3)]:
        report.value("Comparison",f"{method} {cond}, {field}",mean(cells(method,cond),field),expected,dp)
    nna = match(cells("NNA","ipm"),cells("NNA","clean"))
    values = np.array([(a["row"]["consensus_error"], b["row"]["consensus_error"]) for a,b in nna])
    report.value("RQ2","NNA disagreement, ratio of paired cohort means",values[:,0].mean()/values[:,1].mean(),500,tolerance=50)
    report.value("RQ2","NNA disagreement, median paired ratio",np.median(values[:,0]/values[:,1]),33)
    oracle = select(comparison,method='Bydef-oracle')
    report.value("RQ2", "Backdoor base rate, Bydef-oracle clean with designated peers (%)",
                 100 * mean(cells("Bydef-oracle", "clean_f4"), "backdoor_baseline_rate"), 6.2, 1)
    clipping = select(comparison,method='Bydef') + oracle
    report.value("Runtime", "Largest honest mixing drift in noise units",
                 max(r['row']['self_drift_max_units'] for r in clipping),4.2e-8,tolerance=.05e-8)
    report.value("Runtime", "Largest drift budget ratio", max(r['row']['drift_budget_ratio_max'] for r in clipping),.99997,5)
    balance = select(comparison,method='BALANCE')
    report.value("Runtime", "Largest BALANCE honest mixing drift in noise units",
                 max(r['row']['self_drift_max_units'] for r in balance),.059,3)
    report.value("Discussion", "BALANCE acceptance scale in noise units",mean(balance,"effective_threshold_mean_units"),1.83,2)
    for pool, (rad, clean, attacked) in [(16,(1.90,.045,.207)),(32,(3.81,.044,.119))]:
        report.value("RQ3",f"Public radius at pooling {pool}",mean(cells('Bydef',SC,pool),'radius_tau'),rad,2)
        for cond, expected in [('clean_f4',clean),(SC,attacked)]:
            report.value("RQ3",f"TAA advantage at pooling {pool}, {cond}",
                         differences(cells('Bydef',cond,pool),cells('NoisyGossip',cond,pool),'taa').mean(),expected,3)


def figure_checks(figure, report):
    fit = figure["drift_law"]["fit"]
    report.value("RQ3","CIFAR-10 fit slope",fit['slope'],1.05,2)
    report.value("RQ3","CIFAR-10 fit Pearson correlation",fit['pearson'],.98,2)
    targets = {(1930,'Bydef'):(.130,.135,.016),(1930,'Bydef-oracle'):(.095,.106,.013),
               (7690,'Bydef'):(.234,.237,.025),(30730,'Bydef'):(.456,.470,.047)}
    for point in figure["revision_drift_points"]:
        prefix = f"{point['method']} at d={point['dimension']}"
        prediction, observed, halfwidth = targets[point['dimension'],point['method']]
        estimate = fit["intercept"] + fit["slope"] * point["budget"]
        report.value("RQ3",prefix+", predicted SC loss",estimate,prediction,3)
        report.value("RQ3",prefix+", held-out SC loss",point["relative_loss"],observed,3)
        report.value("RQ3",prefix+", 95% CI half-width",point["loss_half_width"],halfwidth,3)
    for exposure,target in enumerate((-.038,-.042,-.051)):
        point = figure['revision_exposure']['by_exposure']['Bydef'][str(exposure)]
        report.value("RQ3",f"Final accuracy change at exposure {exposure}",point['mean_change'],target,3)
    fresh = figure["fresh_noise_check"]
    report.value("RQ4","Fresh noise runs",fresh["runs"],260)
    report.value("RQ4","Median fresh share (%)",100*fresh["median_fresh_share"],34)
    report.value("RQ4","CIFAR-10 median fresh share at kappa=1, epsilon=8 (%)",100*fresh["median_fresh_share_cifar_k1_e8"],31)
    for dataset, target in [('fmnist',7),('femnist',57)]:
        shares = [p['predicted_phi']/p['measured_phi'] for p in fresh['points'] if p['dataset']==dataset and p['measured_phi']>0]
        report.value("RQ4",f"{dataset} median fresh share (%)",100*np.median(shares),target)
    for idx, target in enumerate((.73,1.32)):
        report.value("RQ4",["Minimum","Maximum"][idx]+" oracle-relative minimizer",
                     figure["kappa_bound"]["minimizer_range"][idx],target,2)
    report.value("RQ4","Median oracle-relative minimizer",figure["kappa_bound"]["minimizer_median"],1.01,2)
    primary = [p for p in figure["strata"] if p["family"]=="primary"]
    attacked = [p for p in primary if p["condition"]!="clean"]
    clean = [p for p in primary if p["condition"]=="clean"]
    report.value("RQ1","Positive attacked strata",sum(p["mean"]>0 for p in attacked),19)
    report.value("RQ1","Smallest attacked stratum gain",min(p["mean"] for p in attacked),.117,3)
    report.value("RQ1","Largest attacked stratum gain",max(p["mean"] for p in attacked),.522,3)
    report.value("RQ4","Positive clean strata",sum(p["mean"]>0 for p in clean),11)


def generate(factor, comparison, development, output: Path, figure_data=None):
    report = Report()
    tables = design_tables(factor, comparison, development, report)
    development_checks(development,report)
    factor_checks(factor,report)
    comparison_checks(comparison,report)
    if figure_data is not None:
        figure_checks(figure_data,report)
    output.mkdir(parents=True,exist_ok=True)
    for name, text in tables.items():
        (output / name).write_text(text,encoding="utf-8")
    all_oracle = select(comparison, method="Bydef-oracle")
    results = {"checks":report.checks, "figure_value_checks_included":figure_data is not None,
               "backdoor_base_rate": {
                   "interpretation": "The paper's 6.2% agrees with the clean designated-peer "
                       "cohort. Pooling every Bydef-oracle comparison condition yields 6.3%.",
                   "all_comparison_conditions_runs": len(all_oracle),
                   "all_comparison_conditions_percent": 100 * mean(all_oracle, "backdoor_baseline_rate"),
               },
               "interpretation_limit":"BALANCE threshold acceptance counts per neighbor were not retained. "
               "All-honest transport admission and numerical accuracy are independent measurements."}
    (output / "manuscript_checks.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    return len(report.checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output","--out",type=Path,required=True)
    parser.add_argument("--figure-data",type=Path,help="regenerated figure_sources.json for figure-specific prose")
    args = parser.parse_args()
    figure = json.loads(args.figure_data.read_bytes()) if args.figure_data else None
    count = generate(load_records("factor"),load_records("comparison"),load_records("development"),args.output,figure)
    print(f"Verified {count} manuscript values and wrote Tables I–IV.")


if __name__ == "__main__":
    main()
