"""Reference, design and attack tables for the target manuscript."""

from collections import Counter, defaultdict
from math import isclose


def table(headers, rows):
    def markdown_row(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    return "\n".join([markdown_row(headers), markdown_row(["---"] * len(headers)),
                      *(markdown_row(row) for row in rows)]) + "\n"


def unique(values):
    distinct = set(values)
    if len(distinct) != 1:
        raise ValueError(f"Expected one shared setting, found {distinct}")
    return distinct.pop()


def design_tables(factor, comparison, development, report):
    positioning = [
        ("BRIDGE", "coordinate order statistics", "no", "yes", "no"),
        ("NNA", "distance ranks", "no", "yes", "no"),
        ("CS+-RG", "weighted distance quantile", "no", "yes", "no"),
        ("ClippedGossip", "received differences", "no", "yes", "no"),
        ("BALANCE", "own model norm", "no", "no", "no"),
        ("Theory radii", "honest disagreement", "optional", "no", "yes"),
        ("Bydef-oracle", "largest honest noise", "yes", "no", "yes"),
        ("Bydef", "noise at admission floor", "yes", "no", "no"),
    ]
    tables = {"table_I.md": "# Table I. Threshold selection\n\n" + table(
        ["Rule", "Threshold source", "Common", "Reads messages", "Needs honest set"], positioning)
        + "\nThis classification records algorithm definitions. NNA is the mixing step of MoNNA "
          "(Farhadkhani et al., 2023). The oracle theory radius is common in Gaucher et al. "
          "(2024) and per peer in He et al. (2022). Other reference rules are BRIDGE "
          "(Fang et al., 2022), CS+-RG (Gaucher et al., 2025), and BALANCE (Fang et al., 2024).\n"}
    groups = [
        ("Reference comparison, all-honest and primary conditions", "1–4",
         ["revision_r1_confirmatory"], 600),
        ("Reference comparison, echo, IPM and ALIE", "2", ["revision_r2_threshold_attacks"], 240),
        ("Local training and oracle gossip", "1, 2", ["revision_r3_bracketing"], 40),
        ("Core factor study", "1, 3, 4", ["title_core"], 80),
        ("Clipping multiple and privacy budget", "1, 3, 4", ["kappa_frontier", "privacy_budget"], 100),
        ("Topology, datasets and sensitivity", "1, 3, 4", ["topology_ring", "topology_dcliques",
         "fashion_confirmation", "femnist_confirmation", "heterogeneity_adversary_sensitivity"], 240),
        ("Dimension scaling", "3", ["revision_r4_dimension"], 40),
        ("Stress tests", "2", ["oracle_backdoor_stress"], 40),
        ("Ordinary SGD, emulator, robust controls", "1, 4", ["nonprivate_factorial",
         "multiprocess_emulator", "privacy_matched_robust_baselines"], 172),
    ]
    blocks = Counter(r["row"]["block"] for r in [*factor, *comparison])
    if set(blocks) != {b for _, _, names, _ in groups for b in names}:
        raise ValueError("Evaluation blocks differ from the manuscript")
    rows = []
    for label, rq, names, expected in groups:
        n = sum(blocks[name] for name in names)
        report.value("Table II", label, n, expected)
        rows.append((label, n, rq))
    n_dev = sum(r["study"] == "comparison" for r in development)
    report.value("Table II", "BALANCE and CNN development", n_dev, 36)
    tables["table_II.md"] = "# Table II. Evaluation blocks\n\n" + table(
        ["Block", "Runs", "RQ"], rows + [("BALANCE and CNN development selections", n_dev, "—")])

    core = [r["manifest"] for r in factor if r["row"]["block"] == "title_core"
            and r["row"]["method"] == "Bydef" and r["row"]["condition"] == "clean"]
    public = [r["manifest"] for r in comparison if r["row"]["method"] == "Bydef"
              and r["row"]["block"] == "revision_r1_confirmatory" and r["row"]["condition"] == "clean"]
    fields = [
        ("Peers", "data", "n_clients", 20), ("Designated peers", "attack", "num_byzantine", 4),
        ("Exposure budget", "dfl", "local_byzantine_budget", 2), ("Rounds", "fed", "rounds", 200),
        ("Local steps", "dfl", "local_steps", 1), ("Gossip steps", "dfl", "gossip_steps", 1),
        ("Learning rate", "fed", "lr", 1), ("Per-record clipping norm", "privacy", "max_grad_norm", 1),
        ("Momentum", "fed", "momentum", 0), ("Clipping multiple", "dfl", "clipping_kappa", 1),
        ("Gossip step size", "dfl", "gossip_lr", 1), ("Epsilon", "privacy", "target_epsilon", 8),
        ("Delta", "privacy", "target_delta", 1e-5), ("Expected batch", "privacy", "expected_batch_size", 64)]
    rows = []
    for name, section, key, expected in fields:
        val = unique(m["config"][section][key] for m in core)
        report.value("Table III", name, val, expected, tolerance=1e-12)
        rows.append((name, val))
    for name, section, key, expected in [("All-honest Byzantine count", "attack", "num_byzantine", 0),
                                          ("Public admission floor", "dfl", "radius_floor_samples", 512)]:
        val = unique(m["config"][section][key] for m in public)
        report.value("Table III", name, val, expected)
        rows.append((name, val))
    topology_degrees = defaultdict(set)
    for r in factor:
        m = r["manifest"]
        degree = Counter(node for edge in m["topology"]["edges"] for node in edge)
        if len(degree) != m["config"]["data"]["n_clients"]:
            raise ValueError("Incomplete topology")
        topology_degrees[r["row"]["topology"]].update(degree.values())
    if len(topology_degrees) != 3 or any(d != {6} for d in topology_degrees.values()):
        raise ValueError(f"Unexpected graph degrees: {topology_degrees}")
    rows.append(("Graphs and Metropolis weight", ", ".join(sorted(topology_degrees)) + ", degree 6, weight 1/7"))
    for dataset, pool, expected in [("cifar10", 8, 1930), ("cifar10", 16, 7690),
                                    ("cifar10", 32, 30730), ("fmnist", 8, 650),
                                    ("femnist", 8, 4030)]:
        if dataset == "cifar10":
            d = unique(r["manifest"]["dimension"] for r in comparison if int(r["row"]["pool_size"]) == pool)
        else:
            d = unique(r["manifest"]["dimension"] for r in factor
                       if r["row"]["dataset"].replace("_", "").lower() == dataset)
        label = f"{dataset}, pooling {pool} × {pool}, dimension"
        report.value("Table III", label, d, expected)
        rows.append((label, d))
    sc = [r["manifest"]["config"]["attack"]["params"]["overshoot"] for r in comparison
          if r["row"]["condition"] == "radius_saturating_collusion"]
    report.value("Table III", "SC overshoot", unique(sc), 64)
    rows.append(("SC overshoot", unique(sc)))
    for name, key, bounds in [("Noise multiplier", "noise_multiplier", (0.820, 1.344)),
                              ("Clipping radius", "value", (0.563, 0.923))]:
        vals = [m["bydef_radius"][key] for m in core]
        for agg, expected in zip((min, max), bounds):
            report.value("Table III", f"Oracle {name.lower()} {agg.__name__}", agg(vals), expected, 3)
        rows.append((f"Oracle {name.lower()}, ten core bundles", f"{min(vals):.3f}–{max(vals):.3f}"))
    for label, key, expected in [("Public multiplier", "public_noise_multiplier", 1.390),
                                 ("Public radius", "value", 0.954)]:
        val = unique(m["bydef_radius"][key] for m in public)
        report.value("Table III", label, val, expected, 3)
        rows.append((label, f"{val:.3f}"))
    tables["table_III.md"] = "# Table III. Shared configuration\n\n" + table(["Quantity", "Value"], rows)

    # Formula strings describe the algorithm. Views and numeric parameters come from executed configurations.
    definitions = [
        ("sign_reversal", "Sign reversal", "L", {"scale": 10}, "Own start minus 10 times own update"),
        ("antipodal_update_split", "Antipodal split", "L", {"scale": 10},
         "Own start plus or minus 10 times own update, alternating by recipient"),
        ("radius_saturating_collusion", "Saturating collusion", "K", {"overshoot": 64},
         "Own start plus 64 radii opposite the summed coalition update"),
        ("echo", "Echo", "O", {}, "Return the recipient candidate"),
        ("ipm", "IPM", "O", {"epsilon": 1}, "Reflect the mean of honest neighbor candidates about the recipient"),
        ("alie", "ALIE", "O", {"z": 0.566, "direction": -1},
         "Coordinate mean minus 0.566 standard deviations over recipient and honest neighbors"),
        ("radius_saturating_targeted", "Saturating targeted", "O", {},
         "Recipient candidate plus one radius opposite the honest weighted update"),
        ("dissensus", "Dissensus", "O", {"epsilon": 1.5},
         "Recipient candidate minus 1.5 times the honest weighted update divided by Byzantine weight"),
        ("model_steering", "State override", "O", {}, "Steer an unclipped next model to zero"),
        ("backdoor", "Trigger backdoor", "L", {"poison_frac": 0.5, "target": 0, "trigger": 4},
         "Corner patch of 4 × 4 on half of each Byzantine batch with target class zero")]
    modes = {"sender_local": "L", "local_data_poisoning": "L", "colluder_view": "K",
             "omniscient_recipient_view": "O"}
    rows = []
    for condition, label, view, params, definition in definitions:
        manifests = [r["manifest"] for r in [*factor, *comparison] if r["row"]["condition"] == condition]
        mode = unique(modes[m["adversary"]["knowledge"]] for m in manifests)
        if mode != view:
            raise ValueError(f"Attack view differs for {label}")
        for key, value in params.items():
            actual = unique(m["config"]["attack"]["params"][key] for m in manifests)
            if not isclose(actual, value, rel_tol=0, abs_tol=0.0005):
                raise ValueError(f"Attack parameter differs for {label}, {key}: {actual}")
        rows.append((label, mode, definition))
    tables["table_IV.md"] = "# Table IV. Attacks\n\n" + table(["Attack", "View", "Definition"], rows)
    return tables
