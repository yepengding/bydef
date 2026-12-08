"""Rebuild the manuscript tables, figures, and numerical checks."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

from evidence_io import ROOT, digest, load_records, value_digest
import figures
from manuscript_checks import generate as check_manuscript
from paired_statistics import comparison_statistics, factor_statistics
from table_v import table_v


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def figure_data(factor, comparison, statistics, revision):
    rows = [r["row"] for r in factor]
    runs = [(r["row"], r["manifest"], r["source_sha256"]) for r in sorted(factor, key=lambda r: r["run_id"])
            if r["row"]["method"] == "Bydef" and r["row"]["execution_mode"] == "dfl_sim"]
    return {
        "analysis": figures.analysis_values(),
        "strata": figures.strata_values(statistics["strata"], rows),
        "noise_ratio_by_epsilon": figures.noise_ratio_by_epsilon(factor, rows),
        "fresh_noise_check": figures.fresh_noise_check(runs),
        "kappa_bound": figures.kappa_bound_curves(runs),
        "drift_law": figures.drift_law_original(runs),
        "revision_drift_points": figures.revision_drift_points(revision),
        "revision_mechanism": figures.revision_mechanism(revision),
        "revision_exposure": figures.revision_exposure(comparison),
        "reference_replication": figures.reference_replication(rows, revision),
    }


def rebuild(factor, comparison, output, provenance, *, historical):
    factor_rows = [r["row"] for r in factor]
    comparison_rows = [r["row"] for r in comparison]
    statistics = factor_statistics(factor_rows)
    revision = comparison_statistics(comparison_rows, provenance["comparison_plan_sha256"])
    values = figure_data(factor, comparison, statistics, revision)
    computed = {f"factor.{k}": value_digest(v) for k, v in statistics.items()}
    computed.update({f"figure_data.{k}": value_digest(v) for k, v in values.items()})
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        panels = stage / "figures"
        panels.mkdir()
        figures.style()
        figures.draw_geometry(panels / "clipping_geometry.png")
        figures.draw_strata(values["strata"], panels / "strata_effects.png")
        figures.draw_mechanism(values["revision_mechanism"], panels / "attack_mechanism.png")
        figures.draw_drift_law(values["drift_law"], values["revision_drift_points"], panels / "drift_law.png")
        figures.draw_theory_check(values["fresh_noise_check"], values["kappa_bound"], panels / "theory_check.png")
        for path in panels.iterdir():
            computed[path.name] = digest(path.read_bytes())
        tab = stage / "table_v.tex"
        tab.write_text(table_v(revision), encoding="utf-8")
        computed[tab.name] = digest(tab.read_bytes())
        write_rows(stage / "factor_seed_results.csv", factor_rows)
        write_rows(stage / "comparison_seed_results.csv", comparison_rows)
        write_json(stage / "factor_statistics.json", statistics)
        comparison_path = stage / "comparison_statistics.json"
        write_json(comparison_path, revision)
        if historical:
            expected = provenance["reference_outputs"]
            mismatches = sorted(k for k in expected if expected[k] != computed.get(k))
            if digest(comparison_path.read_bytes()) != provenance["inputs"]["comparison/revision_statistics.json"]:
                mismatches.append(comparison_path.name)
            seeds_path = stage / "comparison_seed_results.csv"
            if digest(seeds_path.read_bytes()) != provenance["inputs"]["comparison/revision_seed_results.csv"]:
                mismatches.append(seeds_path.name)
            if mismatches:
                raise ValueError(f"Historical output mismatch: {', '.join(mismatches)}")
            check_manuscript(factor, comparison, load_records("development"), stage, values)
        write_json(stage / "figure_sources.json", values)
        write_json(stage / "analysis_summary.json", {
            "evaluation_cells": {"factor": len(factor), "comparison": len(comparison)},
            "evidence": "retained" if historical else "fresh",
            "output_digests": computed,
            "comparison_plan_sha256": provenance["comparison_plan_sha256"],
        })
        (output / "figures").mkdir(exist_ok=True)
        for path in stage.rglob("*"):
            if path.is_file():
                target = output / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
    tables = "Tables I–V" if historical else "Table V"
    print(f"Wrote statistics, {tables} and five figures from {len(factor)} + {len(comparison)} cells to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = json.loads((ROOT / "evidence/provenance.json").read_bytes())
    factor = load_records("factor")
    comparison = load_records("comparison")
    rebuild(factor, comparison, args.output, provenance, historical=True)


if __name__ == "__main__":
    main()
