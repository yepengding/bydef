"""Analyze complete fresh evaluation matrices produced by training/run.py."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evidence_io import ROOT, _comparison_row, _factor_row, digest, planned_cells, validate_curve
from reproduce import rebuild


def file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fresh_records(study, raw, provenance):
    raw = raw.resolve()
    spec = json.loads((raw.parent / "run.json").read_bytes())
    training = ROOT / "training"
    source = json.loads((training / "source_provenance.json").read_bytes())[study]["snapshot_sha256"]
    lock = file_digest(ROOT / "poetry.lock")
    if (spec["study"], spec["mode"], spec["source_sha256"], spec["lock_sha256"]) != (study, "full", source, lock):
        raise ValueError(f"{raw} does not belong to the package's full {study} experiment")
    command = [sys.executable, str(training / "run.py"), study, "list", "--resolved",
               "--data", str(raw.parent / spec["data_root"]), "--out", str(raw.parent)]
    configs = {cfg["run"]["id"]: cfg for cfg in json.loads(subprocess.check_output(command))}
    planned = planned_cells(study, provenance)
    if set(configs) != set(planned):
        raise ValueError(f"Launcher and frozen {study} plan have different cells")
    project = _factor_row if study == "factor" else _comparison_row
    records = {}
    for directory in sorted(raw.iterdir()):
        manifest_bytes = (directory / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        cell_id = manifest["cell_id"]
        if cell_id not in planned or cell_id in records:
            raise ValueError(f"Unexpected or duplicate {study} cell {cell_id}")
        cfg = configs[cell_id]
        cfg_digest = digest(json.dumps(cfg, sort_keys=True, default=str).encode())[:12]
        if (manifest["config"] != cfg or manifest["config_hash"] != cfg_digest
                or manifest["publication_plan_sha256"] != cfg["run"]["publication_plan_sha256"]
                or manifest["status"] != "complete"
                or manifest["source_sha"] != source or manifest["source_tree_sha256"] != source
                or manifest["source_dirty"] or manifest["dependency_lock_sha256"] != lock):
            raise ValueError(f"Configuration, implementation or status mismatch for {cell_id}")
        hashes = manifest["artifact_hashes"]
        if set(hashes) != {"event_log.jsonl", "round_log.jsonl", "run.log"}:
            raise ValueError(f"Incomplete log inventory for {cell_id}")
        for filename, checksum in hashes.items():
            if file_digest(directory / filename) != checksum:
                raise ValueError(f"Changed {filename} for {cell_id}")
        row = project(planned[cell_id], manifest)
        validate_curve(manifest, row)
        records[cell_id] = {"row": row, "manifest": manifest, "run_id": directory.name,
                            "source_sha256": digest(manifest_bytes)}
    missing = set(planned) - records.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} {study} cells, including {min(missing)}")
    return [records[cell_id] for cell_id in sorted(records)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor-raw", type=Path, required=True)
    parser.add_argument("--comparison-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = json.loads((ROOT / "evidence/provenance.json").read_bytes())
    factor = fresh_records("factor", args.factor_raw, provenance)
    comparison = fresh_records("comparison", args.comparison_raw, provenance)
    rebuild(factor, comparison, args.output, provenance, historical=False)


if __name__ == "__main__":
    main()
