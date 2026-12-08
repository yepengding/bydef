"""Resolve recorded study designs and execute the selected configurations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

from bydef.config import config_hash
from bydef.env import source_tree_identity
from bydef.harness.dfl_evaluate import config_for_cell
from bydef.harness.dfl_plan import PublicationCell, SeedBundle
from bydef.harness.dfl_runner import run_dfl_experiment
from bydef.locked_env import require_locked_environment


ROOT = Path(__file__).resolve().parents[1]
RAW = Path("raw")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def factor_configs(inputs, mode):
    from bydef.harness.dfl_calibration import _development_config

    plan_file = inputs / "retained_publication_plan.json"
    plan = read(plan_file)
    for field, name in (("selection_sha256", "selected_hyperparameters.json"),
                        ("implementation_conformance_sha256", "implementation_conformance.json"),
                        ("calibration_report_sha256", "calibration_report.json")):
        if sha(inputs / name) != plan[field]:
            raise ValueError(f"Factor plan digest mismatch for {name}")
    selected = read(inputs / "selected_hyperparameters.json")["selected"]
    cells = [PublicationCell(**dict(cell, seed_bundle=SeedBundle(**cell["seed_bundle"])))
             for cell in plan["cells"] if cell["block"] not in ("privacy_audit", "privacy_audit_power")]
    if len(cells) != 632:
        raise ValueError("Incomplete factor-study design")
    if mode == "development":
        configs = []
        for c in (0.5, 1.0):
            for lr in (0.25, 0.5, 1.0):
                for seed in (0, 1):
                    cell = next(cell for cell in cells if cell.block == "title_core"
                                and cell.method == "DP-DPSGD" and cell.condition == "clean"
                                and cell.seed_bundle.bundle_index == seed)
                    configs.append(_development_config(cell, RAW, run_id=f"dev-a-c{c:g}-lr{lr:g}-s{seed}",
                                   max_grad_norm=c, learning_rate=lr, rounds=200))
        return configs
    if mode == "smoke":
        cell = next(cell for cell in cells if cell.block == "title_core" and cell.method == "Bydef"
                    and cell.condition == "radius_saturating_collusion" and cell.seed_bundle.bundle_index == 0)
        cfg = _development_config(cell, RAW, run_id="smoke-factor", rounds=3, **selected)
        cfg.eval.test_every = 1
        return [cfg]
    plan_digest = sha(plan_file)
    return [config_for_cell(cell, RAW, hyperparameters=selected, publication_plan_sha256=plan_digest,
                            calibration_report_sha256=plan["calibration_report_sha256"],
                            tier=plan["scope_tier_id"], gpu_concurrency=plan["gpu_concurrency"])
            for cell in cells]


def comparison_configs(inputs, mode):
    from bydef.harness.dfl_revision import revision_config
    from bydef.harness.dfl_revision_plan import (
        DEVELOPMENT_GROUP, development_cells, document_sha256, evaluation_cells,
    )
    plan = read(inputs / "revision_plan.json")
    selection_file = inputs / "revision_selection.json"
    selection = read(selection_file)
    inventory = read(inputs / "revision_cells.json")
    digest = document_sha256(plan["document"])
    if any(record["plan_sha256"] != digest for record in (plan, selection, inventory)):
        raise ValueError("Comparison plan digest mismatch")
    if sha(selection_file) != inventory["selection_sha256"]:
        raise ValueError("Comparison selection digest mismatch")
    cnn = selection["cnn"]
    cells = evaluation_cells(balance_gamma=selection["balance"]["selected_gamma"],
                             cnn_learning_rate=cnn["selected_learning_rate"] if cnn["runs"] else None,
                             cnn_max_grad_norm=cnn["selected_max_grad_norm"] if cnn["runs"] else None)
    if len(cells) != 920 or [cell.as_dict() for cell in cells] != inventory["cells"]:
        raise ValueError("Comparison cells differ from the frozen inventory")
    if mode == "development":
        cells = development_cells()
    elif mode == "smoke":
        cell = next(cell for cell in cells if cell.method == "Bydef"
                    and cell.condition == "radius_saturating_collusion" and cell.pool_size == 8)
        cells = (replace(cell, cell_id="smoke-comparison", pairing_group=DEVELOPMENT_GROUP,
                         seed=0, split="development"),)
    else:
        cells = sorted(cells, key=lambda cell: (cell.block, cell.seed, cell.method, cell.condition))
    configs = [revision_config(cell, RAW, plan_sha256=digest) for cell in cells]
    if mode == "smoke":
        cfg = configs[0]
        cfg.fed.rounds = cfg.privacy.accounting_horizon_steps = 3
        cfg.eval.test_every = 1
    return configs


def execute(cfg):
    target = Path(cfg.run.output_dir) / f"{cfg.run.id}_seed{cfg.run.seed}_{config_hash(cfg)}"
    if target.exists():
        manifest_path = target / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"Incomplete cell at {target}. Use a new output directory.")
        manifest = read(manifest_path)
        hashes = manifest.get("artifact_hashes", {})
        if (manifest.get("status") != "complete" or manifest.get("config") != cfg.to_dict()
                or manifest.get("source_sha") != source_tree_identity()["sha256"]
                or set(hashes) != {"event_log.jsonl", "round_log.jsonl", "run.log"}
                or any(sha(target / name) != value for name, value in hashes.items())):
            raise RuntimeError(f"Incomplete or changed cell at {target}. Use a new output directory.")
    else:
        run_dfl_experiment(cfg, download=False, log_console=False)
        manifest = read(target / "manifest.json")
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Incomplete cell at {target}")
    print(f"{cfg.run.id}\t{manifest['status']}", flush=True)
    return manifest["final"]["honest_accuracy_auc"]


def development_result(study, configs, scores):
    from collections import defaultdict
    from statistics import mean
    if study == "factor":
        groups = defaultdict(list)
        for cfg, taa in zip(configs, scores):
            groups[(cfg.privacy.max_grad_norm, cfg.fed.lr)].append(taa)
        best = min(groups, key=lambda key: (-mean(groups[key]), key))
        score = mean(groups[best])
        if score < 0.25:
            raise RuntimeError("No candidate passed the 0.25 development floor.")
        return {"selected": {"max_grad_norm": best[0], "learning_rate": best[1]},
                "development_taa": score}
    from bydef.harness.dfl_revision_plan import (
        BLOCK_DEV_BALANCE, CNN_DEVELOPMENT_FLOOR, DEVELOPMENT_TIE_TOLERANCE,
    )
    groups = {"balance": defaultdict(list), "cnn": defaultdict(list)}
    for cfg, taa in zip(configs, scores):
        if cfg.run.block == BLOCK_DEV_BALANCE:
            groups["balance"][(cfg.dfl.balance_gamma,)].append(taa)
        else:
            groups["cnn"][(cfg.privacy.max_grad_norm, cfg.fed.lr)].append(taa)
    results = {}
    for name, group in groups.items():
        means = {key: sum(group[key]) / len(group[key]) for key in group}
        top = max(means.values())
        best = min(key for key, value in means.items() if value >= top - DEVELOPMENT_TIE_TOLERANCE)
        results[name] = {"selected_development_taa": means[best]}
        if name == "balance":
            results[name]["selected_gamma"] = best[0]
        else:
            results[name].update(selected_max_grad_norm=best[0], selected_learning_rate=best[1],
                                 floor=CNN_DEVELOPMENT_FLOOR, runs=means[best] >= CNN_DEVELOPMENT_FLOOR)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("mode")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cell")
    parser.add_argument("--block")
    parser.add_argument("--resolved", action="store_true")
    args = parser.parse_args()
    identity = source_tree_identity()
    if identity["git_dirty"]:
        raise RuntimeError("Staged launcher or source differs from the package snapshot.")
    configs = (factor_configs if args.study == "factor" else comparison_configs)(args.inputs, args.mode)
    if args.cell:
        configs = [cfg for cfg in configs if cfg.run.id == args.cell]
    if args.block:
        configs = [cfg for cfg in configs if cfg.run.block == args.block]
    if not configs:
        parser.error("no cells matched the selector")
    for cfg in configs:
        cfg.data.data_root = os.path.relpath(args.data, args.out)
        cfg.validate()
    if args.mode == "list":
        if args.resolved:
            print(json.dumps([cfg.to_dict() for cfg in configs]))
        else:
            for cfg in configs:
                print(f"{cfg.run.id}\t{cfg.run.block}\t{cfg.run.mode}\t{cfg.data.dataset}")
        return
    if not args.data.is_dir():
        parser.error("dataset root missing; run dataset preparation first")
    require_locked_environment(ROOT / "poetry.lock")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Fresh private training requires CUDA.")
    args.out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.out)
    with Path(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = {"study": args.study, "mode": args.mode, "source_sha256": identity["sha256"],
                "data_root": configs[0].data.data_root, "lock_sha256": sha(ROOT / "poetry.lock")}
        spec_file = Path("run.json")
        if spec_file.exists() and read(spec_file) != spec:
            raise RuntimeError("Output belongs to a different study, data root, stage or source.")
        save(spec_file, spec)
        if args.study == "comparison" and len(configs) > 1:
            with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
                scores = list(pool.map(execute, configs))
        else:
            scores = [execute(cfg) for cfg in configs]
        if args.mode == "development":
            save(Path("selection.json"), development_result(args.study, configs, scores))
        print(f"{len(configs)} completed {args.study} {args.mode} cells")


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
