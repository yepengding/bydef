"""Development-split configuration for the factor study."""

from dataclasses import replace
from pathlib import Path

from .dfl_plan import PublicationCell, SeedBundle
from .dfl_evaluate import config_for_cell


def _development_config(
    cell: PublicationCell,
    raw_dir: Path,
    *,
    run_id: str,
    max_grad_norm: float,
    learning_rate: float,
    rounds: int,
    gpu_concurrency: int = 0,
):
    nonclaim_group = f"nonclaim:{cell.dataset}:{cell.topology}:{cell.execution_mode}"
    nonclaim_cell = replace(
        cell,
        cell_id=run_id,
        seed_bundle=SeedBundle.create(
            nonclaim_group, cell.seed_bundle.bundle_index
        ),
        pairing_key=(
            f"{nonclaim_group}:{cell.condition}:"
            f"s{cell.seed_bundle.bundle_index:02d}"
        ),
    )
    cfg = config_for_cell(
        nonclaim_cell,
        raw_dir,
        hyperparameters={
            "max_grad_norm": max_grad_norm,
            "learning_rate": learning_rate,
        },
        publication_plan_sha256="a" * 64,
        calibration_report_sha256="b" * 64,
        tier="t00",
        gpu_concurrency=max(gpu_concurrency, 1),
        rounds=rounds,
        test_every=10,
    )
    cfg.run.execution_id = ""
    cfg.run.logical_cell_ids = []
    cfg.run.semantic_execution_sha256 = ""
    cfg.run.scope_tier_id = ""
    cfg.run.plan_schema = ""
    cfg.run.publication_plan_sha256 = ""
    cfg.run.calibration_report_sha256 = ""
    cfg.run.budget_status = ""
    cfg.run.block = "development_or_timing_not_a_claim_source"
    cfg.run.pairing_key = ""
    cfg.run.seed_pairing_key = ""
    cfg.run.notes = "development/calibration only; official test set is not evaluated"
    cfg.eval.dataset_split = "development"
    # A development run never audits: an audit issues an extra query against
    # the same private members and would have to be accounted for separately.
    cfg.audit.mode = "none"
    cfg.audit.mechanism_fault = "none"
    # Numerical failure is a publication outcome only in retained descriptive
    # stress cells.  Development, timing, and lease probes always fail hard.
    cfg.eval.terminal_failure_policy = "fail"
    cfg.dfl.gpu_concurrency = gpu_concurrency if cfg.run.mode == "dfl_emu" else 0
    cfg.validate()
    return cfg
