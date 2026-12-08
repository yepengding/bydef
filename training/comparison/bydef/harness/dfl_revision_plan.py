"""Comparison-study design, development selection grid, seed families and eligibility gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping

from scipy.stats import norm

from .dfl_plan import SeedBundle


REVISION_SCHEMA = "bydef.dfl.revision-plan.v1"
PAIRING_GROUP = "cifar10-rr6-primary"
DEVELOPMENT_GROUP = "revision-development:cifar10:random_regular"
# Bundle 10 is excluded from every set: non-claim smoke and timing probes ran
# test-split cells on it before the plan was frozen (see PRE_FREEZE_EXPOSURE).
CONFIRMATORY_BUNDLES = tuple(range(11, 31))
SECONDARY_BUNDLES = tuple(range(11, 21))
SCALING_BUNDLES = tuple(range(11, 16))
DEVELOPMENT_BUNDLES = (0, 1)
ROUNDS = 200
TEST_EVERY = 10
PUBLIC_FLOOR_SAMPLES = 512
NONINFERIORITY_MARGIN = 0.02
CNN_DEVELOPMENT_FLOOR = 0.25
#: Development candidates within this TAA of the best are treated as tied.
DEVELOPMENT_TIE_TOLERANCE = 0.005
#: ALIE's z_max (Baruch et al., 2019) for one recipient neighborhood: n = 7
#: candidates (the recipient and six neighbors) of which f = 2 are Byzantine,
#: s = floor(n/2 + 1) - f = 2, z = Phi^{-1}((n - s)/n) = Phi^{-1}(5/7).
ALIE_Z = float(norm.ppf(5.0 / 7.0))
PRE_FREEZE_EXPOSURE = (
    "Before the freeze, non-claim smoke runs (three rounds) and six 200-round "
    "timing probes (radius_saturating_collusion, s10) executed test-split cells "
    "of bundle 10 of the primary pairing group, and their accuracies were seen. "
    "Bundle 10 is therefore excluded from every revision bundle set."
)

BLOCK_R1 = "revision_r1_confirmatory"
BLOCK_R2 = "revision_r2_threshold_attacks"
BLOCK_R3 = "revision_r3_bracketing"
BLOCK_R4 = "revision_r4_dimension"
BLOCK_R5 = "revision_r5_cnn"
BLOCK_DEV_BALANCE = "revision_dev_balance"
BLOCK_DEV_CNN = "revision_dev_cnn"

#: method label -> DFL settings.  ``Bydef`` is the deployable default: its
#: radius is anchored at the public admission floor.  ``Bydef-oracle`` uses the
#: largest honest multiplier, as in the publication runs.
METHODS: dict[str, dict[str, Any]] = {
    "Bydef": {"algorithm": "fixed_radius_clipping", "radius_anchor": "public_floor"},
    "Bydef-oracle": {"algorithm": "fixed_radius_clipping", "radius_anchor": "max_honest"},
    "NoisyGossip": {"algorithm": "dpsgd"},
    "NNA": {"algorithm": "nna"},
    "CS+-RG": {"algorithm": "csplus_rg", "threshold_rule": "weighted_csplus"},
    "BRIDGE": {"algorithm": "bridge_trimmed"},
    "AdaptiveCG": {"algorithm": "clipped_gossip", "threshold_rule": "he_adaptive_self"},
    "BALANCE": {"algorithm": "balance"},
    "LocalOnly": {"algorithm": "local_sgd"},
    "OracleGossip": {"algorithm": "dpsgd", "exclude_byzantine_messages": True},
}
REFERENCES = ("NNA", "CS+-RG", "BRIDGE", "AdaptiveCG", "BALANCE")
CORE_METHODS = ("Bydef", "Bydef-oracle", "NoisyGossip", "NNA", "CS+-RG", "AdaptiveCG")
SPLIT_METHODS = ("BRIDGE", "BALANCE")

#: condition -> (attack name, attack parameters, Byzantine count)
CONDITIONS: dict[str, tuple[str, dict[str, Any], int]] = {
    # All twenty peers honest: the clean condition without designated peers.
    "clean": ("none", {}, 0),
    # The publication's clean condition: four designated peers that follow the
    # protocol but train with ordinary SGD.
    "clean_f4": ("none", {}, 4),
    "sign_reversal": ("sign_reversal", {"scale": 10.0}, 4),
    "antipodal_update_split": ("antipodal_update_split", {"scale": 10.0}, 4),
    "radius_saturating_collusion": ("radius_saturating_collusion", {"overshoot": 64.0}, 4),
    "echo": ("echo", {}, 4),
    "ipm": ("ipm", {"epsilon": 1.0}, 4),
    "alie": ("alie", {"z": ALIE_Z, "direction": -1.0}, 4),
}
PRIMARY_ATTACKS = ("sign_reversal", "antipodal_update_split", "radius_saturating_collusion")
R2_ATTACKS = ("echo", "ipm", "alie")


@dataclass(frozen=True, slots=True)
class RevisionCell:
    cell_id: str
    block: str
    method: str
    condition: str
    seed: int
    pairing_group: str
    dataset: str = "cifar10"
    model_name: str = "dp_linear"
    pool_size: int = 8
    split: str = "test"
    learning_rate: float = 1.0
    max_grad_norm: float = 1.0
    balance_gamma: float = 0.3
    clipping_kappa: float = 1.0
    settings: tuple[tuple[str, Any], ...] = field(default=())

    @property
    def seed_bundle(self) -> SeedBundle:
        return SeedBundle.create(self.pairing_group, self.seed)

    @property
    def attack(self) -> str:
        return CONDITIONS[self.condition][0]

    @property
    def attack_params(self) -> dict[str, Any]:
        return dict(CONDITIONS[self.condition][1])

    @property
    def num_byzantine(self) -> int:
        return CONDITIONS[self.condition][2]

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["settings"] = dict(self.settings)
        value["attack"] = self.attack
        value["attack_params"] = self.attack_params
        value["num_byzantine"] = self.num_byzantine
        value["seed_bundle"] = asdict(self.seed_bundle)
        return value


def _slug(*parts: object) -> str:
    return "-".join(
        str(part).lower().replace("+", "plus").replace("_", "-") for part in parts
    )


def _cell(
    block: str,
    method: str,
    condition: str,
    seed: int,
    *,
    pairing_group: str = PAIRING_GROUP,
    model_name: str = "dp_linear",
    pool_size: int = 8,
    split: str = "test",
    learning_rate: float = 1.0,
    max_grad_norm: float = 1.0,
    balance_gamma: float = 0.3,
    tag: str = "",
) -> RevisionCell:
    settings = METHODS[method]
    model_part = model_name if model_name != "dp_linear" else f"linear{pool_size}"
    parts = [block, method, condition, model_part, f"s{seed:02d}"]
    if tag:
        parts.append(tag)
    return RevisionCell(
        cell_id=_slug(*parts),
        block=block,
        method=method,
        condition=condition,
        seed=seed,
        pairing_group=pairing_group,
        model_name=model_name,
        pool_size=pool_size,
        split=split,
        learning_rate=learning_rate,
        max_grad_norm=max_grad_norm,
        balance_gamma=balance_gamma,
        settings=tuple(sorted(settings.items())),
    )


def _cross(
    block: str,
    methods: Iterable[str],
    conditions: Iterable[str],
    seeds: Iterable[int],
    **kwargs: Any,
) -> list[RevisionCell]:
    return [
        _cell(block, method, condition, seed, **kwargs)
        for method in methods
        for condition in conditions
        for seed in seeds
    ]


def development_cells() -> tuple[RevisionCell, ...]:
    """Development-split selections, decided before any test-split cell runs.

    BALANCE's acceptance scale gamma is reselected because the published
    default was tuned without privacy noise.  The CNN needs its own learning
    rate and clipping norm.  Both use the publication's selection protocol: a
    clean network with four designated peers, the 10% development split, two
    bundles of a dedicated pairing group, and maximal mean development TAA.
    """

    cells: list[RevisionCell] = []
    # gamma is BALANCE's robustness parameter, so it is selected on clean and
    # attacked development runs; an attack-free criterion would favor the most
    # permissive value.
    for gamma in (0.3, 1.0, 3.0):
        for condition in ("clean_f4", *PRIMARY_ATTACKS):
            for seed in DEVELOPMENT_BUNDLES:
                cells.append(
                    _cell(
                        BLOCK_DEV_BALANCE,
                        "BALANCE",
                        condition,
                        seed,
                        pairing_group=DEVELOPMENT_GROUP,
                        split="development",
                        balance_gamma=gamma,
                        tag=f"g{gamma:g}",
                    )
                )
    for max_grad_norm in (0.5, 1.0):
        for learning_rate in (0.25, 0.5, 1.0):
            for seed in DEVELOPMENT_BUNDLES:
                cells.append(
                    _cell(
                        BLOCK_DEV_CNN,
                        "NoisyGossip",
                        "clean_f4",
                        seed,
                        pairing_group=DEVELOPMENT_GROUP,
                        model_name="dp_cnn",
                        split="development",
                        learning_rate=learning_rate,
                        max_grad_norm=max_grad_norm,
                        tag=f"c{max_grad_norm:g}-lr{learning_rate:g}",
                    )
                )
    return tuple(cells)


def evaluation_cells(
    *,
    balance_gamma: float,
    cnn_learning_rate: float | None,
    cnn_max_grad_norm: float | None,
) -> tuple[RevisionCell, ...]:
    """Test-split cells.  The development selections enter as arguments."""

    cells: list[RevisionCell] = []
    conditions = ("clean", *PRIMARY_ATTACKS)
    cells += _cross(BLOCK_R1, CORE_METHODS, conditions, CONFIRMATORY_BUNDLES)
    cells += _cross(
        BLOCK_R1,
        SPLIT_METHODS,
        conditions,
        SECONDARY_BUNDLES,
        balance_gamma=balance_gamma,
    )
    cells += _cross(BLOCK_R1, ("Bydef", "Bydef-oracle"), ("clean_f4",), CONFIRMATORY_BUNDLES)
    cells += _cross(
        BLOCK_R2,
        (*CORE_METHODS, *SPLIT_METHODS),
        R2_ATTACKS,
        SECONDARY_BUNDLES,
        balance_gamma=balance_gamma,
    )
    cells += _cross(BLOCK_R3, ("LocalOnly", "OracleGossip"), ("clean_f4",), CONFIRMATORY_BUNDLES)
    for pool in (16, 32):
        cells += _cross(
            BLOCK_R4,
            ("Bydef", "NoisyGossip"),
            ("clean_f4", "radius_saturating_collusion"),
            SCALING_BUNDLES,
            pool_size=pool,
        )
    if cnn_learning_rate is not None and cnn_max_grad_norm is not None:
        cnn = dict(
            model_name="dp_cnn",
            learning_rate=cnn_learning_rate,
            max_grad_norm=cnn_max_grad_norm,
        )
        cells += _cross(
            BLOCK_R5,
            ("Bydef", "NoisyGossip", "NNA", "CS+-RG", "AdaptiveCG"),
            ("clean_f4", "radius_saturating_collusion", "echo"),
            SCALING_BUNDLES,
            **cnn,
        )
        cells += _cross(BLOCK_R5, ("Bydef", "NoisyGossip"), ("clean",), SCALING_BUNDLES, **cnn)
    ids = [cell.cell_id for cell in cells]
    if len(ids) != len(set(ids)):
        raise RuntimeError("revision cell identifiers are not unique")
    return tuple(cells)


#: Confirmatory families.  Everything not listed here is descriptive.
FAMILIES: dict[str, Any] = {
    "P1_noninferiority_vs_references": {
        "treatment": "Bydef",
        "comparators": list(REFERENCES),
        "conditions": list(PRIMARY_ATTACKS),
        "block": BLOCK_R1,
        "outcome": "time_averaged_accuracy",
        "test": "paired two-sided 95% t interval; lower limit above -margin",
        "margin": NONINFERIORITY_MARGIN,
        "decision": (
            "non-inferior to a reference when all of its three attacked "
            "contrasts pass (intersection-union; no multiplicity correction)"
        ),
        "bundles": {
            "NNA": "s11-s30",
            "CS+-RG": "s11-s30",
            "AdaptiveCG": "s11-s30",
            "BRIDGE": "s11-s20",
            "BALANCE": "s11-s20",
        },
    },
    "P2_clean_noninferiority": {
        "treatment": "Bydef",
        "comparators": ["NoisyGossip"],
        "conditions": ["clean"],
        "block": BLOCK_R1,
        "outcome": "time_averaged_accuracy",
        "test": "paired two-sided 95% t interval; lower limit above -margin",
        "margin": NONINFERIORITY_MARGIN,
        "bundles": "s11-s30",
    },
    "P3_echo_superiority": {
        "treatment": "Bydef",
        "comparators": list(REFERENCES),
        "conditions": ["echo"],
        "block": BLOCK_R2,
        "outcome": "time_averaged_accuracy",
        "test": "paired t (two-sided) with Holm over the five references; exact sign-flip p reported",
        "alpha": 0.05,
        "bundles": "s11-s20",
    },
}

PREDICTIONS: list[dict[str, str]] = [
    {
        "id": "T1-identities",
        "statement": (
            "For Bydef and Bydef-oracle the honest-only update leaves the honest "
            "average unchanged and the Byzantine part moves it by at most "
            "gamma*tau*mean(beta) in every round (float32 tolerance)."
        ),
    },
    {
        "id": "drift-law",
        "statement": (
            "Bydef's relative SC loss (1 - TAA_SC/TAA_clean_f4) follows the "
            "publication strata fit of loss against tau*mean(beta); predicted SC "
            "TAA about 0.30 at tau_pub = 0.954."
        ),
    },
    {
        "id": "echo",
        "statement": (
            "Under echo an echoed message contributes nothing to Bydef's update, "
            "whereas CS+-RG's effective threshold collapses to zero at peers with "
            "two Byzantine neighbors, and CS+-RG's TAA falls below Bydef's."
        ),
    },
    {
        "id": "dimension",
        "statement": "Bydef's SC-induced TAA loss grows with d through tau.",
    },
    {
        "id": "alie",
        "statement": (
            "ALIE in model space is nearly class-uniform under isotropic DP "
            "noise and is expected to cost every method little."
        ),
    },
]

DECISION_RULES: dict[str, str] = {
    "balance_gamma": (
        "gamma in {0.3, 1, 3} with maximal mean development TAA over clean_f4, "
        "sign reversal, antipodal split, and saturating collusion on two "
        f"development bundles; candidates within {DEVELOPMENT_TIE_TOLERANCE} TAA "
        "of the best are tied, and the smallest tied gamma is chosen"
    ),
    "cnn": (
        "(eta, C) in {0.25, 0.5, 1} x {0.5, 1} with maximal mean development "
        f"TAA of noisy gossip on clean_f4; candidates within {DEVELOPMENT_TIE_TOLERANCE} "
        "TAA are tied and the smallest C, then the smallest eta, is chosen; the CNN "
        f"block runs only if the selected TAA is at least {CNN_DEVELOPMENT_FLOOR}"
    ),
    "alie": (
        "ALIE uses z = Phi^{-1}(5/7) = 0.566, Baruch et al.'s z_max for a "
        "seven-candidate neighborhood with two Byzantine members"
    ),
    "displacement_baselines": (
        "omission baseline (Byzantine messages dropped) for the Section V "
        "identities of common-radius rules; protocol baseline (Byzantine peers "
        "send the candidates they trained) for cross-rule displacement"
    ),
    "terminal_failure": (
        "every revision cell uses the publication's stress policy: a fail-closed "
        "numerical divergence is recorded as zero accuracy from the failure round"
    ),
    "budget": (
        "blocks run in the order R1, R2, R3, R5, R4 and stop when the 12 "
        "GPU-hour budget is spent; a stopped block is reported as not run"
    ),
}


def plan_document(
    *,
    source_commit: str,
    hyperparameters: Mapping[str, float],
    hyperparameter_source_sha256: str,
) -> dict[str, Any]:
    """The design document that the frozen plan hash binds."""

    return {
        "schema": REVISION_SCHEMA,
        "source_commit": source_commit,
        "hyperparameters": dict(hyperparameters),
        "hyperparameter_source_sha256": hyperparameter_source_sha256,
        "rounds": ROUNDS,
        "test_every": TEST_EVERY,
        "public_floor_samples": PUBLIC_FLOOR_SAMPLES,
        "noninferiority_margin": NONINFERIORITY_MARGIN,
        "methods": METHODS,
        "conditions": {
            name: {"attack": attack, "params": params, "num_byzantine": count}
            for name, (attack, params, count) in CONDITIONS.items()
        },
        "families": FAMILIES,
        "predictions": PREDICTIONS,
        "decision_rules": DECISION_RULES,
        "development_cells": [cell.as_dict() for cell in development_cells()],
        "pre_freeze_exposure": PRE_FREEZE_EXPOSURE,
        "alie_z": ALIE_Z,
        "development_tie_tolerance": DEVELOPMENT_TIE_TOLERANCE,
        "evaluation_template": {
            "R1": f"{BLOCK_R1}: {list(CORE_METHODS)} on s11-s30 and {list(SPLIT_METHODS)} "
            "on s11-s20 under clean (all honest) and the three primary attacks, plus "
            "Bydef and Bydef-oracle under clean_f4 on s11-s30",
            "R2": f"{BLOCK_R2}: all eight methods under {list(R2_ATTACKS)} on s11-s20",
            "R3": f"{BLOCK_R3}: LocalOnly and OracleGossip under clean_f4 on s11-s30",
            "R4": f"{BLOCK_R4}: pooling 16 and 32 for Bydef and NoisyGossip under "
            "clean_f4 and SC on s11-s15",
            "R5": f"{BLOCK_R5}: dp_cnn for Bydef, NoisyGossip, NNA, CS+-RG, AdaptiveCG "
            "under clean_f4, SC, echo, plus clean for Bydef and NoisyGossip, on s11-s15",
        },
    }


def document_sha256(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        b"bydef-revision-plan\x00"
        + json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
