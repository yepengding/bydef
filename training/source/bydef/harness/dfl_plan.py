"""Factor-study configuration types and deterministic seed derivation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any

SCHEMA_VERSION = "bydef.dfl.publication-plan.v4"
MASTER_SEED = 0xBDEF2027
SCOPE_TIER_STATUS = {"t00": "within_budget_t00_667_cells"}
AUDIT_POWER_REGIME = {
    "expected_batch_size": 8,
    "subset_per_client": 56,
    "minimum_samples_per_peer": 8,
}


def _derive_seed(*parts: object) -> int:
    material = "\x1f".join(
        str(part) for part in ("bydef-public-plan", MASTER_SEED, *parts)
    )
    # Publication seed fields remain compatible with NumPy's legacy global
    # seeding boundary used for model initialization.
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:4], "big")

@dataclass(frozen=True, slots=True)
class SeedBundle:
    bundle_index: int
    model_init: int
    data_partition: int
    graph: int
    byzantine_placement: int
    attack: int
    churn: int

    @classmethod
    def create(cls, pairing_group: str, bundle_index: int) -> "SeedBundle":
        values = {
            stream: _derive_seed(pairing_group, bundle_index, stream)
            for stream in (
                "model_init",
                "data_partition",
                "graph",
                "byzantine_placement",
                "attack",
                "churn",
            )
        }
        return cls(bundle_index=bundle_index, **values)

@dataclass(frozen=True, slots=True)
class PublicationCell:
    cell_id: str
    block: str
    method: str
    algorithm: str
    private: bool
    target_epsilon: float | None
    condition: str
    attack: str
    dataset: str
    topology: str
    execution_mode: str
    seed_bundle: SeedBundle
    pairing_key: str
    dirichlet_alpha: float
    num_byzantine: int
    local_byzantine_budget: int
    placement: str
    clipping_kappa: float
    partition: str
    churn_rate: float
    audit_mode: str
    audit_regime: str
    audit_fault: str
    terminal_failure_policy: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
