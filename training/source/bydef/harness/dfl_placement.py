"""Deterministic Byzantine placement for topology-aware DFL experiments.

Placements are selected from the communication graph, not from a global client
list.  For the publication setting (``n=20, f=4``) exhaustive enumeration is
small enough to make the stated placement objective auditable and repeatable.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
from typing import Iterable

import numpy as np

from ..topology import HonestSubgraphMetrics, Topology


_PLACEMENT_CACHE: dict[tuple[str, int, str, int, int], "PlacementResult"] = {}


def _seeded_tie_key(seed: int, nodes: tuple[int, ...]) -> bytes:
    material = f"bydef-dfl-placement-v1\0{int(seed)}\0{','.join(map(str, nodes))}"
    return hashlib.sha256(material.encode("ascii")).digest()


@dataclass(frozen=True)
class PlacementResult:
    """A static Byzantine set and the assumptions it induces."""

    name: str
    nodes: tuple[int, ...]
    conformant: bool
    assumptions: HonestSubgraphMetrics
    objective: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "nodes": list(self.nodes),
            "conformant": self.conformant,
            "objective": list(self.objective),
            "assumptions": self.assumptions.to_dict(),
        }


def _candidate_metrics(
    topology: Topology, nodes: Iterable[int], budget: int
) -> tuple[HonestSubgraphMetrics, np.ndarray, int]:
    placement = tuple(sorted(int(node) for node in nodes))
    metrics = topology.honest_metrics(placement, declared_budget=budget)
    exposures = np.asarray(
        [count for _, count in metrics.byzantine_neighbor_counts], dtype=np.int64
    )
    honest_edges = metrics.graph.n_edges
    return metrics, exposures, honest_edges


def _fast_candidate(
    topology: Topology, nodes: tuple[int, ...], budget: int
) -> tuple[bool, np.ndarray, int]:
    """Compute placement-search terms without per-candidate eigendecompositions."""

    byzantine = np.zeros(topology.n, dtype=bool)
    byzantine[list(nodes)] = True
    honest = np.flatnonzero(~byzantine)
    exposure = topology.adjacency[np.ix_(honest, np.flatnonzero(byzantine))].sum(axis=1)
    induced = topology.adjacency[np.ix_(honest, honest)]
    honest_edges = int(induced.sum(dtype=np.int64) // 2)

    seen = np.zeros(len(honest), dtype=bool)
    stack = [0]
    seen[0] = True
    while stack:
        node = stack.pop()
        for neighbor in np.flatnonzero(induced[node]):
            neighbor = int(neighbor)
            if not seen[neighbor]:
                seen[neighbor] = True
                stack.append(neighbor)
    conformant = bool(seen.all()) and int(exposure.max(initial=0)) <= budget
    return conformant, exposure, honest_edges


def choose_byzantine_placement(
    topology: Topology,
    f: int,
    name: str,
    *,
    budget: int,
    seed: int = 0,
) -> PlacementResult:
    """Select a deterministic preregistered placement.

    ``dispersed`` lexicographically minimizes maximum and concentrated honest
    exposure. ``topology_targeted`` maximizes exposure and removes as many
    honest-induced edges as possible while preserving connectivity and the
    declared local budget. ``assumption_violation`` uses the same adversarial
    objective without those constraints. ``uniform`` is a seeded diagnostic
    placement and is labelled conformant only when it happens to satisfy them.
    """

    normalized = (name or "dispersed").strip().lower().replace("-", "_")
    if normalized not in {
        "dispersed",
        "topology_targeted",
        "assumption_violation",
        "uniform",
    }:
        raise ValueError(f"unknown Byzantine placement {name!r}")
    if isinstance(f, bool) or not isinstance(f, (int, np.integer)) or not 0 <= int(f) < topology.n:
        raise ValueError(f"f must satisfy 0 <= f < n; got f={f}, n={topology.n}")
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or int(budget) < 0:
        raise ValueError("budget must be a nonnegative integer")
    f, budget = int(f), int(budget)
    cache_key = (topology.graph_hash, f, normalized, budget, int(seed))
    cached = _PLACEMENT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if normalized == "uniform":
        rng = np.random.default_rng(int(seed))
        nodes = tuple(sorted(int(x) for x in rng.choice(topology.n, size=f, replace=False)))
        metrics, exposure, honest_edges = _candidate_metrics(topology, nodes, budget)
        objective = (
            float(exposure.max(initial=0)),
            float(np.square(exposure).sum()),
            float(-honest_edges),
        )
        conformant = metrics.honest_connected and metrics.budget_satisfied
        result = PlacementResult(normalized, nodes, conformant, metrics, objective)
        _PLACEMENT_CACHE[cache_key] = result
        return result

    best: tuple[tuple[float, ...], bytes, tuple[int, ...]] | None = None
    targeted_primary: tuple[float, ...] | None = None
    targeted_candidates: list[tuple[tuple[int, ...], int]] = []
    for nodes in combinations(range(topology.n), f):
        conformant, exposure, honest_edges = _fast_candidate(topology, nodes, budget)
        if normalized != "assumption_violation" and not conformant:
            continue

        maximum = int(exposure.max(initial=0))
        concentration = int(np.square(exposure).sum())
        if normalized == "dispersed":
            # Lower is better.  Retaining more honest edges is the final graph
            # quality tie-break before the canonical node tuple.
            score = (float(maximum), float(concentration), float(-honest_edges))
        elif normalized == "topology_targeted":
            # First retain every placement tied on the adversarial exposure
            # objective. Spectral connectivity is evaluated only for this
            # typically small tie set below.
            primary = (float(-maximum), float(-concentration))
            if targeted_primary is None or primary < targeted_primary:
                targeted_primary = primary
                targeted_candidates = [(nodes, honest_edges)]
            elif primary == targeted_primary:
                targeted_candidates.append((nodes, honest_edges))
            continue
        else:
            # Lower tuple remains the common selection convention. Prefer a
            # disconnected honest graph only in the violation condition, then
            # maximize local exposure/concentration and delete honest edges.
            # ``conformant`` includes the budget; test connectivity separately
            # so a connected budget violation does not masquerade as a cut.
            connected, _, _ = _fast_candidate(topology, nodes, topology.n)
            disconnected = 0.0 if not connected else 1.0
            score = (
                disconnected if normalized == "assumption_violation" else 0.0,
                float(-maximum),
                float(-concentration),
                float(honest_edges),
            )
        tie_key = _seeded_tie_key(seed, nodes)
        candidate = (score, tie_key, nodes)
        if best is None or candidate < best:
            best = candidate

    if normalized == "topology_targeted" and targeted_candidates:
        for nodes, honest_edges in targeted_candidates:
            metrics, _, _ = _candidate_metrics(topology, nodes, budget)
            score = (
                *(targeted_primary or ()),
                # Symmetric graph automorphisms may differ at machine epsilon
                # after eigendecomposition; quantization preserves the stated
                # objective and lets the declared placement stream resolve the
                # true tie deterministically.
                round(float(metrics.graph.algebraic_connectivity), 12),
                float(honest_edges),
            )
            candidate = (score, _seeded_tie_key(seed, nodes), nodes)
            if best is None or candidate < best:
                best = candidate

    if best is None:
        raise ValueError(
            f"no {normalized} placement of f={f} satisfies connected honest graph "
            f"and local Byzantine-neighbor budget b={budget}"
        )
    score, _tie_key, nodes = best
    metrics, _, _ = _candidate_metrics(topology, nodes, budget)
    conformant = metrics.honest_connected and metrics.budget_satisfied
    result = PlacementResult(normalized, nodes, conformant, metrics, score)
    _PLACEMENT_CACHE[cache_key] = result
    return result
