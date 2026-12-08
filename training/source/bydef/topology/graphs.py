"""Validated communication graphs for decentralized federated learning.

The DFL execution path treats the graph as protocol state, rather than as an
experiment label.  This module therefore provides a small immutable domain
object with canonical hashing, neighbor maps, Metropolis weights, and the graph
diagnostics needed to check Byzantine-neighborhood assumptions.

The historical :func:`build_topology` API is retained for callers that only
need an adjacency matrix.  New code should use :func:`create_topology` so graph
validation and diagnostics cannot be accidentally skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np


class TopologyValidationError(ValueError):
    """Raised when a graph or a declared graph assumption is invalid."""


def _as_adjacency(adjacency: np.ndarray | Sequence[Sequence[int]]) -> np.ndarray:
    """Return a validated, canonical ``int8`` adjacency matrix copy."""

    array = np.asarray(adjacency)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise TopologyValidationError("adjacency must be a square matrix")
    if array.shape[0] == 0:
        raise TopologyValidationError("a topology must contain at least one node")
    try:
        finite = np.isfinite(array)
    except TypeError as exc:
        raise TopologyValidationError("adjacency entries must be finite numbers") from exc
    if not np.all(finite):
        raise TopologyValidationError("adjacency entries must be finite")
    if not np.all((array == 0) | (array == 1)):
        raise TopologyValidationError("adjacency entries must be binary (0 or 1)")
    if not np.array_equal(array, array.T):
        raise TopologyValidationError("DFL topology must be undirected and symmetric")
    if np.any(np.diag(array) != 0):
        raise TopologyValidationError("DFL topology must not contain self-loops")
    return np.array(array, dtype=np.int8, copy=True, order="C")


def _components(adjacency: np.ndarray) -> tuple[tuple[int, ...], ...]:
    n = int(adjacency.shape[0])
    unseen = set(range(n))
    components: list[tuple[int, ...]] = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack = [start]
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            neighbors = np.flatnonzero(adjacency[node]).tolist()
            for neighbor in reversed(neighbors):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        components.append(tuple(sorted(component)))
    return tuple(components)


def is_connected(adjacency: np.ndarray | Sequence[Sequence[int]]) -> bool:
    """Return whether an undirected graph is connected."""

    array = _as_adjacency(adjacency)
    return len(_components(array)) == 1


def validate_adjacency(
    adjacency: np.ndarray | Sequence[Sequence[int]], *, require_connected: bool = True
) -> np.ndarray:
    """Validate graph semantics and return a canonical defensive copy.

    Parameters
    ----------
    require_connected:
        Publication DFL graphs are connected.  Set this to ``False`` only when
        deliberately inspecting an induced subgraph or an invalid fixture.
    """

    array = _as_adjacency(adjacency)
    if require_connected and len(_components(array)) != 1:
        raise TopologyValidationError("DFL topology must be connected")
    return array


def neighbor_map(
    adjacency: np.ndarray | Sequence[Sequence[int]],
) -> Mapping[int, tuple[int, ...]]:
    """Return a deterministic map from each node to its sorted neighbors."""

    array = _as_adjacency(adjacency)
    mapping = {
        node: tuple(int(peer) for peer in np.flatnonzero(array[node]))
        for node in range(array.shape[0])
    }
    return MappingProxyType(mapping)


def graph_hash(
    adjacency: np.ndarray | Sequence[Sequence[int]], *, node_labels: Sequence[int] | None = None
) -> str:
    """Return a canonical SHA-256 identity for a labeled undirected graph."""

    array = _as_adjacency(adjacency)
    labels = tuple(range(array.shape[0])) if node_labels is None else tuple(node_labels)
    if len(labels) != array.shape[0] or len(set(labels)) != len(labels):
        raise TopologyValidationError("node_labels must be unique and match adjacency size")
    digest = hashlib.sha256()
    digest.update(b"bydef-dfl-topology-v1\0")
    digest.update(len(labels).to_bytes(8, "big", signed=False))
    for label in labels:
        if not isinstance(label, (int, np.integer)) or isinstance(label, (bool, np.bool_)):
            raise TopologyValidationError("node labels must be integers")
        digest.update(int(label).to_bytes(8, "big", signed=True))
    upper = array[np.triu_indices(array.shape[0], 1)].astype(np.uint8, copy=False)
    digest.update(np.packbits(upper, bitorder="little").tobytes())
    return digest.hexdigest()


def mixing_matrix(adjacency: np.ndarray | Sequence[Sequence[int]]) -> np.ndarray:
    """Return symmetric doubly-stochastic Metropolis-Hastings weights.

    For an edge ``(i, j)``, ``W[i, j] = 1 / (1 + max(deg(i), deg(j)))``;
    the remaining mass stays on the diagonal.  Disconnected inputs are accepted
    so honest-induced subgraphs can still be diagnosed, but new publication
    topologies should be constructed through :class:`Topology`.
    """

    array = validate_adjacency(adjacency, require_connected=False)
    n = array.shape[0]
    degrees = array.sum(axis=1, dtype=np.int64)
    weights = np.zeros((n, n), dtype=np.float64)
    for i, j in zip(*np.nonzero(np.triu(array, 1))):
        weight = 1.0 / (1.0 + max(int(degrees[i]), int(degrees[j])))
        weights[i, j] = weight
        weights[j, i] = weight
    weights[np.diag_indices(n)] = 1.0 - weights.sum(axis=1)
    # Numerical guards are useful because W is later consumed as protocol state.
    if np.any(weights < -1e-12) or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12):
        raise TopologyValidationError("failed to construct a stochastic mixing matrix")
    if not np.allclose(weights, weights.T, atol=1e-12):
        raise TopologyValidationError("mixing matrix is not symmetric")
    weights[abs(weights) < 1e-15] = 0.0
    return weights


def mixing_matrix_hash(weights: np.ndarray) -> str:
    """Return a canonical SHA-256 identity for a floating mixing matrix."""

    matrix = np.asarray(weights, dtype="<f8")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise TopologyValidationError("mixing matrix must be non-empty and square")
    if not np.all(np.isfinite(matrix)):
        raise TopologyValidationError("mixing matrix must be finite")
    digest = hashlib.sha256(b"bydef-dfl-mixing-matrix-v1\0")
    digest.update(matrix.shape[0].to_bytes(8, "big", signed=False))
    digest.update(np.ascontiguousarray(matrix).tobytes(order="C"))
    return digest.hexdigest()


def spectral_gap(weights: np.ndarray) -> float:
    """Return ``1 - SLEM`` for a symmetric stochastic mixing matrix."""

    matrix = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise TopologyValidationError("mixing matrix must be non-empty and square")
    if not np.all(np.isfinite(matrix)):
        raise TopologyValidationError("mixing matrix must be finite")
    if not np.allclose(matrix, matrix.T, atol=1e-10):
        raise TopologyValidationError("mixing matrix must be symmetric")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-10):
        raise TopologyValidationError("mixing matrix rows must sum to one")
    if matrix.shape[0] == 1:
        return 1.0
    eigenvalues = np.linalg.eigvalsh(matrix)
    slem = float(np.max(np.abs(eigenvalues[:-1])))
    return float(np.clip(1.0 - slem, 0.0, 1.0))


def algebraic_connectivity(adjacency: np.ndarray | Sequence[Sequence[int]]) -> float:
    """Return the second-smallest eigenvalue of the combinatorial Laplacian."""

    array = _as_adjacency(adjacency)
    if array.shape[0] <= 1:
        return 0.0
    laplacian = np.diag(array.sum(axis=1, dtype=np.float64)) - array
    eigenvalues = np.linalg.eigvalsh(laplacian)
    return float(max(0.0, eigenvalues[1]))


def graph_diameter(adjacency: np.ndarray | Sequence[Sequence[int]]) -> int | None:
    """Return graph diameter, or ``None`` when the graph is disconnected."""

    array = _as_adjacency(adjacency)
    if len(_components(array)) != 1:
        return None
    n = array.shape[0]
    diameter = 0
    for source in range(n):
        distances = np.full(n, -1, dtype=np.int64)
        distances[source] = 0
        queue = [source]
        cursor = 0
        while cursor < len(queue):
            node = queue[cursor]
            cursor += 1
            for peer in np.flatnonzero(array[node]):
                peer = int(peer)
                if distances[peer] < 0:
                    distances[peer] = distances[node] + 1
                    queue.append(peer)
        diameter = max(diameter, int(distances.max()))
    return diameter


@dataclass(frozen=True)
class GraphMetrics:
    """Deterministic diagnostics for a full or induced graph."""

    n_nodes: int
    n_edges: int
    degrees: tuple[int, ...]
    min_degree: int
    max_degree: int
    mean_degree: float
    n_components: int
    is_connected: bool
    diameter: int | None
    algebraic_connectivity: float
    spectral_gap: float
    graph_hash: str

    @property
    def is_regular(self) -> bool:
        return self.min_degree == self.max_degree

    def to_dict(self) -> dict[str, object]:
        return {
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "degrees": list(self.degrees),
            "min_degree": self.min_degree,
            "max_degree": self.max_degree,
            "mean_degree": self.mean_degree,
            "n_components": self.n_components,
            "is_connected": self.is_connected,
            "diameter": self.diameter,
            "algebraic_connectivity": self.algebraic_connectivity,
            "spectral_gap": self.spectral_gap,
            "graph_hash": self.graph_hash,
        }


def graph_metrics(
    adjacency: np.ndarray | Sequence[Sequence[int]], *, node_labels: Sequence[int] | None = None
) -> GraphMetrics:
    """Compute the graph diagnostics recorded by every DFL run."""

    array = _as_adjacency(adjacency)
    degrees = tuple(int(value) for value in array.sum(axis=1, dtype=np.int64))
    components = _components(array)
    connected = len(components) == 1
    return GraphMetrics(
        n_nodes=array.shape[0],
        n_edges=int(array.sum(dtype=np.int64) // 2),
        degrees=degrees,
        min_degree=min(degrees),
        max_degree=max(degrees),
        mean_degree=float(np.mean(degrees)),
        n_components=len(components),
        is_connected=connected,
        diameter=graph_diameter(array) if connected else None,
        algebraic_connectivity=algebraic_connectivity(array),
        spectral_gap=spectral_gap(mixing_matrix(array)),
        graph_hash=graph_hash(array, node_labels=node_labels),
    )


@dataclass(frozen=True)
class HonestSubgraphMetrics:
    """Topology assumptions induced by a static Byzantine placement."""

    honest_nodes: tuple[int, ...]
    byzantine_nodes: tuple[int, ...]
    byzantine_neighbor_counts: tuple[tuple[int, int], ...]
    max_byzantine_neighbors: int
    declared_budget: int | None
    budget_satisfied: bool
    graph: GraphMetrics

    @property
    def honest_connected(self) -> bool:
        return self.graph.is_connected

    @property
    def byzantine_neighbor_map(self) -> Mapping[int, int]:
        return MappingProxyType(dict(self.byzantine_neighbor_counts))

    def to_dict(self) -> dict[str, object]:
        return {
            "honest_nodes": list(self.honest_nodes),
            "byzantine_nodes": list(self.byzantine_nodes),
            "byzantine_neighbor_counts": dict(self.byzantine_neighbor_counts),
            "max_byzantine_neighbors": self.max_byzantine_neighbors,
            "declared_budget": self.declared_budget,
            "budget_satisfied": self.budget_satisfied,
            "honest_connected": self.honest_connected,
            "honest_graph": self.graph.to_dict(),
        }


def _normalize_nodes(nodes: Iterable[int], n: int) -> tuple[int, ...]:
    values = tuple(nodes)
    if any(
        not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_))
        for node in values
    ):
        raise TopologyValidationError("Byzantine node identifiers must be integers")
    normalized = tuple(int(node) for node in values)
    if len(set(normalized)) != len(normalized):
        raise TopologyValidationError("Byzantine node identifiers must be unique")
    if any(node < 0 or node >= n for node in normalized):
        raise TopologyValidationError(f"Byzantine node identifier must be in [0, {n})")
    return tuple(sorted(normalized))


def honest_subgraph_metrics(
    adjacency: np.ndarray | Sequence[Sequence[int]],
    byzantine_nodes: Iterable[int],
    *,
    declared_budget: int | None = None,
) -> HonestSubgraphMetrics:
    """Compute connectivity and local exposure for an adversarial placement."""

    array = _as_adjacency(adjacency)
    byzantine = _normalize_nodes(byzantine_nodes, array.shape[0])
    if declared_budget is not None:
        if isinstance(declared_budget, (bool, np.bool_)) or not isinstance(
            declared_budget, (int, np.integer)
        ):
            raise TopologyValidationError("declared Byzantine-neighbor budget must be an integer")
        declared_budget = int(declared_budget)
        if declared_budget < 0:
            raise TopologyValidationError("declared Byzantine-neighbor budget must be nonnegative")
    byzantine_set = set(byzantine)
    honest = tuple(node for node in range(array.shape[0]) if node not in byzantine_set)
    if not honest:
        raise TopologyValidationError("at least one honest node is required")
    counts = tuple(
        (node, int(array[node, list(byzantine)].sum()) if byzantine else 0)
        for node in honest
    )
    maximum = max((count for _, count in counts), default=0)
    induced = array[np.ix_(honest, honest)]
    metrics = graph_metrics(induced, node_labels=honest)
    return HonestSubgraphMetrics(
        honest_nodes=honest,
        byzantine_nodes=byzantine,
        byzantine_neighbor_counts=counts,
        max_byzantine_neighbors=maximum,
        declared_budget=declared_budget,
        budget_satisfied=declared_budget is None or maximum <= declared_budget,
        graph=metrics,
    )


@dataclass(frozen=True, eq=False)
class Topology:
    """Validated immutable topology state used by DFL peers and schedulers."""

    adjacency: np.ndarray
    kind: str = "custom"
    seed: int = 0
    require_connected: bool = True

    def __post_init__(self) -> None:
        canonical = validate_adjacency(self.adjacency, require_connected=self.require_connected)
        canonical.flags.writeable = False
        object.__setattr__(self, "adjacency", canonical)
        object.__setattr__(self, "kind", str(self.kind).strip().lower() or "custom")
        object.__setattr__(self, "seed", int(self.seed))

    @property
    def n(self) -> int:
        return int(self.adjacency.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.adjacency.sum(dtype=np.int64) // 2)

    @property
    def neighbors(self) -> Mapping[int, tuple[int, ...]]:
        return neighbor_map(self.adjacency)

    @property
    def weights(self) -> np.ndarray:
        weights = mixing_matrix(self.adjacency)
        weights.flags.writeable = False
        return weights

    @property
    def graph_hash(self) -> str:
        return graph_hash(self.adjacency)

    @property
    def metrics(self) -> GraphMetrics:
        return graph_metrics(self.adjacency)

    def honest_metrics(
        self, byzantine_nodes: Iterable[int], *, declared_budget: int | None = None
    ) -> HonestSubgraphMetrics:
        return honest_subgraph_metrics(
            self.adjacency, byzantine_nodes, declared_budget=declared_budget
        )

    def validate_byzantine_assumptions(
        self, byzantine_nodes: Iterable[int], *, declared_budget: int
    ) -> HonestSubgraphMetrics:
        """Reject a placement outside the declared DFL theorem envelope."""

        metrics = self.honest_metrics(byzantine_nodes, declared_budget=declared_budget)
        if not metrics.honest_connected:
            raise TopologyValidationError("honest induced graph must remain connected")
        if not metrics.budget_satisfied:
            raise TopologyValidationError(
                "local Byzantine-neighbor budget exceeded: "
                f"observed {metrics.max_byzantine_neighbors}, declared {declared_budget}"
            )
        return metrics


def _validate_n_degree(n: int, degree: int, *, connected: bool = True) -> tuple[int, int]:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise TopologyValidationError("n must be a positive integer")
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TopologyValidationError("degree must be an integer")
    n, degree = int(n), int(degree)
    if degree < 0 or degree >= n:
        raise TopologyValidationError(f"degree must satisfy 0 <= degree < n (got {degree}, n={n})")
    if connected and n > 1 and degree == 0:
        raise TopologyValidationError("a connected multi-node topology cannot have degree zero")
    if (n * degree) % 2:
        raise TopologyValidationError("n * degree must be even for a regular undirected graph")
    return n, degree


def complete(n: int) -> np.ndarray:
    """Return the complete undirected graph on ``n`` nodes."""

    n, _ = _validate_n_degree(n, max(0, int(n) - 1))
    return np.ones((n, n), dtype=np.int8) - np.eye(n, dtype=np.int8)


def ring(n: int, degree: int = 2) -> np.ndarray:
    """Return a deterministic regular ring lattice.

    Even degrees connect equal numbers of clockwise and counter-clockwise
    neighbors.  For even ``n``, an odd degree additionally uses the antipodal
    edge.  This preserves the requested degree.
    """

    n, degree = _validate_n_degree(n, degree)
    if n == 1:
        return np.zeros((1, 1), dtype=np.int8)
    if degree == 1:
        if n != 2:
            raise TopologyValidationError("a connected degree-one regular graph exists only for n=2")
        return complete(2)
    if degree % 2 and n % 2:
        raise TopologyValidationError("odd ring degree requires an even number of nodes")
    adjacency = np.zeros((n, n), dtype=np.int8)
    for offset in range(1, degree // 2 + 1):
        for node in range(n):
            adjacency[node, (node + offset) % n] = 1
            adjacency[node, (node - offset) % n] = 1
    if degree % 2:
        for node in range(n // 2):
            adjacency[node, node + n // 2] = 1
            adjacency[node + n // 2, node] = 1
    return validate_adjacency(adjacency)


def knn(n: int, degree: int = 4) -> np.ndarray:
    """Legacy name for a regular one-dimensional ring lattice."""

    return ring(n, degree)


def connected_random_regular(n: int, degree: int = 4, seed: int = 0) -> np.ndarray:
    """Return a deterministic connected simple random-regular graph.

    The generator starts from a connected ring lattice and applies seeded
    degree-preserving two-edge switches.  A switch is accepted only when the
    graph stays simple and connected, so generation cannot occasionally emit an
    invalid or disconnected publication graph.
    """

    n, degree = _validate_n_degree(n, degree)
    if n == 1:
        return np.zeros((1, 1), dtype=np.int8)
    if degree == n - 1:
        return complete(n)
    adjacency = ring(n, degree)
    rng = np.random.default_rng(int(seed))
    target_switches = max(10, 10 * n * max(1, degree))
    accepted = 0
    attempts = 0
    max_attempts = target_switches * 30
    while accepted < target_switches and attempts < max_attempts:
        attempts += 1
        edges = np.argwhere(np.triu(adjacency, 1) == 1)
        if len(edges) < 2:
            break
        first, second = rng.choice(len(edges), size=2, replace=False)
        a, b = (int(value) for value in edges[first])
        c, d = (int(value) for value in edges[second])
        if len({a, b, c, d}) != 4:
            continue
        if rng.integers(2):
            new_edges = ((a, c), (b, d))
        else:
            new_edges = ((a, d), (b, c))
        if any(x == y or adjacency[x, y] for x, y in new_edges):
            continue
        adjacency[a, b] = adjacency[b, a] = 0
        adjacency[c, d] = adjacency[d, c] = 0
        for x, y in new_edges:
            adjacency[x, y] = adjacency[y, x] = 1
        if len(_components(adjacency)) != 1:
            for x, y in new_edges:
                adjacency[x, y] = adjacency[y, x] = 0
            adjacency[a, b] = adjacency[b, a] = 1
            adjacency[c, d] = adjacency[d, c] = 1
            continue
        accepted += 1
    return validate_adjacency(adjacency)


def random_graph(n: int, degree: int = 4, seed: int = 0) -> np.ndarray:
    """Backward-compatible name for the connected random-regular generator."""

    return connected_random_regular(n, degree, seed)


def dcliques(
    n: int,
    clique_size: int = 5,
    seed: int = 0,
    inter_clique_edges: int = 2,
) -> np.ndarray:
    """Return balanced D-cliques with redundant inter-clique connectivity.

    Nodes are partitioned into equal contiguous cliques.  Consecutive cliques
    in a ring are joined by ``inter_clique_edges`` distinct edges whose
    endpoints are unique for that clique pair.  For the publication setting,
    ``n=20`` and ``clique_size=5`` yields four five-node cliques and two
    edge-disjoint links between every neighboring pair of cliques.
    """

    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise TopologyValidationError("n must be a positive integer")
    if isinstance(clique_size, bool) or not isinstance(clique_size, (int, np.integer)):
        raise TopologyValidationError("clique_size must be an integer")
    if isinstance(inter_clique_edges, bool) or not isinstance(
        inter_clique_edges, (int, np.integer)
    ):
        raise TopologyValidationError("inter_clique_edges must be an integer")
    n, clique_size, inter_clique_edges = int(n), int(clique_size), int(inter_clique_edges)
    if clique_size < 2 or clique_size > n:
        raise TopologyValidationError("clique_size must satisfy 2 <= clique_size <= n")
    if n % clique_size:
        raise TopologyValidationError("balanced D-cliques require n divisible by clique_size")
    if inter_clique_edges < 1 or inter_clique_edges > clique_size:
        raise TopologyValidationError(
            "inter_clique_edges must satisfy 1 <= inter_clique_edges <= clique_size"
        )
    cliques = tuple(
        tuple(range(start, start + clique_size)) for start in range(0, n, clique_size)
    )
    adjacency = np.zeros((n, n), dtype=np.int8)
    for clique in cliques:
        for i in clique:
            for j in clique:
                if i != j:
                    adjacency[i, j] = 1
    if len(cliques) == 1:
        return validate_adjacency(adjacency)
    rng = np.random.default_rng(int(seed))
    pairs = [(idx, idx + 1) for idx in range(len(cliques) - 1)]
    if len(cliques) > 2:
        pairs.append((len(cliques) - 1, 0))
    for left_idx, right_idx in pairs:
        left = np.asarray(cliques[left_idx])[rng.permutation(clique_size)]
        right = np.asarray(cliques[right_idx])[rng.permutation(clique_size)]
        for offset in range(inter_clique_edges):
            i, j = int(left[offset]), int(right[offset])
            adjacency[i, j] = adjacency[j, i] = 1
    return validate_adjacency(adjacency)


def _star(n: int) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise TopologyValidationError("n must be a positive integer")
    n = int(n)
    adjacency = np.zeros((n, n), dtype=np.int8)
    adjacency[0, 1:] = 1
    adjacency[1:, 0] = 1
    return validate_adjacency(adjacency)


def create_topology(
    kind: str,
    n: int,
    degree: int = 4,
    seed: int = 0,
    *,
    clique_size: int | None = None,
    inter_clique_edges: int = 2,
) -> Topology:
    """Build and validate a named DFL topology."""

    normalized = (kind or "complete").strip().lower().replace("-", "_")
    if normalized in {"complete", "fully_connected", "fullyconnected"}:
        adjacency = complete(n)
        canonical_kind = "complete"
    elif normalized in {"ring", "ring_lattice", "knn"}:
        adjacency = ring(n, degree)
        canonical_kind = "ring" if normalized != "knn" else "knn"
    elif normalized in {"random", "random_regular", "connected_random_regular"}:
        adjacency = connected_random_regular(n, degree, seed)
        canonical_kind = "random_regular"
    elif normalized in {"dcliques", "d_cliques"}:
        size = degree if clique_size is None else clique_size
        adjacency = dcliques(n, size, seed, inter_clique_edges)
        canonical_kind = "dcliques"
    elif normalized == "star":
        adjacency = _star(n)
        canonical_kind = "star"
    else:
        raise TopologyValidationError(f"unknown topology '{kind}'")
    return Topology(adjacency=adjacency, kind=canonical_kind, seed=seed)


def build_topology(kind: str, n: int, degree: int = 4, seed: int = 0) -> np.ndarray:
    """Legacy adjacency-only topology factory.

    Unlike the historical implementation, ``random`` now means a connected
    random-regular graph with the requested exact degree.
    """

    normalized = (kind or "complete").strip().lower().replace("-", "_")
    effective_degree = degree
    # Older probe code used a fixed degree four even for tiny n=4 fixtures.  In
    # that adjacency-only compatibility API, interpret this as the densest
    # feasible regular graph.  The strict create_topology API still rejects an
    # impossible declaration so publication configurations cannot be hidden by
    # this accommodation.
    if normalized in {
        "ring",
        "ring_lattice",
        "knn",
        "random",
        "random_regular",
        "connected_random_regular",
    } and isinstance(n, (int, np.integer)) and isinstance(degree, (int, np.integer)):
        effective_degree = min(int(degree), max(0, int(n) - 1))
        if int(n) * effective_degree % 2:
            effective_degree -= 1
    return np.array(
        create_topology(kind, n, degree=effective_degree, seed=seed).adjacency,
        copy=True,
    )
