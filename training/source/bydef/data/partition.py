"""Peer data partitioners.

Four of these simulate heterogeneity from labels -- an IID control, a
Dirichlet(alpha) sweep, pathological label shards, and a topology-aligned
skew.  The fifth, ``natural_user``, does not simulate anything: it hands each
peer a disjoint set of complete human writers, so the skew a peer sees is the
one a real person produced.  Each function returns a list of index arrays, one
per peer, derived deterministically from a NumPy ``Generator``.
"""

import numpy as np


def _topology_groups(
    adjacency: np.ndarray, n_groups: int, rng: np.random.Generator
) -> list[list[int]]:
    """Partition peers by deterministic farthest-point graph clustering."""

    graph = np.asarray(adjacency)
    n = graph.shape[0]
    if graph.shape != (n, n) or not np.array_equal(graph, graph.T):
        raise ValueError("topology_aligned partition requires a symmetric square adjacency")
    distances = np.full((n, n), n + 1, dtype=np.int64)
    for source in range(n):
        distances[source, source] = 0
        queue = [source]
        for node in queue:
            for neighbor in np.flatnonzero(graph[node]):
                neighbor = int(neighbor)
                if distances[source, neighbor] > distances[source, node] + 1:
                    distances[source, neighbor] = distances[source, node] + 1
                    queue.append(neighbor)
    if np.any(distances > n):
        raise ValueError("topology_aligned partition requires a connected graph")
    seeds = [int(rng.integers(n))]
    while len(seeds) < n_groups:
        nearest = distances[:, seeds].min(axis=1)
        nearest[seeds] = -1
        seeds.append(int(np.flatnonzero(nearest == nearest.max())[0]))
    assignment = np.argmin(distances[:, seeds], axis=1)
    return [[int(node) for node in np.flatnonzero(assignment == group)] for group in range(n_groups)]


def topology_aligned_partition(
    targets: np.ndarray,
    n_clients: int,
    adjacency: np.ndarray,
    n_groups: int,
    majority: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Create label skew whose preferred clients are graph-local groups.

    Class ``c`` assigns ``majority`` of its examples to topology group
    ``c mod n_groups`` and the remainder to all other groups.  Samples are then
    split uniformly inside the selected peer sets.  The graph clustering and
    every split are deterministic under the partition seed.
    """

    groups = _topology_groups(adjacency, n_groups, rng)
    clients: list[list[int]] = [[] for _ in range(n_clients)]
    all_clients = set(range(n_clients))
    for label in sorted(int(value) for value in np.unique(targets)):
        indices = np.flatnonzero(targets == label)
        rng.shuffle(indices)
        preferred = groups[label % n_groups]
        secondary = sorted(all_clients - set(preferred))
        cut = int(round(len(indices) * majority))
        for recipients, values in (
            (preferred, indices[:cut]),
            (secondary, indices[cut:]),
        ):
            if not recipients:
                recipients = preferred
            for peer, part in zip(recipients, np.array_split(values, len(recipients))):
                clients[peer].extend(int(index) for index in part)
    if any(not values for values in clients):
        raise ValueError("topology_aligned partition produced an empty peer partition")
    return [np.sort(np.asarray(values, dtype=int)) for values in clients]


def natural_user_partition(
    groups: np.ndarray,
    n_clients: int,
    writers_per_peer: int,
    rng: np.random.Generator,
    *,
    min_size: int = 1,
) -> list[np.ndarray]:
    """Give each peer a disjoint set of complete natural users (writers).

    This is the only partitioner whose heterogeneity is not simulated: the
    label imbalance a peer sees is the one its writers actually produced.  No
    writer is ever split across peers, so a peer boundary is a real person
    boundary.  Peers are assigned from a single deterministic permutation of
    the eligible writers, and a peer that cannot reach ``min_size`` fails the
    run rather than being topped up from someone else's data.
    """

    values = np.asarray(groups)
    unique = np.unique(values)
    required = n_clients * writers_per_peer
    if writers_per_peer <= 0:
        raise ValueError("writers_per_peer must be positive")
    if unique.size < required:
        raise ValueError(
            f"natural_user partition needs {required} writers for {n_clients} "
            f"peers at {writers_per_peer} each, but only {unique.size} are present"
        )
    chosen = unique[rng.permutation(unique.size)[:required]]
    # Sorting inside each peer keeps the partition hash independent of the
    # permutation's internal ordering while the *selection* stays seeded.
    clients: list[np.ndarray] = []
    for peer in range(n_clients):
        assigned = chosen[peer * writers_per_peer : (peer + 1) * writers_per_peer]
        indices = np.flatnonzero(np.isin(values, assigned))
        if indices.size < min_size:
            raise ValueError(
                f"natural_user peer {peer} holds {indices.size} samples across "
                f"{writers_per_peer} writers, below the required {min_size}; "
                "raise writers_per_peer rather than splitting a writer"
            )
        clients.append(np.sort(indices).astype(int, copy=False))
    return clients


def iid_partition(targets: np.ndarray, n_clients: int, rng: np.random.Generator) -> list[np.ndarray]:
    idx = rng.permutation(len(targets))
    return [np.sort(part) for part in np.array_split(idx, n_clients)]


def dirichlet_partition(
    targets: np.ndarray,
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
    min_size: int = 1,
) -> list[np.ndarray]:
    """Label-Dirichlet non-IID partition (Hsu et al. style).

    For each class, sample a Dirichlet(alpha) split across clients.  Smaller
    ``alpha`` -> more skew.  Retries until every client gets >= ``min_size``.
    """
    n_classes = int(targets.max()) + 1
    for _ in range(100):
        client_idx: list[list[int]] = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            idx_c = np.where(targets == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            for cid, part in enumerate(np.split(idx_c, cuts)):
                client_idx[cid].extend(part.tolist())
        sizes = [len(x) for x in client_idx]
        if min(sizes) >= min_size:
            return [np.sort(np.asarray(x, dtype=int)) for x in client_idx]
    raise RuntimeError(
        f"Dirichlet partition failed to give every client at least {min_size} sample(s) "
        "after 100 deterministic attempts"
    )


def pathological_partition(
    targets: np.ndarray,
    n_clients: int,
    shards_per_client: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Sort-by-label shards (McMahan et al.): each client gets a few shards."""
    order = np.argsort(targets, kind="stable")
    n_shards = n_clients * shards_per_client
    shards = np.array_split(order, n_shards)
    shard_ids = rng.permutation(n_shards)
    client_idx = [[] for _ in range(n_clients)]
    for k, sid in enumerate(shard_ids):
        client_idx[k % n_clients].extend(shards[sid].tolist())
    return [np.sort(np.asarray(x, dtype=int)) for x in client_idx]


def partition_indices(
    targets: np.ndarray,
    n_clients: int,
    kind: str,
    alpha: float,
    shards_per_client: int,
    rng: np.random.Generator,
    *,
    adjacency: np.ndarray | None = None,
    topology_groups: int = 4,
    topology_majority: float = 0.8,
    min_size: int = 1,
    groups: np.ndarray | None = None,
    writers_per_peer: int = 10,
) -> list[np.ndarray]:
    """Dispatch to the requested partitioner."""
    if kind == "natural_user":
        if groups is None:
            raise ValueError(
                "natural_user partition requires a per-sample group array; only "
                "FEMNIST carries one"
            )
        return natural_user_partition(
            groups, n_clients, writers_per_peer, rng, min_size=min_size
        )
    if kind == "iid":
        return iid_partition(targets, n_clients, rng)
    if kind == "dirichlet":
        return dirichlet_partition(targets, n_clients, alpha, rng, min_size=min_size)
    if kind == "pathological":
        return pathological_partition(targets, n_clients, shards_per_client, rng)
    if kind == "topology_aligned":
        if adjacency is None:
            raise ValueError("topology_aligned partition requires adjacency")
        return topology_aligned_partition(
            targets,
            n_clients,
            adjacency,
            topology_groups,
            topology_majority,
            rng,
        )
    raise ValueError(f"Unknown partition kind '{kind}'")
