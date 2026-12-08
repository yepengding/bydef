"""Tie datasets + partitions into per-client loaders for the simulation harness.

In simulation mode virtual clients are trained sequentially on one GPU
(manuscript ``operating envelope``), so we keep a single base dataset in memory
and hand each client a ``Subset`` view over its assigned indices.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from .datasets import (
    DatasetMeta,
    dataset_identity,
    get_groups,
    get_targets,
    load_dataset,
)
from .partition import partition_indices


@dataclass
class FederatedData:
    train: object
    test: object
    meta: DatasetMeta
    client_indices: list[np.ndarray]
    development: object | None = None
    # Dataset identities bind the original canonical dataset bytes and
    # transform contract.  They are captured before the simulator replaces
    # transform-on-access datasets with materialized normalized tensors.
    train_identity: dict[str, object] | None = None
    test_identity: dict[str, object] | None = None
    transforms_materialized: bool = False

    @property
    def n_clients(self) -> int:
        return len(self.client_indices)

    def client_loader(
        self,
        client_id: int,
        batch_size: int,
        seed: int,
        shuffle: bool = True,
        *,
        pin_memory: bool = False,
    ) -> DataLoader:
        idx = self.client_indices[client_id]
        gen = torch.Generator().manual_seed(int(seed))
        return DataLoader(
            Subset(self.train, idx.tolist()),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=gen,
            drop_last=False,
            pin_memory=pin_memory,
        )

    def test_loader(self, batch_size: int, *, pin_memory: bool = False) -> DataLoader:
        return DataLoader(
            self.test,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=pin_memory,
        )

    def development_loader(
        self, batch_size: int, *, pin_memory: bool = False
    ) -> DataLoader:
        if self.development is None:
            raise ValueError("this data configuration has no development split")
        return DataLoader(
            self.development,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=pin_memory,
        )


def _stratified_development_split(
    targets: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Reserve a deterministic stratified split before client partitioning."""

    if fraction == 0.0:
        return np.arange(len(targets), dtype=int), np.empty(0, dtype=int)
    train_parts: list[np.ndarray] = []
    development_parts: list[np.ndarray] = []
    for label in np.unique(targets):
        indices = np.flatnonzero(targets == label)
        indices = rng.permutation(indices)
        count = int(round(float(fraction) * len(indices)))
        if count <= 0 or count >= len(indices):
            raise ValueError("development split leaves a class empty")
        development_parts.append(indices[:count])
        train_parts.append(indices[count:])
    return (
        np.sort(np.concatenate(train_parts)).astype(int, copy=False),
        np.sort(np.concatenate(development_parts)).astype(int, copy=False),
    )


def materialize_dataset(dataset, *, batch_size: int = 1024) -> TensorDataset:
    """Evaluate a deterministic transform-on-access dataset exactly once.

    Publication transforms contain only ``ToTensor`` and ``Normalize``.  A
    contiguous :class:`TensorDataset` therefore preserves their exact output
    while avoiding repeated PIL conversion and normalization in every local
    step and peer evaluation.  Existing tensor datasets are already
    materialized and are returned unchanged.
    """

    if isinstance(dataset, TensorDataset):
        if len(dataset.tensors) < 2:
            raise ValueError("a materialized dataset must contain inputs and labels")
        return dataset
    if batch_size <= 0:
        raise ValueError("materialization batch size must be positive")
    inputs: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for batch_inputs, batch_labels in DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    ):
        inputs.append(batch_inputs.detach().cpu())
        labels.append(batch_labels.detach().cpu().to(dtype=torch.long))
    if not inputs:
        raise ValueError("cannot materialize an empty dataset")
    return TensorDataset(
        torch.cat(inputs, dim=0).contiguous(),
        torch.cat(labels, dim=0).contiguous(),
    )


def make_federated_data(
    cfg,
    download: bool = True,
    *,
    partition_seed: int | None = None,
    topology_adjacency: np.ndarray | None = None,
) -> FederatedData:
    """Build :class:`FederatedData` from a :class:`~bydef.config.ExperimentConfig`."""
    train, meta = load_dataset(cfg.data.dataset, cfg.data.data_root, train=True, download=download)
    test, _ = load_dataset(cfg.data.dataset, cfg.data.data_root, train=False, download=download)
    targets = get_targets(train)
    groups = get_groups(train)
    train_identity = dataset_identity(train, meta, "train")
    test_identity = dataset_identity(test, meta, "test")

    # A DFL seed bundle separates the data-partition stream from model, graph,
    # placement, attack, and churn streams while keeping it paired by master
    # seed across methods.  Legacy callers retain the historical run seed.
    effective_partition_seed = cfg.run.seed if partition_seed is None else partition_seed
    split_rng = np.random.default_rng(
        np.random.SeedSequence([int(effective_partition_seed), 0xBDEF, 3])
    )
    train_indices, development_indices = _stratified_development_split(
        targets,
        cfg.data.development_fraction,
        split_rng,
    )
    base_train = train
    train = Subset(base_train, train_indices.tolist())
    development = (
        Subset(base_train, development_indices.tolist())
        if development_indices.size
        else None
    )
    targets = targets[train_indices]
    if groups is not None:
        groups = groups[train_indices]
    rng = np.random.default_rng(effective_partition_seed)
    client_indices = partition_indices(
        targets,
        n_clients=cfg.data.n_clients,
        kind=cfg.data.partition,
        alpha=cfg.data.alpha,
        shards_per_client=cfg.data.shards_per_client,
        rng=rng,
        adjacency=topology_adjacency,
        topology_groups=cfg.data.topology_aligned_groups,
        topology_majority=cfg.data.topology_aligned_majority,
        min_size=cfg.data.min_samples_per_client,
        groups=groups,
        writers_per_peer=cfg.data.writers_per_peer,
    )

    cap = cfg.data.subset_per_client
    if cap and cap > 0:
        client_indices = [
            (idx if len(idx) <= cap else rng.choice(idx, size=cap, replace=False))
            for idx in client_indices
        ]
    transforms_materialized = cfg.run.mode == "dfl_sim"
    if transforms_materialized:
        train = materialize_dataset(train)
        test = materialize_dataset(test)
        if development is not None:
            development = materialize_dataset(development)
    return FederatedData(
        train=train,
        test=test,
        development=development,
        meta=meta,
        client_indices=client_indices,
        train_identity=train_identity,
        test_identity=test_identity,
        transforms_materialized=transforms_materialized,
    )
