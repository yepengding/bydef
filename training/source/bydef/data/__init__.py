"""Datasets, partitioners, and federated loaders."""

from .datasets import (
    DatasetMeta,
    dataset_meta,
    get_groups,
    get_targets,
    load_dataset,
)
from .loaders import FederatedData, make_federated_data, materialize_dataset
from .partition import (
    dirichlet_partition,
    iid_partition,
    natural_user_partition,
    partition_indices,
    pathological_partition,
)

__all__ = [
    "DatasetMeta",
    "dataset_meta",
    "load_dataset",
    "get_targets",
    "get_groups",
    "FederatedData",
    "make_federated_data",
    "materialize_dataset",
    "iid_partition",
    "dirichlet_partition",
    "pathological_partition",
    "natural_user_partition",
    "partition_indices",
]
