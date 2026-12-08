"""Dataset loaders and immutable identities for DFL evaluation.

The implemented datasets are MNIST, Fashion-MNIST, CIFAR-10, and natural-user
FEMNIST.  FEMNIST is the only one carrying a real user boundary: its samples
are grouped by the human writer who produced them (see
:mod:`bydef.data.femnist`), which is what the ``natural_user`` partition
consumes.  torchvision's label-partitioned EMNIST ``balanced`` split is not an
acceptable substitute and is never loaded.

Each loader returns ``(dataset, meta)`` where ``meta`` carries ``in_channels``,
``num_classes`` and ``image_size`` so models can be built generically.
"""

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
import torch
import torchvision

from torchvision import datasets, transforms

from . import femnist


@dataclass
class DatasetMeta:
    name: str
    in_channels: int
    num_classes: int
    image_size: int


_META = {
    "mnist": DatasetMeta("mnist", 1, 10, 28),
    "fmnist": DatasetMeta("fmnist", 1, 10, 28),
    "cifar10": DatasetMeta("cifar10", 3, 10, 32),
    "femnist": DatasetMeta("femnist", 1, femnist.NUM_CLASSES, femnist.IMAGE_SIZE),
}

_NORMALIZE = {
    "mnist": ((0.1307,), (0.3081,)),
    "fmnist": ((0.2860,), (0.3530,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "femnist": ((femnist.PIXEL_MEAN,), (femnist.PIXEL_STD,)),
}


def dataset_meta(name: str) -> DatasetMeta:
    if name not in _META:
        raise ValueError(f"Unknown dataset '{name}'. Known: {sorted(_META)}")
    return _META[name]


def _transform(name: str):
    mean, std = _NORMALIZE[name]
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def _array_digest(value) -> dict[str, object]:
    """Hash an array/tensor without serializing it into a publication artifact."""

    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
    else:
        array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256(b"bydef-dataset-array-v1\0")
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return {
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "sha256": digest.hexdigest(),
    }


def dataset_identity(dataset, meta: DatasetMeta, split: str) -> dict[str, object]:
    """Return a content-bound, machine-readable dataset identity.

    Supported torchvision datasets expose their untransformed samples through
    ``data`` and labels through ``targets``/``labels``.  TensorDataset is also
    covered for deterministic conformance tests.  Publication validation can
    therefore bind the exact sample bytes, label bytes, loader class,
    torchvision version, and normalization contract without logging samples.
    """

    if split not in {"train", "test"}:
        raise ValueError("dataset split must be 'train' or 'test'")
    raw = getattr(dataset, "data", None)
    if raw is None and hasattr(dataset, "tensors"):
        tensors = tuple(dataset.tensors)
        raw = tensors[0] if tensors else np.empty((0,), dtype=np.uint8)
    targets = get_targets(dataset)
    normalization = _NORMALIZE.get(meta.name)
    mean, std = normalization if normalization is not None else ((), ())
    record: dict[str, object] = {
        "schema": "bydef.dataset-identity.v1",
        "name": meta.name,
        "split": split,
        "dataset_class": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
        "length": len(dataset),
        "torchvision_version": torchvision.__version__,
        "meta": asdict(meta),
        "transform": {
            "operations": (
                ["ToTensor", "Normalize"] if normalization is not None else []
            ),
            "mean": list(mean),
            "std": list(std),
        },
        "sample_content": (
            _array_digest(raw)
            if raw is not None
            else {"dtype": None, "shape": None, "sha256": None}
        ),
        "targets": _array_digest(np.asarray(targets, dtype="<i8")),
    }
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    record["identity_sha256"] = hashlib.sha256(
        b"bydef-dataset-identity-v1\0" + canonical
    ).hexdigest()
    return record


def load_dataset(name: str, root: str, train: bool, download: bool = True):
    """Load a torchvision dataset with the canonical per-dataset normalization."""
    name = name.lower()
    meta = dataset_meta(name)
    tfm = _transform(name)
    if name == "mnist":
        ds = datasets.MNIST(root, train=train, download=download, transform=tfm)
    elif name == "fmnist":
        ds = datasets.FashionMNIST(root, train=train, download=download, transform=tfm)
    elif name == "cifar10":
        ds = datasets.CIFAR10(root, train=train, download=download, transform=tfm)
    elif name == "femnist":
        # The pinned parquet is a prerequisite, never a download: ``download``
        # is deliberately ignored so a missing file fails loudly.
        ds = femnist.load_split(root, train=train, transform=tfm)
    else:  # pragma: no cover - guarded by dataset_meta
        raise ValueError(name)
    return ds, meta


def get_groups(dataset) -> "np.ndarray | None":
    """Return the natural user each sample belongs to, when one exists.

    Only FEMNIST carries a real grouping; every other dataset returns ``None``
    and must therefore use a label-driven partition.
    """

    groups = getattr(dataset, "groups", None)
    if groups is None:
        return None
    return np.asarray(groups, dtype=np.int64)


def get_targets(dataset) -> "list[int]":
    """Return integer labels for any of the supported datasets as a numpy array."""
    import numpy as np

    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = getattr(dataset, "labels", None)
    if targets is None:  # pragma: no cover - fallback path
        targets = [int(dataset[i][1]) for i in range(len(dataset))]
    return np.asarray([int(t) for t in targets])
