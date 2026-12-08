"""Natural-user FEMNIST with writer boundaries preserved.

FEMNIST is the artifact's external-validity dataset: unlike the Dirichlet
partitions used elsewhere, its heterogeneity is *real*.  Each peer owns a
disjoint set of complete human writers, so the label imbalance and the stroke
style a peer sees are the ones an actual person produced, not a sampled
simulation of one.

Source of record
----------------
``data/FEMNIST/raw/train-00000-of-00001.parquet`` -- the ``flwrlabs/femnist``
export of NIST Special Database 19 ``by_write`` (public, ungated,
BSD-2-Clause).  It is treated as a pinned local artifact: its SHA-256 is
checked on every load and never silently re-fetched.  814,277 rows carry a
PNG image, an eight-character ``writer_id``, the NIST ``hsf_id``, and a
62-class ``character`` label.

Two preprocessing facts matter and are easy to get wrong:

* NIST stores **dark strokes on a white background**, the inverse of MNIST.
  Images are inverted here so the ``ToTensor``/``Normalize`` contract matches
  every other dataset in the artifact.
* The export ships a **single split**.  The train/test boundary is derived
  here, *within* each writer, from a fixed content-derived order that no run
  seed can influence -- otherwise the dataset identity the validator pins
  would change from run to run.

The writer partition itself lives in :mod:`bydef.data.partition` as the
``natural_user`` kind; this module only supplies the images, labels, and the
writer index each sample belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path

import numpy as np


#: Pinned digest of the upstream parquet.  Verified byte-for-byte against the
#: Hugging Face ``x-linked-etag`` for ``flwrlabs/femnist``.
PARQUET_SHA256 = "cdb389c8d41d5facab79a4a8d452724c30d9c629a1c1e0b1e9ae9de2c633522b"
PARQUET_BYTES = 200_734_290
PARQUET_RELATIVE_PATH = Path("FEMNIST") / "raw" / "train-00000-of-00001.parquet"
CACHE_RELATIVE_PATH = Path("FEMNIST") / "processed" / "femnist-writers-v1.npz"

NUM_CLASSES = 62
IMAGE_SIZE = 28
#: Corpus shape, verified against the pinned parquet.  A mismatch means the
#: file is not the export this artifact was built against.
NUM_ROWS = 814_277
NUM_WRITERS = 3_597
#: The study retains a fixed subset of writers.  Twenty peers draw ten writers
#: each, so 1,000 leaves every seed bundle a genuinely different draw while
#: keeping the materialized corpus about a quarter of the full export -- the
#: rest would be decoded, normalized and held in memory without ever being
#: sampled.  Selection is by ``sha256(writer_id)`` order: deterministic,
#: unbiased with respect to NIST's sequential form numbering, and independent
#: of every run seed, so the dataset identity is stable across the matrix.
RETAINED_WRITERS = 1_000
#: Channel statistics of the *inverted* corpus, measured once over all
#: 814,277 images.  Fixed constants rather than a runtime reduction: the
#: normalization must not depend on which rows a particular run happens to
#: load.
PIXEL_MEAN = 0.0363
PIXEL_STD = 0.1591
#: Fraction of each writer's own samples held out as the global test set.
#: This is LEAF's default "sample" split: every peer's distribution is
#: represented in the test set, which is what the per-peer accuracy metrics
#: reported elsewhere in the artifact assume.
TEST_FRACTION = 0.10

CACHE_SCHEMA = "bydef.femnist-cache.v1"


class FemnistUnavailableError(RuntimeError):
    """Raised when the pinned parquet is absent or fails its integrity check."""


@dataclass(frozen=True, slots=True)
class FemnistArrays:
    """Decoded FEMNIST split with the writer each sample came from."""

    images: np.ndarray  # uint8 [N, 28, 28], MNIST convention (bright strokes)
    labels: np.ndarray  # int64 [N] in [0, 62)
    writer_index: np.ndarray  # int32 [N], index into ``writers``
    writers: np.ndarray  # unicode [W], sorted eight-character writer IDs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parquet_path(root: str | Path) -> Path:
    return Path(root) / PARQUET_RELATIVE_PATH


def verify_source(root: str | Path) -> str:
    """Return the parquet digest, failing closed with an actionable message."""

    path = parquet_path(root)
    if not path.is_file():
        raise FemnistUnavailableError(
            f"FEMNIST parquet is missing at {path}. Place the ungated "
            "'flwrlabs/femnist' export (data/train-00000-of-00001.parquet, "
            f"{PARQUET_BYTES} bytes, sha256 {PARQUET_SHA256}) at that path. "
            "EMNIST and any label partition are not acceptable substitutes: "
            "they carry no writer boundary."
        )
    observed = _sha256(path)
    if observed != PARQUET_SHA256:
        raise FemnistUnavailableError(
            f"FEMNIST parquet at {path} has sha256 {observed}, expected "
            f"{PARQUET_SHA256}. Refusing to build evidence from an unpinned "
            "dataset."
        )
    return observed


def _retained_writers(root: str | Path) -> np.ndarray:
    """Select the retained writers without decoding a single image.

    Reading only ``writer_id`` is cheap, so the expensive PNG decode can be
    restricted to the rows that are actually kept.
    """

    import pyarrow.parquet as pq

    reader = pq.ParquetFile(parquet_path(root))
    seen: set[str] = set()
    rows = 0
    for batch in reader.iter_batches(batch_size=65536, columns=["writer_id"]):
        column = batch.column("writer_id").to_pylist()
        seen.update(column)
        rows += len(column)
    if rows != NUM_ROWS or len(seen) != NUM_WRITERS:
        raise FemnistUnavailableError(
            f"FEMNIST parquet holds {rows} rows over {len(seen)} writers, "
            f"expected {NUM_ROWS} over {NUM_WRITERS}"
        )
    ordered = sorted(seen, key=lambda writer: hashlib.sha256(writer.encode()).digest())
    return np.array(sorted(ordered[:RETAINED_WRITERS]), dtype=np.str_)


def _decode(root: str | Path) -> FemnistArrays:
    """Decode the retained writers' rows once, then cache them."""

    import pyarrow.parquet as pq
    from PIL import Image

    writers = _retained_writers(root)
    retained = set(writers.tolist())
    path = parquet_path(root)
    reader = pq.ParquetFile(path)
    images: list[np.ndarray] = []
    labels: list[int] = []
    writer_ids: list[str] = []
    for batch in reader.iter_batches(
        batch_size=8192, columns=["image", "writer_id", "character"]
    ):
        record = batch.to_pydict()
        for payload, writer, label in zip(
            record["image"], record["writer_id"], record["character"]
        ):
            if writer not in retained:
                continue
            with Image.open(io.BytesIO(payload["bytes"])) as handle:
                frame = np.asarray(handle, dtype=np.uint8)
            if frame.shape != (IMAGE_SIZE, IMAGE_SIZE):
                raise FemnistUnavailableError(
                    f"FEMNIST image has shape {frame.shape}, expected "
                    f"({IMAGE_SIZE}, {IMAGE_SIZE})"
                )
            # NIST is dark-on-white; invert to the MNIST convention so the
            # shared ToTensor/Normalize contract applies unchanged.
            images.append(255 - frame)
            labels.append(int(label))
            writer_ids.append(str(writer))
    lookup = {writer: index for index, writer in enumerate(writers)}
    return FemnistArrays(
        images=np.stack(images),
        labels=np.asarray(labels, dtype=np.int64),
        writer_index=np.asarray([lookup[w] for w in writer_ids], dtype=np.int32),
        writers=writers,
    )


def _build_cache(root: str | Path, digest: str) -> FemnistArrays:
    arrays = _decode(root)
    cache = Path(root) / CACHE_RELATIVE_PATH
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        schema=np.array(CACHE_SCHEMA),
        source_sha256=np.array(digest),
        images=arrays.images,
        labels=arrays.labels,
        writer_index=arrays.writer_index,
        writers=arrays.writers,
    )
    temporary.replace(cache)
    return arrays


def load_arrays(root: str | Path) -> FemnistArrays:
    """Return the decoded corpus, rebuilding the cache when it does not bind.

    The cache records the digest of the parquet it was built from, so a
    replaced or corrupted source can never be silently reused.
    """

    digest = verify_source(root)
    cache = Path(root) / CACHE_RELATIVE_PATH
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as payload:
            if (
                str(payload["schema"]) == CACHE_SCHEMA
                and str(payload["source_sha256"]) == digest
            ):
                return FemnistArrays(
                    images=payload["images"],
                    labels=payload["labels"],
                    writer_index=payload["writer_index"],
                    writers=payload["writers"],
                )
    return _build_cache(root, digest)


def split_indices(arrays: FemnistArrays) -> tuple[np.ndarray, np.ndarray]:
    """Split within each writer, deterministically and seed-independently.

    Every writer contributes to both sides, so the test set covers exactly the
    writers the peers train on.  The order is derived from the data itself
    (writer, then a content hash of the image) rather than from any run seed,
    which is what keeps the dataset identity stable across the whole matrix.
    """

    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for writer in range(len(arrays.writers)):
        member = np.flatnonzero(arrays.writer_index == writer)
        if member.size == 0:
            continue
        # A content-derived order: stable under any row reordering upstream.
        keys = [
            hashlib.sha256(arrays.images[index].tobytes()).digest()
            for index in member
        ]
        member = member[np.argsort(keys, kind="stable")]
        held = int(round(TEST_FRACTION * member.size))
        held = min(max(held, 1), member.size - 1) if member.size > 1 else 0
        test_parts.append(member[:held])
        train_parts.append(member[held:])
    return (
        np.sort(np.concatenate(train_parts)).astype(np.int64),
        np.sort(np.concatenate(test_parts)).astype(np.int64),
    )


class FemnistDataset:
    """One FEMNIST split, shaped like the torchvision datasets around it.

    ``data`` and ``targets`` are what :func:`bydef.data.dataset_identity`
    hashes, so the split's identity is bound to its exact bytes.  ``groups``
    carries the writer each sample came from, which is what the
    ``natural_user`` partition consumes instead of labels.
    """

    def __init__(
        self,
        arrays: FemnistArrays,
        indices: np.ndarray,
        transform=None,
    ) -> None:
        import torch

        self.data = torch.from_numpy(np.ascontiguousarray(arrays.images[indices]))
        self.targets = torch.from_numpy(np.ascontiguousarray(arrays.labels[indices]))
        self.groups = np.ascontiguousarray(arrays.writer_index[indices])
        self.writers = arrays.writers
        self.transform = transform

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int):
        from PIL import Image

        image = Image.fromarray(self.data[index].numpy(), mode="L")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[index])


def load_split(root: str | Path, *, train: bool, transform=None) -> FemnistDataset:
    """Return the train or test half of the fixed per-writer split."""

    arrays = load_arrays(root)
    if arrays.writers.size != RETAINED_WRITERS:
        raise FemnistUnavailableError(
            f"FEMNIST cache holds {arrays.writers.size} writers, expected "
            f"{RETAINED_WRITERS}"
        )
    train_indices, test_indices = split_indices(arrays)
    return FemnistDataset(
        arrays, train_indices if train else test_indices, transform=transform
    )


__all__ = [
    "CACHE_RELATIVE_PATH",
    "FemnistDataset",
    "NUM_ROWS",
    "NUM_WRITERS",
    "RETAINED_WRITERS",
    "PIXEL_MEAN",
    "PIXEL_STD",
    "load_split",
    "FemnistArrays",
    "FemnistUnavailableError",
    "IMAGE_SIZE",
    "NUM_CLASSES",
    "PARQUET_BYTES",
    "PARQUET_RELATIVE_PATH",
    "PARQUET_SHA256",
    "TEST_FRACTION",
    "load_arrays",
    "parquet_path",
    "split_indices",
    "verify_source",
]
