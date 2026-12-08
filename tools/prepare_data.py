"""Acquire the three study datasets and verify the bytes used by the loaders."""

import argparse
import gzip
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request


CIFAR_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR_SOURCE = "https://www.cs.toronto.edu/~kriz/" + CIFAR_ARCHIVE
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
CIFAR_FILES = {
    "batches.meta": "f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb",
    "data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
    "test_batch": "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
}
FASHION_SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
# Compressed source and uncompressed IDX digests, respectively.
FASHION_FILES = {
    "train-images-idx3-ubyte": (
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
        "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
    ),
    "train-labels-idx1-ubyte": (
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
        "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9",
    ),
    "t10k-images-idx3-ubyte": (
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
    ),
    "t10k-labels-idx1-ubyte": (
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
        "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34",
    ),
}
FEMNIST_FILE = "train-00000-of-00001.parquet"
FEMNIST_SOURCE = (
    "https://huggingface.co/datasets/flwrlabs/femnist/resolve/"
    "5c617740df553a6d3e666035d29fb5d85e1c59a2/data/" + FEMNIST_FILE
)
FEMNIST_SHA256 = "cdb389c8d41d5facab79a4a8d452724c30d9c629a1c1e0b1e9ae9de2c633522b"


def verified(path, expected):
    if not path.exists():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return True


def save_verified(stream, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as output:
            shutil.copyfileobj(stream, output)
        verified(temporary, expected)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(path, url, expected, offline):
    if verified(path, expected):
        return
    if offline:
        raise FileNotFoundError(f"Missing {path}. Place the file there or run without --offline.")
    with urllib.request.urlopen(url, timeout=120) as source:
        save_verified(source, path, expected)


def cifar(root, offline):
    directory = root / "cifar-10-batches-py"
    missing = {
        name: checksum for name, checksum in CIFAR_FILES.items()
        if not verified(directory / name, checksum)
    }
    if missing:
        archive = root / CIFAR_ARCHIVE
        acquire(archive, CIFAR_SOURCE, CIFAR_SHA256, offline)
        with tarfile.open(archive, "r:gz") as source:
            for name, checksum in missing.items():
                member = source.getmember(f"cifar-10-batches-py/{name}")
                if not member.isfile():
                    raise ValueError(f"Expected a regular archive member: {name}")
                with source.extractfile(member) as stream:
                    save_verified(stream, directory / name, checksum)


def fashion(root, offline):
    directory = root / "FashionMNIST" / "raw"
    for name, (compressed, uncompressed) in FASHION_FILES.items():
        if verified(directory / name, uncompressed):
            continue
        archive = directory / (name + ".gz")
        acquire(archive, FASHION_SOURCE + archive.name, compressed, offline)
        with gzip.open(archive, "rb") as source:
            save_verified(source, directory / name, uncompressed)


def femnist(root, offline):
    acquire(root / "FEMNIST" / "raw" / FEMNIST_FILE, FEMNIST_SOURCE, FEMNIST_SHA256, offline)


def main():
    datasets = {"cifar10": cifar, "fashion-mnist": fashion, "femnist": femnist}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="dataset directory for training/run.py")
    parser.add_argument("--datasets", nargs="+", choices=list(datasets), default=list(datasets))
    parser.add_argument("--offline", action="store_true", help="use only local archives or verified data")
    args = parser.parse_args()
    for name in args.datasets:
        try:
            datasets[name](args.data, args.offline)
        except (ValueError, OSError, tarfile.TarError, KeyError) as error:
            parser.exit(1, f"{name}: {error}\n")
        print(f"{name}: verified")


if __name__ == "__main__":
    main()
