"""Global seeding for reproducible runs.

The evaluation plan requires fixed seeds with variance bands across >= 3 seeds.
``seed_everything`` seeds Python, NumPy and (lazily) PyTorch, and can require
deterministic kernels. Torch is imported lazily so that config-only tooling
runs without it; unsupported nondeterministic operators fail closed.
"""

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed all RNGs used by the artifact."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # This variable must be present before a deterministic CUDA BLAS
        # workspace is first initialized.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            # Fail closed if a selected operation lacks a deterministic
            # implementation; a publication run must not silently drift.
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def derive_seed(*parts: object) -> int:
    """Deterministically derive a 32-bit seed from arbitrary parts.

    Used to give each (round, client) a stable but distinct stream without
    global-state leakage between virtual clients.
    """
    import hashlib

    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "big")
