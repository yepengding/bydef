"""Model-quality and attack metrics used across the evaluation tables.

The DFL simulator evaluates several persistent peer models on the same test
examples.  ``evaluate_parameter_vectors`` uses ``torch.func.vmap`` so each
test batch is decoded and transferred once, while a bounded number of peer
models are evaluated together.  Publication runs use a fixed, calibrated
chunk size; smoke and calibration runs may explicitly opt into deterministic
halving after a CUDA out-of-memory error.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..models import set_flat_params


@torch.no_grad()
def evaluate(model, loader, device: str) -> tuple[float, float]:
    """Return (cross-entropy loss, top-1 accuracy) on ``loader``."""
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += float(loss_fn(out, y).item())
        correct += int((out.argmax(1) == y).sum().item())
        total += len(y)
    return total_loss / max(total, 1), correct / max(total, 1)


def _flat_parameter_batch(
    vectors: Sequence[np.ndarray | torch.Tensor],
) -> torch.Tensor:
    if not vectors:
        raise ValueError("at least one parameter vector is required")
    values = [
        value.detach().cpu() if isinstance(value, torch.Tensor) else torch.from_numpy(value)
        for value in vectors
    ]
    dimension = int(values[0].numel())
    if dimension <= 0 or any(value.ndim != 1 or value.numel() != dimension for value in values):
        raise ValueError("peer parameter vectors must be nonempty one-dimensional peers of equal size")
    batch = torch.stack([value.to(dtype=torch.float32) for value in values], dim=0)
    if not bool(torch.isfinite(batch).all()):
        raise ValueError("peer parameter vectors must be finite")
    return batch.contiguous()


def _batched_parameter_mapping(model, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    offset = 0
    for name, parameter in model.named_parameters():
        size = parameter.numel()
        result[name] = flat[:, offset : offset + size].view(
            flat.shape[0], *parameter.shape
        )
        offset += size
    if offset != flat.shape[1]:
        raise ValueError(
            f"flat vectors have {flat.shape[1]} elements but model requires {offset}"
        )
    return result


def _is_cuda_oom(error: BaseException, device: str) -> bool:
    if device != "cuda":
        return False
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
    return isinstance(error, cuda_oom) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower()
    )


def _validate_peer_evaluator_policy(
    backend: str,
    peer_chunk_size: int,
    oom_policy: str,
) -> None:
    if backend not in {"vmap", "sequential"}:
        raise ValueError("peer evaluator backend must be 'vmap' or 'sequential'")
    if isinstance(peer_chunk_size, bool) or not isinstance(peer_chunk_size, int):
        raise ValueError("peer evaluator chunk size must be an integer")
    if peer_chunk_size < 0:
        raise ValueError("peer evaluator chunk size cannot be negative")
    if oom_policy not in {"auto_reduce", "fail"}:
        raise ValueError("peer evaluator OOM policy must be 'auto_reduce' or 'fail'")


def _functional_logits(model, parameters, buffers, inputs):
    from torch.func import functional_call

    return functional_call(model, (parameters, buffers), (inputs,))


def _evaluate_parameter_vectors_vmap(
    model,
    flat_cpu: torch.Tensor,
    loader,
    device: str,
    chunk_size: int,
) -> list[tuple[float, float]]:
    from torch.func import vmap

    model.eval()
    flat = flat_cpu.to(device)
    buffers = {
        name: value.detach().to(device) for name, value in model.named_buffers()
    }
    loss_sums = torch.zeros(flat.shape[0], dtype=torch.float64, device=device)
    correct = torch.zeros(flat.shape[0], dtype=torch.int64, device=device)
    total = 0
    chunks = [
        (
            start,
            min(start + chunk_size, flat.shape[0]),
            _batched_parameter_mapping(
                model, flat[start : min(start + chunk_size, flat.shape[0])]
            ),
        )
        for start in range(0, flat.shape[0], chunk_size)
    ]
    with torch.inference_mode():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            for start, stop, parameters in chunks:
                logits = vmap(
                    _functional_logits,
                    in_dims=(None, 0, None, None),
                    randomness="error",
                )(model, parameters, buffers, inputs)
                peer_count = stop - start
                losses = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.repeat(peer_count),
                    reduction="none",
                ).view(peer_count, labels.numel())
                loss_sums[start:stop] += losses.to(torch.float64).sum(dim=1)
                correct[start:stop] += (
                    logits.argmax(dim=-1) == labels.unsqueeze(0)
                ).sum(dim=1)
            total += int(labels.numel())
    denominator = max(total, 1)
    return [
        (float(loss_sums[index].item() / denominator), float(correct[index].item() / denominator))
        for index in range(flat.shape[0])
    ]


@torch.no_grad()
def _evaluate_parameter_vectors_sequential(
    model,
    flat_cpu: torch.Tensor,
    loader,
    device: str,
) -> list[tuple[float, float]]:
    values: list[tuple[float, float]] = []
    for vector in flat_cpu:
        set_flat_params(model, vector.to(device))
        values.append(evaluate(model, loader, device))
    return values


def evaluate_parameter_vectors(
    model,
    vectors: Sequence[np.ndarray | torch.Tensor],
    loader,
    device: str,
    *,
    backend: str = "vmap",
    peer_chunk_size: int = 0,
    oom_policy: str = "auto_reduce",
) -> tuple[list[tuple[float, float]], int]:
    """Evaluate flat peer models and return metrics plus the resolved chunk.

    ``peer_chunk_size=0`` starts with every supplied peer.  Only a CUDA OOM may
    trigger fallback, and fallback is permitted only under ``auto_reduce``.
    All other errors are propagated unchanged.
    """

    _validate_peer_evaluator_policy(backend, peer_chunk_size, oom_policy)
    flat = _flat_parameter_batch(vectors)
    if backend == "sequential":
        return _evaluate_parameter_vectors_sequential(model, flat, loader, device), 1

    chunk = min(peer_chunk_size or flat.shape[0], flat.shape[0])
    while True:
        try:
            return _evaluate_parameter_vectors_vmap(
                model, flat, loader, device, chunk
            ), chunk
        except BaseException as error:
            if not _is_cuda_oom(error, device) or oom_policy != "auto_reduce" or chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            torch.cuda.empty_cache()


def _backdoor_parameter_vector_counts_vmap(
    model,
    flat_cpu: torch.Tensor,
    loader,
    attack: Any,
    device: str,
    chunk_size: int,
) -> list[tuple[int, int]]:
    from torch.func import vmap

    model.eval()
    target = int(attack.params.get("target", 0))
    size = int(attack.params.get("trigger", 4))
    flat = flat_cpu.to(device)
    buffers = {
        name: value.detach().to(device) for name, value in model.named_buffers()
    }
    hits = torch.zeros(flat.shape[0], dtype=torch.int64, device=device)
    trials = 0
    chunks = [
        (
            start,
            min(start + chunk_size, flat.shape[0]),
            _batched_parameter_mapping(
                model, flat[start : min(start + chunk_size, flat.shape[0])]
            ),
        )
        for start in range(0, flat.shape[0], chunk_size)
    ]
    with torch.inference_mode():
        for inputs, labels in loader:
            mask = labels != target
            eligible = int(mask.sum().item())
            if eligible == 0:
                continue
            triggered = inputs[mask].clone().to(device, non_blocking=True)
            triggered[:, :, :size, :size] = float(inputs.max().item())
            for start, stop, parameters in chunks:
                logits = vmap(
                    _functional_logits,
                    in_dims=(None, 0, None, None),
                    randomness="error",
                )(model, parameters, buffers, triggered)
                hits[start:stop] += (logits.argmax(dim=-1) == target).sum(dim=1)
            trials += eligible
    return [(int(value), trials) for value in hits.cpu().tolist()]


def backdoor_parameter_vector_counts(
    model,
    vectors: Sequence[np.ndarray | torch.Tensor],
    loader,
    attack: Any,
    device: str,
    *,
    backend: str = "vmap",
    peer_chunk_size: int = 0,
    oom_policy: str = "auto_reduce",
) -> tuple[list[tuple[int, int]], int]:
    """Batched backdoor hit/trial counts for persistent peer models."""

    _validate_peer_evaluator_policy(backend, peer_chunk_size, oom_policy)
    flat = _flat_parameter_batch(vectors)
    if backend == "sequential":
        values: list[tuple[int, int]] = []
        for vector in flat:
            set_flat_params(model, vector.to(device))
            values.append(backdoor_success_counts(model, loader, attack, device))
        return values, 1

    chunk = min(peer_chunk_size or flat.shape[0], flat.shape[0])
    while True:
        try:
            return _backdoor_parameter_vector_counts_vmap(
                model, flat, loader, attack, device, chunk
            ), chunk
        except BaseException as error:
            if not _is_cuda_oom(error, device) or oom_policy != "auto_reduce" or chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            torch.cuda.empty_cache()


@torch.no_grad()
def backdoor_success_counts(model, loader, attack, device: str) -> tuple[int, int]:
    """Return successful and eligible triggered non-target predictions."""

    model.eval()
    target = int(attack.params.get("target", 0))
    size = int(attack.params.get("trigger", 4))
    hit, total = 0, 0
    for x, y in loader:
        mask = y != target
        if mask.sum() == 0:
            continue
        xb = x[mask].clone().to(device)
        xb[:, :, :size, :size] = float(x.max().item())
        pred = model(xb).argmax(1)
        hit += int((pred == target).sum().item())
        total += int(mask.sum().item())
    return hit, total
