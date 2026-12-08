"""Flatten / unflatten model parameters to and from a single 1-D vector.

The Bydef protocol operates on flat update vectors ``u_i in R^d`` (manuscript
notation).  These helpers convert between a model's ``state_dict`` and the flat
``theta`` vector so the aggregation, masking, commitment and proof modules can
all work on plain tensors regardless of architecture.
"""

import torch
import torch.nn as nn


def flatten_params(model: nn.Module) -> torch.Tensor:
    """Return all trainable parameters as a single detached 1-D tensor."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


@torch.no_grad()
def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    """Write a flat vector back into the model's parameters in order."""
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.copy_(flat[offset : offset + n].view_as(p))
        offset += n
    if offset != flat.numel():
        raise ValueError(f"flat vector has {flat.numel()} elems, model needs {offset}")


def num_params(model: nn.Module) -> int:
    """Model dimension ``d``."""
    return sum(p.numel() for p in model.parameters())
