"""Model registry: build an architecture from a name + dataset metadata."""

import torch.nn as nn

from ..data.datasets import DatasetMeta
from .cnn import CifarCNN, DpConvNet, DpLinearNet, SmallCNN


def build_model(name: str, meta: DatasetMeta) -> nn.Module:
    """Construct a model.  ``name='auto'`` picks a sensible default per dataset."""
    name = (name or "auto").lower()
    if name == "auto":
        name = "cifar_cnn" if meta.in_channels == 3 else "small_cnn"
    if name == "small_cnn":
        return SmallCNN(in_channels=meta.in_channels, num_classes=meta.num_classes)
    if name == "cifar_cnn":
        return CifarCNN(in_channels=meta.in_channels, num_classes=meta.num_classes)
    if name == "dp_cnn":
        return DpConvNet(in_channels=meta.in_channels, num_classes=meta.num_classes)
    if name == "dp_linear":
        return DpLinearNet(in_channels=meta.in_channels, num_classes=meta.num_classes)
    raise ValueError(f"Unknown model '{name}'")
