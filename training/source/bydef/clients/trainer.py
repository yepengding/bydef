"""Local SGD for experimental conditions without privacy noise."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from ..models.params import flatten_params, set_flat_params


@dataclass
class LocalResult:
    update: torch.Tensor  # u_i = theta - theta_local (flat, on CPU)
    loss: float
    n_samples: int
    raw_norm: float  # ||u_i||_2 before any admission clipping


class LocalTrainer:
    """Trains one virtual client at a time, reusing a shared model buffer."""

    def __init__(self, model: nn.Module, fed_cfg, device: str = "cpu"):
        self.model = model.to(device)
        self.fed = fed_cfg
        self.device = device
        self.loss_fn = nn.CrossEntropyLoss()

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.fed.optimizer.lower() != "sgd":
            raise ValueError(f"Unsupported optimizer '{self.fed.optimizer}'")
        return torch.optim.SGD(
            self.model.parameters(),
            lr=self.fed.lr,
            momentum=self.fed.momentum,
            weight_decay=self.fed.weight_decay,
        )

    def train(
        self,
        initial_flat: torch.Tensor,
        loader,
        seed: Optional[int] = None,
        poison_fn=None,
    ) -> LocalResult:
        """Run local SGD.  ``poison_fn(x, y) -> (x, y)`` poisons batches for
        data-level attacks (label-flip / backdoor) on Byzantine clients."""
        if seed is not None:
            torch.manual_seed(seed)
        initial_flat = initial_flat.to(self.device)
        set_flat_params(self.model, initial_flat)
        self.model.train()
        opt = self._make_optimizer()

        total_loss, total_n, steps = 0.0, 0, 0
        max_steps = self.fed.local_steps if self.fed.local_steps > 0 else None
        epochs = 1 if max_steps else self.fed.local_epochs
        done = False
        for _ in range(epochs):
            if done:
                break
            for xb, yb in loader:
                if poison_fn is not None:
                    xb, yb = poison_fn(xb, yb)
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                out = self.model(xb)
                loss = self.loss_fn(out, yb)
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * len(yb)
                total_n += len(yb)
                steps += 1
                if max_steps and steps >= max_steps:
                    done = True
                    break

        end_flat = flatten_params(self.model)
        update = (initial_flat - end_flat).detach().cpu()
        avg_loss = total_loss / max(total_n, 1)
        return LocalResult(
            update=update,
            loss=avg_loss,
            n_samples=total_n,
            raw_norm=float(update.norm().item()),
        )
