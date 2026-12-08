"""Canary-based empirical privacy auditing of the released transcript.

Formal accounting states what the mechanism *should* leak.  An audit measures
what the running implementation *does* leak, and is the only evidence that the
two agree.  The auditor here is a strengthened neighbour: it knows the canary
records, the audited peer's per-round base model, and every released candidate,
so its advantage upper-bounds the advantage of a real neighbour that sees only
the releases.

Method.  ``m`` canary records are independently included in the audited peer's
local dataset with probability one half.  After training, each canary receives
the score

    score_k = sum_r < x_i^r - y_i^r , unit(grad_k(x_i^r)) >,

the accumulated projection of the peer's released displacement on the canary's
own clipped gradient direction.  A present-and-sampled canary contributes
``eta C / B`` to its own score, so an implementation that clips and noises as
declared keeps the score distributions of members and non-members close.

The guessing rule is fixed before the run: the ``m/2`` highest scores are
guessed IN and the ``m/2`` lowest are guessed OUT, giving ``m`` guesses with no
abstention.  Following the one-run auditing analysis of Steinke, Nasr and
Jagielski (NeurIPS 2023), the number of correct guesses of an ``(epsilon,
delta)``-differentially private mechanism is stochastically dominated by
``Binomial(m, e^eps / (1 + e^eps))`` up to an additive ``m * delta``.  Inverting
that tail at confidence ``1 - alpha`` yields ``epsilon_lower``.

Interpretation.  ``epsilon_lower`` is a *lower* bound, so ``epsilon_lower <=
epsilon_claimed`` is a consistency check rather than a proof of tightness,
whereas ``epsilon_lower > epsilon_claimed`` falsifies the implementation.  The
negative-control faults in :mod:`bydef.privacy.dp` exist so that the audit's
detection power is demonstrated rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..models.params import set_flat_params


AUDIT_SCHEMA = "bydef.dfl.privacy-audit.v1"


class CanaryDataset(Dataset):
    """Fixed in-memory canary records appended to a peer's local dataset."""

    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        if inputs.shape[0] != targets.shape[0]:
            raise ValueError("canary inputs and targets must have equal length")
        self.inputs = inputs
        self.targets = targets

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int):
        return self.inputs[index], self.targets[index]


def build_canaries(
    *,
    count: int,
    sample_shape: tuple[int, ...],
    num_classes: int,
    seed: int,
) -> tuple[CanaryDataset, np.ndarray]:
    """Return ``count`` canaries and their independent membership mask.

    Canary features are drawn from a fixed Gaussian and normalised so that each
    record is an out-of-distribution direction; this maximises the auditor's
    power without changing the mechanism being audited.
    """

    if count < 8 or count % 2:
        raise ValueError("canary count must be an even integer of at least eight")
    generator = np.random.default_rng(seed)
    flat = generator.standard_normal((count, int(np.prod(sample_shape))))
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    inputs = torch.from_numpy(
        (flat * math.sqrt(flat.shape[1])).reshape((count, *sample_shape))
    ).float()
    targets = torch.from_numpy(
        generator.integers(0, num_classes, size=count).astype(np.int64)
    )
    membership = generator.random(count) < 0.5
    return CanaryDataset(inputs, targets), membership


class CanaryAuditor:
    """Accumulate per-canary release scores across the audited peer's rounds."""

    def __init__(
        self,
        model: nn.Module,
        canaries: CanaryDataset,
        membership: np.ndarray,
        *,
        peer_id: str,
        device: str,
        max_grad_norm: float,
        confidence: float,
        delta: float,
    ) -> None:
        if membership.shape[0] != len(canaries):
            raise ValueError("membership mask must cover every canary")
        self.peer_id = peer_id
        self.device = device
        self.max_grad_norm = float(max_grad_norm)
        self.confidence = float(confidence)
        self.delta = float(delta)
        self.membership = np.asarray(membership, dtype=bool)
        self._model = model.to(device)
        self._inputs = canaries.inputs.to(device)
        self._targets = canaries.targets.to(device)
        self.scores = np.zeros(len(canaries), dtype=np.float64)
        self.observed_rounds = 0

    def _canary_gradient_directions(self, base: torch.Tensor) -> torch.Tensor:
        """Per-canary gradient directions at the current base model.

        One vectorized pass rather than a backward per canary, so the audit's
        cost stops scaling with the canary count.  The concatenation order
        follows ``named_parameters``, matching the flat layout that
        :func:`set_flat_params` and the released displacement use.
        """

        from torch.func import functional_call, grad, vmap

        set_flat_params(self._model, base.to(self.device))
        parameters = {
            name: value.detach()
            for name, value in self._model.named_parameters()
            if value.requires_grad
        }
        buffers = {name: value.detach() for name, value in self._model.named_buffers()}

        def loss(values, inputs, target):
            logits = functional_call(
                self._model, (values, buffers), (inputs.unsqueeze(0),)
            )
            return F.cross_entropy(logits, target.unsqueeze(0))

        per_sample = vmap(grad(loss), in_dims=(None, 0, 0))(
            parameters, self._inputs, self._targets
        )
        gradients = torch.cat(
            [per_sample[name].reshape(self._inputs.shape[0], -1) for name in parameters],
            dim=1,
        )
        norms = gradients.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return gradients / norms

    @torch.no_grad()
    def _project(self, displacement: torch.Tensor, directions: torch.Tensor) -> np.ndarray:
        return (directions @ displacement.to(self.device)).detach().cpu().numpy()

    def observe(self, base: np.ndarray, released: np.ndarray) -> None:
        """Record one round of the audited peer's released displacement."""

        base_tensor = torch.as_tensor(np.asarray(base, dtype=np.float32))
        released_tensor = torch.as_tensor(np.asarray(released, dtype=np.float32))
        directions = self._canary_gradient_directions(base_tensor)
        displacement = (base_tensor - released_tensor).to(self.device)
        self.scores += self._project(displacement, directions).astype(np.float64)
        self.observed_rounds += 1

    def report(self, *, target_epsilon: float) -> dict[str, Any]:
        guesses, correct = guess_membership(self.scores, self.membership)
        lower = epsilon_lower_bound(
            correct=correct,
            guesses=guesses,
            confidence=self.confidence,
            delta=self.delta,
        )
        threshold = minimum_detectable_correct_guesses(
            guesses=guesses, confidence=self.confidence, delta=self.delta
        )
        return {
            "schema": AUDIT_SCHEMA,
            "audited_peer": self.peer_id,
            "auditor_view": "canary_records_base_models_and_all_releases",
            "guessing_rule": "top_half_in_bottom_half_out_no_abstention",
            "canaries": int(self.membership.size),
            "members": int(self.membership.sum()),
            "observed_rounds": int(self.observed_rounds),
            "guesses": int(guesses),
            "correct_guesses": int(correct),
            "confidence": self.confidence,
            "delta": self.delta,
            "empirical_epsilon_lower_bound": lower,
            "target_epsilon": float(target_epsilon),
            "within_declared_budget": lower <= float(target_epsilon),
            # The instrument's resolution, so a null result is readable: any
            # violation smaller than this would have gone unseen regardless.
            "minimum_detectable_correct_guesses": int(threshold),
            "minimum_detectable_advantage": minimum_detectable_advantage(
                guesses=guesses, confidence=self.confidence, delta=self.delta
            ),
            "bound_reference": "steinke_nasr_jagielski_2023_one_run_auditing",
        }


def guess_membership(scores: np.ndarray, membership: np.ndarray) -> tuple[int, int]:
    """Apply the fixed guessing rule and count correct guesses."""

    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(membership, dtype=bool)
    if values.shape != truth.shape or values.size % 2:
        raise ValueError("scores and membership must share an even shape")
    half = values.size // 2
    # Deterministic tie handling: ``argsort`` with a stable kind keeps the
    # canary index order, so an implementation that emits identical scores
    # cannot gain power from an arbitrary permutation.
    order = np.argsort(values, kind="stable")
    guessed = np.zeros(values.size, dtype=bool)
    guessed[order[half:]] = True
    return int(values.size), int((guessed == truth).sum())


def _binomial_tail(correct: int, guesses: int, probability: float) -> float:
    """Return ``P[Binomial(guesses, probability) >= correct]`` exactly."""

    if correct <= 0:
        return 1.0
    if correct > guesses:
        return 0.0
    total = 0.0
    for successes in range(correct, guesses + 1):
        total += math.comb(guesses, successes) * (
            probability**successes
        ) * ((1.0 - probability) ** (guesses - successes))
    return min(1.0, total)


def epsilon_lower_bound(
    *,
    correct: int,
    guesses: int,
    confidence: float,
    delta: float,
    maximum_epsilon: float = 64.0,
) -> float:
    """Invert the one-run auditing tail bound at the requested confidence.

    Returns the smallest ``epsilon`` whose tail probability is not rejected at
    level ``alpha = 1 - confidence``; every smaller ``epsilon`` is excluded by
    the observed number of correct guesses.
    """

    if guesses <= 0:
        raise ValueError("guesses must be positive")
    if not 0 <= correct <= guesses:
        raise ValueError("correct guesses must lie in [0, guesses]")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must lie in (0.5, 1)")
    alpha = (1.0 - confidence) - guesses * float(delta)
    if alpha <= 0.0:
        # The additive delta term already exhausts the error budget; no
        # positive lower bound is certifiable at this confidence level.
        return 0.0

    def tail(epsilon: float) -> float:
        probability = math.exp(epsilon) / (1.0 + math.exp(epsilon))
        return _binomial_tail(correct, guesses, probability)

    if tail(0.0) > alpha:
        return 0.0
    if tail(maximum_epsilon) <= alpha:
        return maximum_epsilon
    low, high = 0.0, maximum_epsilon
    for _ in range(60):
        middle = (low + high) / 2.0
        if tail(middle) > alpha:
            high = middle
        else:
            low = middle
    return float(high)


def minimum_detectable_correct_guesses(
    *, guesses: int, confidence: float, delta: float
) -> int:
    """Fewest correct guesses that certify any leakage at all.

    Below this count the audit cannot distinguish the mechanism from one that
    leaks nothing, whatever the truth is.  Reporting it turns "the audit found
    nothing" from an implied claim into a bounded one.
    """

    for correct in range(guesses // 2, guesses + 1):
        if (
            epsilon_lower_bound(
                correct=correct, guesses=guesses, confidence=confidence, delta=delta
            )
            > 0.0
        ):
            return correct
    return guesses + 1


def minimum_detectable_advantage(
    *, guesses: int, confidence: float, delta: float
) -> float:
    """Smallest member/non-member accuracy above chance the audit can reject.

    This is the instrument's resolution, expressed in the units the guessing
    rule actually operates on.  It depends only on the canary count and the
    confidence level -- not on the run -- so it can be reported next to a null
    result to say how small a violation would still have gone unseen.
    """

    threshold = minimum_detectable_correct_guesses(
        guesses=guesses, confidence=confidence, delta=delta
    )
    if threshold > guesses:
        return float("inf")
    return (threshold - guesses / 2.0) / guesses


@dataclass(frozen=True, slots=True)
class MechanismFault:
    """A deliberate defect used to demonstrate the audit's detection power.

    Both faults keep the accountant reporting the declared schedule while the
    executed mechanism leaks more, so a powerful audit must reject them:

    ``noise_scaled_down``   divides the Gaussian standard deviation by
                            ``factor`` at the declared sensitivity, so the
                            signal-to-noise ratio improves by the full factor;
    ``clipping_disabled``   raises the per-record clipping norm by ``factor``
                            while holding the noise standard deviation at the
                            declared ``sigma * C``.  Raising ``C`` alone would
                            scale signal and noise together and would *not* be
                            a privacy violation, so the noise multiplier is
                            compensated to keep the absolute noise fixed.
                            This is the *weaker* of the two controls: a
                            record's contribution grows only from ``C`` to its
                            own gradient norm, so the gain is capped at
                            ``||g|| / C`` rather than at ``factor``.  Measured
                            canary norms are near 2.1 against ``C = 1``, so an
                            eight-fold ``clipping_disabled`` fault buys roughly
                            2x, against 8x for ``noise_scaled_down``.  It needs
                            correspondingly more evidence to reject.
    """

    kind: str = "none"
    factor: float = 8.0

    def effective_noise_multiplier(self, declared: float) -> float:
        if self.kind == "noise_scaled_down":
            return declared / self.factor
        if self.kind == "clipping_disabled":
            # sigma' * C' = (sigma / factor) * (C * factor) = sigma * C.
            return declared / self.factor
        return declared

    def effective_max_grad_norm(self, declared: float) -> float:
        return declared * self.factor if self.kind == "clipping_disabled" else declared

    @property
    def enabled(self) -> bool:
        return self.kind != "none"


__all__ = [
    "AUDIT_SCHEMA",
    "CanaryAuditor",
    "CanaryDataset",
    "MechanismFault",
    "build_canaries",
    "epsilon_lower_bound",
    "guess_membership",
    "minimum_detectable_advantage",
    "minimum_detectable_correct_guesses",
]
