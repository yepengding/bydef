"""The Bydef noise-calibrated radius and its Byzantine influence bound."""

from __future__ import annotations

import math


def bydef_radius(
    *,
    kappa: float,
    eta: float,
    max_grad_norm: float,
    noise_multiplier: float,
    dimension: int,
    expected_batch_size: int = 64,
) -> float:
    """Return ``tau = kappa eta C sigma sqrt(d) / expected_batch_size``."""

    values = (kappa, eta, max_grad_norm, noise_multiplier)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("kappa, eta, C, and sigma must be finite and positive")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("dimension must be a positive integer")
    if (
        isinstance(expected_batch_size, bool)
        or not isinstance(expected_batch_size, int)
        or expected_batch_size <= 0
    ):
        raise ValueError("expected_batch_size must be a positive integer")
    return (
        float(kappa)
        * float(eta)
        * float(max_grad_norm)
        * float(noise_multiplier)
        * math.sqrt(dimension)
        / expected_batch_size
    )


def byzantine_influence_bound(
    *,
    tau: float,
    gossip_relaxation: float,
    byzantine_weight: float,
    two_message_sets: bool = False,
) -> float:
    """Bound one Byzantine message set, or twice it for two arbitrary sets.

    ``gossip_relaxation`` is the mixing step ``gamma`` in
    ``x <- y + gamma * sum_j W_ij clip_tau(y_j - y)``.  It is *not* the local
    learning rate: the local optimizer has already been applied when mixing
    runs, and conflating the two would misstate the bound by a factor of eta.
    """

    if not math.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    if not math.isfinite(gossip_relaxation) or gossip_relaxation <= 0:
        raise ValueError("gossip_relaxation must be finite and positive")
    if not math.isfinite(byzantine_weight) or not 0 <= byzantine_weight <= 1:
        raise ValueError("byzantine_weight must lie in [0, 1]")
    multiplier = 2.0 if two_message_sets else 1.0
    return multiplier * gossip_relaxation * tau * byzantine_weight


def bound_to_noise_ratio(
    *, kappa: float, gossip_relaxation: float, byzantine_weight: float
) -> float:
    """Return the privacy-invariant robustness ratio ``kappa*gamma*sum W_ij``.

    Dividing the Proposition 1 bound by the expected magnitude of one honest
    peer's per-step privacy noise cancels ``eta``, ``C``, ``sigma``, ``d`` and
    ``B``, so the adversary's reach relative to the noise the honest peers
    already absorb does not move with the privacy budget.  Measuring this
    quantity across ``epsilon`` levels turns Proposition 2 into a checkable
    per-run fact.
    """

    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive")
    if not math.isfinite(gossip_relaxation) or gossip_relaxation <= 0:
        raise ValueError("gossip_relaxation must be finite and positive")
    if not math.isfinite(byzantine_weight) or not 0 <= byzantine_weight <= 1:
        raise ValueError("byzantine_weight must lie in [0, 1]")
    return kappa * gossip_relaxation * byzantine_weight


__all__ = ["bound_to_noise_ratio", "bydef_radius", "byzantine_influence_bound"]
