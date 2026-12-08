"""Deterministic synchronous-churn primitives shared by execution and validation.

The publication runner and the evidence validator must interpret the churn seed
identically.  Keeping the pure schedule generator here prevents a validator
from merely trusting a self-reported online-peer trace.  Byzantine peers are
always online; an offline honest peer retains its previous model, a policy
implemented by the DFL network rather than by this module.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def generate_churn_schedule(
    peers: Sequence[str],
    byzantine: set[str] | frozenset[str],
    rounds: int,
    rate: float,
    mean_outage: int,
    seed: int,
) -> tuple[frozenset[str], ...]:
    """Return the deterministic two-state synchronous online-peer trace.

    ``rate`` is the stationary offline probability for each honest peer and
    ``mean_outage`` is the geometric offline-spell mean.  Initial honest-peer
    states are drawn from the stationary distribution so short publication
    traces do not have a forced all-online warm-up.
    """

    peer_order = tuple(peers)
    if len(peer_order) != len(set(peer_order)) or any(
        not isinstance(peer, str) or not peer for peer in peer_order
    ):
        raise ValueError("peers must be unique non-empty strings")
    byzantine_set = set(byzantine)
    if not byzantine_set <= set(peer_order):
        raise ValueError("Byzantine peers must belong to the declared peer set")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")
    if not np.isfinite(rate) or not 0.0 <= float(rate) < 1.0:
        raise ValueError("churn rate must lie in [0, 1)")
    if isinstance(mean_outage, bool) or not isinstance(mean_outage, int) or mean_outage <= 0:
        raise ValueError("mean outage must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("churn seed must be a non-negative integer")

    rate = float(rate)
    if rate <= 0:
        return tuple(frozenset(peer_order) for _ in range(rounds))
    rng = np.random.default_rng(int(seed))
    recover_probability = min(1.0, 1.0 / float(mean_outage))
    onset_probability = rate * recover_probability / max(1.0 - rate, 1e-12)
    if onset_probability > 1.0:
        raise ValueError(
            "requested churn rate and mean outage cannot be represented by a "
            "two-state Markov process"
        )
    offline = {
        peer: bool(rng.random() < rate)
        for peer in peer_order
        if peer not in byzantine_set
    }
    schedule: list[frozenset[str]] = []
    for _round in range(rounds):
        online = set(byzantine_set)
        for peer in peer_order:
            if peer not in byzantine_set and not offline[peer]:
                online.add(peer)
        schedule.append(frozenset(online))
        for peer in offline:
            if offline[peer]:
                if rng.random() < recover_probability:
                    offline[peer] = False
            elif rng.random() < onset_probability:
                offline[peer] = True
    return tuple(schedule)


def churn_recovery(
    schedule: Sequence[frozenset[str]],
    honest: Sequence[str],
    node_accuracy_curves: Mapping[str, list[tuple[int, float]]],
) -> tuple[float | None, int, int]:
    """Measure per-peer recovery and retain right-censored outage episodes."""

    recovered: list[int] = []
    censored = 0
    episode_count = 0
    for peer in honest:
        curve = node_accuracy_curves.get(peer, [])
        episodes: list[tuple[int, int | None]] = []
        start: int | None = None
        for round_index, online in enumerate(schedule):
            is_offline = peer not in online
            if is_offline and start is None:
                start = round_index
            elif not is_offline and start is not None:
                episodes.append((start, round_index))
                start = None
        if start is not None:
            episodes.append((start, None))
        episode_count += len(episodes)
        for onset, first_online in episodes:
            prior = [value for point, value in curve if point <= onset]
            if not prior or first_online is None:
                censored += 1
                continue
            baseline = prior[-1]
            eligible = [
                point
                for point, value in curve
                if point >= first_online + 1 and value >= baseline
            ]
            if eligible:
                recovered.append(int(eligible[0] - (first_online + 1)))
            else:
                censored += 1
    mean = float(np.mean(recovered)) if recovered else None
    return mean, episode_count, censored


__all__ = ["churn_recovery", "generate_churn_schedule"]
