"""Neighbor-only mixing rules for synchronous decentralized learning.

The rules in this module operate on a peer's locally trained candidate and the
directed messages received from its graph neighbors.  None of them has access
to a global model or to non-neighbor candidates.

Reference boundaries
--------------------
``BridgeTrimmedRule`` implements BRIDGE-T screening (Fang, Yang, and Bajwa,
2022, Eq. 7--10): trim ``b`` largest and smallest *neighbor* values in each
coordinate, then average the survivors with the local candidate.

``ClippedGossipRule`` implements the self-centered ClippedGossip update (He,
Karimireddy, and Jaggi, 2023).  With an explicit radius it is the specified
update.  Its optional adaptive radius follows the final paper's empirical
close-neighbor equation, with a deterministic maximal complete-prefix
resolution of the paper's underspecified weighted-set boundary.  It is not the
paper's oracle theoretical radius and does not import the paper's theorem.

``CshePracticalRule`` preserves the distinct practical CShe rule published in
the later CS+-RG authors' code.  It exists only for numeric conformance and is
not registered as a publication-facing Bydef algorithm.

``CsPlusRgRule`` implements the F-RG difference update with the CS+ adaptive
threshold of Gaucher, Dieuleveut, and Hendrikx (2025).  An integer neighbor
budget is conservatively converted to the sum of the largest ``b`` incident
weights.  This is a documented weighted specialization, not a claim of source
implementation equivalence.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from .messages import MessageValidationError, PeerMessage, vector_hash


def _readonly_vector(value: np.ndarray, *, field_name: str = "vector") -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{field_name} must be a non-empty one-dimensional vector")
    if array.dtype.kind != "f" or array.dtype.itemsize not in (4, 8):
        raise ValueError(f"{field_name} dtype must be float32 or float64")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field_name} must contain only finite values")
    dtype = np.dtype(f"<f{array.dtype.itemsize}")
    immutable = np.frombuffer(np.ascontiguousarray(array, dtype=dtype).tobytes(), dtype=dtype)
    return immutable


def _metadata(value: Mapping[str, Any]) -> Mapping[str, str | int | float | bool | None]:
    safe: dict[str, str | int | float | bool | None] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, (str, int, float, bool, type(None))):
            raise ValueError("mix metadata may contain only scalar JSON values")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("mix metadata floats must be finite")
        safe[key] = item
    return MappingProxyType(safe)


class _ValidatedInbox(tuple[PeerMessage, ...]):
    """Private marker for messages validated while entering a peer inbox."""

    def __new__(cls, messages: Sequence[PeerMessage]) -> "_ValidatedInbox":
        return super().__new__(cls, tuple(messages))


@dataclass(frozen=True, slots=True)
class NeighborContext:
    """Validated input available to one peer's neighbor rule."""

    peer_id: str
    self_candidate: np.ndarray
    messages: tuple[PeerMessage, ...]
    neighbors: tuple[str, ...]
    weights: Mapping[str, float]
    byzantine_budget: int = 0
    gossip_step: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.peer_id, str) or not self.peer_id:
            raise ValueError("peer_id must be a non-empty string")
        candidate = _readonly_vector(self.self_candidate, field_name="self_candidate")
        raw_neighbors = tuple(self.neighbors)
        if any(not isinstance(peer, str) or not peer for peer in raw_neighbors):
            raise ValueError("neighbor identities must be non-empty strings")
        neighbors = tuple(sorted(raw_neighbors))
        if len(neighbors) != len(set(neighbors)) or self.peer_id in neighbors:
            raise ValueError("neighbors must be unique and exclude the local peer")
        if isinstance(self.byzantine_budget, bool) or not isinstance(self.byzantine_budget, int):
            raise ValueError("byzantine_budget must be an integer")
        if not 0 <= self.byzantine_budget <= len(neighbors):
            raise ValueError("byzantine_budget must be between zero and the neighbor count")
        if not math.isfinite(self.gossip_step) or not 0 < self.gossip_step <= 1:
            raise ValueError("gossip_step must be in (0, 1]")

        expected_weights = {self.peer_id, *neighbors}
        if set(self.weights) != expected_weights:
            raise ValueError("weights must contain exactly the local peer and every neighbor")
        weights = {peer: float(weight) for peer, weight in self.weights.items()}
        if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
            raise ValueError("mixing weights must be finite and non-negative")
        if not math.isclose(sum(weights.values()), 1.0, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("mixing weights must sum to one")

        messages_already_validated = isinstance(self.messages, _ValidatedInbox)
        raw_messages = tuple(self.messages)
        if any(not isinstance(message, PeerMessage) for message in raw_messages):
            raise TypeError("messages must contain only PeerMessage values")
        messages = tuple(sorted(raw_messages, key=lambda message: message.sender))
        senders: set[str] = set()
        for message in messages:
            if not messages_already_validated:
                message.validate()
            if message.recipient != self.peer_id:
                raise MessageValidationError("message recipient does not match context peer")
            if message.sender not in neighbors:
                raise MessageValidationError("message sender is not a graph neighbor")
            if message.sender in senders:
                raise MessageValidationError("duplicate message from neighbor")
            if message.dimension != candidate.size:
                raise MessageValidationError("message dimension does not match local candidate")
            if message.dtype != candidate.dtype.str:
                raise MessageValidationError("message dtype does not match local candidate")
            senders.add(message.sender)

        object.__setattr__(self, "self_candidate", candidate)
        object.__setattr__(self, "neighbors", neighbors)
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "weights", MappingProxyType(weights))

    @property
    def received_senders(self) -> tuple[str, ...]:
        return tuple(message.sender for message in self.messages)

    @property
    def missing_senders(self) -> tuple[str, ...]:
        received = set(self.received_senders)
        return tuple(peer for peer in self.neighbors if peer not in received)

    @property
    def effective_self_weight(self) -> float:
        """Local weight after the required missing-neighbor-to-self transfer."""

        return self.weights[self.peer_id] + sum(self.weights[peer] for peer in self.missing_senders)

    def candidate_for(self, peer: str) -> np.ndarray:
        if peer == self.peer_id or peer in self.missing_senders:
            return self.self_candidate
        for message in self.messages:
            if message.sender == peer:
                return message.candidate
        raise KeyError(peer)


@dataclass(frozen=True, slots=True)
class NeighborMixResult:
    """One peer's next candidate and scalar-only provenance."""

    candidate: np.ndarray
    used_senders: tuple[str, ...] = ()
    dropped_senders: tuple[str, ...] = ()
    missing_senders: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    _candidate_hash: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        candidate = _readonly_vector(self.candidate, field_name="mixed candidate")
        object.__setattr__(self, "candidate", candidate)
        object.__setattr__(self, "used_senders", tuple(sorted(self.used_senders)))
        object.__setattr__(self, "dropped_senders", tuple(sorted(self.dropped_senders)))
        object.__setattr__(self, "missing_senders", tuple(sorted(self.missing_senders)))
        object.__setattr__(self, "metadata", _metadata(self.metadata))
        object.__setattr__(self, "_candidate_hash", vector_hash(candidate))

    @property
    def candidate_hash(self) -> str:
        return self._candidate_hash


class NeighborRule(ABC):
    """Transport-independent rule for one peer's neighbor mixing step."""

    name: str

    @abstractmethod
    def mix(self, context: NeighborContext) -> NeighborMixResult:
        raise NotImplementedError

    @staticmethod
    def _result(
        context: NeighborContext,
        candidate: np.ndarray,
        *,
        used: Sequence[str] | None = None,
        dropped: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> NeighborMixResult:
        return NeighborMixResult(
            candidate=candidate,
            used_senders=tuple(context.received_senders if used is None else used),
            dropped_senders=tuple(dropped),
            missing_senders=context.missing_senders,
            metadata={} if metadata is None else metadata,
        )


class LocalSgdRule(NeighborRule):
    """Diagnostic: retain the local training candidate without gossip."""

    name = "local_sgd"

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        return self._result(
            context,
            context.self_candidate,
            used=(),
            dropped=context.received_senders,
            metadata={"effective_self_weight": 1.0},
        )


class DpsgdRule(NeighborRule):
    """Ordinary weighted D-PSGD/Metropolis gossip."""

    name = "dpsgd"

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        # Difference form is algebraically the same as weighted averaging and
        # preserves an identical-candidate fixed point bit-for-bit.
        output = np.array(context.self_candidate, copy=True)
        for message in context.messages:
            output += context.gossip_step * context.weights[message.sender] * (
                message.candidate - context.self_candidate
            )
        return self._result(
            context,
            output,
            metadata={
                "effective_self_weight": context.effective_self_weight,
                "gossip_step": context.gossip_step,
            },
        )


MetropolisRule = DpsgdRule


def _clip(vector: np.ndarray, radius: float) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        norm = float(np.linalg.norm(vector))
    if norm == 0.0 or norm <= radius:
        return vector
    if not math.isfinite(norm):
        # A finite float32 vector can have an infinite float32 sum of squares.
        # Recompute only that exceptional path in a wider working dtype.  This
        # retains the ordinary fast path (and its dtype/rounding) while making
        # clipping total for every finite protocol vector.
        if not np.all(np.isfinite(vector)):
            raise ValueError("clip input must contain only finite values")
        work_dtype = np.float64 if vector.dtype.itemsize == 4 else np.longdouble
        work = np.asarray(vector, dtype=work_dtype)
        scale = np.max(np.abs(work))
        stable_norm = scale * np.sqrt(np.sum(np.square(work / scale), dtype=work_dtype))
        clipped = work * (work_dtype(radius) / stable_norm)
        return np.asarray(clipped, dtype=vector.dtype)
    return vector * (radius / norm)


def _wide_clipped_difference(
    candidate: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Subtract and clip in a dtype that cannot overflow finite inputs.

    Float32 subtraction can overflow before :func:`_clip` sees the vector
    (for example, ``finfo.max - -finfo.max``).  Float64 is sufficient for all
    finite float32 inputs; the host's extended ``longdouble`` similarly keeps
    the float64 exceptional path representable.  A scaled norm avoids overflow
    in the subsequent sum of squares.
    """

    work_dtype = np.float64 if candidate.dtype.itemsize == 4 else np.longdouble
    left = np.asarray(candidate, dtype=work_dtype)
    right = np.asarray(center, dtype=work_dtype)
    difference = left - right
    if not math.isfinite(radius):
        return difference
    scale = np.max(np.abs(difference))
    if scale == 0:
        return difference
    norm = scale * np.sqrt(
        np.sum(np.square(difference / scale), dtype=work_dtype)
    )
    if norm <= radius:
        return difference
    return difference * (work_dtype(radius) / norm)


class FixedRadiusClippingRule(NeighborRule):
    """Self-centered weighted clipping with a fixed, auditable radius."""

    name = "fixed_radius_clipping"

    def __init__(self, radius: float) -> None:
        self.radius = float(radius)
        if not math.isfinite(self.radius) or self.radius < 0:
            raise ValueError("radius must be finite and non-negative")

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        # A declared zero-fault budget must recover ordinary weighted gossip;
        # clipping remains active only in the robust (positive-budget) mode.
        effective_radius = math.inf if context.byzantine_budget == 0 else self.radius
        output = np.array(context.self_candidate, copy=True)
        maximum = 0.0
        ordinary_safe = True
        with np.errstate(over="ignore", invalid="ignore"):
            for message in context.messages:
                difference = message.candidate - context.self_candidate
                if not np.all(np.isfinite(difference)):
                    ordinary_safe = False
                    break
                contribution = context.weights[message.sender] * _clip(
                    difference, effective_radius
                )
                output += context.gossip_step * contribution
                edge_norm = float(np.linalg.norm(context.gossip_step * contribution))
                if not np.all(np.isfinite(output)) or not math.isfinite(edge_norm):
                    ordinary_safe = False
                    break
                maximum = max(maximum, edge_norm)

        if not ordinary_safe:
            # Restart the complete sum so a dangerous message cannot combine
            # with a partially rounded/overflowed float32 accumulator.
            work_dtype = (
                np.float64
                if context.self_candidate.dtype.itemsize == 4
                else np.longdouble
            )
            output_wide = np.asarray(context.self_candidate, dtype=work_dtype).copy()
            maximum = 0.0
            for message in context.messages:
                clipped = _wide_clipped_difference(
                    message.candidate,
                    context.self_candidate,
                    effective_radius,
                )
                contribution = work_dtype(context.weights[message.sender]) * clipped
                weighted = work_dtype(context.gossip_step) * contribution
                output_wide += weighted
                scale = np.max(np.abs(weighted))
                edge_norm = (
                    work_dtype(0)
                    if scale == 0
                    else scale
                    * np.sqrt(
                        np.sum(np.square(weighted / scale), dtype=work_dtype)
                    )
                )
                maximum = max(maximum, float(edge_norm))

            dtype_limit = work_dtype(np.finfo(context.self_candidate.dtype).max)
            output_wide = np.clip(output_wide, -dtype_limit, dtype_limit)
            output = np.asarray(output_wide, dtype=context.self_candidate.dtype)
            if not np.all(np.isfinite(output)):
                raise FloatingPointError("fixed-radius mixing produced a non-finite model")
        return self._result(
            context,
            output,
            metadata={
                "radius": self.radius,
                "radius_source": (
                    "no_byzantine_reduction"
                    if context.byzantine_budget == 0
                    else "configured"
                ),
                "max_weighted_contribution": maximum,
                "gossip_step": context.gossip_step,
            },
        )


class BridgeTrimmedRule(NeighborRule):
    """BRIDGE-T coordinate screening with missing peers replaced by self."""

    name = "bridge_trimmed"

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        budget = context.byzantine_budget
        degree = len(context.neighbors)
        if degree < 2 * budget + 1:
            raise ValueError("BRIDGE-T requires at least 2b+1 graph neighbors")
        neighbor_values = np.stack([context.candidate_for(peer) for peer in context.neighbors], axis=0)
        sorted_values = np.sort(neighbor_values, axis=0)
        survivors = sorted_values[budget : degree - budget] if budget else sorted_values
        output = (survivors.sum(axis=0) + context.self_candidate) / (survivors.shape[0] + 1)
        return self._result(
            context,
            output,
            metadata={
                "trimmed_each_side": budget,
                "surviving_neighbor_values_per_coordinate": int(survivors.shape[0]),
                "missing_replaced_by_self": bool(context.missing_senders),
            },
        )


class ClippedGossipRule(NeighborRule):
    """ClippedGossip with an explicit or final-paper adaptive radius.

    The final paper describes a closest-neighbor set whose weight does not
    exceed the presumed honest mass, but its displayed ``argmin`` does not
    constrain that set to be maximal (the empty set would otherwise win).
    Bydef resolves that ambiguity as the maximal complete prefix after sorting
    by ``(distance, peer_id)``.  Exact cumulative-weight boundaries are
    included and an edge that overshoots the target is excluded without a
    fractional contribution.  The integer neighbor budget is conservatively
    converted to the sum of the largest incident edge weights.  The prefix
    target is the final paper's literal ``1 - delta_max`` row mass even though
    the selected set ranges only over neighbors and the row has nonzero self
    weight.
    """

    name = "clipped_gossip"

    def __init__(self, radius: float | None = None) -> None:
        if radius is not None and (not math.isfinite(radius) or radius < 0):
            raise ValueError("radius must be finite and non-negative")
        self.radius = None if radius is None else float(radius)

    def _radius(
        self, context: NeighborContext
    ) -> tuple[float, str, float, float]:
        if context.byzantine_budget == 0:
            return math.inf, "no_byzantine_reduction", 0.0, float(
                sum(context.weights[peer] for peer in context.neighbors)
            )
        if self.radius is not None:
            incident = sorted(
                (context.weights[peer] for peer in context.neighbors), reverse=True
            )
            bad_weight = float(sum(incident[: context.byzantine_budget]))
            return self.radius, "explicit", bad_weight, 0.0
        differences: list[tuple[float, str, np.ndarray]] = []
        for peer in context.neighbors:
            difference = context.candidate_for(peer) - context.self_candidate
            differences.append((float(np.linalg.norm(difference)), peer, difference))
        incident = sorted((context.weights[peer] for peer in context.neighbors), reverse=True)
        bad_weight = float(sum(incident[: context.byzantine_budget]))
        if bad_weight <= 0:
            return math.inf, "zero_byzantine_edge_weight", 0.0, float(sum(incident))
        # NeighborContext validates a stochastic row.  The final arXiv-v2
        # adaptive equation constrains S_i (a subset of neighbors) by
        # sum_{j in S_i} W_ij <= 1 - delta_max.  Do not subtract W_ii here.
        target = 1.0 - bad_weight
        # The final paper's empirical radius is the square root of the weighted
        # squared norms in the closest complete prefix.  Unlike the later CShe
        # implementation below, it does not divide this sum by bad_weight.
        cumulative = 0.0
        weighted_sq = 0.0
        for _, peer, difference in sorted(differences, key=lambda item: (item[0], item[1])):
            weight = context.weights[peer]
            next_cumulative = cumulative + weight
            # The paper uses a <= mass constraint.  Include an exact boundary,
            # but stop before the first complete edge that would overshoot it.
            if next_cumulative > target and not math.isclose(
                next_cumulative, target, rel_tol=1e-10, abs_tol=1e-12
            ):
                break
            cumulative = next_cumulative
            weighted_sq += weight * float(np.dot(difference, difference))
        return (
            math.sqrt(max(0.0, weighted_sq)),
            "he_v2_adaptive_complete_prefix",
            bad_weight,
            cumulative,
        )

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        radius, source, bad_weight, retained_weight = self._radius(context)
        output = np.array(context.self_candidate, copy=True)
        maximum = 0.0
        for message in context.messages:
            contribution = context.weights[message.sender] * _clip(
                message.candidate - context.self_candidate, radius
            )
            output += context.gossip_step * contribution
            maximum = max(maximum, float(np.linalg.norm(context.gossip_step * contribution)))
        rendered_radius = (
            radius
            if math.isfinite(radius)
            else float(np.finfo(context.self_candidate.dtype).max)
        )
        return self._result(
            context,
            output,
            metadata={
                "radius": rendered_radius,
                "radius_source": source,
                "byzantine_edge_weight_budget": bad_weight,
                "adaptive_target_edge_weight": (
                    1.0 - bad_weight
                    if source == "he_v2_adaptive_complete_prefix"
                    else None
                ),
                "adaptive_retained_edge_weight": retained_weight,
                "adaptive_boundary_inclusive": True,
                "max_weighted_contribution": maximum,
                "gossip_step": context.gossip_step,
            },
        )


class CshePracticalRule(NeighborRule):
    """Later CShe practical heuristic retained only for source conformance.

    This rule mirrors ``CShe_RG`` in the pinned Gaucher et al. repository: it
    excludes the searchsorted boundary and divides the retained weighted
    squared norm by the Byzantine edge-weight budget.  Those mechanics differ
    from the final ClippedGossip paper's adaptive equation, so this class is
    deliberately absent from :func:`get_neighbor_rule`.
    """

    name = "cshe_practical"

    def _radius(self, context: NeighborContext) -> tuple[float, float, float]:
        if context.byzantine_budget == 0:
            return math.inf, 0.0, float(
                sum(context.weights[peer] for peer in context.neighbors)
            )
        differences = sorted(
            (
                (
                    float(np.linalg.norm(context.candidate_for(peer) - context.self_candidate)),
                    peer,
                    context.candidate_for(peer) - context.self_candidate,
                )
                for peer in context.neighbors
            ),
            key=lambda item: (item[0], item[1]),
        )
        incident = sorted(
            (context.weights[peer] for peer in context.neighbors), reverse=True
        )
        bad_weight = float(sum(incident[: context.byzantine_budget]))
        if bad_weight <= 0:
            return math.inf, 0.0, float(sum(incident))
        target = float(sum(incident)) - bad_weight
        cumulative = 0.0
        weighted_sq = 0.0
        for _, peer, difference in differences:
            weight = context.weights[peer]
            # torch.searchsorted followed by [:idx] excludes both an exact
            # boundary and the first edge that overshoots it.
            if cumulative + weight >= target - 1e-12:
                break
            cumulative += weight
            weighted_sq += weight * float(np.dot(difference, difference))
        return math.sqrt(max(0.0, weighted_sq / bad_weight)), bad_weight, cumulative

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        radius, bad_weight, retained_weight = self._radius(context)
        output = np.array(context.self_candidate, copy=True)
        maximum = 0.0
        for message in context.messages:
            contribution = context.weights[message.sender] * _clip(
                message.candidate - context.self_candidate, radius
            )
            output += context.gossip_step * contribution
            maximum = max(
                maximum, float(np.linalg.norm(context.gossip_step * contribution))
            )
        rendered_radius = (
            radius
            if math.isfinite(radius)
            else float(np.finfo(context.self_candidate.dtype).max)
        )
        return self._result(
            context,
            output,
            metadata={
                "radius": rendered_radius,
                "radius_source": "gaucher_cshe_practical",
                "byzantine_edge_weight_budget": bad_weight,
                "adaptive_retained_edge_weight": retained_weight,
                "adaptive_boundary_inclusive": False,
                "max_weighted_contribution": maximum,
                "gossip_step": context.gossip_step,
            },
        )


class NnaRule(NeighborRule):
    """Weighted nearest-neighbor robust gossip with a fractional boundary.

    The closest incident differences retain total weight ``total-bad_weight``;
    if the target crosses an edge weight, only the required fraction is kept.
    Removed weight remains implicitly on the local candidate.  Consequently,
    budget zero reduces exactly to ordinary weighted gossip.  This is Bydef's
    deterministic weighted specialization; it is not labeled as an oracle for
    any third-party NNA implementation.
    """

    name = "nna"

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        budget = context.byzantine_budget
        ranked: list[tuple[float, str, np.ndarray]] = []
        for peer in context.neighbors:
            candidate = context.candidate_for(peer)
            ranked.append((float(np.linalg.norm(candidate - context.self_candidate)), peer, candidate))
        ranked.sort(key=lambda item: (item[0], item[1]))
        incident_weights = sorted((context.weights[peer] for peer in context.neighbors), reverse=True)
        bad_weight = float(sum(incident_weights[:budget]))
        target = float(sum(incident_weights)) - bad_weight
        retained = 0.0
        robust_difference = np.zeros_like(context.self_candidate)
        used: list[str] = []
        dropped: list[str] = []
        for _, peer, candidate in ranked:
            take = min(context.weights[peer], max(0.0, target - retained))
            if take > 0:
                robust_difference += take * (context.self_candidate - candidate)
                retained += take
                if peer in context.received_senders:
                    used.append(peer)
            elif peer in context.received_senders:
                dropped.append(peer)
        output = context.self_candidate - context.gossip_step * robust_difference
        return self._result(
            context,
            output,
            used=used,
            dropped=dropped,
            metadata={
                "filtered_farthest_budget": budget,
                "byzantine_edge_weight_budget": bad_weight,
                "retained_edge_weight": retained,
                "fractional_boundary": True,
                "gossip_step": context.gossip_step,
            },
        )


class CsPlusRgRule(NeighborRule):
    """CS+-RG robust difference gossip with a conservative weight budget."""

    name = "csplus_rg"

    def _threshold(self, context: NeighborContext) -> tuple[float, float]:
        budget = context.byzantine_budget
        if budget == 0:
            return math.inf, 0.0
        incident_weights = sorted((context.weights[peer] for peer in context.neighbors), reverse=True)
        bad_weight = float(sum(incident_weights[:budget]))
        total_incident = float(sum(incident_weights))
        target = total_incident - 2.0 * bad_weight
        if target < -1e-12:
            raise ValueError("CS+-RG requires twice the Byzantine edge-weight budget to fit incident mass")
        ranked = sorted(
            (
                (float(np.linalg.norm(context.self_candidate - context.candidate_for(peer))), peer)
                for peer in context.neighbors
            ),
            key=lambda item: (item[0], item[1]),
        )
        cumulative = 0.0
        previous_norm = 0.0
        for norm, peer in ranked:
            weight = context.weights[peer]
            if weight <= 0:
                continue
            next_cumulative = cumulative + weight
            # Mirror the primary code's searchsorted boundary: an exact match
            # uses the current distance, while an overshoot uses the previous
            # distance.  A first-edge overshoot therefore clips to zero.
            if next_cumulative > target + 1e-12:
                return previous_norm, bad_weight
            cumulative = next_cumulative
            previous_norm = norm
            if math.isclose(cumulative, target, rel_tol=1e-12, abs_tol=1e-12):
                return norm, bad_weight
        return previous_norm, bad_weight

    def mix(self, context: NeighborContext) -> NeighborMixResult:
        threshold, bad_weight = self._threshold(context)
        robust_difference = np.zeros_like(context.self_candidate)
        for message in context.messages:
            difference = context.self_candidate - message.candidate
            robust_difference += context.weights[message.sender] * _clip(difference, threshold)
        output = context.self_candidate - context.gossip_step * robust_difference
        rendered_threshold = (
            threshold if math.isfinite(threshold) else float(np.finfo(context.self_candidate.dtype).max)
        )
        return self._result(
            context,
            output,
            metadata={
                "threshold": rendered_threshold,
                "byzantine_edge_weight_budget": bad_weight,
                "threshold_source": "csplus_weight_quantile",
                "gossip_step": context.gossip_step,
            },
        )


def get_neighbor_rule(name: str, **kwargs: Any) -> NeighborRule:
    """Construct a neighbor rule from the publication-facing algorithm name."""

    normalized = name.strip().lower().replace("-", "_")
    if normalized == "local_sgd":
        return LocalSgdRule()
    if normalized in {"dpsgd", "metropolis"}:
        return DpsgdRule()
    if normalized in {"fixed_radius_clipping", "fixed_clip"}:
        return FixedRadiusClippingRule(**kwargs)
    if normalized in {"bridge_trimmed", "bridge"}:
        return BridgeTrimmedRule()
    if normalized == "clipped_gossip":
        return ClippedGossipRule(**kwargs)
    if normalized == "nna":
        return NnaRule()
    if normalized in {"csplus_rg", "cs+_rg"}:
        return CsPlusRgRule()
    raise ValueError(f"unknown DFL neighbor rule '{name}'")
