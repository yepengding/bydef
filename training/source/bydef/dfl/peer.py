"""Per-peer state machine for synchronous decentralized learning."""

from __future__ import annotations

from enum import Enum
import math
import time
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np

from .messages import (
    MessageValidationError,
    PeerMessage,
    _CandidatePayload,
    vector_hash,
)
from .auth import Ed25519Identity, MembershipRegistry
from .mixing import (
    NeighborContext,
    NeighborMixResult,
    NeighborRule,
    _readonly_vector,
    _ValidatedInbox,
)


LocalStep = Callable[[np.ndarray, str, int], np.ndarray]


class PeerStateError(RuntimeError):
    """Raised when train/receive/finalize is invoked out of phase."""


class PeerPhase(str, Enum):
    READY = "ready"
    TRAINED = "trained"
    RECEIVING = "receiving"


class DflPeer:
    """A peer that owns one persistent model and talks only to its neighbors.

    The scheduler may invoke methods on this object, but it does not perform
    model aggregation.  A round is strictly ``train -> receive* -> finalize``.
    Local training is represented by a callback so this core remains agnostic
    to PyTorch, datasets, and the experiment harness.
    """

    def __init__(
        self,
        peer_id: str,
        run_id: str,
        initial_model: np.ndarray,
        neighbors: tuple[str, ...] | list[str],
        weights: Mapping[str, float],
        rule: NeighborRule,
        byzantine_budget: int = 0,
        gossip_step: float = 1.0,
        train_step: LocalStep | None = None,
        signing_identity: Ed25519Identity | None = None,
        membership: MembershipRegistry | None = None,
    ) -> None:
        if not isinstance(peer_id, str) or not peer_id:
            raise ValueError("peer_id must be a non-empty string")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(rule, NeighborRule):
            raise TypeError("rule must implement NeighborRule")
        raw_neighbors = tuple(neighbors)
        if any(not isinstance(peer, str) or not peer for peer in raw_neighbors):
            raise ValueError("neighbor identities must be non-empty strings")
        neighbor_tuple = tuple(sorted(raw_neighbors))
        if len(neighbor_tuple) != len(set(neighbor_tuple)) or peer_id in neighbor_tuple:
            raise ValueError("neighbors must be unique and exclude the local peer")
        expected = {peer_id, *neighbor_tuple}
        if set(weights) != expected:
            raise ValueError("weights must contain exactly the local peer and every neighbor")
        normalized_weights = {identity: float(weight) for identity, weight in weights.items()}
        if any(not math.isfinite(weight) or weight < 0 for weight in normalized_weights.values()):
            raise ValueError("weights must be finite and non-negative")
        if not math.isclose(sum(normalized_weights.values()), 1.0, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("weights must sum to one")
        if isinstance(byzantine_budget, bool) or not isinstance(byzantine_budget, int):
            raise ValueError("byzantine_budget must be an integer")
        if not 0 <= byzantine_budget <= len(neighbor_tuple):
            raise ValueError("byzantine_budget must be between zero and the neighbor count")
        if not math.isfinite(gossip_step) or not 0 < gossip_step <= 1:
            raise ValueError("gossip_step must be in (0, 1]")
        model = _readonly_vector(initial_model, field_name="initial_model")
        if (signing_identity is None) != (membership is None):
            raise ValueError("signing identity and membership must be configured together")
        if signing_identity is not None:
            if signing_identity.peer_id != peer_id:
                raise ValueError("signing identity does not belong to this peer")
            if membership.key_id(peer_id) != signing_identity.key_id:
                raise ValueError("signing identity is not the registered membership key")

        self.peer_id = peer_id
        self.run_id = run_id
        self.neighbors = neighbor_tuple
        self.weights = MappingProxyType(normalized_weights)
        self.rule = rule
        self.byzantine_budget = byzantine_budget
        self.gossip_step = float(gossip_step)
        self._train_step = train_step
        self._signing_identity = signing_identity
        self._membership = membership
        self._model = model
        self._model_hash = vector_hash(model)
        self._phase = PeerPhase.READY
        self._last_round = -1
        self._active_round: int | None = None
        self._base_hash: str | None = None
        self._candidate: np.ndarray | None = None
        self._candidate_hash: str | None = None
        self._candidate_payload: _CandidatePayload | None = None
        self._inbox: dict[str, PeerMessage] = {}
        self._signing_time_ns = 0
        self._verification_time_ns = 0

    @property
    def signing_time_ns(self) -> int:
        return self._signing_time_ns

    @property
    def verification_time_ns(self) -> int:
        return self._verification_time_ns

    @property
    def phase(self) -> PeerPhase:
        return self._phase

    @property
    def last_round(self) -> int:
        return self._last_round

    @property
    def active_round(self) -> int | None:
        return self._active_round

    @property
    def model(self) -> np.ndarray:
        """Return a read-only snapshot of this peer's model (never a global model)."""

        return self._model

    @property
    def model_hash(self) -> str:
        return self._model_hash

    @property
    def base_hash(self) -> str:
        if self._base_hash is None:
            raise PeerStateError("peer has not trained in an active round")
        return self._base_hash

    @property
    def candidate_hash(self) -> str:
        if self._candidate_hash is None:
            raise PeerStateError("peer has not trained in an active round")
        return self._candidate_hash

    def train(self, round_index: int, local_step: LocalStep | None = None) -> str:
        """Compute this round's local candidate and return its model hash."""

        if self._phase is not PeerPhase.READY:
            raise PeerStateError(f"cannot train while peer is in {self._phase.value} phase")
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
            raise ValueError("round_index must be a non-negative integer")
        if round_index <= self._last_round:
            raise PeerStateError("round_index must be greater than the peer's last completed round")
        step = local_step if local_step is not None else self._train_step
        base = np.array(self._model, copy=True)
        candidate_value = base if step is None else step(base, self.peer_id, round_index)
        payload = _CandidatePayload.from_candidate(candidate_value)
        candidate = payload.candidate
        if candidate.shape != self._model.shape:
            raise ValueError("local training candidate dimension changed")
        if candidate.dtype != self._model.dtype:
            raise ValueError("local training candidate dtype changed")

        self._active_round = round_index
        self._base_hash = self._model_hash
        self._candidate = candidate
        self._candidate_hash = payload.payload_hash
        self._candidate_payload = payload
        self._inbox = {}
        self._phase = PeerPhase.TRAINED
        return payload.payload_hash

    def outbound(self, recipient: str) -> PeerMessage:
        """Create one directed message for a configured graph neighbor."""

        if self._phase not in (PeerPhase.TRAINED, PeerPhase.RECEIVING):
            raise PeerStateError("outbound is only valid after local training and before finalize")
        if recipient not in self.neighbors:
            raise MessageValidationError("cannot send a model message to a non-neighbor")
        assert (
            self._active_round is not None
            and self._candidate_payload is not None
            and self._base_hash is not None
        )
        message = PeerMessage._from_validated_payload(
            run=self.run_id,
            round_index=self._active_round,
            sender=self.peer_id,
            recipient=recipient,
            base_hash=self._base_hash,
            payload=self._candidate_payload,
        )
        if self._signing_identity is not None:
            started_ns = time.perf_counter_ns()
            message = message.signed(
                self._signing_identity.key_id,
                self._signing_identity.private_key,
            )
            self._signing_time_ns += time.perf_counter_ns() - started_ns
        return message

    def receive(self, message: PeerMessage, expected_base_hash: str | None = None) -> None:
        """Validate and stage a neighbor message without updating the model."""

        if self._phase not in (PeerPhase.TRAINED, PeerPhase.RECEIVING):
            raise PeerStateError("receive is only valid after local training and before finalize")
        if not isinstance(message, PeerMessage):
            raise TypeError("message must be a PeerMessage")
        message.validate()
        self._receive_validated(message, expected_base_hash=expected_base_hash)

    def _receive_validated(
        self,
        message: PeerMessage,
        expected_base_hash: str | None = None,
    ) -> None:
        """Stage a message already validated by a trusted in-process router.

        This private path deliberately skips the payload digest scan.  Public
        callers must use :meth:`receive`, and wire messages must first pass
        :meth:`PeerMessage.from_wire`.
        """

        if self._phase not in (PeerPhase.TRAINED, PeerPhase.RECEIVING):
            raise PeerStateError("receive is only valid after local training and before finalize")
        if not isinstance(message, PeerMessage):
            raise TypeError("message must be a PeerMessage")
        if self._membership is not None:
            started_ns = time.perf_counter_ns()
            message.verify_signature(self._membership)
            self._verification_time_ns += time.perf_counter_ns() - started_ns
        if message.run != self.run_id:
            raise MessageValidationError("message run does not match peer run")
        if message.round != self._active_round:
            raise MessageValidationError("message round is stale or premature")
        if message.recipient != self.peer_id:
            raise MessageValidationError("message recipient does not match peer")
        if message.sender not in self.neighbors:
            raise MessageValidationError("message sender is not a graph neighbor")
        if message.sender in self._inbox:
            raise MessageValidationError("duplicate message from neighbor")
        assert self._candidate is not None
        if message.dimension != self._candidate.size:
            raise MessageValidationError("message dimension does not match peer model")
        if message.dtype != self._candidate.dtype.str:
            raise MessageValidationError("message dtype does not match peer model")
        if expected_base_hash is not None and message.base_hash != expected_base_hash:
            raise MessageValidationError("message base_hash does not match sender round snapshot")
        self._inbox[message.sender] = message
        self._phase = PeerPhase.RECEIVING

    def finalize(self) -> NeighborMixResult:
        """Atomically apply the neighbor rule and complete the active round."""

        result = self._preview_finalize()
        self._commit_finalize(result)
        return result

    def _preview_finalize(self) -> NeighborMixResult:
        """Compute a next model without committing it (network phase barrier)."""

        if self._phase not in (PeerPhase.TRAINED, PeerPhase.RECEIVING):
            raise PeerStateError("finalize is only valid after local training")
        assert self._candidate is not None and self._active_round is not None
        context = NeighborContext(
            peer_id=self.peer_id,
            self_candidate=self._candidate,
            messages=_ValidatedInbox(self._inbox.values()),
            neighbors=self.neighbors,
            weights=self.weights,
            byzantine_budget=self.byzantine_budget,
            gossip_step=self.gossip_step,
        )
        result = self.rule.mix(context)
        if result.candidate.shape != self._model.shape or result.candidate.dtype != self._model.dtype:
            raise ValueError("neighbor rule changed candidate dimension or dtype")
        return result

    def _commit_finalize(self, result: NeighborMixResult) -> None:
        """Commit a previously previewed result after the network barrier."""

        if self._phase not in (PeerPhase.TRAINED, PeerPhase.RECEIVING):
            raise PeerStateError("finalize commit is only valid after local training")
        assert self._active_round is not None
        if result.candidate.shape != self._model.shape or result.candidate.dtype != self._model.dtype:
            raise ValueError("neighbor rule changed candidate dimension or dtype")
        self._model = result.candidate
        self._model_hash = result.candidate_hash
        self._last_round = self._active_round
        self._active_round = None
        self._base_hash = None
        self._candidate = None
        self._candidate_hash = None
        self._candidate_payload = None
        self._inbox = {}
        self._phase = PeerPhase.READY
