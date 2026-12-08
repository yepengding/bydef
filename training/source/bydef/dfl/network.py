"""Synchronous neighbor-only message routing for the DFL reference model."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .messages import MessageValidationError, PeerMessage
from .peer import DflPeer, LocalStep, PeerPhase, PeerStateError


AttackHook = Callable[[PeerMessage], PeerMessage | None]
DeliveryOrder = Callable[[tuple[PeerMessage, ...]], Sequence[PeerMessage]]


@dataclass(frozen=True, slots=True)
class DflEvent:
    """Scalar/hash-only protocol event; model vectors are never logged."""

    run: str
    round: int
    phase: str
    peer: str
    neighbor: str | None = None
    model_hash: str | None = None
    message_hash: str | None = None
    payload_hash: str | None = None
    accepted: bool = True
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in {"train", "send", "receive", "reject", "finalize", "offline"}:
            raise ValueError(f"unknown DFL event phase '{self.phase}'")


class SynchronousNetwork:
    """A phase-barrier scheduler that only routes graph-edge messages.

    The network deliberately has no aggregate/model property.  It owns peer
    objects for in-process simulation and records hashes and scalar routing
    outcomes only.  Messages created by a peer and returned unchanged by an
    attack hook use a private validated-delivery path; altered and public
    messages still cross the peer's full validation boundary.
    """

    def __init__(
        self,
        peers: Mapping[str, DflPeer],
        adjacency: np.ndarray,
        node_order: Sequence[str] | None = None,
    ) -> None:
        if not peers:
            raise ValueError("a synchronous network requires at least one peer")
        order = tuple(sorted(peers) if node_order is None else node_order)
        if len(order) != len(set(order)) or set(order) != set(peers):
            raise ValueError("node_order must contain every peer exactly once")
        matrix = np.asarray(adjacency)
        n = len(order)
        if matrix.shape != (n, n):
            raise ValueError("adjacency must be square and match the peer count")
        if not np.array_equal(matrix, matrix.T):
            raise ValueError("adjacency must be symmetric")
        if np.any(np.diag(matrix) != 0):
            raise ValueError("adjacency must have a zero diagonal")
        if not np.all(np.isin(matrix, (0, 1, False, True))):
            raise ValueError("adjacency entries must be binary")
        matrix = np.asarray(matrix, dtype=np.uint8)
        run_ids = {peer.run_id for peer in peers.values()}
        if len(run_ids) != 1:
            raise ValueError("all peers in a network must share one run_id")
        dimensions = {(peer.model.size, peer.model.dtype.str) for peer in peers.values()}
        if len(dimensions) != 1:
            raise ValueError("all peers in a network must share model dimension and dtype")
        for index, peer_id in enumerate(order):
            if peers[peer_id].peer_id != peer_id:
                raise ValueError("peer mapping keys must match DflPeer.peer_id")
            expected_neighbors = tuple(order[j] for j in np.flatnonzero(matrix[index]))
            if tuple(sorted(expected_neighbors)) != peers[peer_id].neighbors:
                raise ValueError(f"peer '{peer_id}' neighbors do not match adjacency")

        self._peers = dict(peers)
        self._adjacency = np.frombuffer(matrix.tobytes(), dtype=np.uint8).reshape(matrix.shape)
        self._node_order = order
        self._run_id = next(iter(run_ids))
        self._events: list[DflEvent] = []
        self._last_round = -1

    @property
    def node_order(self) -> tuple[str, ...]:
        return self._node_order

    @property
    def adjacency(self) -> np.ndarray:
        return self._adjacency

    @property
    def events(self) -> tuple[DflEvent, ...]:
        return tuple(self._events)

    @property
    def directed_edge_count(self) -> int:
        return int(self._adjacency.sum())

    @property
    def last_round(self) -> int:
        return self._last_round

    def peer_model_hashes(self) -> Mapping[str, str]:
        """Return per-peer hashes for conformance checks, never model values."""

        return {peer_id: self._peers[peer_id].model_hash for peer_id in self._node_order}

    def run_round(
        self,
        round_index: int,
        local_steps: Mapping[str, LocalStep] | None = None,
        online: set[str] | frozenset[str] | None = None,
        attack_hook: AttackHook | None = None,
        delivery_order: DeliveryOrder | None = None,
    ) -> tuple[DflEvent, ...]:
        """Execute atomic train, broadcast, delivery, and finalize phases."""

        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
            raise ValueError("round_index must be a non-negative integer")
        if round_index <= self._last_round:
            raise PeerStateError("network round_index must increase monotonically")
        if any(peer.phase is not PeerPhase.READY for peer in self._peers.values()):
            raise PeerStateError("all peers must be ready before a network round")
        online_ids = set(self._node_order if online is None else online)
        if not online_ids <= set(self._node_order):
            raise ValueError("online contains an unknown peer")
        steps = {} if local_steps is None else dict(local_steps)
        if not set(steps) <= online_ids:
            raise ValueError("local_steps may only name online peers")

        round_events: list[DflEvent] = []
        base_hashes: dict[str, str] = {}

        # Phase 1: all local candidates are computed before any message exists.
        for peer_id in self._node_order:
            peer = self._peers[peer_id]
            if peer_id not in online_ids:
                round_events.append(
                    DflEvent(self._run_id, round_index, "offline", peer_id, model_hash=peer.model_hash)
                )
                continue
            candidate_hash = peer.train(round_index, steps.get(peer_id))
            base_hashes[peer_id] = peer.base_hash
            round_events.append(
                DflEvent(self._run_id, round_index, "train", peer_id, model_hash=candidate_hash)
            )

        # Phase 2: construct exactly one directed message per online edge.
        pending: list[PeerMessage] = []
        internally_validated: set[int] = set()
        for sender in self._node_order:
            if sender not in online_ids:
                continue
            peer = self._peers[sender]
            for recipient in peer.neighbors:
                if recipient not in online_ids:
                    continue
                original = peer.outbound(recipient)
                message = original if attack_hook is None else attack_hook(original)
                if message is not None and not isinstance(message, PeerMessage):
                    raise TypeError("attack_hook must return PeerMessage or None")
                envelope_error = None
                if message is not None and (
                    message.run != original.run
                    or message.round != original.round
                    or message.sender != original.sender
                    or message.recipient != original.recipient
                    or message.base_hash != original.base_hash
                ):
                    # The graph transport authenticates its directed endpoint.
                    # Byzantine logic may equivocate in the candidate payload,
                    # but may not impersonate another peer or rewrite routing.
                    envelope_error = "attack_hook_changed_authenticated_envelope"
                round_events.append(
                    DflEvent(
                        self._run_id,
                        round_index,
                        "send",
                        sender,
                        neighbor=recipient,
                        message_hash=original.message_hash if message is None else message.message_hash,
                        payload_hash=None if message is None else message.payload_hash,
                        accepted=message is not None and envelope_error is None,
                        reason=("dropped_by_attack_hook" if message is None else envelope_error),
                    )
                )
                if message is not None and envelope_error is None:
                    pending.append(message)
                    if message is original:
                        internally_validated.add(id(message))

        # Delivery order is intentionally pluggable for deterministic
        # conformance tests, but may only permute the already-created objects.
        ordered = tuple(pending) if delivery_order is None else tuple(delivery_order(tuple(pending)))
        if Counter(map(id, ordered)) != Counter(map(id, pending)):
            raise ValueError("delivery_order must be a permutation of pending messages")

        # Phase 3: receive validates everything but changes no model.
        for message in ordered:
            recipient = self._peers.get(message.recipient)
            expected_base = base_hashes.get(message.sender)
            try:
                if message.recipient not in online_ids or recipient is None:
                    raise MessageValidationError("message targets an offline or unknown peer")
                if id(message) in internally_validated:
                    recipient._receive_validated(message, expected_base_hash=expected_base)
                else:
                    recipient.receive(message, expected_base_hash=expected_base)
            except (MessageValidationError, PeerStateError) as exc:
                round_events.append(
                    DflEvent(
                        self._run_id,
                        round_index,
                        "reject",
                        message.recipient,
                        neighbor=message.sender,
                        message_hash=message.message_hash,
                        payload_hash=message.payload_hash,
                        accepted=False,
                        reason=str(exc),
                    )
                )
            else:
                round_events.append(
                    DflEvent(
                        self._run_id,
                        round_index,
                        "receive",
                        message.recipient,
                        neighbor=message.sender,
                        message_hash=message.message_hash,
                        payload_hash=message.payload_hash,
                    )
                )

        # Phase 4: peers commit only after the delivery barrier.  Missing
        # messages are represented by each rule's self-weight policy.
        results = {
            peer_id: self._peers[peer_id]._preview_finalize()
            for peer_id in self._node_order
            if peer_id in online_ids
        }
        for peer_id, result in results.items():
            self._peers[peer_id]._commit_finalize(result)
            round_events.append(
                DflEvent(
                    self._run_id,
                    round_index,
                    "finalize",
                    peer_id,
                    model_hash=result.candidate_hash,
                )
            )

        self._events.extend(round_events)
        self._last_round = round_index
        return tuple(round_events)
