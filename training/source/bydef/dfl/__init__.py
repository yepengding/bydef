"""Genuine neighbor-only decentralized federated learning primitives."""

from .auth import Ed25519Identity, MembershipRegistry, public_key_id
from .bydef import bound_to_noise_ratio, bydef_radius, byzantine_influence_bound

from .messages import MessageValidationError, PeerMessage, vector_hash
from .mixing import (
    BridgeTrimmedRule,
    ClippedGossipRule,
    CsPlusRgRule,
    DpsgdRule,
    FixedRadiusClippingRule,
    LocalSgdRule,
    MetropolisRule,
    NeighborContext,
    NeighborMixResult,
    NeighborRule,
    NnaRule,
    get_neighbor_rule,
)
from .network import AttackHook, DeliveryOrder, DflEvent, SynchronousNetwork
from .peer import DflPeer, LocalStep, PeerPhase, PeerStateError

__all__ = [
    "AttackHook",
    "BridgeTrimmedRule",
    "ClippedGossipRule",
    "CsPlusRgRule",
    "DeliveryOrder",
    "DflEvent",
    "DflPeer",
    "Ed25519Identity",
    "DpsgdRule",
    "FixedRadiusClippingRule",
    "LocalSgdRule",
    "LocalStep",
    "MessageValidationError",
    "MetropolisRule",
    "MembershipRegistry",
    "NeighborContext",
    "NeighborMixResult",
    "NeighborRule",
    "NnaRule",
    "PeerMessage",
    "PeerPhase",
    "PeerStateError",
    "SynchronousNetwork",
    "get_neighbor_rule",
    "bydef_radius",
    "byzantine_influence_bound",
    "bound_to_noise_ratio",
    "vector_hash",
    "public_key_id",
]
