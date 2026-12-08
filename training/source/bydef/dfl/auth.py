"""Ed25519 membership and message authentication for DFL transports."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from typing import Mapping

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)


def public_key_id(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)
    return hashlib.sha256(b"bydef-ed25519-key-id\x00" + raw).hexdigest()


@dataclass(frozen=True, slots=True)
class Ed25519Identity:
    peer_id: str
    private_key: Ed25519PrivateKey
    key_id: str

    @classmethod
    def generate(cls, peer_id: str) -> "Ed25519Identity":
        if not isinstance(peer_id, str) or not peer_id:
            raise ValueError("peer_id must be a non-empty string")
        private_key = Ed25519PrivateKey.generate()
        return cls(peer_id, private_key, public_key_id(private_key.public_key()))

    @classmethod
    def from_private_bytes(cls, peer_id: str, value: bytes) -> "Ed25519Identity":
        key = Ed25519PrivateKey.from_private_bytes(bytes(value))
        return cls(peer_id, key, public_key_id(key.public_key()))

    def private_bytes(self) -> bytes:
        return self.private_key.private_bytes(
            Encoding.Raw,
            PrivateFormat.Raw,
            NoEncryption(),
        )

    def public_bytes(self) -> bytes:
        return self.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


class MembershipRegistry:
    """Immutable one-key-per-peer authenticated membership."""

    def __init__(self, members: Mapping[str, Ed25519PublicKey]) -> None:
        if not members:
            raise ValueError("membership cannot be empty")
        normalized: dict[str, tuple[str, Ed25519PublicKey]] = {}
        key_ids: set[str] = set()
        for peer_id, key in members.items():
            if not isinstance(peer_id, str) or not peer_id:
                raise ValueError("membership identities must be non-empty strings")
            if not isinstance(key, Ed25519PublicKey):
                raise TypeError("membership values must be Ed25519 public keys")
            key_id = public_key_id(key)
            if key_id in key_ids:
                raise ValueError("an Ed25519 key cannot authenticate multiple peers")
            key_ids.add(key_id)
            normalized[peer_id] = (key_id, key)
        self._members = MappingProxyType(normalized)

    @classmethod
    def from_identities(
        cls, identities: Mapping[str, Ed25519Identity]
    ) -> "MembershipRegistry":
        if any(peer != identity.peer_id for peer, identity in identities.items()):
            raise ValueError("identity mapping key must equal identity.peer_id")
        return cls(
            {peer: identity.private_key.public_key() for peer, identity in identities.items()}
        )

    @classmethod
    def from_public_bytes(cls, members: Mapping[str, bytes]) -> "MembershipRegistry":
        return cls(
            {
                peer: Ed25519PublicKey.from_public_bytes(bytes(value))
                for peer, value in members.items()
            }
        )

    def key_id(self, peer_id: str) -> str:
        try:
            return self._members[peer_id][0]
        except KeyError as exc:
            raise ValueError(f"peer {peer_id!r} is not in membership") from exc

    def public_key(self, peer_id: str, key_id: str) -> Ed25519PublicKey:
        try:
            expected_id, key = self._members[peer_id]
        except KeyError as exc:
            raise ValueError(f"peer {peer_id!r} is not in membership") from exc
        if key_id != expected_id:
            raise ValueError("message key identifier does not match sender membership")
        return key

    def manifest(self) -> dict[str, str]:
        return {peer: value[0] for peer, value in sorted(self._members.items())}


__all__ = [
    "Ed25519Identity",
    "MembershipRegistry",
    "public_key_id",
]
