"""Transport-neutral, immutable messages for decentralized learning.

The wire hash covers the complete message envelope while ``payload_hash``
covers the canonical vector representation.  A locally trained candidate is
canonicalized and hashed once, then its immutable payload is shared by every
directed envelope produced by that sender.  Public and wire-facing entry
points still perform full validation at their trust boundaries.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Mapping

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .auth import MembershipRegistry


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WIRE_FIELDS = frozenset(
    {
        "run",
        "round",
        "sender",
        "recipient",
        "base_hash",
        "payload_hash",
        "message_hash",
        "key_id",
        "signature",
        "dtype",
        "dimension",
        "candidate_b64",
    }
)
_CANONICAL_DTYPES = frozenset(("<f4", "<f8"))


class MessageValidationError(ValueError):
    """Raised when a peer message is malformed or inconsistent."""


def _canonical_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector)
    if array.ndim != 1 or array.size == 0:
        raise MessageValidationError("candidate must be a non-empty one-dimensional vector")
    if array.dtype.kind != "f" or array.dtype.itemsize not in (4, 8):
        raise MessageValidationError("candidate dtype must be float32 or float64")
    if not np.all(np.isfinite(array)):
        raise MessageValidationError("candidate must contain only finite values")
    dtype = np.dtype(f"<f{array.dtype.itemsize}")
    return np.ascontiguousarray(array, dtype=dtype)


def _payload_digest(candidate_bytes: bytes, dtype: str, dimension: int) -> str:
    header = json.dumps(
        {"dimension": dimension, "dtype": dtype},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + candidate_bytes).hexdigest()


def _require_sha256(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise MessageValidationError(f"{field_name} must be a lowercase SHA-256 hex digest")


@dataclass(frozen=True, slots=True)
class _CandidatePayload:
    """Private immutable candidate representation shared across envelopes."""

    data: bytes = field(repr=False)
    dtype: str
    dimension: int
    payload_hash: str

    @classmethod
    def from_candidate(cls, candidate: np.ndarray) -> "_CandidatePayload":
        array = _canonical_vector(candidate)
        data = array.tobytes(order="C")
        dtype = array.dtype.str
        dimension = int(array.size)
        return cls(data, dtype, dimension, _payload_digest(data, dtype, dimension))

    @classmethod
    def from_wire(
        cls,
        data: bytes,
        dtype: str,
        dimension: int,
        payload_hash: str,
    ) -> "_CandidatePayload":
        _require_sha256(payload_hash, "payload_hash")
        if dtype not in _CANONICAL_DTYPES:
            raise MessageValidationError("wire candidate dtype or dimension is invalid")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise MessageValidationError("wire candidate dtype or dimension is invalid")
        if not isinstance(data, bytes) or len(data) != dimension * np.dtype(dtype).itemsize:
            raise MessageValidationError("wire candidate byte length does not match dimension")
        candidate = np.frombuffer(data, dtype=np.dtype(dtype), count=dimension)
        if not np.all(np.isfinite(candidate)):
            raise MessageValidationError("candidate must contain only finite values")
        expected = _payload_digest(data, dtype, dimension)
        if payload_hash != expected:
            raise MessageValidationError("payload_hash does not match candidate")
        return cls(data, dtype, dimension, payload_hash)

    @property
    def candidate(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=np.dtype(self.dtype), count=self.dimension)

    def validate(self) -> None:
        """Recheck this payload when crossing an untrusted public boundary."""

        if not isinstance(self.data, bytes):
            raise MessageValidationError("candidate payload must be immutable bytes")
        if self.dtype not in _CANONICAL_DTYPES:
            raise MessageValidationError("candidate dtype must be canonical float32 or float64")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int):
            raise MessageValidationError("candidate dimension must be a positive integer")
        if self.dimension <= 0 or len(self.data) != self.dimension * np.dtype(self.dtype).itemsize:
            raise MessageValidationError("candidate byte length does not match dimension")
        _require_sha256(self.payload_hash, "payload_hash")
        if _payload_digest(self.data, self.dtype, self.dimension) != self.payload_hash:
            raise MessageValidationError("payload_hash does not match candidate")
        if not np.all(np.isfinite(self.candidate)):
            raise MessageValidationError("candidate must contain only finite values")


def vector_hash(vector: np.ndarray) -> str:
    """Return a platform-independent SHA-256 digest for a model vector."""

    return _CandidatePayload.from_candidate(vector).payload_hash


def _validate_envelope_fields(
    *,
    run: str,
    round_index: int,
    sender: str,
    recipient: str,
    base_hash: str,
) -> None:
    if not isinstance(run, str) or not run.strip():
        raise MessageValidationError("run must be a non-empty string")
    if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
        raise MessageValidationError("round must be a non-negative integer")
    if not isinstance(sender, str) or not sender.strip():
        raise MessageValidationError("sender must be a non-empty string")
    if not isinstance(recipient, str) or not recipient.strip():
        raise MessageValidationError("recipient must be a non-empty string")
    if sender == recipient:
        raise MessageValidationError("sender and recipient must differ")
    _require_sha256(base_hash, "base_hash")


def _envelope_digest(
    *,
    run: str,
    round_index: int,
    sender: str,
    recipient: str,
    base_hash: str,
    payload_hash: str,
    dtype: str,
    dimension: int,
) -> str:
    envelope = {
        "base_hash": base_hash,
        "dimension": dimension,
        "dtype": dtype,
        "payload_hash": payload_hash,
        "recipient": recipient,
        "round": round_index,
        "run": run,
        "sender": sender,
    }
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class PeerMessage:
    """An immutable directed model message.

    ``base_hash`` identifies the sender model from which its local candidate
    was trained.  ``message_hash`` commits to routing metadata as well as the
    candidate payload hash, preventing replay under another envelope.
    """

    run: str
    round: int
    sender: str
    recipient: str
    base_hash: str
    payload_hash: str
    message_hash: str
    key_id: str
    signature: str
    dtype: str
    dimension: int
    _payload: _CandidatePayload = field(repr=False)

    def __init__(
        self,
        run: str,
        round: int,
        sender: str,
        recipient: str,
        candidate: np.ndarray,
        base_hash: str,
        payload_hash: str | None = None,
        message_hash: str | None = None,
        key_id: str = "",
        signature: str = "",
    ) -> None:
        payload = _CandidatePayload.from_candidate(candidate)
        if payload_hash is not None:
            _require_sha256(payload_hash, "payload_hash")
            if payload_hash != payload.payload_hash:
                raise MessageValidationError("payload_hash does not match candidate")
        self._initialize(
            run=run,
            round_index=round,
            sender=sender,
            recipient=recipient,
            base_hash=base_hash,
            payload=payload,
            message_hash=message_hash,
            key_id=key_id,
            signature=signature,
        )

    def _initialize(
        self,
        *,
        run: str,
        round_index: int,
        sender: str,
        recipient: str,
        base_hash: str,
        payload: _CandidatePayload,
        message_hash: str | None,
        key_id: str = "",
        signature: str = "",
    ) -> None:
        _validate_envelope_fields(
            run=run,
            round_index=round_index,
            sender=sender,
            recipient=recipient,
            base_hash=base_hash,
        )
        if not isinstance(payload, _CandidatePayload):
            raise TypeError("payload must be a canonical candidate payload")
        expected_message = _envelope_digest(
            run=run,
            round_index=round_index,
            sender=sender,
            recipient=recipient,
            base_hash=base_hash,
            payload_hash=payload.payload_hash,
            dtype=payload.dtype,
            dimension=payload.dimension,
        )
        if message_hash is not None:
            _require_sha256(message_hash, "message_hash")
            if message_hash != expected_message:
                raise MessageValidationError("message_hash does not match message envelope")
        else:
            message_hash = expected_message
        if not isinstance(key_id, str) or not isinstance(signature, str):
            raise MessageValidationError("key_id and signature must be strings")
        if bool(key_id) != bool(signature):
            raise MessageValidationError("key_id and signature must be declared together")
        if key_id:
            _require_sha256(key_id, "key_id")
            try:
                raw_signature = base64.b64decode(signature, validate=True)
            except (TypeError, ValueError) as exc:
                raise MessageValidationError("signature encoding is invalid") from exc
            if len(raw_signature) != 64:
                raise MessageValidationError("signature must encode exactly 64 bytes")

        object.__setattr__(self, "run", run)
        object.__setattr__(self, "round", round_index)
        object.__setattr__(self, "sender", sender)
        object.__setattr__(self, "recipient", recipient)
        object.__setattr__(self, "base_hash", base_hash)
        object.__setattr__(self, "payload_hash", payload.payload_hash)
        object.__setattr__(self, "message_hash", message_hash)
        object.__setattr__(self, "key_id", key_id)
        object.__setattr__(self, "signature", signature)
        object.__setattr__(self, "dtype", payload.dtype)
        object.__setattr__(self, "dimension", payload.dimension)
        object.__setattr__(self, "_payload", payload)

    @classmethod
    def _from_validated_payload(
        cls,
        *,
        run: str,
        round_index: int,
        sender: str,
        recipient: str,
        base_hash: str,
        payload: _CandidatePayload,
        message_hash: str | None = None,
        key_id: str = "",
        signature: str = "",
    ) -> "PeerMessage":
        """Build an envelope around an already validated private payload."""

        message = object.__new__(cls)
        message._initialize(
            run=run,
            round_index=round_index,
            sender=sender,
            recipient=recipient,
            base_hash=base_hash,
            payload=payload,
            message_hash=message_hash,
            key_id=key_id,
            signature=signature,
        )
        return message

    @property
    def _candidate_bytes(self) -> bytes:
        """Compatibility alias for the former private byte field."""

        return self._payload.data

    @property
    def candidate(self) -> np.ndarray:
        """Return a read-only zero-copy view backed by immutable bytes."""

        return self._payload.candidate

    @property
    def run_id(self) -> str:
        return self.run

    @property
    def round_index(self) -> int:
        return self.round

    def validate(self) -> None:
        """Recheck hashes and canonical fields at a public trust boundary."""

        _validate_envelope_fields(
            run=self.run,
            round_index=self.round,
            sender=self.sender,
            recipient=self.recipient,
            base_hash=self.base_hash,
        )
        if not isinstance(self._payload, _CandidatePayload):
            raise MessageValidationError("candidate payload is invalid")
        self._payload.validate()
        if self.dtype != self._payload.dtype or self.dimension != self._payload.dimension:
            raise MessageValidationError("message dtype or dimension does not match candidate")
        if self.payload_hash != self._payload.payload_hash:
            raise MessageValidationError("payload_hash does not match candidate")
        expected_message = _envelope_digest(
            run=self.run,
            round_index=self.round,
            sender=self.sender,
            recipient=self.recipient,
            base_hash=self.base_hash,
            payload_hash=self.payload_hash,
            dtype=self.dtype,
            dimension=self.dimension,
        )
        _require_sha256(self.message_hash, "message_hash")
        if expected_message != self.message_hash:
            raise MessageValidationError("message_hash does not match message envelope")
        if bool(self.key_id) != bool(self.signature):
            raise MessageValidationError("key_id and signature must be declared together")
        if self.key_id:
            _require_sha256(self.key_id, "key_id")
            try:
                raw_signature = base64.b64decode(self.signature, validate=True)
            except (TypeError, ValueError) as exc:
                raise MessageValidationError("signature encoding is invalid") from exc
            if len(raw_signature) != 64:
                raise MessageValidationError("signature must encode exactly 64 bytes")

    def signing_bytes(self) -> bytes:
        """Canonical fields covered by the Ed25519 signature."""

        value = {
            "base_hash": self.base_hash,
            "candidate_hash": self.payload_hash,
            "recipient": self.recipient,
            "round": self.round,
            "run": self.run,
            "sender": self.sender,
        }
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def signed(self, key_id: str, private_key: Ed25519PrivateKey) -> "PeerMessage":
        """Return a signed envelope sharing the exact immutable payload."""

        if not isinstance(private_key, Ed25519PrivateKey):
            raise TypeError("private_key must be an Ed25519 private key")
        unsigned = PeerMessage._from_validated_payload(
            run=self.run,
            round_index=self.round,
            sender=self.sender,
            recipient=self.recipient,
            base_hash=self.base_hash,
            payload=self._payload,
            message_hash=self.message_hash,
        )
        signature = base64.b64encode(private_key.sign(unsigned.signing_bytes())).decode("ascii")
        return PeerMessage._from_validated_payload(
            run=self.run,
            round_index=self.round,
            sender=self.sender,
            recipient=self.recipient,
            base_hash=self.base_hash,
            payload=self._payload,
            message_hash=self.message_hash,
            key_id=key_id,
            signature=signature,
        )

    def verify_signature(self, membership: MembershipRegistry) -> None:
        """Verify membership and the Ed25519 envelope signature."""

        self.validate()
        if not self.key_id or not self.signature:
            raise MessageValidationError("authenticated transport requires a signature")
        try:
            public_key = membership.public_key(self.sender, self.key_id)
            public_key.verify(base64.b64decode(self.signature), self.signing_bytes())
        except (InvalidSignature, ValueError) as exc:
            raise MessageValidationError("message signature or membership is invalid") from exc

    def _wire_value(self, candidate_b64: str) -> dict[str, str | int]:
        return {
            "run": self.run,
            "round": self.round,
            "sender": self.sender,
            "recipient": self.recipient,
            "base_hash": self.base_hash,
            "payload_hash": self.payload_hash,
            "message_hash": self.message_hash,
            "key_id": self.key_id,
            "signature": self.signature,
            "dtype": self.dtype,
            "dimension": self.dimension,
            "candidate_b64": candidate_b64,
        }

    def to_wire(self) -> dict[str, str | int]:
        """Serialize without lossy JSON conversion of floating-point values."""

        encoded = base64.b64encode(self._payload.data).decode("ascii")
        return self._wire_value(encoded)

    def serialized_size(self) -> int:
        """Return the exact canonical JSON wire size without Base64 materialization.

        The accounting convention matches ``json.dumps(..., sort_keys=True,
        separators=(",", ":"))`` encoded as UTF-8.  Base64 is ASCII and never
        JSON-escaped, so its encoded length can be added to the empty-payload
        envelope exactly.
        """

        empty_wire_size = len(
            json.dumps(
                self._wire_value(""),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        )
        base64_size = 4 * ((len(self._payload.data) + 2) // 3)
        return empty_wire_size + base64_size

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "PeerMessage":
        """Parse and fully validate a serialized message."""

        if not isinstance(value, Mapping) or set(value) != _WIRE_FIELDS:
            raise MessageValidationError("wire message has missing or unexpected fields")
        string_fields = (
            "run",
            "sender",
            "recipient",
            "base_hash",
            "payload_hash",
            "message_hash",
            "key_id",
            "signature",
            "dtype",
            "candidate_b64",
        )
        if any(not isinstance(value[field], str) for field in string_fields):
            raise MessageValidationError("wire string fields must have string values")
        if isinstance(value["round"], bool) or not isinstance(value["round"], int):
            raise MessageValidationError("wire round must be an integer")
        if isinstance(value["dimension"], bool) or not isinstance(value["dimension"], int):
            raise MessageValidationError("wire dimension must be an integer")
        dtype = value["dtype"]
        dimension = value["dimension"]
        if dtype not in _CANONICAL_DTYPES or dimension <= 0:
            raise MessageValidationError("wire candidate dtype or dimension is invalid")
        expected_raw_size = dimension * np.dtype(dtype).itemsize
        expected_base64_size = 4 * ((expected_raw_size + 2) // 3)
        if len(value["candidate_b64"]) != expected_base64_size:
            raise MessageValidationError("wire candidate byte length does not match dimension")
        try:
            raw = base64.b64decode(value["candidate_b64"], validate=True)
        except (TypeError, ValueError) as exc:
            raise MessageValidationError("wire candidate encoding is invalid") from exc
        payload = _CandidatePayload.from_wire(
            raw,
            dtype,
            dimension,
            value["payload_hash"],
        )
        return cls._from_validated_payload(
            run=value["run"],
            round_index=value["round"],
            sender=value["sender"],
            recipient=value["recipient"],
            base_hash=value["base_hash"],
            payload=payload,
            message_hash=value["message_hash"],
            key_id=value["key_id"],
            signature=value["signature"],
        )
