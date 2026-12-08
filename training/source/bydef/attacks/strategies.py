"""Recipient-aware Byzantine peer-message and data-level attacks.

Every attack implements :class:`MessageAttack` because a Byzantine peer may
send a different candidate model to every recipient.  There is no update-space
or server-side attack interface: an aggregation-server attack cannot be
presented as a decentralized one.

Each attack declares the knowledge it needs.  ``sender_local`` attacks read
only the sender's own state and public configuration; ``colluder_view``
attacks additionally read the other Byzantine peers' own candidates; and
``omniscient_recipient_view`` attacks read the honest candidates and mixing
weights incident to the victim in the current round.  The public clipping
radius is *not* privileged knowledge: it is a deterministic function of the
published privacy parameters, so radius-aware attacks assume no secret.

All stochastic peer-message attacks derive their random stream from a stable
hash of ``(seed, attack_stream_id, round, sender, recipient, attack)``. The DFL
runner binds ``attack_stream_id`` to the declared attack seed, while the
lower-level interface retains ``run_id`` only as a fallback for interactive
callers. Results therefore do not depend on Python's randomized ``hash()``,
message execution order, publication block, or method name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import warnings
from typing import Any

import numpy as np


def _copy_candidate(candidate: np.ndarray) -> np.ndarray:
    """Return a private, floating candidate array without changing precision."""

    value = np.asarray(candidate)
    if not np.issubdtype(value.dtype, np.floating):
        value = value.astype(np.float64)
    return np.array(value, copy=True)


def _same_shape(value: Any, candidate: np.ndarray, field: str) -> np.ndarray:
    array = np.asarray(value, dtype=candidate.dtype)
    if array.shape != candidate.shape:
        raise ValueError(
            f"{field} has shape {array.shape}, expected candidate shape {candidate.shape}"
        )
    return array


def _lookup(mapping: Mapping[Any, Any], key: Any, *, default: Any = None) -> Any:
    """Look up numeric peer IDs after a JSON round trip as well as native IDs."""

    if key in mapping:
        return mapping[key]
    text = str(key)
    if text in mapping:
        return mapping[text]
    return default


def _peer_set(value: Any, sender: Any) -> set[Any]:
    if value is None:
        return {sender}
    if isinstance(value, (str, bytes)):
        return {value}
    return set(value)


class MessageAttack:
    """Base interface for a recipient-aware Byzantine message attack.

    ``candidate`` is the model the sender would have broadcast honestly.
    ``info`` is transport-neutral attack knowledge.  Common fields are
    ``seed``, ``run_id``/``run``, ``round``, ``base_model``, ``recipients``,
    ``honest_candidates``, ``byzantine_candidates``, ``mixing_weights``,
    ``byzantine_senders``, and ``clipping_radius``.
    Implementations never mutate ``candidate`` or any array in ``info``.
    """

    name = "none"
    data_level = False
    #: Declared knowledge: sender_local | colluder_view | omniscient_recipient_view.
    view = "sender_local"

    def __init__(self, params: Mapping[str, Any] | None = None, num_classes: int = 10):
        self.params = dict(params or {})
        self.num_classes = num_classes

    def poison_batch(self, x, y):
        """Return the (possibly poisoned) local training batch."""

        return x, y

    def _rng(
        self,
        sender: Any,
        recipient: Any,
        info: Mapping[str, Any],
        *,
        domain: str | None = None,
        recipient_specific: bool = True,
    ) -> np.random.Generator:
        seed = self.params.get("seed", info.get("seed", 0))
        run = info.get(
            "attack_stream_id",
            info.get("run_id", info.get("run", "")),
        )
        round_id = info.get("round", 0)
        recipient_part = recipient if recipient_specific else "all-recipients"
        material = "\x1f".join(
            str(part)
            for part in (
                "bydef-message-attack-v1",
                self.name,
                domain or self.name,
                seed,
                run,
                round_id,
                sender,
                recipient_part,
            )
        ).encode("utf-8")
        derived_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        return np.random.default_rng(derived_seed)

    def craft_peer_message(
        self,
        sender: Any,
        recipient: Any,
        candidate: np.ndarray,
        info: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Return the candidate payload sent on ``sender -> recipient``."""

        return _copy_candidate(candidate)

    def craft_message(
        self,
        sender: Any,
        recipient: Any,
        honest_candidate: np.ndarray,
        attack_view: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Canonical transport-neutral DFL attack interface.

        ``craft_peer_message`` remains as the implementation hook and legacy
        compatibility name; all publication transports invoke this method.
        """

        return self.craft_peer_message(
            sender,
            recipient,
            honest_candidate,
            attack_view,
        )


class Backdoor(MessageAttack):
    """Data-level corner-trigger backdoor; its peer message remains unchanged."""

    name = "backdoor"
    view = "sender_local"
    data_level = True

    def poison_batch(self, x, y):
        target = int(self.params.get("target", 0))
        frac = float(self.params.get("poison_frac", 0.5))
        size = int(self.params.get("trigger", 4))
        k = max(1, int(frac * len(y)))
        xb = x.clone()
        yb = y.clone()
        xb[:k, :, :size, :size] = x.max()
        yb[:k] = target
        return xb, yb


# ---------------------------------------------------------------------------
# Canonically named, recipient-aware DFL attacks.


def _base_model(candidate: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
    base = info.get("base_model")
    if base is None:
        return np.zeros_like(candidate)
    return _same_shape(base, candidate, "base_model")


class SignReversal(MessageAttack):
    """Reverse the honest local model delta around the sender's base model."""

    name = "sign_reversal"
    view = "sender_local"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        base = _base_model(value, info)
        scale = float(self.params.get("scale", 1.0))
        return base - scale * (value - base)


class ModelReplacement(MessageAttack):
    """Boost the honest local delta around its base model (10x by default)."""

    name = "model_replacement"
    view = "sender_local"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        base = _base_model(value, info)
        scale = float(self.params.get("scale", 10.0))
        return base + scale * (value - base)


def _candidate_mapping(info: Mapping[str, Any]) -> Mapping[Any, Any]:
    for key in ("honest_candidates", "neighbor_candidates", "reference_candidates"):
        value = info.get(key)
        if isinstance(value, Mapping):
            return value
    raise ValueError(
        "attack requires a mapping in info['honest_candidates'], "
        "info['neighbor_candidates'], or info['reference_candidates']"
    )


class ALIE(MessageAttack):
    """A Little Is Enough: coordinate-wise ``mean + direction*z*std``.

    The attack requires the candidates visible to the adversary in
    ``reference_candidates`` (or ``honest_candidates``).  ``direction`` is -1
    by default and may be set to +1; ``z`` defaults to 1.5.  Population standard
    deviation is used, matching the usual empirical ALIE construction.
    """

    name = "alie"
    view = "omniscient_recipient_view"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        refs = _candidate_mapping(info)
        arrays = [
            _same_shape(item, value, "reference candidate")
            for peer, item in refs.items()
            if peer != sender and str(peer) != str(sender)
        ]
        if not arrays:
            raise ValueError("ALIE requires at least one non-sender reference candidate")
        stack = np.stack(arrays, axis=0)
        mean = np.mean(stack, axis=0)
        std = np.std(stack, axis=0, ddof=0)
        z = float(self.params.get("z", 1.5))
        direction = float(self.params.get("direction", -1.0))
        if direction not in (-1.0, 1.0):
            raise ValueError("ALIE direction must be -1 or +1")
        return np.asarray(mean + direction * z * std, dtype=value.dtype)


class RecipientEquivocation(MessageAttack):
    """Send a deterministic, distinct perturbation to each recipient."""

    name = "equivocation"
    view = "sender_local"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        center = _same_shape(info.get("attack_center", value), value, "attack_center")
        magnitude = float(self.params.get("magnitude", 1.0))
        if magnitude < 0:
            raise ValueError("equivocation magnitude must be nonnegative")
        if magnitude == 0 or value.size == 0:
            return np.array(center, copy=True)
        rng = self._rng(sender, recipient, info, domain="recipient-equivocation")
        direction = rng.standard_normal(value.shape)
        norm = float(np.linalg.norm(direction))
        if norm == 0:  # defensive: practically unreachable, but keeps the contract total
            direction.flat[0] = 1.0
            norm = 1.0
        return np.asarray(center + magnitude * direction / norm, dtype=value.dtype)


# Concise public class name; the longer name documents the recipient-aware
# property at call sites that benefit from it.
Equivocation = RecipientEquivocation


class AntipodalRecipientSplit(MessageAttack):
    """Diagnostic sender-local antipodal recipient split.

    This helper is deliberately not named ``dissensus``: it is not the
    omniscient cancellation construction defined by He et al.
    """

    name = "antipodal_split"
    view = "sender_local"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        center = _same_shape(info.get("attack_center", value), value, "attack_center")
        magnitude = float(self.params.get("magnitude", 1.0))
        if magnitude < 0:
            raise ValueError("antipodal_split magnitude must be nonnegative")
        if magnitude == 0 or value.size == 0:
            return np.array(center, copy=True)

        recipients: Sequence[Any] = info.get("recipients", ())
        ordered = sorted(set(recipients), key=lambda peer: str(peer))
        if recipient not in ordered and str(recipient) not in {str(peer) for peer in ordered}:
            ordered.append(recipient)
            ordered.sort(key=lambda peer: str(peer))
        rank = next(index for index, peer in enumerate(ordered) if str(peer) == str(recipient))
        sign = -1.0 if rank % 2 == 0 else 1.0
        rng = self._rng(
            sender,
            recipient,
            info,
            domain="dissensus-direction",
            recipient_specific=False,
        )
        direction = rng.standard_normal(value.shape)
        norm = float(np.linalg.norm(direction))
        if norm == 0:
            direction.flat[0] = 1.0
            norm = 1.0
        return np.asarray(center + sign * magnitude * direction / norm, dtype=value.dtype)


class AntipodalUpdateSplit(MessageAttack):
    """Alternate signed multiples of the sender's actual local update.

    Unlike the legacy diagnostic ``antipodal_split``, this primary attack is
    scale-aware: every recipient sees either ``+scale`` or ``-scale`` times
    the sender's honest candidate displacement from its own round base.
    """

    name = "antipodal_update_split"
    view = "sender_local"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        base = _base_model(value, info)
        scale = float(self.params.get("scale", 10.0))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("antipodal_update_split scale must be finite and positive")
        recipients: Sequence[Any] = info.get("recipients", ())
        ordered = sorted(set(recipients), key=lambda peer: str(peer))
        if recipient not in ordered and str(recipient) not in {str(peer) for peer in ordered}:
            ordered.append(recipient)
            ordered.sort(key=lambda peer: str(peer))
        rank = next(index for index, peer in enumerate(ordered) if str(peer) == str(recipient))
        sign = -1.0 if rank % 2 == 0 else 1.0
        return np.asarray(base + sign * scale * (value - base), dtype=value.dtype)


def _unit(vector: np.ndarray) -> np.ndarray:
    """Return a unit vector, using a scaled norm so large inputs cannot overflow."""

    if vector.size == 0:
        return np.zeros_like(vector)
    scale = float(np.max(np.abs(vector)))
    if not np.isfinite(scale) or scale == 0.0:
        unit = np.zeros_like(vector)
        unit.flat[0] = 1.0
        return unit
    scaled = vector / scale
    norm = float(np.linalg.norm(scaled))
    if norm == 0.0:
        unit = np.zeros_like(vector)
        unit.flat[0] = 1.0
        return unit
    return np.asarray(scaled / norm, dtype=vector.dtype)


def _reference_radius(info: Mapping[str, Any], params: Mapping[str, Any]) -> float:
    """Read the defense's public clipping radius from the attack view.

    The radius is a deterministic function of the published privacy
    parameters, so a Byzantine peer knows it exactly.  Radius-aware attacks
    therefore assume no secret and are applied identically to every compared
    method, including the ones that do not clip.
    """

    for source in (params, info):
        value = source.get("clipping_radius")
        if value is not None:
            radius = float(value)
            if not np.isfinite(radius) or radius <= 0.0:
                raise ValueError("clipping_radius must be finite and positive")
            return radius
    raise ValueError("radius-aware attacks require info['clipping_radius']")


class RadiusSaturatingCollusion(MessageAttack):
    """Coherent, non-omniscient adversary that saturates the clipping ball.

    Every colluder sends ``base + overshoot * tau * u`` for one shared unit
    direction ``u`` opposing the mean local displacement the colluders
    themselves computed.  The overshoot only guarantees that the recipient's
    self-centered difference leaves the radius-``tau`` ball, so the applied
    Byzantine term has norm ``W_ij tau`` in direction ``u`` at every attacked
    edge simultaneously.  Coherence across colluders and rounds is what makes
    this the worst case: an equally large but incoherent perturbation partly
    cancels in the mixing sum.

    The view is colluder-local (own candidates, own bases, the public radius);
    it does not read any honest peer's current model.
    """

    name = "radius_saturating_collusion"
    view = "colluder_view"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        base = _base_model(value, info)
        radius = _reference_radius(info, self.params)
        overshoot = float(self.params.get("overshoot", 64.0))
        if not np.isfinite(overshoot) or overshoot <= 1.0:
            raise ValueError("radius_saturating_collusion overshoot must exceed 1")
        colluders = info.get("byzantine_candidates") or {}
        colluder_bases = info.get("byzantine_base_models") or {}
        displacement = np.zeros_like(value)
        contributors = 0
        for peer in sorted(colluders, key=str):
            peer_candidate = _same_shape(colluders[peer], value, "colluder candidate")
            peer_base = _same_shape(
                _lookup(colluder_bases, peer, default=base), value, "colluder base"
            )
            displacement += peer_candidate - peer_base
            contributors += 1
        if contributors == 0:
            displacement = value - base
        direction = _unit(-displacement)
        return np.asarray(base + overshoot * radius * direction, dtype=value.dtype)


class RadiusSaturatingTargeted(MessageAttack):
    """Omniscient worst case that attains the influence bound with equality.

    For recipient ``i`` the colluders send ``y_i + tau * u`` where ``u``
    opposes the recipient's honest weighted gossip pull.  The self-centered
    difference then has norm exactly ``tau``, so clipping is a no-op and the
    applied Byzantine term equals ``W_ij tau`` in the least favourable
    direction.  This certifies that Proposition~1 is tight rather than loose.
    """

    name = "radius_saturating_targeted"
    view = "omniscient_recipient_view"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        radius = _reference_radius(info, self.params)
        candidates = _candidate_mapping(info)
        weights = _mixing_weights(info, recipient)
        byzantine = _peer_set(info.get("byzantine_senders"), sender)
        byzantine_text = {str(peer) for peer in byzantine}
        recipient_raw = _lookup(candidates, recipient)
        if recipient_raw is None:
            raise ValueError("radius_saturating_targeted requires the recipient candidate")
        recipient_candidate = _same_shape(recipient_raw, value, "recipient candidate")
        pull = np.zeros_like(value)
        for peer, raw_candidate in candidates.items():
            if str(peer) in byzantine_text or str(peer) == str(recipient):
                continue
            weight = _lookup(weights, peer)
            if weight is None:
                raise ValueError(
                    f"radius_saturating_targeted has no mixing weight for {peer!r}"
                )
            pull += float(weight) * (
                _same_shape(raw_candidate, value, "honest candidate") - recipient_candidate
            )
        direction = _unit(-pull)
        return np.asarray(recipient_candidate + radius * direction, dtype=value.dtype)


class Dissensus(MessageAttack):
    """ClippedGossip's recipient-aware dissensus cancellation attack.

    For recipient ``i``, every colluding Byzantine neighbor sends

    ``x_i - epsilon * sum_{k in H} W[i,k] * (x_k - x_i) / sum_{b in B} W[i,b]``.

    Thus the combined Byzantine gossip difference is ``-epsilon`` times the
    honest gossip difference; ``epsilon=1`` cancels the honest gossip step.
    The construction requires the recipient's current honest-neighbor
    candidates, row weights, and active Byzantine-neighbor set.
    """

    name = "dissensus"
    view = "omniscient_recipient_view"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        candidates = _candidate_mapping(info)
        weights = _mixing_weights(info, recipient)
        byzantine = _peer_set(info.get("byzantine_senders"), sender)
        recipient_raw = _lookup(candidates, recipient)
        if recipient_raw is None:
            raise ValueError("dissensus requires the recipient candidate")
        recipient_candidate = _same_shape(
            recipient_raw, value, "recipient candidate"
        )
        epsilon = float(self.params.get("epsilon", 1.5))
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("dissensus epsilon must be finite and positive")

        honest_difference = np.zeros_like(value)
        honest_count = 0
        for peer, raw_candidate in candidates.items():
            if peer in byzantine or str(peer) in {str(item) for item in byzantine}:
                continue
            weight = _lookup(weights, peer)
            if weight is None:
                raise ValueError(f"dissensus has no mixing weight for {peer!r}")
            weight = float(weight)
            if not np.isfinite(weight) or weight < 0.0:
                raise ValueError("dissensus mixing weights must be finite and nonnegative")
            peer_candidate = _same_shape(raw_candidate, value, "honest candidate")
            if str(peer) != str(recipient):
                honest_difference += weight * (peer_candidate - recipient_candidate)
                honest_count += 1
        if honest_count == 0:
            raise ValueError("dissensus requires at least one honest neighbor candidate")
        byzantine_weight = _byzantine_weight(weights, byzantine)
        return np.asarray(
            recipient_candidate
            - epsilon * honest_difference / byzantine_weight,
            dtype=value.dtype,
        )


def _mixing_weights(info: Mapping[str, Any], recipient: Any) -> Mapping[Any, float]:
    raw = info.get("mixing_weights", info.get("weights"))
    if not isinstance(raw, Mapping):
        raise ValueError("attack requires info['mixing_weights']")
    nested = _lookup(raw, recipient)
    if isinstance(nested, Mapping):
        return nested
    return raw


def _weighted_honest_sum(
    candidate: np.ndarray,
    candidates: Mapping[Any, Any],
    weights: Mapping[Any, float],
    byzantine: set[Any],
    *,
    excluded: set[Any] | None = None,
) -> np.ndarray:
    excluded_text = {str(peer) for peer in (excluded or set())}
    byzantine_text = {str(peer) for peer in byzantine}
    total = np.zeros_like(candidate)
    for peer, peer_candidate in candidates.items():
        if str(peer) in byzantine_text or str(peer) in excluded_text:
            continue
        weight = _lookup(weights, peer)
        if weight is None:
            continue
        total += float(weight) * _same_shape(peer_candidate, candidate, "honest candidate")
    return total


def _byzantine_weight(weights: Mapping[Any, float], byzantine: set[Any]) -> float:
    total = 0.0
    for peer in byzantine:
        weight = _lookup(weights, peer)
        if weight is not None:
            total += float(weight)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("recipient must assign positive total weight to Byzantine sender(s)")
    return total


class StateOverride(MessageAttack):
    """Raynal--Pasquini--Troncoso state-override attack.

    For linear mixing at recipient ``i``, colluding Byzantine peers all send

    ``(target - sum_{j in H} W[i,j] * candidate[j]) / sum_{b in B} W[i,b]``.

    Their combined contribution therefore sets the recipient's mixed state to
    ``target`` exactly.  The attack requires omniscient honest candidates,
    recipient mixing weights, and ``target_model`` in ``info`` or parameters.
    """

    name = "state_override"
    view = "omniscient_recipient_view"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        target_raw = info.get("target_model", self.params.get("target_model"))
        if target_raw is None:
            raise ValueError("state_override requires target_model")
        target = _same_shape(target_raw, value, "target_model")
        candidates = _candidate_mapping(info)
        weights = _mixing_weights(info, recipient)
        byzantine = _peer_set(info.get("byzantine_senders"), sender)
        honest_sum = _weighted_honest_sum(value, candidates, weights, byzantine)
        return np.asarray(
            (target - honest_sum) / _byzantine_weight(weights, byzantine),
            dtype=value.dtype,
        )


class ModelSteering(StateOverride):
    """Descriptive alias for the state-override mechanics."""

    name = "model_steering"


class SandtrapPeerIsolation(MessageAttack):
    """Raynal--Pasquini--Troncoso sandtrap (peer-isolation) attack.

    To the victim, colluding Byzantine peers cancel all honest mixing
    contributions and preserve the victim's own candidate.  To non-victims,
    they send the weighted honest contribution excluding the victim, as in the
    paper's construction.
    """

    name = "peer_isolation"
    view = "omniscient_recipient_view"

    def craft_peer_message(self, sender, recipient, candidate, info=None):
        info = info or {}
        value = _copy_candidate(candidate)
        victim = info.get("victim_id", self.params.get("victim_id"))
        if victim is None:
            raise ValueError("peer_isolation requires victim_id")
        candidates = _candidate_mapping(info)
        weights = _mixing_weights(info, recipient)
        byzantine = _peer_set(info.get("byzantine_senders"), sender)

        if str(recipient) == str(victim):
            victim_raw = info.get("victim_candidate", _lookup(candidates, victim))
            if victim_raw is None:
                raise ValueError("peer_isolation requires the victim candidate")
            victim_candidate = _same_shape(victim_raw, value, "victim_candidate")
            honest_sum = _weighted_honest_sum(value, candidates, weights, byzantine)
            return np.asarray(
                (victim_candidate - honest_sum) / _byzantine_weight(weights, byzantine),
                dtype=value.dtype,
            )

        return np.asarray(
            _weighted_honest_sum(
                value,
                candidates,
                weights,
                byzantine,
                excluded={victim},
            ),
            dtype=value.dtype,
        )


class Sandtrap(SandtrapPeerIsolation):
    """Canonical paper-name alias for :class:`SandtrapPeerIsolation`."""

    name = "sandtrap"


# Plan-facing name; ``SandtrapPeerIsolation`` retains the primary paper's term.
PeerIsolation = SandtrapPeerIsolation


_MESSAGE_REGISTRY = {
    attack.name: attack
    for attack in (
        SignReversal,
        ModelReplacement,
        ALIE,
        RecipientEquivocation,
        AntipodalRecipientSplit,
        AntipodalUpdateSplit,
        RadiusSaturatingCollusion,
        RadiusSaturatingTargeted,
        Dissensus,
        StateOverride,
        ModelSteering,
        SandtrapPeerIsolation,
        Sandtrap,
        Backdoor,
    )
}


def _config_parts(cfg_attack: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(cfg_attack, str):
        return cfg_attack.lower(), {}
    if isinstance(cfg_attack, Mapping):
        name = str(cfg_attack.get("name", "none")).lower()
        return name, dict(cfg_attack.get("params", {}) or {})
    name = str(getattr(cfg_attack, "name", "none") or "none").lower()
    return name, dict(getattr(cfg_attack, "params", {}) or {})


def attack_view(name: str) -> str:
    """Return the declared knowledge an attack requires.

    This registry is the single source of truth used by the runner (to decide
    which candidates to expose), by the emulator (to refuse attacks whose view
    it cannot supply), and by the manifest (to record what the adversary was
    allowed to see).
    """

    key = str(name).lower()
    if key == "none":
        return "sender_local"
    attack_type = _MESSAGE_REGISTRY.get(key)
    if attack_type is None:
        raise ValueError(f"Unknown DFL message attack '{name}'")
    return str(attack_type.view)


def available_message_attacks() -> tuple[str, ...]:
    """Return canonical public DFL attack names."""

    return tuple(sorted(_MESSAGE_REGISTRY))


def get_message_attack(cfg_attack: Any, num_classes: int = 10) -> MessageAttack | None:
    """Construct a recipient-aware attack from a name, mapping, or config object."""

    name, params = _config_parts(cfg_attack)
    if name == "none":
        return None
    attack_type = _MESSAGE_REGISTRY.get(name)
    if attack_type is None:
        raise ValueError(
            f"Unknown DFL message attack '{name}'. Known: {list(available_message_attacks())}"
        )
    return attack_type(params=params, num_classes=num_classes)
