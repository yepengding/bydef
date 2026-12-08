"""Auditable record-level DP-SGD for honest decentralized peers.

The trainer owns one shared GPU model buffer and one private state per honest
peer.  Each state contains a persistent RDP accountant and a persistent ChaCha
stream used for both Poisson sampling and Gaussian noise.  Only commitments
and accountant scalars leave this object; seed material is never serialized.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import secrets
import warnings
from functools import lru_cache
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dp_accounting import dp_event as google_dp_event
from dp_accounting import rdp as google_rdp
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.grad_sample import GradSampleModuleFastGradientClipping
from opacus.optimizers import DPOptimizerFastGradientClipping
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed
from opacus.utils.fast_gradient_clipping_utils import DPLossFastGradientClipping
from randomgen import ChaCha

from ..clients.trainer import LocalResult
from ..models.params import flatten_params, set_flat_params
from .audit import MechanismFault


# Domain separation tags are versioned on purpose: changing one changes
# every derived stream, so the suffix records which scheme produced a
# commitment rather than which release of the artifact wrote it.
_COMMITMENT_DOMAIN = b"bydef-v3-private-peer-seed-commitment\x00"
_INDEPENDENT_RDP_ORDERS = tuple(value / 10 for value in range(20, 110)) + tuple(
    range(11, 64)
) + (128, 256, 512, 1024)


class PrivacyBudgetError(RuntimeError):
    """Raised before a private peer can release beyond its declared budget."""


@lru_cache(maxsize=4096)
def _calibrate_noise_multiplier_scalar(
    sample_rate: float,
    steps: int,
    target_epsilon: float,
    target_delta: float,
) -> float:
    opacus_candidate = float(
        get_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            sample_rate=sample_rate,
            steps=steps,
            accountant="rdp",
            epsilon_tolerance=1e-4,
        )
    )
    if independent_epsilon_for_schedule(
        noise_multiplier=opacus_candidate,
        sample_rate=sample_rate,
        steps=steps,
        delta=target_delta,
    ) <= target_epsilon:
        return opacus_candidate

    lower = opacus_candidate
    upper = opacus_candidate * 1.05
    while independent_epsilon_for_schedule(
        noise_multiplier=upper,
        sample_rate=sample_rate,
        steps=steps,
        delta=target_delta,
    ) > target_epsilon:
        upper *= 1.05
    for _ in range(24):
        midpoint = (lower + upper) / 2.0
        if independent_epsilon_for_schedule(
            noise_multiplier=midpoint,
            sample_rate=sample_rate,
            steps=steps,
            delta=target_delta,
        ) <= target_epsilon:
            upper = midpoint
        else:
            lower = midpoint
    return float(upper)


def calibrate_noise_multiplier(
    *,
    sample_rates: Mapping[str, float] | list[float] | tuple[float, ...],
    steps: int,
    target_epsilon: float,
    target_delta: float,
) -> float:
    """Calibrate against both Opacus and an independent Google RDP accountant."""

    rates = list(sample_rates.values()) if isinstance(sample_rates, Mapping) else list(sample_rates)
    if not rates or any(not math.isfinite(q) or not 0 < q <= 1 for q in rates):
        raise ValueError("sample_rates must be a non-empty collection in (0, 1]")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(target_epsilon) or target_epsilon <= 0:
        raise ValueError("target_epsilon must be finite and positive")
    if not math.isfinite(target_delta) or not 0 < target_delta < 1:
        raise ValueError("target_delta must lie in (0, 1)")
    value = _calibrate_noise_multiplier_scalar(
        max(float(q) for q in rates),
        steps,
        float(target_epsilon),
        float(target_delta),
    )
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError("Opacus returned an invalid noise multiplier")
    return float(value)


def epsilon_for_schedule(
    *, noise_multiplier: float, sample_rate: float, steps: int, delta: float
) -> float:
    """Recompute the Opacus RDP result for a fixed schedule."""

    accountant = RDPAccountant()
    for _ in range(steps):
        accountant.step(
            noise_multiplier=float(noise_multiplier),
            sample_rate=float(sample_rate),
        )
    return float(accountant.get_epsilon(delta=float(delta)))


@lru_cache(maxsize=16384)
def independent_epsilon_for_schedule(
    *, noise_multiplier: float, sample_rate: float, steps: int, delta: float
) -> float:
    """Cross-check add/remove Poisson-SGM RDP with Google dp-accounting.

    Orders below two are excluded because the independent implementation can
    fail to converge there for publication sample rates. The retained grid
    contains every Opacus order from 2 through 63 plus four larger integer
    orders; omitting orders can only make the resulting epsilon bound more
    conservative.
    """

    accountant = google_rdp.RdpAccountant(orders=_INDEPENDENT_RDP_ORDERS)
    event = google_dp_event.PoissonSampledDpEvent(
        float(sample_rate),
        google_dp_event.GaussianDpEvent(float(noise_multiplier)),
    )
    accountant.compose(event, count=int(steps))
    return float(accountant.get_epsilon(target_delta=float(delta)))


@dataclass(frozen=True, slots=True)
class PrivacyPeerReport:
    peer_id: str
    mechanism: str
    accountant: str
    sampling: str
    rng: str
    secure_noise_draws: int
    sample_rate: float
    expected_batch_size: int
    max_grad_norm: float
    noise_multiplier: float
    steps: int
    max_steps: int
    epsilon: float
    delta: float
    seed_commitment: str
    accountant_digest: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _PeerPrivacyState:
    __slots__ = (
        "peer_id",
        "sample_rate",
        "accountant",
        "generator",
        "noise_multiplier",
        "seed_commitment",
        "steps",
    )

    def __init__(
        self,
        peer_id: str,
        sample_rate: float,
        noise_multiplier: float,
        *,
        seed_material: bytes | None = None,
    ) -> None:
        material = secrets.token_bytes(32) if seed_material is None else bytes(seed_material)
        if len(material) < 32:
            raise ValueError("private test seed material must contain at least 32 bytes")
        stream_seed = hashlib.sha256(
            b"bydef-v3-private-peer-chacha-stream\x00"
            + peer_id.encode("utf-8")
            + b"\x00"
            + material
        ).digest()
        entropy = np.frombuffer(stream_seed, dtype="<u8").tolist()
        self.peer_id = peer_id
        self.sample_rate = float(sample_rate)
        self.noise_multiplier = float(noise_multiplier)
        self.accountant = RDPAccountant()
        self.generator = np.random.Generator(ChaCha(key=entropy, rounds=20))
        self.seed_commitment = hashlib.sha256(
            _COMMITMENT_DOMAIN + peer_id.encode("utf-8") + b"\x00" + material
        ).hexdigest()
        self.steps = 0


class _ChaChaGhostOptimizer(DPOptimizerFastGradientClipping):
    """Opacus ghost-clipping optimizer with four-draw ChaCha noise."""

    def __init__(self, *args, chacha_generator: np.random.Generator, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._chacha_generator = chacha_generator

    def add_noise(self) -> None:
        standard_deviation = float(self.noise_multiplier * self.max_grad_norm)
        for parameter in self.params:
            _check_processed_flag(parameter.summed_grad)
            shape = tuple(parameter.summed_grad.shape)
            if standard_deviation == 0.0:
                noise = torch.zeros_like(parameter.summed_grad)
            else:
                # Match Opacus secure_mode's floating-point hardening: discard
                # one draw, then sum four independent Gaussian draws and divide
                # by two so the requested standard deviation is preserved.
                total = _four_draw_gaussian(
                    self._chacha_generator, shape, standard_deviation
                )
                noise = torch.from_numpy(total).to(
                    device=parameter.summed_grad.device,
                    dtype=parameter.summed_grad.dtype,
                )
            parameter.grad = (parameter.summed_grad + noise).view_as(parameter)
            _mark_as_processed(parameter.summed_grad)


def _four_draw_gaussian(
    generator: np.random.Generator, shape: tuple[int, ...], standard_deviation: float
) -> np.ndarray:
    """Floating-point-hardened Gaussian used by every parameter tensor."""

    generator.standard_normal()  # discard the first generated Gaussian
    total = np.zeros(shape, dtype=np.float64)
    for _ in range(4):
        total += generator.standard_normal(shape)
    total *= float(standard_deviation) / 2.0
    return total


class PrivateLocalTrainer:
    """One-step Poisson DP-SGD with a shared model and persistent peer states."""

    def __init__(
        self,
        model: nn.Module,
        fed_cfg: Any,
        privacy_cfg: Any,
        *,
        device: str,
        sample_rates: Mapping[str, float],
        noise_multiplier: float | Mapping[str, float],
        max_steps: int,
        deterministic_test_seeds: Mapping[str, bytes] | None = None,
        mechanism_fault: "MechanismFault | None" = None,
    ) -> None:
        if privacy_cfg.mechanism != "record_dp_sgd":
            raise ValueError("PrivateLocalTrainer requires mechanism=record_dp_sgd")
        if device != "cuda" and deterministic_test_seeds is None:
            raise ValueError("non-test private training requires CUDA")
        rates = {peer: float(value) for peer, value in sample_rates.items()}
        if not rates:
            raise ValueError("sample_rates cannot be empty")
        if any(not math.isfinite(value) or not 0 < value <= 1 for value in rates.values()):
            raise ValueError("sample_rates must be fixed public values in (0, 1]")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.fed = fed_cfg
        self.privacy = privacy_cfg
        self.device = device
        self.max_steps = int(max_steps)
        # A declared fault changes what the *implementation* does while the
        # accountant keeps reporting the declared schedule.  The transcript
        # therefore leaks more than the manifest claims, which is exactly the
        # condition the empirical audit has to detect.
        self.fault = mechanism_fault or MechanismFault()
        self._effective_max_grad_norm = self.fault.effective_max_grad_norm(
            float(privacy_cfg.max_grad_norm)
        )
        self.model = GradSampleModuleFastGradientClipping(
            model.to(device),
            batch_first=True,
            loss_reduction="mean",
            max_grad_norm=self._effective_max_grad_norm,
            use_ghost_clipping=True,
        )
        seeds = dict(deterministic_test_seeds or {})
        if deterministic_test_seeds is not None and set(seeds) != set(rates):
            raise ValueError("deterministic test seeds must cover exactly the private peers")
        if isinstance(noise_multiplier, Mapping):
            multipliers = {peer: float(value) for peer, value in noise_multiplier.items()}
            if set(multipliers) != set(rates):
                raise ValueError("noise multipliers must cover exactly the private peers")
        else:
            multipliers = {peer: float(noise_multiplier) for peer in rates}
        if any(not math.isfinite(value) or value <= 0 for value in multipliers.values()):
            raise ValueError("noise multipliers must be finite and positive")
        self._states = {
            peer: _PeerPrivacyState(
                peer,
                rates[peer],
                multipliers[peer],
                seed_material=seeds.get(peer),
            )
            for peer in rates
        }

    def _optimizer(self, state: _PeerPrivacyState) -> tuple[_ChaChaGhostOptimizer, Any]:
        if str(self.fed.optimizer).lower() != "sgd":
            raise ValueError("record_dp_sgd currently supports only SGD")
        base = torch.optim.SGD(
            self.model.parameters(),
            lr=float(self.fed.lr),
            momentum=float(self.fed.momentum),
            weight_decay=float(self.fed.weight_decay),
        )
        optimizer = _ChaChaGhostOptimizer(
            base,
            noise_multiplier=self.fault.effective_noise_multiplier(
                state.noise_multiplier
            ),
            max_grad_norm=self._effective_max_grad_norm,
            expected_batch_size=int(self.privacy.expected_batch_size),
            loss_reduction="mean",
            chacha_generator=state.generator,
        )
        criterion = DPLossFastGradientClipping(
            self.model,
            optimizer,
            nn.CrossEntropyLoss(reduction="mean"),
            loss_reduction="mean",
        )
        return optimizer, criterion

    def train(
        self,
        peer_id: str,
        initial_flat: torch.Tensor,
        dataset: Any,
        *,
        poison_fn=None,
    ) -> LocalResult:
        """Produce exactly one private candidate release for ``peer_id``."""

        if poison_fn is not None:
            raise ValueError("honest private peers cannot use a data-poisoning transform")
        try:
            state = self._states[peer_id]
        except KeyError as exc:
            raise ValueError(f"unknown private peer {peer_id!r}") from exc
        if state.steps >= self.max_steps:
            raise PrivacyBudgetError(
                f"peer {peer_id} exhausted its {self.max_steps}-release privacy budget"
            )
        initial = initial_flat.to(self.device)
        set_flat_params(self.model, initial)
        self.model.train()
        optimizer, criterion = self._optimizer(state)
        optimizer.zero_grad()

        selected = np.flatnonzero(state.generator.random(len(dataset)) < state.sample_rate)
        total_loss = 0.0
        total_n = int(selected.size)
        if total_n:
            loader = DataLoader(
                Subset(dataset, selected.tolist()),
                batch_size=total_n,
                shuffle=False,
                drop_last=False,
            )
            xb, yb = next(iter(loader))
            xb, yb = xb.to(self.device), yb.to(self.device)
            output = self.model(xb)
            loss = criterion(output, yb)
            total_loss = float(loss.loss_per_sample.detach().mean().item())
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Full backward hook is firing when gradients are computed.*",
                    category=UserWarning,
                )
                loss.backward()
        else:
            # The empty Poisson batch still consumes one Gaussian mechanism.
            for parameter in self.model.parameters():
                parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        state.accountant.step(
            noise_multiplier=state.noise_multiplier,
            sample_rate=state.sample_rate,
        )
        state.steps += 1

        end = flatten_params(self.model)
        update = (initial - end).detach().cpu()
        return LocalResult(
            update=update,
            loss=total_loss,
            n_samples=total_n,
            raw_norm=float(update.norm().item()),
        )

    def report(self, peer_id: str, *, delta: float) -> PrivacyPeerReport:
        state = self._states[peer_id]
        epsilon = (
            float(state.accountant.get_epsilon(delta=float(delta)))
            if state.steps
            else 0.0
        )
        public = {
            "accountant": "rdp",
            "delta": float(delta),
            "epsilon": epsilon,
            "max_grad_norm": float(self.privacy.max_grad_norm),
            "noise_multiplier": state.noise_multiplier,
            "sample_rate": state.sample_rate,
            "steps": state.steps,
        }
        digest = hashlib.sha256(
            json.dumps(public, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        return PrivacyPeerReport(
            peer_id=peer_id,
            mechanism=(
                "record_dp_sgd"
                if not self.fault.enabled
                else f"record_dp_sgd_faulted_{self.fault.kind}"
            ),
            accountant="rdp",
            sampling="poisson",
            rng="chacha20",
            secure_noise_draws=4,
            sample_rate=state.sample_rate,
            expected_batch_size=int(self.privacy.expected_batch_size),
            max_grad_norm=float(self.privacy.max_grad_norm),
            noise_multiplier=state.noise_multiplier,
            steps=state.steps,
            max_steps=self.max_steps,
            epsilon=epsilon,
            delta=float(delta),
            seed_commitment=state.seed_commitment,
            accountant_digest=digest,
        )

    def reports(self, *, delta: float) -> dict[str, dict[str, Any]]:
        return {
            peer: self.report(peer, delta=delta).as_dict()
            for peer in sorted(self._states)
        }
