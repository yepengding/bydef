"""Validated experiment parameters for synchronous decentralized training."""

import dataclasses
import math
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, get_args, get_origin


@dataclass
class RunConfig:
    """Top-level run identity, device, and reproducibility settings."""

    id: str = "default"
    seed: int = 0
    seeds: list[int] = field(default_factory=lambda: [0])
    mode: str = "dfl_sim"  # dfl_sim | dfl_emu
    output_dir: str = "results"
    device: str = "auto"  # auto | cuda | cpu
    precision: str = "fp32"  # fp32 | fp16 | bf16
    deterministic: bool = True
    # Optional publication-plan streams.  When empty, they are derived from
    # ``seed`` for interactive/smoke runs.
    seed_bundle: dict[str, int] = field(default_factory=dict)
    cell_id: str = ""
    execution_id: str = ""
    logical_cell_ids: list[str] = field(default_factory=list)
    semantic_execution_sha256: str = ""
    scope_tier_id: str = ""
    block: str = ""
    pairing_key: str = ""
    seed_pairing_key: str = ""
    plan_schema: str = ""
    publication_plan_sha256: str = ""
    calibration_report_sha256: str = ""
    budget_status: str = ""
    notes: str = ""


@dataclass
class DataConfig:
    """Dataset selection and peer partitioning."""

    dataset: str = "mnist"  # mnist | fmnist | cifar10
    data_root: str = "./data"
    partition: str = "dirichlet"
    # iid | dirichlet | pathological | topology_aligned | natural_user
    alpha: float = 0.5  # Dirichlet concentration
    shards_per_client: int = 2  # pathological partition
    topology_aligned_groups: int = 4
    topology_aligned_majority: float = 0.8
    n_clients: int = 10  # n
    batch_size: int = 64
    test_batch_size: int = 256
    subset_per_client: int = 0  # 0 -> use all assigned samples; >0 caps for speed
    development_fraction: float = 0.0  # publication cells reserve 0.10
    min_samples_per_client: int = 1
    # natural_user only: complete writers handed to each peer.  Writers are
    # never split, so this is the sole knob controlling per-peer dataset size.
    writers_per_peer: int = 10


@dataclass
class ModelConfig:
    name: str = "auto"  # auto picks a per-dataset default in models/registry


@dataclass
class FedConfig:
    """Local optimization hyper-parameters."""

    rounds: int = 10
    local_epochs: int = 1
    local_steps: int = 0  # if > 0, use a fixed number of SGD steps instead of epochs
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 0.0
    optimizer: str = "sgd"
    dropout_rate: float = 0.0  # per-round peer churn rate (0 = all online)


@dataclass
class TopologyConfig:
    """Communication graph G = (V, E, W)."""

    kind: str = "ring"  # complete | ring | random_regular | dcliques
    degree: int = 6
    seed: int = 0
    require_connected: bool = True
    clique_size: int = 5
    inter_clique_edges: int = 2


@dataclass
class DflConfig:
    """Peer-to-peer learning and robust neighbour mixing.

    ``local_byzantine_budget`` is an upper bound on how many Byzantine
    neighbours an honest peer may have; it is never a list of known Byzantine
    identities.  ``clipping_kappa`` is the Bydef radius multiple: the mixing
    threshold is ``kappa`` times the expected magnitude of one honest peer's
    per-step privacy noise.
    """

    enabled: bool = False
    algorithm: str = "csplus_rg"
    # local_sgd | dpsgd | bridge_trimmed | clipped_gossip | nna |
    # csplus_rg | fixed_radius_clipping
    schedule: str = "synchronous"
    exchange: str = "model"
    local_steps: int = 1
    gossip_steps: int = 1
    local_byzantine_budget: int = 0
    clipping_radius: float = 5.0  # only used when no privacy-calibrated radius exists
    trim_count: int = 0  # 0 -> local_byzantine_budget
    gossip_lr: float = 0.0  # 0 -> rule/topology-derived default
    threshold_rule: str = "weighted_csplus"
    missing_neighbor_policy: str = "self_weight"
    churn_mean_outage: int = 3
    clipping_kappa: float = 1.0
    gpu_concurrency: int = 0  # 0 -> interactive auto; publication plans lock it


@dataclass
class PrivacyConfig:
    """Record-level privacy mechanism for honest peers.

    A zero ``noise_multiplier`` requests an accountant-calibrated common value
    once the peer partition sizes are known.  It is never interpreted as a
    noiseless private execution.
    """

    mechanism: str = "none"  # none | record_dp_sgd
    target_epsilon: float = 8.0
    target_delta: float = 1e-5
    sampling: str = "poisson"
    expected_batch_size: int = 64
    accountant: str = "rdp"
    accounting_horizon_steps: int = 0  # 0 -> the configured run length
    max_grad_norm: float = 1.0
    noise_multiplier: float = 0.0  # 0 -> calibrate from worst honest sample rate
    rng: str = "chacha20"
    secure_noise_draws: int = 4
    release_policy: str = "one_candidate_per_peer_round"


@dataclass
class AuthConfig:
    """Peer message authentication.

    The single-host transports bind logical endpoint identity to graph edges.
    Ed25519 signing additionally gives message-origin integrity, recipient
    binding, and replay rejection.  It is not a deployed public-key
    infrastructure and makes no confidentiality claim.
    """

    message_authentication: str = "none"  # none | ed25519


@dataclass
class AuditConfig:
    """Empirical privacy auditing of the released candidate transcript.

    ``mechanism_fault`` deliberately breaks the private trainer so the audit's
    detection power can be demonstrated.  A faulted run can never be a claim
    source: it is admissible only inside the declared negative-control block.
    """

    mode: str = "none"  # none | canary_release
    regime: str = "none"  # none | deployment | high_rate
    canaries: int = 64
    confidence: float = 0.95
    seed: int = 0
    mechanism_fault: str = "none"  # none | noise_scaled_down | clipping_disabled
    mechanism_fault_factor: float = 8.0


@dataclass
class AttackConfig:
    """Adversary configuration.  ``num_byzantine`` is ``f``."""

    name: str = "none"
    num_byzantine: int = 0  # f; if 0 and fraction > 0, derived from fraction
    fraction: float = 0.0  # alternative way to specify f as a fraction of n
    placement: str = "dispersed"  # dispersed | topology_targeted | assumption_violation | uniform
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalConfig:
    dataset_split: str = "test"  # test | development
    test_every: int = 1
    accuracy_threshold: float = 0.7
    # Peer-set evaluation policy.  A zero chunk starts with all distinct peer
    # models; only calibration/smoke profiles may use auto_reduce after OOM.
    peer_evaluator_backend: str = "vmap"  # vmap | sequential
    peer_evaluator_chunk_size: int = 0
    peer_evaluator_oom_policy: str = "auto_reduce"  # auto_reduce | fail
    # Publication stress cells may treat a fail-closed numerical divergence as
    # a measured zero-utility outcome.  Every other cell fails the artifact.
    terminal_failure_policy: str = "fail"  # fail | stress_zero_utility_v1


STRESS_BLOCK = "oracle_backdoor_stress"
AUDIT_BLOCK = "privacy_audit"
AUDIT_POWER_BLOCK = "privacy_audit_power"


@dataclass
class ExperimentConfig:
    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    fed: FedConfig = field(default_factory=FedConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    dfl: DflConfig = field(default_factory=DflConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ----- convenience -------------------------------------------------
    @property
    def n(self) -> int:
        return self.data.n_clients

    @property
    def f(self) -> int:
        if self.attack.num_byzantine > 0:
            return self.attack.num_byzantine
        return int(round(self.attack.fraction * self.data.n_clients))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def validate(self) -> None:
        """Reject semantically impossible or publication-unsafe configs."""

        self._validate_run()
        self._validate_data()
        self._validate_optimization()
        self._validate_privacy()
        self._validate_evaluation()
        self._validate_publication_bindings()
        if self.dfl.enabled:
            self._validate_dfl()

    # ----- validation sections ------------------------------------------
    def _validate_run(self) -> None:
        if not isinstance(self.run.id, str) or not self.run.id.strip():
            raise ValueError("run.id must be a non-empty string")
        if self.run.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("run.device must be auto, cpu, or cuda")
        if not isinstance(self.run.deterministic, bool):
            raise ValueError("run.deterministic must be a boolean")
        if any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            for seed in self.run.seeds
        ):
            raise ValueError("run.seeds must contain only nonnegative integers")
        if self.run.mode not in {"dfl_sim", "dfl_emu"}:
            raise ValueError("run.mode must be dfl_sim or dfl_emu")
        if not self.dfl.enabled:
            raise ValueError("dfl.enabled must be true; there is no centralized path")

    def _validate_data(self) -> None:
        if self.n <= 0:
            raise ValueError("data.n_clients must be positive")
        publication_datasets = {"mnist", "fmnist", "cifar10", "femnist"}
        if self.run.cell_id and self.data.dataset not in publication_datasets:
            raise ValueError(f"unknown publication data.dataset {self.data.dataset!r}")
        if self.data.subset_per_client < 0:
            raise ValueError("data.subset_per_client cannot be negative")
        if not 0.0 <= self.data.development_fraction < 1.0:
            raise ValueError("data.development_fraction must lie in [0, 1)")
        if (
            isinstance(self.data.min_samples_per_client, bool)
            or not isinstance(self.data.min_samples_per_client, int)
            or self.data.min_samples_per_client <= 0
        ):
            raise ValueError("data.min_samples_per_client must be a positive integer")
        if not 0 <= self.f < self.n:
            raise ValueError(f"Byzantine count f={self.f} must satisfy 0 <= f < n={self.n}")
        if self.attack.num_byzantine > 0 and self.attack.fraction > 0:
            raise ValueError("declare either attack.num_byzantine or attack.fraction, not both")
        if self.data.batch_size <= 0 or self.data.test_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if self.data.partition == "dirichlet" and self.data.alpha <= 0:
            raise ValueError("data.alpha must be positive for a Dirichlet partition")
        if self.data.partition not in {
            "iid",
            "dirichlet",
            "pathological",
            "topology_aligned",
            "natural_user",
        }:
            raise ValueError(f"unknown data.partition {self.data.partition!r}")
        if (
            isinstance(self.data.writers_per_peer, bool)
            or not isinstance(self.data.writers_per_peer, int)
            or self.data.writers_per_peer <= 0
        ):
            raise ValueError("data.writers_per_peer must be a positive integer")
        if self.data.partition == "natural_user" and self.data.dataset != "femnist":
            raise ValueError(
                "natural_user partition requires a dataset with real user "
                "boundaries; only femnist has them"
            )
        if self.data.topology_aligned_groups <= 1 or self.data.topology_aligned_groups > self.n:
            raise ValueError("data.topology_aligned_groups must satisfy 2 <= groups <= n")
        if not 0.5 < self.data.topology_aligned_majority <= 1.0:
            raise ValueError("data.topology_aligned_majority must lie in (0.5, 1]")

    def _validate_optimization(self) -> None:
        if self.fed.rounds <= 0 or self.fed.local_epochs <= 0:
            raise ValueError("fed.rounds and fed.local_epochs must be positive")
        if self.fed.local_steps < 0:
            raise ValueError("fed.local_steps cannot be negative")
        for label, value in (
            ("fed.lr", self.fed.lr),
            ("fed.momentum", self.fed.momentum),
            ("fed.weight_decay", self.fed.weight_decay),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and nonnegative")
        if self.fed.lr == 0:
            raise ValueError("fed.lr must be positive")
        if not 0.0 <= self.fed.dropout_rate < 1.0:
            raise ValueError("fed.dropout_rate must satisfy 0 <= rate < 1")

    def _validate_privacy(self) -> None:
        if self.auth.message_authentication not in {"none", "ed25519"}:
            raise ValueError("auth.message_authentication must be none or ed25519")
        if self.privacy.mechanism not in {"none", "record_dp_sgd"}:
            raise ValueError("privacy.mechanism must be none or record_dp_sgd")
        if not math.isfinite(self.privacy.target_epsilon) or self.privacy.target_epsilon <= 0:
            raise ValueError("privacy.target_epsilon must be finite and positive")
        if not math.isfinite(self.privacy.target_delta) or not 0 < self.privacy.target_delta < 1:
            raise ValueError("privacy.target_delta must lie in (0, 1)")
        if self.privacy.sampling != "poisson":
            raise ValueError("privacy.sampling must be poisson")
        if (
            isinstance(self.privacy.expected_batch_size, bool)
            or not isinstance(self.privacy.expected_batch_size, int)
            or self.privacy.expected_batch_size <= 0
        ):
            raise ValueError("privacy.expected_batch_size must be a positive integer")
        if self.privacy.accountant != "rdp":
            raise ValueError("privacy.accountant must be rdp")
        if (
            isinstance(self.privacy.accounting_horizon_steps, bool)
            or not isinstance(self.privacy.accounting_horizon_steps, int)
            or self.privacy.accounting_horizon_steps < 0
        ):
            raise ValueError("privacy.accounting_horizon_steps must be a nonnegative integer")
        if (
            self.privacy.accounting_horizon_steps
            and self.privacy.accounting_horizon_steps < self.fed.rounds
        ):
            raise ValueError("privacy accounting horizon cannot be shorter than the run")
        if not math.isfinite(self.privacy.max_grad_norm) or self.privacy.max_grad_norm <= 0:
            raise ValueError("privacy.max_grad_norm must be finite and positive")
        if (
            not math.isfinite(self.privacy.noise_multiplier)
            or self.privacy.noise_multiplier < 0
        ):
            raise ValueError("privacy.noise_multiplier must be finite and nonnegative")
        if self.privacy.rng != "chacha20":
            raise ValueError("privacy.rng must be chacha20")
        if self.privacy.secure_noise_draws != 4:
            raise ValueError("privacy.secure_noise_draws must be exactly four")
        if self.privacy.release_policy != "one_candidate_per_peer_round":
            raise ValueError("privacy.release_policy must be one_candidate_per_peer_round")
        self._validate_audit()

    def _validate_audit(self) -> None:
        if self.audit.mode not in {"none", "canary_release"}:
            raise ValueError("audit.mode must be none or canary_release")
        if self.audit.mechanism_fault not in {
            "none",
            "noise_scaled_down",
            "clipping_disabled",
        }:
            raise ValueError("unknown audit.mechanism_fault")
        if self.audit.regime not in {"none", "deployment", "high_rate"}:
            raise ValueError("unknown audit.regime")
        if self.audit.mode == "none":
            if self.audit.mechanism_fault != "none":
                raise ValueError("a mechanism fault requires audit.mode=canary_release")
            if self.audit.regime != "none":
                raise ValueError("an audit regime requires audit.mode=canary_release")
            return
        if self.audit.regime == "none":
            raise ValueError("an audit must declare its sampling regime")
        if self.privacy.mechanism != "record_dp_sgd":
            raise ValueError("privacy auditing requires record_dp_sgd")
        if (
            isinstance(self.audit.canaries, bool)
            or not isinstance(self.audit.canaries, int)
            or self.audit.canaries < 8
        ):
            raise ValueError("audit.canaries must be an integer of at least eight")
        if not 0.5 < self.audit.confidence < 1.0:
            raise ValueError("audit.confidence must lie in (0.5, 1)")
        if isinstance(self.audit.seed, bool) or not isinstance(self.audit.seed, int) or self.audit.seed < 0:
            raise ValueError("audit.seed must be a nonnegative integer")
        if not math.isfinite(self.audit.mechanism_fault_factor) or self.audit.mechanism_fault_factor <= 1.0:
            raise ValueError("audit.mechanism_fault_factor must exceed one")
        if self.audit.mechanism_fault != "none" and self.run.block != AUDIT_POWER_BLOCK:
            raise ValueError(
                "a deliberately faulted privacy mechanism is admissible only in the "
                f"{AUDIT_POWER_BLOCK!r} block"
            )
        if self.run.block == AUDIT_POWER_BLOCK and self.audit.regime != "high_rate":
            raise ValueError("the audit power block requires the high-rate regime")

    def _validate_evaluation(self) -> None:
        if not 0.0 <= self.eval.accuracy_threshold <= 1.0:
            raise ValueError("eval.accuracy_threshold must lie in [0, 1]")
        if self.eval.dataset_split not in {"test", "development"}:
            raise ValueError("eval.dataset_split must be test or development")
        if self.eval.dataset_split == "development" and self.data.development_fraction <= 0:
            raise ValueError("development evaluation requires a reserved development split")
        if self.eval.test_every <= 0:
            raise ValueError("eval.test_every must be positive")
        if self.eval.peer_evaluator_backend not in {"vmap", "sequential"}:
            raise ValueError("eval.peer_evaluator_backend must be vmap or sequential")
        if (
            isinstance(self.eval.peer_evaluator_chunk_size, bool)
            or not isinstance(self.eval.peer_evaluator_chunk_size, int)
            or self.eval.peer_evaluator_chunk_size < 0
        ):
            raise ValueError("eval.peer_evaluator_chunk_size must be a nonnegative integer")
        if self.eval.peer_evaluator_oom_policy not in {"auto_reduce", "fail"}:
            raise ValueError("eval.peer_evaluator_oom_policy must be auto_reduce or fail")
        if self.eval.terminal_failure_policy not in {"fail", "stress_zero_utility_v1"}:
            raise ValueError("unknown eval.terminal_failure_policy")
        if self.eval.terminal_failure_policy == "stress_zero_utility_v1" and not (
            self.run.block == STRESS_BLOCK and self.run.mode == "dfl_sim"
        ):
            raise ValueError("stress_zero_utility_v1 is restricted to simulator stress cells")

    def _validate_publication_bindings(self) -> None:
        from ..harness.dfl_plan import SCHEMA_VERSION, SCOPE_TIER_STATUS

        if self.run.seed_bundle:
            required_streams = {
                "model_init",
                "data_partition",
                "graph",
                "byzantine_placement",
                "attack",
                "churn",
            }
            if set(self.run.seed_bundle) != required_streams:
                raise ValueError(
                    "run.seed_bundle must contain exactly the six publication streams"
                )
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in self.run.seed_bundle.values()
            ):
                raise ValueError("run.seed_bundle values must be nonnegative integers")
        if self.run.cell_id and self.run.cell_id != self.run.id:
            raise ValueError(
                "run.cell_id must equal run.id for immutable publication executions"
            )
        execution_bindings = (
            self.run.execution_id,
            self.run.logical_cell_ids,
            self.run.semantic_execution_sha256,
            self.run.scope_tier_id,
        )
        if any(execution_bindings):
            if not all(execution_bindings):
                raise ValueError(
                    "execution_id, logical_cell_ids, semantic hash, and scope tier must be declared together"
                )
            if self.run.id != self.run.execution_id:
                raise ValueError("run.id must equal run.execution_id for a publication cell")
            if self.run.cell_id and self.run.cell_id != self.run.execution_id:
                raise ValueError("run.cell_id must equal run.execution_id")
            if (
                any(
                    not isinstance(value, str) or not value.strip()
                    for value in self.run.logical_cell_ids
                )
                or len(set(self.run.logical_cell_ids)) != len(self.run.logical_cell_ids)
            ):
                raise ValueError("run.logical_cell_ids must be nonempty unique strings")
            if self.run.scope_tier_id not in SCOPE_TIER_STATUS:
                raise ValueError(
                    f"run.scope_tier_id must be one of {sorted(SCOPE_TIER_STATUS)}"
                )
        elif self.run.logical_cell_ids:
            raise ValueError("run.logical_cell_ids require publication execution bindings")
        bindings = (
            self.run.publication_plan_sha256,
            self.run.calibration_report_sha256,
            self.run.budget_status,
        )
        if any(bindings) and not all(bindings):
            raise ValueError(
                "publication plan hash, calibration hash, and budget status must be declared together"
            )
        for label, digest in (
            ("run.publication_plan_sha256", self.run.publication_plan_sha256),
            ("run.calibration_report_sha256", self.run.calibration_report_sha256),
            ("run.semantic_execution_sha256", self.run.semantic_execution_sha256),
        ):
            if digest and (
                len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(f"{label} must be a lowercase SHA-256 digest")
        tier_by_status = {status: tier for tier, status in SCOPE_TIER_STATUS.items()}
        selected_tier = tier_by_status.get(self.run.budget_status)
        if self.run.budget_status and selected_tier is None:
            raise ValueError(
                "run.budget_status is not an executable publication budget decision"
            )
        if selected_tier is not None and (
            self.eval.peer_evaluator_backend != "vmap"
            or self.eval.peer_evaluator_chunk_size <= 0
            or self.eval.peer_evaluator_oom_policy != "fail"
        ):
            raise ValueError(
                "a publication cell requires a fixed vmap peer evaluator chunk with OOM fail-closed"
            )
        if (
            selected_tier is not None
            and self.run.scope_tier_id
            and selected_tier != self.run.scope_tier_id
        ):
            raise ValueError("run.budget_status tier must match run.scope_tier_id")
        if self.run.plan_schema and self.run.plan_schema != SCHEMA_VERSION:
            raise ValueError(
                f"run.plan_schema must be {SCHEMA_VERSION!r}; legacy plans are not executable"
            )
        if self.run.plan_schema == SCHEMA_VERSION:
            if self.auth.message_authentication != "ed25519":
                raise ValueError("a publication cell requires Ed25519 message authentication")
            if self.run.device != "cuda":
                raise ValueError("a publication cell requires run.device=cuda")
            if self.run.mode == "dfl_emu" and self.dfl.gpu_concurrency <= 0:
                raise ValueError("publication emulation requires a calibrated GPU concurrency")

    def _validate_dfl(self) -> None:
        from ..attacks import attack_view, available_message_attacks

        if self.run.precision != "fp32":
            raise ValueError("the publication DFL runner currently supports only fp32")
        if not self.run.deterministic:
            raise ValueError("DFL evidence requires deterministic execution")
        algorithms = {
            "local_sgd",
            "dpsgd",
            "bridge_trimmed",
            "clipped_gossip",
            "nna",
            "csplus_rg",
            "fixed_radius_clipping",
        }
        if self.dfl.algorithm not in algorithms:
            raise ValueError(f"unknown dfl.algorithm {self.dfl.algorithm!r}")
        if self.dfl.schedule != "synchronous":
            raise ValueError("the publication DFL path supports only synchronous scheduling")
        if self.dfl.exchange != "model":
            raise ValueError("the publication DFL path exchanges model candidates")
        if self.dfl.local_steps != 1 or self.dfl.gossip_steps != 1:
            raise ValueError("the publication schedule is exactly one local and one gossip step")
        if self.fed.local_steps != self.dfl.local_steps:
            raise ValueError("fed.local_steps and dfl.local_steps must agree")
        if self.dfl.local_byzantine_budget < 0:
            raise ValueError("dfl.local_byzantine_budget cannot be negative")
        if not math.isfinite(self.dfl.clipping_radius) or self.dfl.clipping_radius <= 0:
            raise ValueError("dfl.clipping_radius must be positive")
        if not math.isfinite(self.dfl.clipping_kappa) or self.dfl.clipping_kappa <= 0:
            raise ValueError("dfl.clipping_kappa must be finite and positive")
        if not math.isfinite(self.dfl.gossip_lr) or not 0.0 <= self.dfl.gossip_lr <= 1.0:
            raise ValueError("dfl.gossip_lr must be 0 (automatic) or lie in (0, 1]")
        if (
            isinstance(self.dfl.trim_count, bool)
            or not isinstance(self.dfl.trim_count, int)
            or self.dfl.trim_count < 0
        ):
            raise ValueError("dfl.trim_count must be a nonnegative integer")
        if self.dfl.churn_mean_outage <= 0:
            raise ValueError("dfl.churn_mean_outage must be positive")
        if (
            isinstance(self.dfl.gpu_concurrency, bool)
            or not isinstance(self.dfl.gpu_concurrency, int)
            or not 0 <= self.dfl.gpu_concurrency <= self.n
        ):
            raise ValueError("dfl.gpu_concurrency must lie in [0, n]")
        if self.dfl.threshold_rule not in {"fixed", "he_adaptive", "weighted_csplus"}:
            raise ValueError(f"unknown dfl.threshold_rule {self.dfl.threshold_rule!r}")
        if self.dfl.algorithm == "clipped_gossip" and self.dfl.threshold_rule not in {
            "fixed",
            "he_adaptive",
        }:
            raise ValueError("clipped_gossip threshold_rule must be fixed or he_adaptive")
        if self.dfl.algorithm == "csplus_rg" and self.dfl.threshold_rule != "weighted_csplus":
            raise ValueError("csplus_rg threshold_rule must be weighted_csplus")
        if self.dfl.missing_neighbor_policy != "self_weight":
            raise ValueError("only missing_neighbor_policy=self_weight is currently defined")
        if not self.topology.require_connected:
            raise ValueError("DFL execution requires topology.require_connected=true")
        if self.topology.kind not in {"complete", "ring", "random_regular", "dcliques"}:
            raise ValueError(f"unsupported topology kind {self.topology.kind!r}")
        if self.topology.degree <= 0 or self.topology.degree >= self.n:
            raise ValueError("topology.degree must satisfy 1 <= degree < n")
        if self.topology.kind in {"ring", "random_regular"} and self.topology.degree % 2:
            raise ValueError(f"{self.topology.kind} requires an even degree")
        if self.dfl.algorithm == "bridge_trimmed":
            trim = self.dfl.trim_count or self.dfl.local_byzantine_budget
            if trim != self.dfl.local_byzantine_budget:
                raise ValueError(
                    "bridge_trimmed currently requires trim_count to equal the declared local budget"
                )
            if self.topology.kind != "complete" and self.topology.degree <= 2 * trim:
                raise ValueError("bridge_trimmed requires degree > 2 * trim_count")
        if self.attack.name != "none" and self.attack.name not in available_message_attacks():
            raise ValueError(f"unknown DFL message attack {self.attack.name!r}")
        if self.run.mode == "dfl_emu" and attack_view(self.attack.name) != "sender_local":
            raise ValueError(
                "dfl_emu supports only sender-local message attacks and local backdoor "
                "poisoning; colluder and omniscient views require dfl_sim"
            )
        if self.attack.placement not in {
            "dispersed",
            "topology_targeted",
            "assumption_violation",
            "uniform",
        }:
            raise ValueError(f"unknown DFL Byzantine placement {self.attack.placement!r}")
        if self.privacy.mechanism == "record_dp_sgd":
            if self.data.batch_size != self.privacy.expected_batch_size:
                raise ValueError(
                    "record_dp_sgd requires data.batch_size to equal expected_batch_size"
                )
            if self.data.min_samples_per_client < self.privacy.expected_batch_size:
                raise ValueError(
                    "record_dp_sgd requires min_samples_per_client >= expected_batch_size"
                )
        elif self.privacy.noise_multiplier != 0.0:
            raise ValueError("privacy.noise_multiplier requires record_dp_sgd")


def _convert(value: Any, typ: Any) -> Any:
    """Recursively coerce ``value`` into the annotated type ``typ``."""
    if is_dataclass(typ) and isinstance(value, dict):
        return from_dict(typ, value)
    origin = get_origin(typ)
    if origin in (list, tuple) and isinstance(value, (list, tuple)):
        (elem_typ,) = get_args(typ) or (Any,)
        seq = [_convert(v, elem_typ) for v in value]
        return tuple(seq) if origin is tuple else seq
    return value


def from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Build a (possibly nested) dataclass from a plain dict.

    Unknown keys raise ``KeyError`` so typos in YAML configs fail loudly rather
    than silently doing nothing.
    """
    if not is_dataclass(cls):
        return data
    field_map = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(field_map)
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown config keys {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, f in field_map.items():
        if name in data:
            kwargs[name] = _convert(data[name], f.type)
    obj = cls(**kwargs)
    if cls is ExperimentConfig:
        obj.validate()
    return obj
