"""Experiment configuration: typed schema, YAML loader, CLI overrides."""

from .loader import config_hash, load_config, parse_overrides
from .schema import (
    AttackConfig,
    AuditConfig,
    AuthConfig,
    DataConfig,
    DflConfig,
    EvalConfig,
    ExperimentConfig,
    FedConfig,
    ModelConfig,
    PrivacyConfig,
    RunConfig,
    TopologyConfig,
    from_dict,
)

__all__ = [
    "load_config",
    "parse_overrides",
    "config_hash",
    "from_dict",
    "ExperimentConfig",
    "RunConfig",
    "DataConfig",
    "DflConfig",
    "ModelConfig",
    "PrivacyConfig",
    "FedConfig",
    "TopologyConfig",
    "AuthConfig",
    "AuditConfig",
    "AttackConfig",
    "EvalConfig",
]
