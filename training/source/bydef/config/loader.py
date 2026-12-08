"""Load :class:`ExperimentConfig` from YAML with inheritance and CLI overrides.

A config file may declare ``base: other.yaml`` to inherit (deep-merged) from a
sibling file, which keeps the many ``configs/`` variants DRY.  CLI overrides are
dotted ``key.subkey=value`` strings parsed with YAML scalar rules.
"""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .schema import ExperimentConfig, from_dict


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ValueError(f"Cyclic config inheritance via {path}")
    _seen.add(path)
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    base_ref = data.pop("base", None)
    if base_ref is None:
        return data
    base_path = (path.parent / base_ref)
    base_data = _load_raw(base_path, _seen)
    return _deep_merge(base_data, data)


def _set_dotted(d: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
        if not isinstance(cur, dict):
            raise KeyError(f"Cannot set '{dotted}': '{k}' is not a section")
    cur[keys[-1]] = value


def parse_overrides(overrides: list[str] | None) -> dict[str, Any]:
    """Turn ``["agg.norm_bound=3.0", "run.seed=1"]`` into a nested dict."""
    out: dict[str, Any] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must be of the form key=value")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)  # types ints/floats/bools/lists like YAML
        _set_dotted(out, key.strip(), value)
    return out


def load_config(
    path: str | Path | None = None,
    overrides: list[str] | None = None,
    raw: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Load and validate an :class:`ExperimentConfig`.

    Parameters
    ----------
    path: optional YAML file (supports ``base:`` inheritance).
    overrides: optional dotted ``key=value`` CLI overrides applied last.
    raw: optional pre-built dict (used instead of ``path``).
    """
    data: dict[str, Any] = {}
    if raw is not None:
        data = copy.deepcopy(raw)
    elif path is not None:
        data = _load_raw(Path(path))
    if overrides:
        data = _deep_merge(data, parse_overrides(overrides))
    return from_dict(ExperimentConfig, data)


def config_hash(cfg: ExperimentConfig) -> str:
    """Stable short hash of the resolved config (for run manifests)."""
    blob = json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
