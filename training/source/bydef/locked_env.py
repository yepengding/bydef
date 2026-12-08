"""Verification and capture of the Poetry-locked publication runtime."""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path
import re
import sys
from typing import Iterable


SCHEMA = "bydef.locked-environment.v1"
REQUIRED_DISTRIBUTIONS = (
    "cryptography",
    "dp-accounting",
    "matplotlib",
    "numpy",
    "opacus",
    "pyarrow",
    "pyyaml",
    "pytest",
    "pytest-cov",
    "randomgen",
    "scipy",
    "torch",
    "torchvision",
    "typer",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _locked_version_sets(path: str | Path = "poetry.lock") -> dict[str, set[str]]:
    """Parse Poetry package blocks without adding a Python 3.10 TOML dependency."""

    text = Path(path).read_text(encoding="utf-8")
    versions: dict[str, set[str]] = {}
    for block in re.split(r"(?m)^\[\[package\]\]\s*$", text)[1:]:
        name_match = re.search(r'(?m)^name = "([^"]+)"\s*$', block)
        version_match = re.search(r'(?m)^version = "([^"]+)"\s*$', block)
        if name_match is None or version_match is None:
            continue
        name = name_match.group(1).lower()
        version = version_match.group(1)
        versions.setdefault(name, set()).add(version)
    if not versions:
        raise ValueError("poetry.lock contains no parseable package blocks")
    return versions


def locked_versions(path: str | Path = "poetry.lock") -> dict[str, str]:
    """Return packages with one unambiguous locked version.

    Poetry may legitimately carry multiple platform-specific versions of a
    transitive CUDA distribution.  Publication-critical packages are checked
    separately and must each resolve to exactly one version.
    """

    return {
        name: next(iter(values))
        for name, values in _locked_version_sets(path).items()
        if len(values) == 1
    }


def locked_environment_report(
    lock_path: str | Path = "poetry.lock",
    required: Iterable[str] = REQUIRED_DISTRIBUTIONS,
) -> dict[str, object]:
    path = Path(lock_path)
    issues: list[str] = []
    locked: dict[str, set[str]] = {}
    if not path.is_file():
        issues.append(f"dependency lock not found: {path}")
    else:
        try:
            locked = _locked_version_sets(path)
        except (OSError, UnicodeError, ValueError) as exc:
            issues.append(f"cannot parse dependency lock: {exc}")

    distributions: dict[str, dict[str, str | None]] = {}
    for raw_name in required:
        name = raw_name.lower()
        candidates = locked.get(name, set())
        expected = next(iter(candidates)) if len(candidates) == 1 else None
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        distributions[name] = {"locked": expected, "installed": installed}
        if not candidates:
            issues.append(f"required distribution absent from lock: {name}")
        elif len(candidates) != 1:
            issues.append(
                f"required distribution has ambiguous locked versions: "
                f"{name}={sorted(candidates)}"
            )
        elif installed is None:
            issues.append(f"required distribution is not installed: {name}")
        elif installed != expected:
            issues.append(
                f"installed {name}=={installed} differs from locked {name}=={expected}"
            )

    return {
        "schema": SCHEMA,
        "ok": not issues,
        "python": sys.version.split()[0],
        "lock_path": str(path),
        "lock_sha256": _sha256(path) if path.is_file() else None,
        "distributions": distributions,
        "issues": sorted(issues),
    }


def require_locked_environment(lock_path: str | Path = "poetry.lock") -> dict[str, object]:
    """Return the report or raise with every mismatch in one actionable error."""

    report = locked_environment_report(lock_path)
    issues = report["issues"]
    if issues:
        raise RuntimeError("locked environment mismatch: " + "; ".join(issues))
    return report


__all__ = [
    "REQUIRED_DISTRIBUTIONS",
    "SCHEMA",
    "locked_environment_report",
    "locked_versions",
    "require_locked_environment",
]
