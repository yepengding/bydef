"""Capture the training environment and identify the effective standalone source snapshot."""

import platform
import subprocess
import sys
import hashlib
from pathlib import Path
from typing import Any


def _safe(cmd: list[str], *, cwd: str | Path | None = None) -> str:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=15)
        return out.stdout.strip() or out.stderr.strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"<unavailable: {exc}>"


def source_tree_identity(root: str | Path | None = None) -> dict[str, Any]:
    """Hash the effective source, including the package launcher, in the working snapshot."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    files = sorted(p for sub in ("src", "scripts") for p in (base / sub).rglob("*.py"))
    digest = hashlib.sha256(b"bydef-standalone-training-v1\0")
    for path in files:
        name = path.relative_to(base).as_posix().encode("utf-8")
        value = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(len(value).to_bytes(8, "big") + value)
    observed = digest.hexdigest()
    expected = (base / "SOURCE.sha256").read_text(encoding="ascii").strip()
    return {"sha256": observed, "file_count": len(files), "git_dirty": expected != observed}


def git_sha() -> str:
    """Return the package snapshot digest for the historical manifest field."""
    return source_tree_identity()["sha256"]


def capture_env() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of the runtime environment."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_sha": git_sha(),
    }
    try:
        import numpy

        info["numpy"] = numpy.__version__
    except ImportError:
        info["numpy"] = None
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            info["gpu_count"] = torch.cuda.device_count()
    except ImportError:
        info["torch"] = None
    info["nvidia_smi"] = _safe(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    )
    try:
        from .locked_env import locked_environment_report

        report = locked_environment_report(Path(__file__).resolve().parents[2] / "poetry.lock")
        report["lock_path"] = "poetry.lock"
        info["locked_environment"] = report
    except Exception as exc:  # pragma: no cover - defensive environment capture
        info["locked_environment"] = {
            "schema": "bydef.locked-environment.v1",
            "ok": False,
            "issues": [f"locked environment capture failed: {exc}"],
        }
    return info


def device_string(preference: str = "auto") -> str:
    """Resolve a device preference (auto/cuda/cpu) to a concrete torch device."""
    if preference not in {"auto", "cuda", "cpu"}:
        raise ValueError("device preference must be auto, cuda, or cpu")
    if preference == "cpu":
        return "cpu"
    try:
        import torch

        if preference in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
    except ImportError:
        if preference == "cuda":
            raise RuntimeError("CUDA was requested but PyTorch is unavailable")
    if preference == "cuda":
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    return "cpu"


def device_report(selected: str | None = None) -> dict[str, Any]:
    """Summarize the compute device for startup logging / diagnostics.

    Reports the PyTorch build, CUDA toolkit version, availability, GPU name and
    compute capability, and the selected device.  ``cpu_only_build`` flags the
    common failure mode where a CPU-only wheel is installed on a CUDA host (the
    reason for 0% GPU utilization).
    """
    info: dict[str, Any] = {
        "torch": None, "torch_cuda": None, "cuda_available": False,
        "device_count": 0, "gpu": None, "gpu_capability": None,
        "cpu_only_build": False, "selected_device": selected,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = getattr(torch.version, "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cpu_only_build"] = info["torch_cuda"] is None or "+cpu" in (info["torch"] or "")
        if info["cuda_available"]:
            info["device_count"] = torch.cuda.device_count()
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except ImportError:
        pass
    if selected is None:
        info["selected_device"] = "cuda" if info["cuda_available"] else "cpu"
    return info


def device_report_str(selected: str | None = None) -> str:
    """One-line, human-readable device banner; warns on a CPU-only build."""
    r = device_report(selected)
    line = (
        f"device={r['selected_device']} | torch={r['torch']} "
        f"cuda={r['torch_cuda']} available={r['cuda_available']}"
    )
    if r["gpu"]:
        line += f" | GPU={r['gpu']} (sm_{(r['gpu_capability'] or '').replace('.', '')})"
    if r["selected_device"] == "cpu" and r["cpu_only_build"]:
        line += "  [CPU-only PyTorch build]"
    return line
