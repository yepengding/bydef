"""Immutable per-run manifests, round records, and signed-message event records."""

import json
import logging
import hashlib
import os
import time
from pathlib import Path
from typing import Any


class RunLogger:
    """Per-run structured logger writing a manifest and a JSONL round log."""

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str,
        console: bool = True,
        immutable: bool = False,
    ):
        self.dir = Path(output_dir) / run_name
        if immutable and self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f"immutable run directory already exists: {self.dir}")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.round_path = self.dir / "round_log.jsonl"
        self.event_path = self.dir / "event_log.jsonl"
        self.manifest_path = self.dir / "manifest.json"
        self._round_fh = open(self.round_path, "w", buffering=1)
        self._event_fh = open(self.event_path, "w", buffering=1)
        self.start_time = time.time()

        self.logger = logging.getLogger(f"bydef.{run_name}")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        self.logger.propagate = False
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
        fh = logging.FileHandler(self.dir / "run.log", mode="w")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)
        if console:
            ch = logging.StreamHandler()
            ch.setFormatter(fmt)
            self.logger.addHandler(ch)

    # ----- manifest ----------------------------------------------------
    def write_manifest(self, manifest: dict[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        with open(tmp, "w") as fh:
            json.dump(manifest, fh, indent=2, default=str, sort_keys=True)
        os.replace(tmp, self.manifest_path)

    # ----- round records ----------------------------------------------
    def log_round(self, record: dict[str, Any]) -> None:
        """Append one JSON record (must be JSON-serializable) to the round log."""
        record = {"wall_clock": round(time.time() - self.start_time, 4), **record}
        self._round_fh.write(json.dumps(record, default=_json_default) + "\n")

    def log_event(self, event: dict[str, Any]) -> None:
        """Append a topology/protocol event without model-vector payloads."""

        forbidden = {"model", "candidate", "vector", "update", "payload"}
        if forbidden & set(event):
            raise ValueError(f"event log may not contain model vectors: {sorted(forbidden & set(event))}")
        self._event_fh.write(json.dumps(event, default=_json_default, sort_keys=True) + "\n")

    def artifact_hashes(self) -> dict[str, str]:
        """Return SHA-256 for the completed run's auditable artifacts."""

        self._round_fh.flush()
        self._event_fh.flush()
        hashes: dict[str, str] = {}
        for path in (self.round_path, self.event_path, self.dir / "run.log"):
            if path.exists():
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return hashes

    # ----- console -----------------------------------------------------
    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def close(self) -> None:
        try:
            self._round_fh.close()
            self._event_fh.close()
        finally:
            for h in list(self.logger.handlers):
                h.close()
                self.logger.removeHandler(h)

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _json_default(obj: Any) -> Any:
    # Tolerate numpy / torch scalars in records.
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def read_round_log(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL round log back into a list of records."""
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
