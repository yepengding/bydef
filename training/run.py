"""Run a frozen study with the source version that produced its measurements."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent


def assemble(study, directory):
    src = directory / "src"
    shutil.copytree(HERE / "source", src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if study == "comparison":
        shutil.copytree(HERE / "comparison", src, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        with (HERE / "comparison.patch").open("rb") as delta:
            subprocess.run(["patch", "--batch", "--forward", "--quiet", "--fuzz=0",
                            "--no-backup-if-mismatch", "-p1"], stdin=delta, cwd=src, check=True)
    provenance = json.loads((HERE / "source_provenance.json").read_text())[study]
    expected = provenance["effective_files"]
    actual = {p.relative_to(src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in src.rglob("*.py")}
    if actual != {name: entry["distributed_sha256"] for name, entry in expected.items()}:
        raise RuntimeError("The assembled source differs from its provenance manifest.")
    scripts = directory / "scripts"
    scripts.mkdir()
    for script in ("run.py", "execute.py"):
        shutil.copyfile(HERE / script, scripts / script)
    shutil.copyfile(PACKAGE / "poetry.lock", directory / "poetry.lock")
    (directory / "SOURCE.sha256").write_text(provenance["snapshot_sha256"] + "\n")
    return src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("factor", "comparison"))
    parser.add_argument("mode", choices=("full", "development", "smoke", "list"))
    parser.add_argument("--data", type=Path, default=PACKAGE / "data", help="prepared dataset root")
    parser.add_argument("--out", type=Path, help="fresh output directory, resumable with the same arguments")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cell", help="one test-split cell identifier")
    group.add_argument("--block", help="one test-split block name")
    parser.add_argument("--resolved", action="store_true", help="print resolved configurations as JSON (list)")
    args = parser.parse_args()
    if (args.cell or args.block) and args.mode not in ("list", "full"):
        parser.error("--cell and --block apply to full or list")
    if args.resolved and args.mode != "list":
        parser.error("--resolved applies to list")
    out = args.out or PACKAGE / "outputs" / "training" / args.study / args.mode
    with tempfile.TemporaryDirectory(prefix="bydef-training-") as tmp:
        directory = Path(tmp)
        src = assemble(args.study, directory)
        env = dict(os.environ, PYTHONPATH=str(src), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "4")
        command = [sys.executable, "-B", str(directory / "scripts/execute.py"),
                   args.study, args.mode, str(HERE / "configs" / args.study),
                   str(args.data.resolve()), str(out.resolve())]
        if args.cell:
            command.extend(["--cell", args.cell])
        if args.block:
            command.extend(["--block", args.block])
        if args.resolved:
            command.append("--resolved")
        return subprocess.run(command, cwd=directory, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
