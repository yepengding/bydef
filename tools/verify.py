"""Check release file hashes and installed study dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    seen = set()
    for line in entries:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if path.resolve() != path or not path.is_relative_to(ROOT) or name in seen:
            raise ValueError(f"Invalid checksum entry: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        seen.add(name)
    if not seen:
        raise ValueError("Empty checksum inventory")
    print(f"{len(seen)} release files verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", action="store_true", help="also check the installed distributions")
    args = parser.parse_args()
    verify_files()
    if args.environment:
        sys.path.insert(0, str(ROOT / "training" / "source"))
        from bydef.locked_env import require_locked_environment

        report = require_locked_environment(ROOT / "poetry.lock")
        print(json.dumps({name: item["installed"] for name, item in report["distributions"].items()},
                         sort_keys=True))


if __name__ == "__main__":
    main()
