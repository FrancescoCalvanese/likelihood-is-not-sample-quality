"""Write or verify SHA-256 checksums for the portable replication package."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "MANIFEST.sha256"
INCLUDED_NAMES = {
    "AAAI_CIFAR10_DDPM_Replication.ipynb",
    "README.md",
    "aaai_analysis_utils.py",
    "build_notebook.py",
    "environment.yml",
    "requirements.txt",
    "verify_package.py",
}


def package_files() -> list[Path]:
    files = [ROOT / name for name in INCLUDED_NAMES]
    files.extend(path for path in (ROOT / "data").rglob("*") if path.is_file())
    files.extend(path for path in (ROOT / "model").rglob("*") if path.is_file())
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest() -> None:
    lines = [
        f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in package_files()
    ]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST.name} with {len(lines)} entries.")


def verify_manifest() -> None:
    failures = []
    lines = MANIFEST.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, relative = line.split("  ", maxsplit=1)
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
        else:
            actual = sha256(path)
            if actual != expected:
                failures.append(f"checksum mismatch: {relative}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified {len(lines)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write",
        action="store_true",
        help="Create or replace MANIFEST.sha256 instead of verifying it.",
    )
    arguments = parser.parse_args()
    write_manifest() if arguments.write else verify_manifest()
