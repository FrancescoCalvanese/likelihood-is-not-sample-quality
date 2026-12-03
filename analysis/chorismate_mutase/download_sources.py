"""Retrieve pinned upstream assets with SHA-256 verification (standard library only)."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / "sources/download_manifest.json").read_text())
    for item in manifest["files"]:
        out = ROOT / "sources" / Path(item["repository_path"]).name
        if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == item["sha256"]:
            print(f"Verified {out.name}")
            continue
        with urlopen(item["url"], timeout=120) as response:
            data = response.read()
        assert len(data) == item["bytes"]
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        out.write_bytes(data)
        print(f"Downloaded and verified {out.name}")


if __name__ == "__main__":
    main()
