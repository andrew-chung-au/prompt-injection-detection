"""Download the exported detector (INT8 ONNX model, tokenizer, metadata) from a GitHub Release.

    python download_model.py                 # -> models/detector/, checked against model_manifest.json

Maintainer, after `train.py` has written models/detector/ and before uploading the release:

    python download_model.py --write-manifest --tag model-v2
    gh release create model-v2 models/detector/model.onnx models/detector/tokenizer.json \
        models/detector/metadata.json --title "Detector model v2"

Standard library only, so it runs in the Docker build and with the serving dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "model_manifest.json"
MODEL_DIR = Path("models/detector")
FILES = ["model.onnx", "tokenizer.json", "metadata.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def github_repo() -> str:
    """owner/name of the `origin` remote."""
    url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True,
                         check=True).stdout.strip()
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", url)
    if not m:
        sys.exit(f"origin is not a GitHub remote: {url}")
    return m.group(1)


def write_manifest(tag: str, model_dir: Path) -> None:
    base = f"https://github.com/{github_repo()}/releases/download/{tag}"
    files = {name: {"sha256": sha256(model_dir / name), "bytes": (model_dir / name).stat().st_size}
             for name in FILES}
    meta = json.loads((model_dir / "metadata.json").read_text())
    manifest = {"tag": tag, "base_url": base, "checkpoint": meta.get("checkpoint"),
                "threshold": meta.get("threshold"), "files": files}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.name} for {base}")


def download(model_dir: Path) -> None:
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST.name} not found: train the model with train.py instead")
    manifest = json.loads(MANIFEST.read_text())
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, info in manifest["files"].items():
        dest = model_dir / name
        if dest.exists() and sha256(dest) == info["sha256"]:
            print(f"ok      {dest} (already present)")
            continue
        url = f"{manifest['base_url']}/{name}"
        print(f"fetch   {url} ({info['bytes'] / 2**20:.1f} MB)")
        with tempfile.NamedTemporaryFile(dir=model_dir, delete=False) as tmp:
            with urllib.request.urlopen(url, timeout=60) as r:
                shutil.copyfileobj(r, tmp)
        got = sha256(Path(tmp.name))
        if got != info["sha256"]:
            Path(tmp.name).unlink()
            sys.exit(f"checksum mismatch for {name}: expected {info['sha256']}, got {got}")
        os.chmod(tmp.name, 0o644)              # temp files are owner-only; the model must be world-readable
        Path(tmp.name).replace(dest)           # (the Docker image runs as a non-root user)
        print(f"ok      {dest}")
    print(f"model {manifest['tag']} ready in {model_dir}/ (threshold {manifest['threshold']:.3f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=MODEL_DIR, help="model directory (default models/detector)")
    ap.add_argument("--write-manifest", action="store_true", help="record checksums of --dir for a release")
    ap.add_argument("--tag", default="model-v2", help="release tag for --write-manifest")
    args = ap.parse_args(argv)
    if args.write_manifest:
        write_manifest(args.tag, args.dir)
    else:
        download(args.dir)


if __name__ == "__main__":
    main()
