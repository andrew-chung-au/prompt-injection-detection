import hashlib
import json

import pytest

import download_model as dm


def _setup(tmp_path, monkeypatch, served: bytes, recorded: bytes):
    src = tmp_path / "release"
    src.mkdir()
    (src / "model.onnx").write_bytes(served)
    manifest = {"tag": "t", "base_url": src.as_uri(), "threshold": 0.5,
                "files": {"model.onnx": {"sha256": hashlib.sha256(recorded).hexdigest(), "bytes": len(served)}}}
    path = tmp_path / "model_manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(dm, "MANIFEST", path)
    return tmp_path / "out"


def test_download_verifies_checksum(tmp_path, monkeypatch):
    out = _setup(tmp_path, monkeypatch, served=b"weights", recorded=b"weights")
    dm.download(out)
    assert (out / "model.onnx").read_bytes() == b"weights"
    assert (out / "model.onnx").stat().st_mode & 0o777 == 0o644   # readable by the image's non-root user
    dm.download(out)                       # second run: already present, no error


def test_download_rejects_tampered_file(tmp_path, monkeypatch):
    out = _setup(tmp_path, monkeypatch, served=b"tampered", recorded=b"weights")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        dm.download(out)
    assert not (out / "model.onnx").exists()
