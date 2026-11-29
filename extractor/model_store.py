"""Select and inspect installed models used by extraction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def reference_key(checksums) -> str:
    """Identify a reference set without selecting or creating a private model."""
    return hashlib.sha256(json.dumps(sorted(set(checksums)), separators=(",", ":")).encode()).hexdigest()


def active_speaker_path(model_dir: Path) -> Path:
    binary = model_dir / "pytorch_model.bin"
    if binary.is_file():
        return binary
    safe = model_dir / "model.safetensors"
    return safe if safe.is_file() else binary


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_checkpoint_metadata(path: Path) -> dict:
    """Read optional calibration metadata embedded in a speaker checkpoint."""
    path = Path(path)
    if not path.is_file():
        return {}
    key = "voice_extract_reinforcement"
    try:
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
                raw = (checkpoint.metadata() or {}).get(key)
            return json.loads(raw) if raw else {}
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = getattr(state, "_metadata", {}).get("", {}).get(key)
        return dict(meta) if isinstance(meta, dict) else {}
    except Exception:
        return {}
