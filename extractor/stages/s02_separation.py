"""Universal separation stage, cached independently of identity and STT options."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Callable

from .base import ArtifactCache, ArtifactKey, Stage
from .. import pipeline_common as common
from ..model_store import file_sha256
from ..vocal_separator import resolve_vocal_separator, separator_cache_identity


# The previous release concatenated the hashes of this stage, uvr_memory, audio
# and stem_stitching before the HP2 weight hash. Keep that read-only cache key.
_PRESET_HP2_LEGACY_CODE = (
    "a673d8fe6dec3d4dc4bc9a6372692fa70ce73f5b447543e8f73041129f8b6a31"
    "bb32f638af895f4230885ae0135c24b1b3be2ce530800881b4281c9a4c0574c8"
    "344d52e41fbeba7d941de9836e810ef85ed5fbd817859e6401780e4004a76f72"
    "d374038cbaf9fbe117c823de74db9eefb5e7ec86507c9c1fb2d73dd9ef273c34"
)


@dataclass
class SeparationInput:
    items: list[tuple[Path, Path]]
    device: str
    progress: Callable[[float, str], None]
    separator_spec: object = None


def _cache_versions(spec):
    digest, tag = separator_cache_identity(spec)
    root = Path(__file__).parents[1]
    files = [Path(__file__), root / "audio.py", root / "vocal_separator.py"]
    if spec.kind == "uvr_vr":
        files.extend((root / "uvr_memory.py", root / "stem_stitching.py"))
    code = "".join(file_sha256(path) for path in files)
    versions = [hashlib.sha256((code + digest).encode()).hexdigest()]
    if tag == "hp2-60s-2s":
        versions.append(hashlib.sha256((_PRESET_HP2_LEGACY_CODE + digest).encode()).hexdigest())
    return versions, tag


def _cached_stem(cache, key):
    marker = cache.read(key)
    cached = cache.root / key.digest / "vocals.wav"
    try:
        metadata = json.loads(marker) if marker else None
        if (isinstance(metadata, dict) and cached.is_file()
                and metadata.get("audio_sha256") == file_sha256(cached)):
            return cached
    except (OSError, ValueError):
        return None
    return None


class SeparationStage(Stage[SeparationInput, list[Path]]):
    name = 's02_separation'

    def run(self, value):
        spec = value.separator_spec or resolve_vocal_separator()
        if os.environ.get('VOICE_EXTRACT_PERSIST_CACHE') != '1':
            return common.UVR5Separator(value.device, separator_spec=spec).separate_many(
                value.items, progress=value.progress)
        from ..media_cache import CACHE_ROOT, _atomic_copy
        cache = ArtifactCache(CACHE_ROOT / 'stages' / self.name)
        versions, tag = _cache_versions(spec)
        keys, missing = {}, []
        for source, destination in value.items:
            source_digest = file_sha256(source)
            candidates = [ArtifactKey(self.name, source_digest, version, tag) for version in versions]
            for key in candidates:
                cached = _cached_stem(cache, key)
                if cached is not None:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cached, destination)
                    break
            else:
                keys[destination] = candidates[0]
                missing.append((source, destination))
        if missing:
            common.UVR5Separator(value.device, separator_spec=spec).separate_many(missing, progress=value.progress)
        for _, destination in missing:
            key = keys[destination]
            root = cache.root / key.digest
            root.mkdir(parents=True,exist_ok=True)
            _atomic_copy(destination, root / 'vocals.wav')
            cache.write(key, json.dumps({'audio_sha256': file_sha256(destination)}).encode())
        return [destination for _, destination in value.items]
