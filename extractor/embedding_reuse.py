"""Content-addressed batching shared by all callers of an encoder instance."""
from functools import wraps
import hashlib

from .nextgen.embedding_cache import EmbeddingCache, file_digest


def configure_cache(encoder, weight, *, implementation=None):
    from pathlib import Path
    from .config import CACHE_ROOT
    import torch
    code = Path(implementation) if implementation else Path(__file__).with_name("speaker.py")
    version = "|".join((file_digest(Path(weight)), file_digest(code),
                        file_digest(Path(__file__)), torch.__version__,
                        str(getattr(encoder, "device", "cpu"))))
    encoder.feature_version = hashlib.sha256(version.encode()).hexdigest()
    encoder.feature_cache = EmbeddingCache(CACHE_ROOT / "speaker_features")


def waveform_key(version, waveform):
    samples = waveform.detach().cpu().float().contiguous().numpy()
    return hashlib.sha256(version.encode() + samples.tobytes()).hexdigest()


def equal_length_groups(items):
    """Preserve scalar padding and process the longest waveforms first."""
    by_length = {}
    for key, wave in items:
        by_length.setdefault(max(8000, wave.numel()), []).append((key, wave))
    for length in sorted(by_length, reverse=True):
        yield by_length[length]


def cached_batch(method):
    @wraps(method)
    def wrapper(self, waveforms, batch_size=None, progress=None):
        import torch
        cache = getattr(self, "feature_cache", None)
        if cache is None or not waveforms:
            return method(self, waveforms, batch_size=batch_size, progress=progress)
        keys = [waveform_key(self.feature_version, w) for w in waveforms]
        found = cache.get_many(keys)
        missing = {}
        for key, wave in zip(keys, waveforms):
            if key not in found:
                missing.setdefault(key, wave)
        variable_batch = getattr(self, "_supports_variable_wave_batch", False)
        if variable_batch:
            groups = [missing.items()] if missing else []
        else:
            groups = equal_length_groups(missing.items())
        fresh = []
        total_missing = len(missing)
        completed = len(waveforms) - total_missing
        def report_missing(done, _total):
            progress(len(waveforms) - total_missing + done, len(waveforms))

        for group in groups:
            vectors = method(self, [wave for _, wave in group], batch_size=batch_size,
                             progress=report_missing if variable_batch and progress is not None else None)
            for (key, _), vector in zip(group, vectors):
                value = vector.detach().cpu().numpy()
                found[key] = (value, value)
                fresh.append((key, found[key]))
            completed += len(group)
            if progress is not None and not variable_batch:
                progress(completed, len(waveforms))
        cache.put_many(fresh)
        if progress is not None and total_missing == 0:
            progress(len(waveforms), len(waveforms))
        return torch.stack([torch.from_numpy(found[key][0].copy()) for key in keys])
    return wrapper
