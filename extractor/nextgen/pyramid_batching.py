"""Equal-length ONNX batches for the pyramid, preserving encoder/cache contracts."""
import logging

import numpy as np

from ..model_pool import (ModelPool, _PooledEngine, adaptive_batch_size, batch_size_for_length,
                          effective_device, is_memory_error, reduced_batch_budget)

LOGGER = logging.getLogger(__name__)


def _on_cuda(encoder):
    # An evicted encoder may still be on CPU until its next lease starts.
    return "cuda" in str(effective_device(encoder)).lower()


def _anime_features(waves):
    from .anime_embedding import InsufficientSpeech, speechbrain_compatible_fbank
    try:
        from .anime_embedding import speechbrain_compatible_fbank_batch
    except ImportError:
        # Older, scalar-only frontends still support per-window abstention.
        for wave in waves:
            try:
                yield speechbrain_compatible_fbank(wave)
            except InsufficientSpeech:
                yield None
    else:
        for wave, row in zip(waves, speechbrain_compatible_fbank_batch(waves)):
            # The encoder API has always distinguished corrupt PCM from silence.
            if row is None and not np.isfinite(wave.detach().cpu().float().numpy()).all():
                raise ValueError("Expected finite mono audio at 16 kHz")
            yield row


def anime_batch(encoders, waveforms, batch_size=None):
    from ..embedding_reuse import waveform_key
    features, output = {}, []
    for encoder in encoders:
        base_step = (adaptive_batch_size(effective_device(encoder), 32,
                                         tier_8gb=64, tier_16gb=128, tier_24gb=192)
                     if batch_size is None else max(1, int(batch_size)))
        call_options = {"_defer_oom": True} if isinstance(encoder, _PooledEngine) else {}
        run_cpu = getattr(encoder, "run_features_cpu", None)
        cache = encoder.feature_cache
        keys = [waveform_key(encoder.feature_version,wave) for wave in waveforms]
        found = cache.get_many(keys)
        missing = [i for i, key in enumerate(keys) if key not in found and i not in features]
        if missing:
            rows = _anime_features([waveforms[i] for i in missing])
            for index, row in zip(missing, rows):
                features[index] = row.numpy() if row is not None else None
        groups = {}
        for index,key in enumerate(keys):
            if key in found:
                continue
            feature = features[index]
            if feature is not None:
                groups.setdefault(feature.shape, []).append(index)
        fresh = []
        for shape, indexes in sorted(groups.items(), key=lambda item: item[0][0], reverse=True):
            frame_count = shape[0]
            step = base_step
            if batch_size is None and _on_cuda(encoder):
                step = batch_size_for_length(step, frame_count, getattr(encoder, "_oom_frame_budget", None))
            offset = 0
            while offset < len(indexes):
                batch = indexes[offset:offset + step]
                feat_stack = np.stack([features[i] for i in batch])
                try:
                    result = encoder.run_features(feat_stack, **call_options)
                    vectors = np.asarray(result, dtype=np.float32)
                except Exception as err:
                    if is_memory_error(err):
                        if not _on_cuda(encoder):
                            raise
                        if len(batch) > 1:
                            step = ModelPool._halve_cuda_batch(len(batch), "AnimeSpeakerOnnx")
                            encoder._oom_frame_budget = reduced_batch_budget(
                                getattr(encoder, "_oom_frame_budget", None), step, frame_count)
                            continue
                        if run_cpu is None:
                            raise
                        ModelPool._release_cuda_cache()
                        LOGGER.warning("AnimeSpeakerOnnx 单条输入超出显存，仅此条改用 CPU")
                    vectors = None
                offset += len(batch)
                if vectors is not None and vectors.ndim == 3 and vectors.shape[1] == 1:
                    vectors = vectors[:, 0, :]
                if vectors is not None and vectors.shape == (len(batch), 192) and np.isfinite(vectors).all():
                    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                    if np.isfinite(norms).all() and (norms > 1e-8).all():
                        for index, vector in zip(batch, vectors / norms):
                            found[keys[index]] = (vector, vector)
                            fresh.append((keys[index], (vector, vector)))
                        continue

                invalid_cuda_output = vectors is not None and _on_cuda(encoder)
                recovered_any = False
                cpu_errors = []
                for index in batch:
                    try:
                        result = (run_cpu or encoder.run_features)(features[index][None], **call_options)
                        vector = np.asarray(result, dtype=np.float32).reshape(-1)
                    except Exception as err:
                        if is_memory_error(err):
                            raise
                        cpu_errors.append(err)
                        continue
                    if vector.shape != (192,) or not np.isfinite(vector).all():
                        continue
                    norm = float(np.linalg.norm(vector))
                    if np.isfinite(norm) and norm > 1e-8:
                        unit_vec = vector / norm
                        found[keys[index]] = (unit_vec, unit_vec)
                        fresh.append((keys[index], (unit_vec, unit_vec)))
                        recovered_any = True
                if not recovered_any and len(cpu_errors) == len(batch):
                    raise cpu_errors[0]
                if invalid_cuda_output and recovered_any:
                    LOGGER.warning("AnimeSpeakerOnnx CUDA 批量声纹无效，CPU 逐条恢复成功，永久切换至 CPU")
                    encoder._force_cpu_fallback = True
                    fallback = getattr(encoder, "cpu_fallback", None)
                    if fallback is not None:
                        fallback()
        cache.put_many(fresh)
        output.append([found[key][0] if key in found else None for key in keys])
    return [tuple(channel[i] for channel in output)
            if all(channel[i] is not None for channel in output) else None
            for i in range(len(waveforms))]
