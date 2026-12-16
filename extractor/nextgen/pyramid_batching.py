"""Equal-length ONNX batches for the pyramid, preserving encoder/cache contracts."""
import logging

import numpy as np

LOGGER = logging.getLogger(__name__)


def anime_batch(encoders, waveforms, batch_size=32):
    from .anime_embedding import speechbrain_compatible_fbank, InsufficientSpeech
    from ..embedding_reuse import waveform_key
    from ..model_pool import is_memory_error
    features, output = {}, []
    for encoder in encoders:
        cache = encoder.feature_cache
        keys = [waveform_key(encoder.feature_version,wave) for wave in waveforms]
        found = cache.get_many(keys)
        groups = {}
        for index,key in enumerate(keys):
            if key in found:
                continue
            if index not in features:
                try:
                    features[index] = speechbrain_compatible_fbank(waveforms[index]).numpy()
                except InsufficientSpeech:
                    features[index] = None
            feature = features[index]
            if feature is not None:
                groups.setdefault(feature.shape, []).append(index)
        fresh = []
        for _shape, indexes in sorted(groups.items(), key=lambda item: item[0][0], reverse=True):
            for start in range(0,len(indexes),batch_size):
                batch = indexes[start:start+batch_size]
                feat_stack = np.stack([features[i] for i in batch])
                try:
                    vectors = np.asarray(encoder.run_features(feat_stack), dtype=np.float32)
                except Exception as err:
                    if is_memory_error(err):
                        raise
                    vectors = None
                if vectors is not None and vectors.ndim == 3 and vectors.shape[1] == 1:
                    vectors = vectors[:, 0, :]
                if vectors is not None and vectors.shape == (len(batch), 192) and np.isfinite(vectors).all():
                    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                    if np.isfinite(norms).all() and (norms > 1e-8).all():
                        for index, vector in zip(batch, vectors / norms):
                            found[keys[index]] = (vector, vector)
                            fresh.append((keys[index], (vector, vector)))
                        continue

                on_cuda = (vectors is not None and not getattr(encoder, "_force_cpu_fallback", False)
                           and "cuda" in str(getattr(encoder, "device", "")).lower())
                run_cpu = getattr(encoder, "run_features_cpu", encoder.run_features)
                recovered_any = False
                cpu_errors = []
                for index in batch:
                    try:
                        vector = np.asarray(run_cpu(features[index][None]), dtype=np.float32).reshape(-1)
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
                if on_cuda and recovered_any:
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
