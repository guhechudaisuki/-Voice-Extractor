"""Local CTranslate2 Whisper batches with explicit, independent audio fences."""
from collections import defaultdict
import gc
import hashlib
import json
import logging
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .config import CACHE_ROOT
from .languages import WHISPER_LANGUAGE_CODES, normalize_stt_language
from .model_pool import MODEL_POOL, is_memory_error, resource_key

LOGGER = logging.getLogger(__name__)


def converted_model(snapshot):
    snapshot = Path(snapshot)
    if (snapshot / 'model.bin').is_file():
        return snapshot
    key = resource_key('ct2-whisper-float16-v1', snapshot)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    parent = CACHE_ROOT / 'whisper_ct2'
    output = parent / digest
    if (output / 'conversion.json').is_file() and (output / 'model.bin').is_file():
        return output
    from ctranslate2.converters import TransformersConverter

    class _CompatTransformersConverter(TransformersConverter):
        def load_model(self, model_class, model_name_or_path, **kwargs):
            try:
                return super().load_model(model_class, model_name_or_path, **kwargs)
            except TypeError as exc:
                if 'dtype' in kwargs and 'torch_dtype' not in kwargs and 'dtype' in str(exc):
                    compat_kwargs = dict(kwargs)
                    compat_kwargs['torch_dtype'] = compat_kwargs.pop('dtype')
                    return super().load_model(model_class, model_name_or_path, **compat_kwargs)
                raise

    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='conversion-', dir=parent))
    try:
        copy_files = [name for name in ('tokenizer.json', 'preprocessor_config.json') if (snapshot / name).is_file()]
        _CompatTransformersConverter(
            str(snapshot), copy_files=copy_files, load_as_float16=True,
        ).convert(str(staging), quantization='float16', force=True)
        if not (staging / 'tokenizer.json').is_file():
            from transformers import WhisperTokenizerFast

            tokenizer = WhisperTokenizerFast.from_pretrained(str(snapshot), local_files_only=True)
            tokenizer.backend_tokenizer.save(str(staging / 'tokenizer.json'))
        model = staging / 'model.bin'
        if not model.is_file() or model.stat().st_size == 0:
            raise RuntimeError('Whisper conversion did not produce weights')
        checksum = hashlib.sha256()
        with model.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                checksum.update(block)
        (staging / 'conversion.json').write_text(json.dumps(
            {'source': digest, 'model_sha256': checksum.hexdigest()}), encoding='utf-8')
        if output.exists():
            # A different worker may have completed the identical conversion.
            if not (output / 'conversion.json').is_file():
                raise RuntimeError('Incomplete Whisper conversion cache: ' + str(output))
        else:
            staging.replace(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return output


class FasterWhisperBackend:
    _batched_pipeline = None

    def __init__(self, snapshot, device):
        from faster_whisper import WhisperModel
        self.path = converted_model(snapshot)
        self.device = device
        self.batch_size = 16
        self._batched_pipeline = None
        self._force_cpu_fallback = False
        self._oom_during_evict = False
        if device == 'cuda':
            MODEL_POOL.evict_all_gpu()
        try:
            self.model = WhisperModel(str(self.path), device=device,
                                      compute_type='float16' if device == 'cuda' else 'int8',
                                      local_files_only=True)
        except RuntimeError as error:
            if device != 'cuda':
                raise
            self._initialized_after_oom = is_memory_error(error)
            reason = f'初始化：{error}'
        else:
            return
        self.cpu_fallback(permanent=not self._initialized_after_oom, reason=reason)

    def to_device(self, device):
        # CT2 can retain weights on the CPU when unloading GPU buffers. CPU
        # inference needs a CPU runtime, instantiated only on fallback.
        if device == 'cpu' and self.device == 'cuda':
            if self.model is None:
                self.device = 'unloaded'
                return False
            unload = getattr(self.model.model, 'unload_model', None)
            if unload is None:
                return False  # Whisper CT2 builds may not expose offloading.
            try:
                unload(to_cpu=True)
            except RuntimeError as error:
                permanent, reason = not is_memory_error(error), f'卸载：{error}'
            else:
                self.device = 'parked'
                return True
            del unload
            self.cpu_fallback(permanent=permanent, reason=reason)
            self._oom_during_evict = not permanent
            return True
        if device == 'cuda' and self.device == 'parked' and self.model is None:
            self.device = 'unloaded'
        if device == 'cuda' and self.device == 'parked':
            try:
                self.model.model.load_model()
            except RuntimeError as error:
                if is_memory_error(error):
                    raise
                self.cpu_fallback(permanent=True, reason=str(error))
                return False
            self.device = 'cuda'
            self._oom_during_evict = False
            return True
        if device == 'cuda' and self.device in {'cpu', 'unloaded'} and not self._force_cpu_fallback:
            from faster_whisper import WhisperModel
            try:
                model = WhisperModel(str(self.path), device='cuda', compute_type='float16', local_files_only=True)
            except RuntimeError as error:
                if is_memory_error(error):
                    raise
                reason = f'重新初始化：{error}'
            else:
                self._batched_pipeline = None
                self.model = model
                self.device = 'cuda'
                self._oom_during_evict = False
                return True
            self.cpu_fallback(permanent=True, reason=reason)
            return False
        return self.device == device

    def cpu_fallback(self, *, permanent: bool = False, reason: str = ''):
        if permanent:
            self._oom_during_evict = False
        if permanent and not self._force_cpu_fallback:
            self._force_cpu_fallback = True
            LOGGER.warning('Whisper CUDA 运行时或架构兼容异常，永久切换至 CPU int8：%s', reason)
        if self.device == 'cpu' and self.model is not None:
            return
        if not self._force_cpu_fallback:
            if reason:
                LOGGER.warning('Whisper GPU 显存不足，临时切换至 CPU int8：%s', reason)
            else:
                LOGGER.warning('Whisper 切换至 CPU int8')
        self.device = 'unloaded'
        self._batched_pipeline = None
        self.model = None
        gc.collect()
        MODEL_POOL._release_cuda_cache()
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(self.path), device='cpu', compute_type='int8',
                                  local_files_only=True)
        self.device = 'cpu'

    def _detect_language(self, wave):
        try:
            return self.model.detect_language(audio=wave)
        except RuntimeError as error:
            if self.device != 'cuda':
                raise
            permanent, reason = not is_memory_error(error), str(error)
        self.cpu_fallback(permanent=permanent, reason=reason)
        return self.model.detect_language(audio=wave)

    def recognize_many(self, waves, language=None, **kwargs):
        """Bucket by language/length; no chunk contains two caller intervals."""
        language = normalize_stt_language(language)
        if language == "auto":
            language = None
        output = [None] * len(waves)
        groups = defaultdict(list)
        if language is None:
            non_empty = [(i, np.asarray(w, dtype=np.float32)) for i, w in enumerate(waves) if len(w)]
            if len(non_empty) >= 4:
                sample_items = sorted(non_empty, key=lambda x: len(x[1]), reverse=True)[:8]
                lang_weights: dict[str, float] = defaultdict(float)
                total_weight = 0.0
                for _, swave in sample_items:
                    det = self._detect_language(swave)
                    if det:
                        dlang = str(det[0]).lower()
                        dprob = float(det[1]) if isinstance(det, (tuple, list)) and len(det) > 1 and isinstance(det[1], (int, float)) else 1.0
                        w_dur = max(0.2, len(swave) / 16000.0) * max(0.1, dprob)
                        lang_weights[dlang] += w_dur
                        total_weight += w_dur
                total_sample_sec = sum(len(sw) / 16000.0 for _, sw in sample_items)
                if lang_weights and total_weight > 0 and total_sample_sec >= 3.0:
                    top_lang, top_w = max(lang_weights.items(), key=lambda kv: kv[1])
                    if top_lang in WHISPER_LANGUAGE_CODES and (top_w / total_weight) >= 0.60:
                        language = top_lang
        for index, wave in enumerate(waves):
            wave = np.asarray(wave, dtype=np.float32)
            if not len(wave):
                output[index] = {'text': '', 'chunks': [], 'language': language or 'auto'}
                continue
            detected = language
            if detected is None:
                detected = self._detect_language(wave)[0]
            groups[detected].append((index, wave))
        for detected, group in groups.items():
            group.sort(key=lambda item: len(item[1]), reverse=True)
            cursor = 0
            while cursor < len(group):
                batch = group[cursor:cursor + self.batch_size]
                try:
                    results = self._batch([wave for _, wave in batch], detected, **kwargs)
                except RuntimeError as error:
                    if self.device != 'cuda':
                        raise
                    permanent = not is_memory_error(error)
                    if not permanent and self.batch_size > 1:
                        self.batch_size = max(1, self.batch_size // 2)
                        continue
                    reason = str(error)
                else:
                    for (index, _), result in zip(batch, results):
                        output[index] = result
                    cursor += len(batch)
                    continue
                self.cpu_fallback(permanent=permanent, reason=reason)
        return output

    def _batch(self, waves, language, **kwargs):
        from faster_whisper import BatchedInferencePipeline
        packed, clips, owners = [], [], []
        offset = 0
        results = [dict(text='', chunks=[], language=language) for _ in waves]
        # 30 seconds is the model's acoustic context. Metadata retains the
        # original window offset even when a caller supplied a longer interval.
        for owner, wave in enumerate(waves):
            for start in range(0, len(wave), 480000):
                part = wave[start:start + 480000]
                packed.append(part)
                clips.append({'start': offset, 'end': offset + len(part)})
                # Use exact integer 10 ms frame index (offset // 160) to avoid
                # IEEE-754 float truncation mismatches against segment.seek.
                owners.append((offset // 160, owner, offset / 16000., (offset + len(part)) / 16000., start / 16000.))
                offset += len(part)
                # CT2 exposes a floored 10 ms seek. Align starts to that grid
                # so a fractional boundary cannot map to the previous clip.
                pad = (-offset) % 160
                if pad:
                    packed.append(np.zeros(pad, dtype=np.float32))
                    offset += pad
        by_seek = {seek: (owner, begin, end, local) for seek, owner, begin, end, local in owners}
        if self._batched_pipeline is None:
            self._batched_pipeline = BatchedInferencePipeline(self.model)
        opts = dict(kwargs)
        no_speech_thr = opts.pop('no_speech_threshold', 0.6)
        log_prob_thr = opts.pop('log_prob_threshold', -1.0)
        comp_thr = opts.pop('compression_ratio_threshold', 2.4)
        if hasattr(self._batched_pipeline, 'last_speech_timestamp'):
            self._batched_pipeline.last_speech_timestamp = 0.0
        try:
            segments, _ = self._batched_pipeline.transcribe(
                np.concatenate(packed), language=language, task='transcribe',
                word_timestamps=True, vad_filter=False, clip_timestamps=clips,
                batch_size=self.batch_size, condition_on_previous_text=False,
                **opts)
            for segment in segments:
                ns_prob = float(getattr(segment, 'no_speech_prob', 0.0) or 0.0)
                avg_lp = float(getattr(segment, 'avg_logprob', 0.0) or 0.0)
                comp_ratio = float(getattr(segment, 'compression_ratio', 1.0) or 1.0)
                if (no_speech_thr is not None and log_prob_thr is not None
                        and ns_prob > float(no_speech_thr) and avg_lp < float(log_prob_thr)):
                    continue
                if comp_thr is not None and comp_ratio > float(comp_thr):
                    continue
                # Match the chunk seek, not a potentially hallucinated word onset.
                row = by_seek.get(segment.seek)
                if row is None:
                    # Fallback to nearest seek if a decoder backend uses rounded frames.
                    nearest = min(by_seek, key=lambda key: abs(key - segment.seek))
                    row = by_seek[nearest]
                owner, begin, end, local = row
                result = results[owner]
                result['text'] += segment.text
                for word in segment.words or ():
                    valid = begin <= word.start < word.end <= end
                    start = max(begin, min(end, word.start))
                    finish = max(begin, min(end, word.end))
                    result['chunks'].append({'text': word.word,
                        'timestamp': (start - begin + local, finish - begin + local)
                                     if finish > start else None,
                        'timing_estimated': not valid})
                if not segment.words and segment.text:
                    # Segment timing is not a word alignment. Keep text, explicitly
                    # estimated, so partial training exports cannot use it.
                    result['chunks'].append({'text': segment.text, 'timestamp': None})
        finally:
            if self._batched_pipeline is not None and hasattr(self._batched_pipeline, 'last_speech_timestamp'):
                self._batched_pipeline.last_speech_timestamp = 0.0
        return results

    def __call__(self, audio, *, generate_kwargs=None, **unused):
        options = dict(generate_kwargs or {})
        options.pop('task', None)
        if 'logprob_threshold' in options:
            options['log_prob_threshold'] = options.pop('logprob_threshold')
        return self.recognize_many([audio['raw']], **options)[0]


def whisper_pool_key(snapshot, device):
    return (resource_key('faster-whisper', snapshot), device)


def whisper_backend(snapshot, device):
    key = whisper_pool_key(snapshot, device)
    return MODEL_POOL.get(key, lambda: FasterWhisperBackend(snapshot, device), device=device)
