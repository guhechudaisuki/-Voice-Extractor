"""Local CTranslate2 Whisper batches with explicit, independent audio fences."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import gc
import hashlib
import inspect
import json
import logging
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from .config import CACHE_ROOT
from .languages import WHISPER_LANGUAGE_CODES, normalize_stt_language, whisper_punctuation_prompt
from .model_pool import (MODEL_POOL, adaptive_batch_size, cuda_free_vram_gb, cuda_vram_gb,
                         is_cuda_runtime_error, is_memory_error, resource_key)
from .model_store import file_sha256

LOGGER = logging.getLogger(__name__)


def _is_valid_ct2_dir(directory: Path, expected_source: str, *, verify_digest=False) -> bool:
    def nonempty(name):
        path = directory / name
        return path.is_file() and path.stat().st_size > 0

    try:
        metadata = json.loads((directory / 'conversion.json').read_text(encoding='utf-8'))
        if not isinstance(metadata, dict) or metadata.get('source') != expected_source:
            return False
        checksum = metadata.get('model_sha256')
        size = metadata.get('model_size')
        model = directory / 'model.bin'
        return (isinstance(checksum, str) and re.fullmatch(r'[0-9a-f]{64}', checksum) is not None
                and type(size) is int and size > 0 and model.is_file() and model.stat().st_size == size
                and nonempty('tokenizer.json') and (nonempty('vocabulary.json') or nonempty('vocabulary.txt'))
                and (not verify_digest or file_sha256(model) == checksum))
    except (OSError, ValueError):
        return False


def _major_minor(version):
    match = re.match(r'^(\d+)\.(\d+)', str(version))
    return (int(match[1]), int(match[2])) if match else ()


def _clip_timestamps_in_seconds() -> bool:
    try:
        from faster_whisper import __version__
    except ImportError:
        return False
    return _major_minor(__version__) >= (1, 2)


def _needs_torch_dtype(model_class):
    try:
        parameters = inspect.signature(model_class.from_pretrained).parameters
    except (TypeError, ValueError):
        return False
    if 'dtype' in parameters:
        return False
    if 'torch_dtype' in parameters:
        return True
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        import transformers
        version = _major_minor(getattr(transformers, '__version__', ''))
        return bool(version) and version < (4, 56)
    return False


def converted_model(snapshot, progress=None):
    snapshot = Path(snapshot)
    if (snapshot / 'model.bin').is_file():
        return snapshot
    key = resource_key('ct2-whisper-float16-v1', snapshot)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    parent = CACHE_ROOT / 'whisper_ct2'
    output = parent / digest
    if _is_valid_ct2_dir(output, digest):
        return output
    return _convert_locked(snapshot, output, progress)


def _convert_locked(snapshot, output, progress, *, repair=False):
    from filelock import FileLock

    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + '.lock'):
        if _is_valid_ct2_dir(output, output.name, verify_digest=repair):
            return None if repair else output
        return _convert_model(snapshot, output, progress)


def _convert_model(snapshot, output, progress):
    from ctranslate2.converters import TransformersConverter

    digest = output.name
    started = time.perf_counter()
    if progress is not None:
        progress(0.0, 'Whisper：正在转换 CTranslate2 加速格式，后续直接复用缓存…')

    class _CompatTransformersConverter(TransformersConverter):
        def load_model(self, model_class, model_name_or_path, **kwargs):
            if 'dtype' in kwargs and 'torch_dtype' not in kwargs and _needs_torch_dtype(model_class):
                kwargs['torch_dtype'] = kwargs.pop('dtype')
            try:
                model = super().load_model(model_class, model_name_or_path, **kwargs)
            except TypeError as exc:
                if 'dtype' in kwargs and 'torch_dtype' not in kwargs and 'dtype' in str(exc):
                    compat_kwargs = dict(kwargs)
                    compat_kwargs['torch_dtype'] = compat_kwargs.pop('dtype')
                    model = super().load_model(model_class, model_name_or_path, **compat_kwargs)
                else:
                    raise
            if progress is not None:
                progress(0.5, 'Whisper：原始权重已加载，正在转换为 CTranslate2 格式…')
            return model

    with tempfile.TemporaryDirectory(prefix='conversion-', dir=output.parent) as workspace:
        staging = Path(workspace) / 'model'
        staging.mkdir()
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
        if progress is not None:
            progress(0.9, 'Whisper：正在校验转换后的模型文件…')
        (staging / 'conversion.json').write_text(json.dumps({
            'source': digest, 'model_size': model.stat().st_size, 'model_sha256': file_sha256(model),
        }), encoding='utf-8')
        if not _is_valid_ct2_dir(staging, digest):
            raise RuntimeError('Incomplete Whisper conversion: ' + str(staging))
        if output.exists() or output.is_symlink():
            output.replace(Path(workspace) / 'incomplete')
        staging.replace(output)
    if progress is not None:
        elapsed = time.perf_counter() - started
        progress(1.0, f'Whisper：CTranslate2 格式转换完成（{elapsed:.1f} 秒）')
    return output


def _is_whisper_cuda_error(error):
    message = str(error).lower()
    if isinstance(error, FileNotFoundError):
        return False
    if isinstance(error, RuntimeError) and 'invalid device ordinal' in message:
        return True
    if isinstance(error, (RuntimeError, OSError)) and re.search(
            r'\b(?:lib)?(?:cuda|cublas|cudnn|cudart|nvrtc)\w*\b', message):
        return True
    if isinstance(error, OSError) or any(term in message for term in (
            'no such file', 'unable to open file', 'cannot open file', 'file not found',
            'invalid model', 'invalid argument', 'invalid parameter', 'invalid path', 'invalid file')):
        return False
    if not isinstance(error, ValueError) and (is_memory_error(error) or is_cuda_runtime_error(error)):
        return True
    if 'invalid' in message:
        return False
    if isinstance(error, ValueError):
        return bool(re.search(r'\brequested\s+.*?compute type\b.*?support', message, re.DOTALL))
    if not isinstance(error, RuntimeError):
        return False
    return bool(re.search(
        r'\b(?:gpu|driver|compute type)\b|'
        r'\b(?:unsupported|no compatible|no available|failed to initialize) device\b|'
        r'\bdevice (?:is )?(?:error|failure|unsupported|not supported|unavailable|not found)|device-side assert',
        message))


def _compute_type(device):
    return 'float16' if device == 'cuda' else 'int8'


def _cuda_device_available():
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except ImportError:
        return False
    except Exception as error:
        LOGGER.warning('Whisper 显存不足后无法确认 CUDA 设备状态：%s', error)
        return False


def _chunk_origin(seek, by_seek, fps):
    # A decoder seek may differ from the packed start by one frame.
    matched = seek if seek in by_seek else min(by_seek, key=lambda key: abs(key - seek))
    owner, begin, duration, local = by_seek[matched]
    origin = seek / fps if abs(seek - matched) <= 1 else begin
    return owner, origin, duration, local


@contextmanager
def _isolate_word_timestamps(model, by_seek):
    """Align on the GPU once per batch, then apply Whisper's pause rules per input."""
    orig_add = getattr(model, 'add_word_timestamps', None)
    orig_find = getattr(model, 'find_alignment', None)
    if not callable(orig_add) or not callable(orig_find):
        yield
        return

    fps = getattr(model, 'frames_per_second', 100)
    owner_last_speech = {}

    def add_word_timestamps(segments, tokenizer, encoder_output, num_frames, *rest, **kw):
        if not segments:
            return rest[2] if len(rest) >= 3 else kw.get('last_speech_timestamp', 0.0)
        text_tokens = [[token for sub in segment for token in sub['tokens'] if token < tokenizer.eot]
                       for segment in segments]
        alignments = orig_find(tokenizer, text_tokens, encoder_output, num_frames)
        args = list(rest)
        last = 0.0
        for idx, (segment, alignment) in enumerate(zip(segments, alignments)):
            if not segment:
                continue
            orig_seek = segment[0]['seek']
            owner, origin, _, local = _chunk_origin(orig_seek, by_seek, fps)
            shift = origin - local
            # Whisper also uses absolute word times in its long-word correction.
            for sub in segment:
                sub['seek'] = round(local * fps)
                sub['start'] = round(sub['start'] - shift, 6)
                sub['end'] = round(sub['end'] - shift, 6)
            try:
                model.find_alignment = lambda *a, current=alignment, **kwargs: [current]
                seg_frames = num_frames[idx:idx + 1] if isinstance(num_frames, list) else num_frames
                previous = owner_last_speech.get(owner, 0.0)
                if len(args) >= 3:  # Positional after the two punctuation arguments.
                    args[2] = previous
                else:
                    kw['last_speech_timestamp'] = previous
                last = orig_add([segment], tokenizer, encoder_output, seg_frames, *args, **kw)
                owner_last_speech[owner] = last
            finally:
                model.find_alignment = orig_find
                for sub in segment:
                    sub['seek'] = orig_seek
                    sub['start'] += shift
                    sub['end'] += shift
                    for word in sub.get('words') or ():
                        word['start'] += shift
                        word['end'] += shift
        return last

    try:
        model.add_word_timestamps = add_word_timestamps
        yield
    finally:
        model.add_word_timestamps = orig_add
        model.find_alignment = orig_find


class FasterWhisperBackend:
    _batched_pipeline = None

    def __init__(self, snapshot, device, progress=None):
        def report(message):
            if progress is not None:
                progress(0.8, message)

        conversion_progress = None if progress is None else lambda value, message: progress(0.8 * value, message)
        self.path = converted_model(snapshot, progress=conversion_progress)
        self.device = device
        self._pool_key = None
        self._oom_batch_reduced = False
        self.model = None
        self._batched_pipeline = None
        self._force_cpu_fallback = False
        self._oom_during_evict = False
        self._last_cuda_error = ''
        report(f'Whisper：正在加载模型到 {device} ({_compute_type(device)})…')
        failure = None
        try:
            self.model = self._load_initial_model(device, Path(snapshot), conversion_progress)
        except Exception as error:
            oom = is_memory_error(error)
            if device != 'cuda' or not (oom or _is_whisper_cuda_error(error)):
                raise
            self._initialized_after_oom = oom
            failure = f'初始化：{error}'
        if failure is not None:
            self.cpu_fallback(permanent=not self._initialized_after_oom, reason=failure, report=report)
        else:
            self.batch_size = self._default_batch_size()
        if progress is not None:
            progress(1.0, f'Whisper：模型已就绪（{self.device} / {_compute_type(self.device)}）')

    def _default_batch_size(self):
        return adaptive_batch_size(self.device, 16, tier_8gb=32, tier_16gb=48, tier_24gb=64)

    def _load_initial_model(self, device, snapshot, conversion_progress):
        try:
            return self._load_model(device)
        except Exception as error:
            if is_memory_error(error):
                if device != 'cuda':
                    raise
                LOGGER.warning('Whisper 首次加载显存不足，释放闲置模型后重试 CUDA：%s', error)
            else:
                # Native CT2 directories belong to the user. Only repair managed conversions.
                if self.path == snapshot or not isinstance(error, (OSError, RuntimeError, ValueError)):
                    raise
                if _convert_locked(snapshot, self.path, conversion_progress, repair=True) is None:
                    raise
                return self._load_model(device)
        MODEL_POOL.evict_all_gpu(exclude=self._pool_key)
        return self._load_model(device)

    def _load_model(self, device):
        from faster_whisper import WhisperModel
        if device == 'cuda':
            MODEL_POOL._release_cuda_cache()
        return WhisperModel(str(self.path), device=device, compute_type=_compute_type(device),
                            local_files_only=True)

    def to_device(self, device):
        # CT2 can retain weights on the CPU when unloading GPU buffers. CPU
        # inference needs a CPU runtime, instantiated only on fallback.
        if device == 'cpu' and self.device == 'cuda':
            if self.model is None:
                self.device = 'unloaded'
                return False
            unload = getattr(self.model.model, 'unload_model', None)
            if not callable(unload):
                self._batched_pipeline = None
                self.model = None
                self.device = 'unloaded'
                gc.collect()
                MODEL_POOL._release_cuda_cache()
                return True
            try:
                unload(to_cpu=True)
            except (RuntimeError, ValueError, MemoryError) as error:
                if not _is_whisper_cuda_error(error):
                    raise
                permanent, reason = not is_memory_error(error), f'卸载：{error}'
            else:
                self.device = 'parked'
                return True
            del unload
            self.cpu_fallback(permanent=permanent, reason=reason)
            self._oom_during_evict = not permanent
            return True
        if (device == 'cuda' and self.device in {'parked', 'cpu', 'unloaded'}
                and not self._force_cpu_fallback):
            try:
                if self.device == 'parked' and self.model is not None:
                    MODEL_POOL._release_cuda_cache()
                    self.model.model.load_model()
                else:
                    self.model = self._load_model('cuda')
                    self._batched_pipeline = None
            except (RuntimeError, ValueError, MemoryError) as error:
                if not _is_whisper_cuda_error(error):
                    raise
                self._last_cuda_error = f'重新加载：{error}'
                if is_memory_error(error):
                    raise
            else:
                self.device = 'cuda'
                if not getattr(self, '_oom_batch_reduced', False):
                    self.batch_size = self._default_batch_size()
                self._last_cuda_error = ''
                self._oom_during_evict = False
                return True
            self.cpu_fallback(permanent=True, reason=self._last_cuda_error)
            return False
        return self.device == device

    def cpu_fallback(self, *, permanent: bool = False, reason: str = '', report=None):
        self._last_cuda_error = reason or self._last_cuda_error
        if permanent:
            self._oom_during_evict = False
        if permanent and not self._force_cpu_fallback:
            self._force_cpu_fallback = True
            LOGGER.warning('Whisper CUDA 运行时或架构兼容异常，永久切换至 CPU int8：%s', reason)
        if self.device == 'cpu' and self.model is not None:
            return
        if not self._force_cpu_fallback:
            if self._last_cuda_error:
                LOGGER.warning('Whisper GPU 显存不足，临时切换至 CPU int8：%s', self._last_cuda_error)
            else:
                LOGGER.warning('Whisper 切换至 CPU int8')
        if report is not None:
            report(f'Whisper：CUDA 异常，正在加载 CPU int8 模型（{self._last_cuda_error}）')
        self.device = 'unloaded'
        self._batched_pipeline = None
        self.model = None
        gc.collect()
        MODEL_POOL._release_cuda_cache()
        self.model = self._load_model('cpu')
        self.device = 'cpu'
        if not getattr(self, '_oom_batch_reduced', False):
            self.batch_size = self._default_batch_size()
        if report is not None:
            report(f'Whisper：CUDA 异常，已回退 CPU int8（{self._last_cuda_error}）')

    def _detect_language(self, wave, report=None):
        try:
            return self.model.detect_language(audio=wave)
        except (RuntimeError, ValueError, MemoryError) as error:
            if self.device != 'cuda' or not _is_whisper_cuda_error(error):
                raise
            permanent, reason = not is_memory_error(error), f'语种探测：{error}'
        self.cpu_fallback(permanent=permanent, reason=reason, report=report)
        return self.model.detect_language(audio=wave)

    def _cuda_batch_limit(self, batch_limit, groups):
        MODEL_POOL._release_cuda_cache()
        free_gb = cuda_free_vram_gb('cuda')
        target_batch = min(batch_limit, max((len(g) for g in groups.values()), default=1))
        # CT2 needs workspace for 3000-frame attention, beam search and word alignment.
        need_gb = 1.6 + 0.18 * target_batch
        if free_gb is not None and free_gb < need_gb:
            MODEL_POOL.evict_all_gpu(exclude=self._pool_key)
            MODEL_POOL._release_cuda_cache()
            free_gb = cuda_free_vram_gb('cuda')
            if free_gb is not None and free_gb < need_gb:
                limit = max(1, min(batch_limit, int((free_gb - 1.6) / 0.18)))
                LOGGER.info('Whisper 实际空闲显存 %.2f GiB，预计需要 %.2f GiB，本次批大小限制为 %d',
                            free_gb, need_gb, limit)
                return limit
        return batch_limit

    def _rebuild_cuda_after_oom(self):
        self.device = 'unloaded'
        self._batched_pipeline = None
        self.model = None
        gc.collect()
        MODEL_POOL.evict_all_gpu(exclude=self._pool_key)
        MODEL_POOL._release_cuda_cache()
        self.model = self._load_model('cuda')
        self.device = 'cuda'

    def recognize_many(self, waves, language=None, progress=None, **kwargs):
        """Bucket by language/length; no chunk contains two caller intervals."""
        language = normalize_stt_language(language)
        if language == "auto":
            language = None
        if language is None and not getattr(getattr(self.model, "model", None), "is_multilingual", True):
            language = "en"
        requested_batch = kwargs.pop('batch_size', None)
        batch_limit = int(requested_batch or self.batch_size)
        if batch_limit < 1:
            raise ValueError('Whisper batch_size must be positive')
        output = [None] * len(waves)
        valid = []
        for index, wave in enumerate(waves):
            wave = np.asarray(wave, dtype=np.float32)
            if not wave.size or not np.isfinite(wave).all():
                output[index] = {'text': '', 'chunks': [], 'language': language or 'auto'}
            else:
                valid.append((index, wave))
        total = len(valid)
        if not total:
            if progress is not None:
                progress(1.0, 'Whisper：没有有效音频窗口')
            return output
        valid.sort(key=lambda item: len(item[1]), reverse=True)
        fraction = 0.0
        detection_share = 0.2 if language is None else 0.0
        detected_cache = {}

        def report(message):
            if progress is not None:
                progress(fraction, message)

        def detect(index, wave, count):
            nonlocal fraction
            fraction = detection_share * len(detected_cache) / total
            report(f'Whisper：自动探测语种 {len(detected_cache) + 1}/{count}')
            detection = self._detect_language(wave, report=report)
            detected_cache[index] = str(detection[0]).lower()
            return detection

        if language is None and total >= 4:
            samples = valid[:8]
            lang_weights: dict[str, float] = defaultdict(float)
            total_seconds = 0.0
            for index, wave in samples:
                detection = detect(index, wave, len(samples))
                probability = (float(detection[1]) if len(detection) > 1
                               and isinstance(detection[1], (int, float, np.floating)) else 1.0)
                seconds = len(wave) / 16000.0
                total_seconds += seconds
                lang_weights[detected_cache[index]] += max(0.2, seconds) * max(0.1, probability)
            top_lang = max(lang_weights, key=lang_weights.get)
            if (total_seconds >= 3.0 and top_lang in WHISPER_LANGUAGE_CODES
                    and lang_weights[top_lang] / sum(lang_weights.values()) >= 0.60):
                language = top_lang

        groups = defaultdict(list)
        for index, wave in valid:
            if language is None and index not in detected_cache:
                detect(index, wave, total)
            detected = language or detected_cache[index]
            groups[detected].append((index, wave))

        def halve_batch(size):
            nonlocal batch_limit
            batch_limit = max(1, size // 2)
            if not requested_batch:
                self.batch_size = batch_limit
                self._oom_batch_reduced = True

        if self.device == 'cuda':
            batch_limit = self._cuda_batch_limit(batch_limit, groups)
        saw_oom = rebuilt_after_oom = False
        done = 0
        fraction = detection_share
        for detected, group in groups.items():
            cursor = 0
            while cursor < len(group):
                effective_batch = min(batch_limit, 4) if self.device == 'cpu' else batch_limit
                batch = group[cursor:cursor + effective_batch]
                report(f'Whisper：正在转写 {done}/{total} 窗（语言 {detected}，设备 {self.device}，批大小 {len(batch)}）')
                try:
                    results = self._batch([wave for _, wave in batch], detected,
                                          batch_size=len(batch), **kwargs)
                except (RuntimeError, ValueError, MemoryError, OSError) as error:
                    if self.device != 'cuda' or not _is_whisper_cuda_error(error):
                        raise
                    permanent = not is_memory_error(error)
                    reason = f'转写：{error}'
                else:
                    for (index, _), result in zip(batch, results):
                        output[index] = result
                    cursor += len(batch)
                    done += len(batch)
                    fraction = detection_share + (1.0 - detection_share) * (done / total)
                    report(f'Whisper：已完成转写和词对齐 {done}/{total} 窗')
                    continue
                # Leave the exception handler before collecting CT2 buffers held by the traceback.
                if not permanent:
                    MODEL_POOL.evict_all_gpu(exclude=self._pool_key)
                    gc.collect()
                    MODEL_POOL._release_cuda_cache()
                    saw_oom = True
                    if len(batch) > 1:
                        halve_batch(len(batch))
                        message = f'Whisper：显存不足，批大小降至 {batch_limit} 重试（{reason}）'
                        LOGGER.warning('%s', message)
                        report(message)
                        continue
                elif saw_oom and not rebuilt_after_oom and _cuda_device_available():
                    LOGGER.warning('Whisper 显存不足后出现 CUDA 异常，重建模型重试一次：%s', reason)
                    try:
                        self._rebuild_cuda_after_oom()
                    except Exception as error:
                        permanent = not is_memory_error(error)
                        reason = f'{reason}，重建 CUDA 模型失败：{error}'
                    else:
                        if batch_limit > 1:
                            halve_batch(batch_limit)
                        rebuilt_after_oom = True
                        continue
                self.cpu_fallback(permanent=permanent, reason=reason, report=report)
        return output

    def _batch(self, waves, language, *, batch_size=None, **kwargs):
        from faster_whisper import BatchedInferencePipeline
        in_seconds = _clip_timestamps_in_seconds()
        packed, clips, by_seek = [], [], {}
        offset = 0
        results = [dict(text='', chunks=[], language=language) for _ in waves]
        # 30 seconds is the model's acoustic context. Metadata retains the
        # original window offset even when a caller supplied a longer interval.
        for owner, wave in enumerate(waves):
            for start in range(0, len(wave), 480000):
                part = wave[start:start + 480000]
                packed.append(part)
                begin = offset / 16000.0
                if in_seconds:
                    clips.append({'start': begin, 'end': (offset + len(part)) / 16000.0})
                else:
                    clips.append({'start': offset, 'end': offset + len(part)})
                by_seek[offset // 160] = (owner, begin, len(part) / 16000.0, start / 16000.0)
                offset += len(part)
                # Quarter seconds stay exact when Whisper truncates int(start_time * 100).
                pad = (-offset) % 4000
                if pad:
                    packed.append(np.zeros(pad, dtype=np.float32))
                    offset += pad
        if self._batched_pipeline is None:
            self._batched_pipeline = BatchedInferencePipeline(self.model)
        opts = dict(kwargs)
        prompt = opts.pop('initial_prompt', None)
        if not prompt or (isinstance(prompt, str) and not prompt.strip()):
            prompt = whisper_punctuation_prompt(language)
        if prompt is not None:
            opts['initial_prompt'] = prompt
        no_speech_thr = opts.pop('no_speech_threshold', 0.6)
        log_prob_thr = opts.pop('log_prob_threshold', -1.0)
        comp_thr = opts.pop('compression_ratio_threshold', 2.4)
        if hasattr(self._batched_pipeline, 'last_speech_timestamp'):
            self._batched_pipeline.last_speech_timestamp = 0.0
        fps = getattr(self.model, 'frames_per_second', 100)
        try:
            # The pipeline decodes lazily as its segments are consumed.
            with _isolate_word_timestamps(self.model, by_seek):
                segments, _ = self._batched_pipeline.transcribe(
                    np.concatenate(packed), language=language, task='transcribe',
                    word_timestamps=True, vad_filter=False, clip_timestamps=clips,
                    batch_size=batch_size or self.batch_size, condition_on_previous_text=False,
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
                    owner, origin, duration, local = _chunk_origin(segment.seek, by_seek, fps)
                    result = results[owner]
                    result['text'] += segment.text
                    for word in segment.words or ():
                        w_start = round(word.start - origin, 6)
                        w_end = round(word.end - origin, 6)
                        valid = -1e-6 <= w_start < w_end <= duration + 1e-6
                        ts_start = round(max(0.0, min(duration, w_start)) + local, 6)
                        ts_end = round(max(0.0, min(duration, w_end)) + local, 6)
                        result['chunks'].append({
                            'text': word.word,
                            'timestamp': (ts_start, ts_end) if ts_end > ts_start else None,
                            'timing_estimated': not valid,
                        })
                    if not segment.words and segment.text:
                        # Segment timing is not a word alignment. Keep text, explicitly
                        # estimated, so partial training exports cannot use it.
                        result['chunks'].append({'text': segment.text, 'timestamp': None})
        finally:
            if self._batched_pipeline is not None and hasattr(self._batched_pipeline, 'last_speech_timestamp'):
                self._batched_pipeline.last_speech_timestamp = 0.0
        return results

    def __call__(self, audio, *, generate_kwargs=None, batch_size=None, progress=None, **unused):
        options = dict(generate_kwargs or {})
        options.pop('task', None)
        if batch_size is not None:
            options['batch_size'] = batch_size
        if progress is not None:
            options['progress'] = progress
        if 'logprob_threshold' in options:
            options['log_prob_threshold'] = options.pop('logprob_threshold')
        return self.recognize_many([audio['raw']], **options)[0]


def whisper_pool_key(snapshot, device):
    return (resource_key('faster-whisper', snapshot), device)


def whisper_backend(snapshot, device, progress=None):
    key = whisper_pool_key(snapshot, device)
    if device == 'cuda' and cuda_vram_gb(device) < 14.0:
        MODEL_POOL.evict_all_gpu(exclude=key)
    created = False

    def create():
        nonlocal created
        created = True
        return FasterWhisperBackend(snapshot, device, progress=progress)

    pipe = MODEL_POOL.get(key, create, device=device)
    if not created and progress is not None:
        progress(0.8, f'Whisper：正在复用模型（目标 {device} / {_compute_type(device)}）…')
        with MODEL_POOL.lease(key, device) as engine:
            actual = engine.device
            reason = engine._last_cuda_error
        if actual == 'cpu' and reason:
            progress(0.8, f'Whisper：CUDA 异常，已回退 CPU int8（{reason}）')
        progress(1.0, f'Whisper：模型已就绪（{actual} / {_compute_type(actual)}）')
    return pipe
