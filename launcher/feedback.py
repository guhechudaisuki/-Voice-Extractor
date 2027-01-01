"""Local, opt-in-to-share diagnostics. Never serialize raw worker events or manifests."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import threading
import time
from weakref import WeakValueDictionary

from extractor.asr_backend import ASR_ENGINES, ASR_PRESETS
from extractor.languages import WHISPER_LANGUAGE_CODES
from extractor.types import new_batch_id
from launcher.app_updater import APP_BUILD, APP_VERSION
from launcher.training_material import LABELS, partial_intervals, review_candidate


_LOCK = threading.RLock()
_LOGGER = logging.getLogger(__name__)
_ACTIVE = WeakValueDictionary()
_OPTIONS = (
    'use_diarization use_target_extract use_stt speaker_threshold silence_min_seconds '
    'stt_language asr_engine asr_model use_llm_correction '
    'silence_split_seconds silence_max_seconds overlap_threshold singing_threshold '
    'min_sentence_seconds min_output_seconds max_sentence_seconds pad_seconds keep_rejected '
    'use_singing_detector use_overlap_detector use_raw_speaker_rescue export_all_sentences '
    'export_video_clips export_sample_rate normalize_lufs target_lufs cleanup_work '
    'cluster_target_margin cluster_keep_narration cluster_embedding_cache cluster_require_dominant '
    'cluster_bootstrap cluster_bootstrap_max_rounds cluster_wavlm_channel cluster_wespeaker_arbitration '
    'cluster_raw_crosscheck cluster_cross_episode_pool use_shot_boundaries'
).split()
_SCORES = ('start end speaker_score window_min_score window_p20_score speaker_vote_ratio '
           'window_vote_ratio speaker_threshold overlap_score singing_score speech_score snr_db').split()
_DIAGNOSTICS = ('speaker_reference_floor speaker_calibration_base eres_reference_median '
                'eres_reference_max camplus_score camplus_window_p20 camplus_window_vote_ratio '
                'wavlm_score wespeaker_arbitration wespeaker_floor calibrated_fusion_score '
                'tier_b_rank_score remaining_sentence_export cluster_removed').split()
_REASONS = (
    ('excluded', '排除|负样本|excluded'), ('singing', '唱|歌|singing'), ('overlap', '重叠|多人|overlap'),
    ('duration', '过短|过长|时长|太短|duration'), ('duplicate', '重复|去重|duplicate'),
    ('cluster', '簇|cluster'), ('speaker', '声纹|角色|换人|非目标|身份|speaker'),
    ('boundary', '切分|边界|残片|不完整'), ('silence', '静音|无声|silence'), ('subtitle', '字幕'),
)
_FAILURES = (
    ('gpu_oom', 'out of memory|显存不足|gpu memory exhaust|cuda_error_out_of_memory'),
    ('non_finite', r'\bnan\b|\binf\b|non.finite|非有限|零范数'),
    ('cpu_fallback', '回退.*cpu|固定.*cpu|切换.*cpu|retrying .* on cpu|pinning .* to cpu'),
    ('cudnn', 'cudnn'), ('cuda', 'cuda'), ('ffmpeg', 'ffmpeg|ffprobe|解码'),
    ('model', '权重|模型|model'), ('dependency', 'importerror|modulenotfound|no module|依赖'),
    ('storage', 'no space|磁盘|disk full'), ('permission', 'permission|拒绝访问'),
    ('not_found', 'filenotfound|no such file|不存在'), ('memory', 'memoryerror'),
    ('timeout', 'timeout|超时'), ('network', '下载|connection|network'),
)
_STAGES = (
    ('export', '打包|导出|写入|生成片段'),
    ('transcription', '转写|语音识别|asr|whisper|sensevoice|paraformer|ctranslate2|ct2'),
    ('identity', '声纹|说话人|聚类|角色|身份|连续解码器|局部核验|微窗换人|连续证据场|预计算'),
    ('filter', '过滤|重叠|歌声|纯度'),
    ('segmentation', '切分|分段|vad|静音'), ('separation', '分离|uvr'),
    ('input', '参考音频|读取|加载|检查|音频解码|视频解码|解码音频|解码视频|ffmpeg|ffprobe'),
)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


@contextmanager
def _isolated():
    try:
        with _LOCK:
            yield
    except Exception as exc:
        _LOGGER.warning('反馈日志更新失败，不影响原任务：%s', type(exc).__name__)


def _path(logs, batch):
    try:
        name = new_batch_id(batch.name)
    except ValueError:
        name = 'batch_' + hashlib.sha256(os.fsencode(batch.name)).hexdigest()[:24]
    return logs / 'feedback' / (name + '.json')


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    data['updated_at'] = _now()
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _numbers(source, keys):
    return {key: source[key] for key in keys if type(source.get(key)) in (int, float, bool)
            and math.isfinite(source[key])}


def _category(value, rules, default='other'):
    return next((code for code, pattern in rules if re.search(pattern, value, re.I)), default)


def _error(message, level, stage):
    item = {'time': _now(), 'level': level, 'stage': stage, 'category': _category(message, _FAILURES)}
    frames = re.findall(
        r'[/\\](desktop_worker|studio_(?:backend|preferences|runtime|corpus|transcription|batches|edits)|'
        r'voice_extractor_desktop|speaker|model_pool|runner|multi_speaker|s07_export|whisper_backend)\.py", line (\d+)',
        message,
    )
    if frames:
        component, line = frames[-1]
        item.update(component=component, line=int(line))
    if re.search('cpu', message, re.I) and re.search('回退|固定|切换|降级|重试|retry|pinning', message, re.I):
        item['cpu_fallback'] = True
    for model in ('wavlm', 'wespeaker', 'eres2net', 'camplus', 'whisper', 'uvr', 'paraformer', 'panns'):
        if model in message.lower():
            item['model'] = model
            break
    for kind in ('FileNotFoundError', 'PermissionError', 'ModuleNotFoundError', 'ImportError', 'RuntimeError',
                 'ValueError', 'TypeError', 'OSError', 'MemoryError', 'TimeoutError', 'AssertionError'):
        if kind in message:
            item['exception'] = kind
            break
    return item


def startup_error(logs, detail):
    with _isolated():
        path = logs / 'feedback' / 'startup_errors.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        item = _error(detail, 'error', 'startup')
        item.update(version=APP_VERSION, build=APP_BUILD, os=sys.platform)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')


def _cuda_peaks(cuda):
    return {'peak_allocated_bytes': cuda.max_memory_allocated(),
            'peak_reserved_bytes': cuda.max_memory_reserved()}


def runtime_info():
    info = {'python': platform.python_version()}
    with _isolated():
        import torch
        if 'onnxruntime' in sys.modules:
            info['onnxruntime'] = getattr(sys.modules['onnxruntime'], '__version__', '')
        info.update(torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        info['gpu_available'] = torch.cuda.is_available()
        if info['gpu_available']:
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            info.update(gpu=device.name, vram_bytes=device.total_memory, **_cuda_peaks(torch.cuda))
    return info


def _project(manifest):
    sources = {value: index for index, value in enumerate((manifest.get('source_media_map') or {}).values(), 1)}
    speakers, results = {}, []
    for ordinal, row in enumerate(manifest['sentences'], 1):
        diagnostics = row.get('diagnostics') or {}
        source = row.get('source_media') or row.get('target') or diagnostics.get('target_name')
        speaker = row.get('speaker_label') or diagnostics.get('speaker_label')
        accepted = bool(row.get('accepted'))
        item = {'ordinal': ordinal, 'source': sources.setdefault(source, len(sources) + 1),
                'accepted': accepted, 'reviewable': review_candidate(row), **_numbers(row, _SCORES),
                **_numbers(diagnostics, _DIAGNOSTICS)}
        if 'start' in item and 'end' in item:
            item['duration'] = round(item['end'] - item['start'], 5)
        if speaker:
            item['speaker'] = speakers.setdefault(speaker, len(speakers) + 1)
        if row.get('speaker_kind') in ('target', 'excluded', 'preprocess', 'discovered', 'other', 'minor'):
            item['speaker_kind'] = row['speaker_kind']
        if not accepted:
            item['reject_reason'] = _category(str(row.get('reject_reason') or ''), _REASONS)
        if row.get('quality_grade') in ('Gold', 'Silver', 'Review'):
            item['quality_grade'] = row['quality_grade']
        results.append(item)
    return results


def _summarize(data):
    rows = data['extraction']
    labels = Counter(item['label'] for item in data['reviews'].values() if item['original_ordinal'] is not None)
    reviewed = sum(labels.values()) - labels['skip']
    eligible = sum(row['reviewable'] for row in rows)
    accepted = sum(row['accepted'] for row in rows)
    data['summary'] = {'total': len(rows), 'accepted': accepted, 'rejected': len(rows) - accepted,
                       'reviewable': eligible, 'reviewed': reviewed, 'labels': dict(labels),
                       'unmatched_reviews': len(data['reviews']) - sum(labels.values()),
                       'coverage': round(reviewed / eligible, 6) if eligible else None}


def _labels(manifest, reviews, original):
    if not reviews:
        return {}
    rows = _project(manifest)
    unchanged = rows == original
    def identity(item):
        return item['source'], item.get('start'), item.get('end'), item.get('speaker_score'), item['accepted']

    index = {}
    if not unchanged:
        for item in original:
            key = identity(item)
            index[key] = item['ordinal'] if key not in index and item['reviewable'] else None
        for key, count in Counter(map(identity, rows)).items():
            if count > 1:
                index.pop(key, None)
    result = {}
    for row, entry in zip(manifest['sentences'], rows):
        review = reviews.get(str(entry['ordinal'])) or {}
        label = review.get('label')
        if (not entry['reviewable'] or label not in LABELS or review.get('ordinal') != entry['ordinal']
                or review.get('filename') != str(row['audio_file']).replace('\\', '/').split('/')[-1]):
            continue
        ordinal = entry['ordinal'] if unchanged else index.get(identity(entry))
        item = {'label': label, 'original_ordinal': ordinal, 'boundary_adjusted': bool(review.get('boundary_adjust')),
                'text_revised': review.get('revised_text') is not None}
        if label == 'partial':
            item['partial_intervals'] = partial_intervals(row, review)
        result[str(entry['ordinal'])] = item
    return result


def sync_reviews(logs, batch, manifest=None, reviews=None):
    with _isolated():
        path = _path(logs, batch)
        if not path.is_file():
            return
        if manifest is None:
            manifest = json.loads((batch / 'batch_manifest.json').read_text(encoding='utf-8'))
        if reviews is None:
            from launcher.review_store import read_review
            reviews = read_review(batch).get('reviews', {})
        active = _ACTIVE.get(path)
        data = active.data if active else json.loads(path.read_text(encoding='utf-8'))
        data['reviews'] = _labels(manifest, reviews, data['extraction'])
        _summarize(data)
        _save(path, data)


class BatchFeedback:
    def __init__(self, logs, batch, request):
        self.batch = batch
        self.path = _path(logs, batch)
        self.stage_since = self.last_save = time.monotonic()
        self.stage = 'startup'
        self.signature = None
        self.data = {'schema': 1, 'batch_id': self.path.stem, 'created_at': _now(), 'status': 'running',
                     'environment': {'version': APP_VERSION, 'build': APP_BUILD, 'os': sys.platform},
                     'performance': {'stage_seconds': {}, 'elapsed_seconds': 0},
                     'extraction': [], 'reviews': {}, 'errors': [], 'summary': {}}
        if request.get('resume_batch_dir'):
            with _isolated():
                if self.path.is_file():
                    previous = json.loads(self.path.read_text(encoding='utf-8'))
                    if previous.get('schema') == 1 and previous.get('batch_id') == self.path.stem:
                        self.data = previous
                        self.data['status'] = 'running'
                        self.data.pop('exit_code', None)
        with _isolated():
            _ACTIVE[self.path] = self
            self.data['attempts'] = self.data.get('attempts', 0) + 1
            self.data['progress'] = 0.0
            self.data['environment']['os_release'] = platform.release()
            roles = request.get('target_roles') or []
            references = sum(len(role['references']) for role in roles) if roles else len(request.get('references', []))
            self.data['config'] = {'targets': len(request['targets']), 'roles': len(roles), 'references': references,
                                   'negative_groups': len(request.get('negative_groups', [])),
                                   'export_all_speakers': bool(request.get('export_all_speakers'))}
            self._options(request['options'])
            self._flush()

    def _options(self, options):
        self.data['config'].update(_numbers(options, _OPTIONS))
        for key, allowed in (('stt_language', WHISPER_LANGUAGE_CODES | {'auto'}),
                             ('asr_engine', ASR_ENGINES),
                             ('asr_model', {*ASR_PRESETS, 'custom', ''})):
            if isinstance(options.get(key), str) and options[key] in allowed:
                self.data['config'][key] = options[key]
        if options.get('cluster_identity_mode') in ('off', 'audit', 'enforce'):
            self.data['config']['cluster_identity_mode'] = options['cluster_identity_mode']

    def _tick(self, stage):
        now = time.monotonic()
        elapsed = now - self.stage_since
        perf = self.data['performance']
        times = perf['stage_seconds']
        times[self.stage] = round(times.get(self.stage, 0) + elapsed, 4)
        perf['elapsed_seconds'] = round(perf['elapsed_seconds'] + elapsed, 4)
        self.stage, self.stage_since = stage, now

    def _update_peaks(self, info):
        perf = self.data['performance']
        for key, value in _numbers(info, ('peak_allocated_bytes', 'peak_reserved_bytes')).items():
            perf[key] = max(perf.get(key, 0), value)

    def _flush(self):
        self._tick(self.stage)
        self.data['stage'] = self.stage
        torch = sys.modules.get('torch')
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    self._update_peaks(_cuda_peaks(torch.cuda))
            except Exception as exc:
                _LOGGER.debug('无法读取 CUDA 显存峰值：%s', type(exc).__name__)
        _summarize(self.data)
        _save(self.path, self.data)
        self.last_save = time.monotonic()

    def runtime(self, info):
        with _isolated():
            env = self.data['environment']
            for key in ('python', 'torch', 'cuda', 'onnxruntime'):
                value = str(info.get(key) or '')
                if re.fullmatch(r'[0-9.]+(?:\+(?:cu\d+|cpu))?', value):
                    env[key] = value
            if re.fullmatch(r'[A-Za-z0-9 .()_-]{1,96}', str(info.get('gpu') or '')):
                env['gpu'] = info['gpu']
            env.update(_numbers(info, ('cudnn', 'vram_bytes', 'gpu_available')))
            self._update_peaks(info)
            self._flush()

    def progress(self, value, message):
        with _isolated():
            self.data['progress'] = min(1.0, max(0.0, float(value)))
            detail = message.rsplit(' · ', 1)[-1]
            stage = _category(detail, _STAGES, self.stage)
            stage_changed = stage != self.stage
            if stage_changed:
                self._tick(stage)
            flushed = self.worker_line(detail)
            if not flushed and (stage_changed or time.monotonic() - self.last_save >= 15):
                self._flush()

    def _record(self, message, level):
        event = _error(message, level, self.stage)
        errors = self.data['errors']
        if errors and dict(errors[-1], time=event['time'], count=1) == dict(event, count=1):
            errors[-1]['count'] += 1
        else:
            errors.append({**event, 'count': 1})

    def warning(self, message):
        with _isolated():
            self._record(message, 'warning')
            if self.data['errors'][-1]['count'] == 1 or time.monotonic() - self.last_save >= 15:
                self._flush()
                return True
        return False

    def worker_line(self, line):
        if re.search(r'warning|error|警告|失败|异常|降级|回退|重试|不可用|显存不足|固定至|禁用 cuDNN|NaN/Inf|gpu memory', line, re.I):
            return self.warning(line)
        return False

    @contextmanager
    def cli_session(self):
        class Warnings(logging.Handler):
            def emit(handler, record):
                with _isolated():
                    self.warning(record.getMessage())

        logger = logging.getLogger('extractor')
        handler = Warnings(logging.WARNING)
        fallback = logging.lastResort if not logger.hasHandlers() else None
        if fallback:
            logger.addHandler(fallback)
        logger.addHandler(handler)
        self.runtime(runtime_info())
        try:
            yield
        except BaseException as exc:
            self.finish('cancelled' if isinstance(exc, KeyboardInterrupt) else 'failed', f'{type(exc).__name__}: {exc}')
            raise
        else:
            self.runtime(runtime_info())
            self.finish('completed')
        finally:
            logger.removeHandler(handler)
            if fallback:
                logger.removeHandler(fallback)

    def _snapshot(self):
        manifest = self.batch / 'batch_manifest.json'
        if not manifest.is_file():
            return
        metadata = manifest.stat()
        signature = metadata.st_size, metadata.st_mtime_ns
        if signature == self.signature:
            return
        content = json.loads(manifest.read_text(encoding='utf-8'))
        self._options(content.get('options') or {})
        if content.get('mode') in ('zero_ref', 'target_plus_all', 'multi_target', 'preprocess', 'stt_only'):
            self.data['config']['mode'] = content['mode']
        self.data['extraction'] = _project(content)
        self.signature = signature
        with _isolated():
            from launcher.review_store import read_review
            reviews = read_review(self.batch).get('reviews', {})
            self.data['reviews'] = _labels(content, reviews, self.data['extraction'])

    def episode(self, payload):
        with _isolated():
            self.data['performance']['completed_episode'] = int(payload['episode_index'])
            self._snapshot()
            self._flush()

    def finish(self, status, message='', exit_code=None):
        with _isolated():
            _ACTIVE.pop(self.path, None)
            self.data['status'] = status
            if status == 'completed':
                self.data['progress'] = 1.0
            if exit_code is not None:
                self.data['exit_code'] = exit_code
            if status == 'failed':
                self._record(message, 'error')
            with _isolated():
                self._snapshot()
            self._flush()
