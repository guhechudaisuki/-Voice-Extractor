"""Portable, checked review packages for local identity training."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
from pathlib import Path
from extractor.languages import normalize_stt_language
from extractor.model_store import reference_key
import subprocess
import sys
import unicodedata
import wave
import zipfile

LABELS = {"correct", "wrong", "partial", "singing", "overlap", "skip"}
SCHEMA = 2


def training_text(row: dict, review: dict | None = None) -> str:
    if review and review.get('label') == 'correct' and review.get('revised_text') is not None:
        return ' '.join(str(review['revised_text']).replace('|', '／').splitlines()).strip()
    # Match the final transcript shown during review, including Chinese ASR
    # refinement. Subtitle-only text can be a translation, never a speech label.
    for key in ('text', 'whisper_text'):
        value = str(row.get(key) or '').strip()
        if value:
            return ' '.join(value.replace('|', '／').splitlines()).strip()
    return ''


def aligned_words(row: dict, text: str, start: float, end: float) -> list[dict]:
    """Require complete, ordered ASR words matching the effective transcript and clip."""
    from extractor.timed_text import complete_timing

    diagnostics = row.get("diagnostics") or {}
    if row.get("timing_estimated") or diagnostics.get("timing_estimated"):
        return []
    words = diagnostics.get("word_timestamps") or row.get("word_timestamps")
    if not isinstance(words, list):
        return []
    selected = []
    for word in words:
        if not isinstance(word, dict) or not all(isinstance(word.get(k), (int, float)) for k in ("start", "end")):
            return []
        if word["end"] > start and word["start"] < end:
            selected.append(word)
    return complete_timing(text, selected, (start, end))


def _fade_edges(samples, rate, fade_ms, *, linear=False):
    import numpy as np

    fade = min(round(rate * (fade_ms / 1000.0)), len(samples) // 2)
    if fade > 0:
        if linear:
            ramp = np.linspace(0.0, 1.0, fade)[:, None]
        else:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))[:, None]
        samples[:fade] *= ramp
        samples[-fade:] *= ramp[::-1]


def _pad_silence(samples, rate, pad_ms):
    import numpy as np

    frames = round(rate * (pad_ms / 1000.0))
    if frames > 0:
        silence = np.zeros((frames, samples.shape[1]), dtype=samples.dtype)
        return np.concatenate((silence, samples, silence))
    return samples


def _prepare_pcm_audio(source, destination, fade_ms, pad_ms):
    from array import array
    import tempfile

    def read_pcm(path):
        with wave.open(str(path), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise wave.Error("需要 16-bit PCM")
            return wav.getframerate(), wav.getnchannels(), array("h", wav.readframes(wav.getnframes()))

    try:
        rate, channels, pcm = read_pcm(source)
    except (wave.Error, EOFError):
        from launcher.audio_export import _decode_pcm
        with tempfile.TemporaryDirectory(prefix="voice_pcm_") as temp:
            decoded = Path(temp) / "decoded.wav"
            _decode_pcm(source, decoded)
            rate, channels, pcm = read_pcm(decoded)
    if not pcm:
        raise ValueError("训练音频为空或包含非有限采样值")
    if sys.byteorder != "little":
        pcm.byteswap()
    frames = len(pcm) // channels
    fade = min(round(rate * fade_ms / 1000), frames // 2)
    linear = abs(fade_ms - 20.0) < 1e-6 and pad_ms == 0
    for frame in range(fade):
        fraction = frame / max(1, fade - 1)
        gain = fraction if linear else (1 - math.cos(math.pi * fraction)) / 2
        for index in (frame, frames - 1 - frame):
            for channel in range(channels):
                pos = index * channels + channel
                pcm[pos] = round(pcm[pos] * gain)
    ceiling = math.floor(32768 * 10 ** (-1 / 20))
    peak = max(map(abs, pcm))
    if peak > ceiling:
        pcm = array("h", (round(value * ceiling / peak) for value in pcm))
    if sys.byteorder != "little":
        pcm.byteswap()
    pad = round(rate * pad_ms / 1000)
    silence = bytes(pad * channels * 2)
    with wave.open(str(destination), "wb") as wav:
        wav.setparams((channels, 2, rate, frames + 2 * pad, "NONE", "not compressed"))
        wav.writeframesraw(silence)
        wav.writeframesraw(pcm)
        wav.writeframes(silence)
    return (frames + 2 * pad) / rate


def prepare_training_audio(source: Path, destination: Path, *, fade_ms: float = 20.0,
                           pad_ms: float = 0.0) -> float:
    """Fade speech edges, preserve 1 dB of peak headroom and add digital silence."""
    fade_ms = max(0.0, min(200.0, float(fade_ms)))
    pad_ms = max(0.0, min(500.0, float(pad_ms)))
    try:
        import numpy as np
        import soundfile as sf
    except (ImportError, OSError):
        return _prepare_pcm_audio(source, destination, fade_ms, pad_ms)

    samples, rate = sf.read(str(source), dtype='float64', always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError('训练音频为空或包含非有限采样值')
    if fade_ms > 0:
        _fade_edges(samples, rate, fade_ms, linear=abs(fade_ms - 20.0) < 1e-6 and pad_ms == 0.0)
    ceiling = np.floor(10 ** (-1.0 / 20) * 32768) / 32768
    peak = float(np.max(np.abs(samples)))
    if peak > ceiling:
        samples *= ceiling / peak
    samples = _pad_silence(samples, rate, pad_ms)
    sf.write(str(destination), samples, rate, subtype='PCM_16', format='WAV')
    return len(samples) / rate


def export_language(row, fallback='JA'):
    for value in (row.get('language'), row.get('language_code'), fallback):
        if any(char in str(value) for char in '|\r\n'):
            raise ValueError('语言代码无效')
        try:
            code = normalize_stt_language(value)
        except ValueError:
            # Imported datasets can use ISO codes outside the ASR catalog.
            code = str(value).strip()
            if re.fullmatch(r'[A-Za-z]{2,3}', code):
                return code.upper()
            continue
        if code != 'auto':
            return code.upper()
    return 'JA'


def _sovits_language(record):
    return export_language(record)


def write_training_manifests(archive, records: list[dict], speaker: str, *, gpt_sovits_list: bool = False) -> dict:
    if not speaker.strip() or any(char in speaker for char in '|\r\n'):
        raise ValueError('说话人不可为空或包含索引分隔符')
    valid = [record for record in records if record['duration_seconds'] > 0
             and any(unicodedata.category(char)[0] in 'LN' for char in record['text'])]
    lines, metadata = [], []
    for record in valid:
        language = _sovits_language(record)
        lines.append(f"{record['path']}|{speaker}|{language}|{record['text']}\n")
        metadata.append({'audio_filepath': record['path'], 'text': record['text'],
                         'duration': record['duration_seconds'], 'speaker': speaker, 'language': language})
    index = ''.join(lines)
    archive.writestr('slicer_opt.list', index)
    if gpt_sovits_list:
        archive.writestr('train.list', index)
    archive.writestr('metadata.jsonl', ''.join(json.dumps(item, ensure_ascii=False,
                     allow_nan=False) + '\n' for item in metadata))
    return {'valid_count': len(valid),
            'total_duration_seconds': sum(record['duration_seconds'] for record in valid),
            'slicer_opt_path': 'slicer_opt.list', 'metadata_path': 'metadata.jsonl'}


def review_rank(row: dict) -> float:
    """Rank a sentence without ever changing its manifest ordinal."""
    diagnostics = row.get('diagnostics') or {}
    for value in (diagnostics.get('tier_b_rank_score'),
                  diagnostics.get('calibrated_fusion_score'), row.get('speaker_score')):
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return -math.inf


def information_rank(row: dict) -> float:
    diagnostics = row.get('diagnostics') or {}
    value = (diagnostics.get('identity_heatmap') or {}).get('information_score')
    if isinstance(value,(int,float)) and math.isfinite(value):
        return float(value)
    value = review_rank(row)
    return -abs(value-.5) if math.isfinite(value) else 0.


def high_confidence_borderline(row: dict) -> bool:
    diagnostics = row.get('diagnostics') or {}
    if not isinstance(diagnostics, dict) or diagnostics.get('cluster_tier') != 'B':
        return False
    if (diagnostics.get('local_classifier_multi_veto')
            or diagnostics.get('cluster_source_identity_conflict')
            or diagnostics.get('cluster_reason') == 'local_classifier_multi_veto'
            or 'local_classifier_multi_veto' in str(row.get('reject_reason') or '')):
        return False
    if diagnostics.get('clean_core_certificate'):
        return True
    # Aggregate certificates may describe other turns; require full coverage.
    certificates = diagnostics.get('clean_core_certificates')
    start, end = row.get('start'), row.get('end')
    if (isinstance(certificates, dict)
            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in (start, end))
            and end > start):
        for spans in certificates.values():
            if not isinstance(spans, (list, tuple)):
                continue
            for span in spans:
                if (isinstance(span, (list, tuple)) and len(span) == 2
                        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in span)
                        and span[0] <= start + 1e-6 and span[1] >= end - 1e-6):
                    return True
    return any(isinstance(value, (int, float)) and math.isfinite(value) and value >= limit
               for value, limit in ((diagnostics.get('tier_b_rank_score'), 1.38),
                                    (diagnostics.get('calibrated_fusion_score'), .70)))


def _speaker_manifest(root: Path, folder: Path):
    path = next((path for path in (folder / 'manifest.json', folder / 'batch_manifest.json',
                 root / 'batch_manifest.json', root / 'manifest.json') if path.is_file()), None)
    return (json.loads(path.read_text(encoding='utf-8')), path.parent) if path else ({}, folder)


def _speaker_operation_worker(batch: Path, operation: str, cluster_ids=None, *, install_root=None):
    """Use the same installed runtime as desktop audio export, outside the frozen UI."""
    from launcher.portable_resources import resolve_frozen_python

    python, resource, environment, preamble = resolve_frozen_python(install_root)
    if not python.is_file():
        raise RuntimeError("尚未安装便携 Python 运行环境，请先在设置页完成运行库安装")
    script = (
        preamble
        + 'import json,sys; from pathlib import Path; '
        + 'from launcher.training_material import discover_batch_speakers, export_batch_seeds; '
        + 'a=json.loads(sys.stdin.read()); '
        + 'r=(discover_batch_speakers(Path(a["batch"])) if a["operation"] == "discover" '
        + 'else export_batch_seeds(Path(a["batch"]), a["cluster_ids"])); '
        + 'print(json.dumps(r, ensure_ascii=False))'
    )
    payload = json.dumps({'batch': str(batch.resolve()), 'operation': operation,
                          'cluster_ids': cluster_ids}, ensure_ascii=False)
    result = subprocess.run([str(python), '-B', '-X', 'utf8', '-c', script],
        input=payload, cwd=resource, env=environment, capture_output=True, text=True,
        encoding='utf-8', errors='replace', timeout=120,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('角色探索或种子导出失败：' + (result.stderr or result.stdout)[-1000:])
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError('角色探索或种子导出返回了无效结果') from exc


_WINDOWS_RESERVED_NAMES = frozenset({
    'CON', 'PRN', 'AUX', 'NUL',
    *(f'COM{i}' for i in range(1, 10)),
    *(f'LPT{i}' for i in range(1, 10)),
})


def _safe_float(value, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return default


def _is_link_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        isjunction = getattr(os.path, 'isjunction', None)
        return bool(isjunction and isjunction(path))
    except OSError:
        return True


def _has_unsafe_link_under(base: Path, relative: str) -> bool:
    cur = base
    for part in Path(relative).parts:
        if part in ('', '.'):
            continue
        if part == '..':
            return True
        cur = cur / part
        if _is_link_or_junction(cur):
            return True
    return False


def _resolve_manifest_audio(root: Path, raw_audio: object) -> tuple[str, Path] | None:
    rel = str(raw_audio or '').replace('\\', '/').strip()
    if not rel:
        return None
    rel_path = Path(rel)
    if rel_path.is_absolute() or _has_unsafe_link_under(root, rel):
        return None
    candidate = root / rel_path
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if root not in resolved.parents or not resolved.is_file() or _is_link_or_junction(resolved):
        return None
    return resolved.relative_to(root).as_posix(), resolved


def _normalize_manifest_seed(item: dict, norm_rel: str) -> dict:
    diag = item.get('diagnostics') if isinstance(item.get('diagnostics'), dict) else {}
    episode = str(
        item.get('episode')
        or item.get('target')
        or diag.get('target_name')
        or ''
    ).strip()
    start = _safe_float(item.get('start'), 0.0)
    end = _safe_float(item.get('end'), start)
    dur = _safe_float(item.get('duration'), max(0.0, end - start))
    if dur <= 0.0 and end > start:
        dur = end - start
    elif end <= start and dur > 0.0:
        end = start + dur
    start = round(start, 3)
    end = round(end, 3)
    dur = round(max(0.0, dur), 3)
    text = str(item.get('text') or item.get('whisper_text') or '').strip()
    return {
        'audio_file': norm_rel,
        'episode': episode,
        'start': start,
        'end': end,
        'span': [start, end],
        'duration': dur,
        'text': text,
    }


def _discover_manifest_speakers(root: Path) -> list[dict]:
    manifest_path = next(
        (p for p in (root / 'batch_manifest.json', root / 'manifest.json') if p.is_file()),
        None,
    )
    if manifest_path is None:
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    if not isinstance(manifest, dict):
        return []
    raw_speakers = manifest.get('speakers')
    if not isinstance(raw_speakers, list) or not raw_speakers:
        return []

    grouped_rows: dict[str, list[dict]] = {}
    for row in manifest.get('sentences') or ():
        if not isinstance(row, dict) or not row.get('accepted'):
            continue
        diag = row.get('diagnostics') if isinstance(row.get('diagnostics'), dict) else {}
        row_label = str(row.get('speaker_label') or diag.get('speaker_label') or '').strip()
        if row_label:
            grouped_rows.setdefault(row_label, []).append(row)

    speakers: list[dict] = []
    used_cluster_ids: set[int] = set()
    for idx, sp in enumerate(raw_speakers, 1):
        if not isinstance(sp, dict):
            continue
        label = str(sp.get('speaker_label') or '').strip()
        if not label:
            continue
        kind = str(sp.get('kind') or 'discovered').strip()
        spk_rows = grouped_rows.get(label, [])
        raw_acc = sp.get('accepted_count')
        accepted_count = (
            int(raw_acc)
            if isinstance(raw_acc, (int, float)) and not isinstance(raw_acc, bool) and math.isfinite(raw_acc)
            else 0
        )
        if len(spk_rows) == 0 and accepted_count <= 0:
            continue

        match = re.search(r'(?:^|_)speaker_(\d+)$', label)
        if match is not None:
            parsed_id = int(match.group(1))
            cluster_id = parsed_id if parsed_id >= 0 and parsed_id not in used_cluster_ids else idx
        else:
            cluster_id = idx
        while cluster_id in used_cluster_ids or cluster_id < 0:
            cluster_id += 1
        used_cluster_ids.add(cluster_id)

        member_count = int(accepted_count or len(spk_rows))
        raw_dur = _safe_float(sp.get('total_duration'), 0.0)
        if raw_dur > 0.0:
            total_speech_seconds = round(raw_dur, 3)
        else:
            total_speech_seconds = round(
                sum(
                    max(0.0, _safe_float(r.get('end'), 0.0) - _safe_float(r.get('start'), 0.0))
                    for r in spk_rows
                ),
                3,
            )

        scores = [
            float(r['speaker_score'])
            for r in spk_rows
            if isinstance(r.get('speaker_score'), (int, float))
            and not isinstance(r.get('speaker_score'), bool)
            and math.isfinite(r['speaker_score'])
        ]
        purity_score = (
            round(max(0.0, min(1.0, float(statistics.median(scores)))), 4)
            if scores
            else 0.0
        )

        recommended_seeds: list[dict] = []
        seen_seed_files: set[str] = set()
        for seed in sp.get('top_seeds') or ():
            if len(recommended_seeds) >= 4:
                break
            if not isinstance(seed, dict):
                continue
            resolved = _resolve_manifest_audio(root, seed.get('audio_file'))
            if resolved is None:
                continue
            norm_rel, _ = resolved
            if norm_rel in seen_seed_files:
                continue
            seen_seed_files.add(norm_rel)
            recommended_seeds.append(_normalize_manifest_seed(seed, norm_rel))

        if len(recommended_seeds) < 4 and spk_rows:
            candidates: list[tuple[tuple[int, float, float], str, dict]] = []
            for r in spk_rows:
                resolved = _resolve_manifest_audio(root, r.get('audio_file'))
                if resolved is None:
                    continue
                norm_rel, _ = resolved
                if norm_rel in seen_seed_files:
                    continue
                dur = max(0.0, _safe_float(r.get('end'), 0.0) - _safe_float(r.get('start'), 0.0))
                if dur <= 0.0:
                    dur = _safe_float(r.get('duration'), 0.0)
                score = _safe_float(r.get('speaker_score'), 0.0)
                rank = (1 if 1.5 <= dur <= 6.0 else 0, score, min(dur, 6.0))
                candidates.append((rank, norm_rel, r))
            candidates.sort(key=lambda item: item[0], reverse=True)
            for _rank, norm_rel, r in candidates:
                if len(recommended_seeds) >= 4:
                    break
                if norm_rel in seen_seed_files:
                    continue
                seen_seed_files.add(norm_rel)
                recommended_seeds.append(_normalize_manifest_seed(r, norm_rel))

        sample_texts: list[str] = []
        for seed in recommended_seeds:
            txt = str(seed.get('text') or '').strip()
            if txt and txt not in sample_texts:
                sample_texts.append(txt)
            if len(sample_texts) >= 4:
                break
        if len(sample_texts) < 4:
            for r in spk_rows:
                txt = str(r.get('text') or r.get('whisper_text') or '').strip()
                if txt and txt not in sample_texts:
                    sample_texts.append(txt)
                if len(sample_texts) >= 4:
                    break

        is_mixed = (kind == 'minor' or label == '_minor_speakers')
        speakers.append({
            'cluster_id': cluster_id,
            'speaker_label': label,
            'speaker_kind': kind,
            'episode': '.',
            'key': f'manifest::{label}',
            'member_count': member_count,
            'total_speech_seconds': total_speech_seconds,
            'purity_score': purity_score,
            'recommended_seeds': recommended_seeds,
            'sample_texts': sample_texts,
            'distinctiveness_margin': 0.0,
            'is_target': kind == 'target',
            'is_mixed': is_mixed,
            'quality_flags': ('minor_speakers',) if is_mixed else (),
        })
    return speakers


def _sanitize_seed_folder_name(label: str, cluster_id: int) -> str:
    safe = re.sub(r'[<>:"/\\|?*]+', '_', label).strip(' .')
    if not safe or safe.upper() in _WINDOWS_RESERVED_NAMES:
        return f'cluster_{cluster_id:02d}'
    return safe


def _export_manifest_speaker_seeds(
    root: Path,
    manifest_speakers: list[dict],
    explicit_request: bool,
    exported: list[str],
    warnings: list[str],
) -> None:
    dest_raw = root / 'discovered_seeds'
    if _is_link_or_junction(dest_raw):
        raise ValueError('种子导出目录越界')
    destination = dest_raw.resolve()
    if root not in destination.parents:
        raise ValueError('种子导出目录越界')

    for speaker in manifest_speakers:
        label = str(speaker.get('speaker_label') or '').strip()
        cluster_id = int(speaker['cluster_id'])
        if cluster_id < 0:
            raise ValueError('角色簇 ID 必须为非负整数')
        if speaker.get('is_mixed'):
            if explicit_request:
                warnings.append(f"{label or speaker['key']} 为小簇汇总/混合角色，已跳过纯净种子导出")
            continue

        safe_folder_name = _sanitize_seed_folder_name(label, cluster_id)
        destination.mkdir(parents=True, exist_ok=True)
        seed_dir_raw = destination / safe_folder_name
        if _is_link_or_junction(seed_dir_raw):
            raise ValueError('种子角色目录越界')
        seed_dir = seed_dir_raw.resolve()
        if destination not in seed_dir.parents:
            raise ValueError('种子角色目录越界')
        seed_dir.mkdir(parents=True, exist_ok=True)
        for existing in seed_dir.glob('*.wav'):
            if _is_link_or_junction(existing) or seed_dir not in existing.resolve().parents:
                raise ValueError('种子音频路径越界')

        speaker_exported = 0
        for number, seed in enumerate(speaker.get('recommended_seeds', ())[:4], 1):
            if not isinstance(seed, dict):
                continue
            raw_audio = str(seed.get('audio_file') or '').replace('\\', '/').strip()
            if not raw_audio or Path(raw_audio).is_absolute() or _has_unsafe_link_under(root, raw_audio):
                warnings.append(f"{speaker['key']} 的种子 {number} 路径无效或越界")
                continue
            clip_raw = root / raw_audio
            try:
                clip = clip_raw.resolve()
            except OSError:
                warnings.append(f"{speaker['key']} 的种子 {number} 无法读取")
                continue
            if root not in clip.parents or not clip.is_file() or _is_link_or_junction(clip):
                warnings.append(f"{speaker['key']} 的种子 {number} 缺少可用切片或路径越界")
                continue
            dest_wav_raw = seed_dir / f'seed_{number:02d}.wav'
            if _is_link_or_junction(dest_wav_raw):
                raise ValueError('种子音频路径越界')
            dest_wav = dest_wav_raw.resolve()
            if seed_dir not in dest_wav.parents:
                raise ValueError('种子音频路径越界')
            shutil.copy2(clip, dest_wav)
            exported.append(str(dest_wav.resolve()))
            speaker_exported += 1
        if speaker_exported == 0:
            warnings.append(f"{label or speaker['key']} 没有可导出的纯净切片种子")


def discover_batch_speakers(batch: Path, *, install_root=None) -> list[dict]:
    """Adapt the public discovery contract for both UI clients, scoped by episode."""
    if getattr(sys, 'frozen', False):
        return _speaker_operation_worker(batch, 'discover', install_root=install_root)
    root = batch.resolve()
    speakers = []
    report_paths = [
        path for path in sorted(root.rglob('cluster_report.json'))
        if root in path.resolve().parents
    ]
    if report_paths:
        from dataclasses import asdict, is_dataclass
        from extractor.nextgen.speaker_discovery import discover_episode_speakers
        for path in report_paths:
            report = json.loads(path.read_text(encoding='utf-8'))
            episode = path.parent.relative_to(root).as_posix()
            manifest, audio_base = _speaker_manifest(root, path.parent)
            sentences = manifest.get('sentences', [])
            if audio_base == root and path.parent != root:
                sentences = [row for row in sentences if str(row.get('audio_file', '')).replace('\\', '/').startswith(episode + '/')]
            for speaker in discover_episode_speakers(report, max_seeds=4):
                data = asdict(speaker) if is_dataclass(speaker) else dict(speaker)
                data.update(episode=episode, key=f"{episode}::{data['cluster_id']}")
                if not data.get('sample_texts'):
                    previews = []
                    for seed in data.get('recommended_seeds', ()):
                        start, end = seed.get('span') or (seed.get('start'), seed.get('end'))
                        for row in sentences:
                            text = str(row.get('text') or row.get('whisper_text') or '').strip()
                            if (text and start is not None and end is not None
                                    and float(row.get('end', 0)) > start and float(row.get('start', 0)) < end
                                    and text not in previews):
                                previews.append(text)
                    data['sample_texts'] = previews[:4]
                speakers.append(data)
    if not speakers:
        speakers = _discover_manifest_speakers(root)
    return speakers


def _resolve_portable_stem(
    root: Path,
    folder: Path,
    report: dict,
    stored_source: object,
    audio_base: Path,
    use_manifest_provenance: bool,
) -> Path | None:
    """Resolve episode vocal stem across _masters/, relocated work/, and stored paths."""
    candidates: list[Path] = [
        folder / '_masters' / 'target_vocals.wav',
        root / '_masters' / 'target_vocals.wav',
    ]
    raw_texts = [str(stored_source)] if stored_source else []
    meta_stem = (report.get('meta') or {}).get('source_stem')
    if meta_stem:
        raw_texts.append(str(meta_stem))

    work_roots = [root.parent.parent / 'work']
    env_work = os.environ.get('VOICE_EXTRACT_WORK_ROOT', '').strip()
    if env_work:
        work_roots.append(Path(env_work))

    for raw in raw_texts:
        norm = raw.replace('\\', '/')
        if '/work/' in norm:
            suffix = norm.split('/work/', 1)[1].lstrip('/')
            for wroot in work_roots:
                if wroot:
                    candidates.append(wroot / suffix)
        p = Path(raw)
        if not p.is_absolute():
            p = (audio_base if use_manifest_provenance else folder) / p
        candidates.append(p)

    meta_job = str((report.get('meta') or {}).get('job_id') or '').strip()
    if meta_job:
        for wroot in work_roots:
            if wroot:
                candidates.append(wroot / meta_job / 'stems' / 'target_vocals.wav')

    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _resolve_stem_for_row(batch: Path, row: dict, source_audio: Path) -> Path | None:
    diag = row.get("diagnostics") or {}
    if not isinstance(diag, dict):
        diag = {}
    if diag.get("is_merged_clip"):
        return None
    root = batch.resolve()
    stored = str(diag.get("aligned_vocal_audio") or "").replace("\\", "/")
    folder = source_audio.parent.parent if source_audio.parent.name in {"audio", "remaining_audio"} else source_audio.parent
    candidates = []
    parts = Path(stored).parts
    if ".." in parts:
        stored, parts = "", ()
    if stored:
        original = Path(stored)
        candidates.append((folder / original, not original.is_absolute() or original.is_relative_to(root)))
        for index, part in enumerate(parts):
            if part.lower() == "_masters_ep":
                candidates.append((root.joinpath(*parts[index:]), True))
                break
    episode = root / "_masters_ep" / folder.name
    for directory in (episode / "_masters", episode, folder / "_masters", root / "_masters"):
        candidates.append((directory / "target_vocals.wav", True))

    def checked(path, batch_local):
        try:
            if path.is_file():
                resolved = path.resolve(strict=True)
                if not batch_local or root in resolved.parents:
                    return resolved
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    for candidate, batch_local in candidates:
        stem = checked(candidate, batch_local)
        if stem is not None:
            return stem
    # Older manifests may identify the stem in a relocated work directory.
    if "/work/" in stored:
        legacy = _resolve_portable_stem(root, folder, {}, stored, source_audio.parent, False)
        if legacy is not None:
            return checked(legacy, legacy.is_relative_to(root))
    return None


def export_batch_seeds(batch: Path, cluster_ids=None, *, install_root=None) -> dict:
    """Export selected episode-scoped roles; recover available seeds from clips."""
    if getattr(sys, 'frozen', False):
        return _speaker_operation_worker(batch, 'export', cluster_ids, install_root=install_root)
    root = batch.resolve()
    speakers = discover_batch_speakers(root)
    selected = speakers
    if cluster_ids is not None:
        selected = []
        for identifier in cluster_ids:
            ident_str = str(identifier)
            matches = [
                speaker for speaker in speakers
                if speaker['key'] == ident_str
                or (speaker.get('speaker_label') and str(speaker.get('speaker_label')) == ident_str)
                or str(speaker['cluster_id']) == ident_str
            ]
            if len(matches) != 1:
                raise ValueError(f'角色簇不存在或跨集重名，请使用完整角色键：{identifier}')
            if matches[0] not in selected:
                selected.append(matches[0])

    manifest_selected: list[dict] = []
    report_selected: list[dict] = []
    for speaker in selected:
        if str(speaker.get('key', '')).startswith('manifest::'):
            manifest_selected.append(speaker)
            continue
        folder = (root / speaker['episode']).resolve()
        if folder != root and root not in folder.parents:
            raise ValueError('角色簇路径越界')
        if not (folder / 'cluster_report.json').is_file():
            manifest_selected.append(speaker)
        else:
            report_selected.append(speaker)

    exported, warnings = [], []
    if manifest_selected:
        _export_manifest_speaker_seeds(
            root,
            manifest_selected,
            explicit_request=(cluster_ids is not None),
            exported=exported,
            warnings=warnings,
        )

    if report_selected:
        from extractor.nextgen.speaker_discovery import export_speaker_seeds
        from launcher.audio_export import write_clip
        for episode in dict.fromkeys(speaker['episode'] for speaker in report_selected):
            folder = (root / episode).resolve()
            if folder != root and root not in folder.parents:
                raise ValueError('角色簇路径越界')
            report = json.loads((folder / 'cluster_report.json').read_text(encoding='utf-8'))
            roles = [speaker for speaker in report_selected if speaker['episode'] == episode and not speaker.get('is_mixed')]
            ids = {int(speaker['cluster_id']) for speaker in roles}
            if any(identifier < 0 for identifier in ids):
                raise ValueError('角色簇 ID 必须为非负整数')
            report = {**report, 'clusters': [cluster for cluster in report.get('clusters', []) if cluster.get('cluster_id') in ids]}
            manifest, audio_base = _speaker_manifest(root, folder)
            # A multi-episode batch's first input is not necessarily this episode.
            use_manifest_provenance = audio_base == folder or len({speaker['episode'] for speaker in speakers}) == 1
            provenance = (manifest if use_manifest_provenance else report).get('provenance')
            inputs = (provenance or {}).get('inputs') or []
            if not inputs:
                inputs = (report.get('provenance') or {}).get('inputs') or []
                use_manifest_provenance = False
            source = inputs[0] if inputs else None
            if isinstance(source, dict):
                source = source.get('path') or source.get('file')
            source = _resolve_portable_stem(root, folder, report, source, audio_base, use_manifest_provenance)
            destination = root / 'discovered_seeds'
            if episode != '.':
                destination /= episode
            destination = destination.resolve()
            if root not in destination.parents:
                raise ValueError('种子导出目录越界')
            destination.mkdir(parents=True, exist_ok=True)
            # A pre-existing junction must not redirect writes outside the batch.
            for identifier in ids:
                cluster_dir = (destination / f'cluster_{identifier:02d}').resolve()
                if destination not in cluster_dir.parents:
                    raise ValueError('种子角色目录越界')
                if any(cluster_dir not in path.resolve().parents for path in cluster_dir.glob('*.wav')):
                    raise ValueError('种子音频路径越界')
            if source is not None and source.is_file():
                try:
                    result = export_speaker_seeds(source, report, destination, max_clusters=max(1, len(ids)))
                    exported.extend(str(Path(path).resolve()) for paths in result.values() for path in paths[:4])
                    continue
                except (OSError, ValueError, RuntimeError) as exc:
                    warnings.append(f'{episode} 原轨导出失败，改用已有切片：{exc}')
            # The public exporter consumes an entire stem. When it is gone, use its
            # discovery-selected absolute intervals and translate into saved clips.
            rows = []
            for row in manifest.get('sentences', []):
                relative = str(row.get('audio_file') or '').replace('\\', '/')
                clip = (audio_base / relative).resolve()
                if relative and root in clip.parents and clip.is_file():
                    # Aggregate manifests use the original episode as a prefix.
                    if audio_base == root and folder != root and folder not in clip.parents:
                        continue
                    rows.append((row, clip))
            for speaker in roles:
                out = destination / f"cluster_{speaker['cluster_id']:02d}"
                out.mkdir(parents=True, exist_ok=True)
                for number, seed in enumerate(speaker.get('recommended_seeds', ())[:4], 1):
                    span = seed.get('span') or (seed.get('start'), seed.get('end'))
                    start, end = span
                    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in span) or end <= start:
                        continue
                    match = next(((row, path) for row, path in rows
                                  if float(row.get('start', 0)) <= start and float(row.get('end', 0)) >= end), None)
                    if match is None:
                        warnings.append(f"{speaker['key']} 的种子 {number} 缺少原轨和完整切片")
                        continue
                    row, clip = match
                    path = out / f'seed_{number:02d}.wav'
                    write_clip(clip, path, start - float(row['start']), end - float(row['start']), normalize_level=True)
                    exported.append(str(path.resolve()))
    return {'paths': list(dict.fromkeys(exported)), 'warnings': warnings,
            'output_dir': str(root / 'discovered_seeds')}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def review_candidate(row: dict) -> bool:
    diagnostics = row.get('diagnostics')
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    return bool(row.get('audio_file') and (row.get('accepted') or row.get('speaker_kind') == 'remaining'
                or diagnostics.get('cluster_removed')
                or diagnostics.get('cluster_tier') == 'B' or diagnostics.get('remaining_sentence_export') is True))


def reviewable(batch_dir: Path, manifest: dict) -> list[tuple[int, dict, Path, str]]:
    result = []
    root = batch_dir.resolve()
    sentences = manifest.get("sentences")
    if not isinstance(sentences, list):
        return result
    for ordinal, row in enumerate(sentences, 1):
        if not isinstance(row, dict):
            continue
        # Saved remaining speech is available for manual review; review access
        # does not grant a positive training label. Retain old diagnostic clips.
        if not review_candidate(row):
            continue
        relative = str(row.get("audio_file") or "").replace("\\", "/")
        clip = (root / relative).resolve()
        if root not in clip.parents:
            raise ValueError(f"片段 {ordinal} 路径越界")
        if clip.is_file():
            result.append((ordinal, row, clip, relative))
    return result


def partial_intervals(row: dict, review: dict) -> list[tuple[float, float]]:
    """Validate and merge relative contamination intervals; accept legacy pairs."""
    duration = float(row.get('end') or 0) - float(row.get('start') or 0)
    values = review.get('partial_intervals')
    if values is None:
        values = [(review.get('partial_start'), review.get('partial_end'))]
    if not isinstance(values, (list, tuple)) or not values or not math.isfinite(duration) or duration <= 0:
        raise ValueError('错人区间无效')
    intervals = []
    for pair in values:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pair)):
            raise ValueError('错人区间必须是有限秒数对')
        start, end = pair
        if not 0 <= start < end <= duration + .02:
            raise ValueError('错人区间超出片段范围')
        intervals.append((float(start), min(float(end), duration)))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def partial_keep_segments(row: dict, review: dict) -> list[tuple[float, float]]:
    duration = float(row.get('end') or 0) - float(row.get('start') or 0)
    cursor, segments = 0., []
    for start, end in partial_intervals(row, review):
        if start > cursor:
            segments.append((cursor, start))
        cursor = end
    if cursor < duration:
        segments.append((cursor, duration))
    return segments


def _cut_to_archive(archive: zipfile.ZipFile, clip: Path, start: float, end: float,
                    name: str, workspace: Path) -> Path | None:
    """从片段音频切出保留区间，添加 20ms 淡入淡出及峰值保护。"""
    from extractor.recall import MIN_TARGET_SECONDS
    if end - start < MIN_TARGET_SECONDS - 1e-9:
        return None
    from launcher.audio_export import write_clip
    temporary = workspace / (name.replace("/", "_"))
    try:
        write_clip(clip, temporary, start, end, normalize_level=True)
        prepare_training_audio(temporary, temporary)
    except (ValueError, OSError, RuntimeError):
        return None
    archive.write(temporary, name)
    return temporary


def validate_review_item(ordinal, row, clip, item, *, require_label=False):
    if not isinstance(item, dict):
        raise ValueError(f"第 {ordinal} 段标注格式无效")
    if type(item.get("ordinal")) is not int or item["ordinal"] != ordinal or item.get("filename") != clip.name:
        raise ValueError(f"第 {ordinal} 段标注与音频不对应")
    label = item.get("label")
    if label in (None, "") and not require_label and any(
        item.get(field) is not None for field in ("boundary_adjust", "revised_text", "notes")
    ):
        return False
    if not isinstance(label, str) or label not in LABELS:
        raise ValueError(f"第 {ordinal} 段标注无效或未打标")
    if label == "partial":
        partial_intervals(row, item)
    return True


def validated_rows(batch_dir: Path, manifest: dict, reviews: dict, *, require_all: bool = False) -> list[tuple[int, dict, Path, str, dict]]:
    rows = reviewable(batch_dir, manifest)
    if not rows:
        raise ValueError("此批次没有可试听片段")
    if not isinstance(reviews, dict):
        raise ValueError("标注格式无效")
    result = []
    has_draft = False
    for ordinal, row, clip, relative in rows:
        item = reviews.get(str(ordinal))
        if item is None and not require_all:
            continue
        if not validate_review_item(ordinal, row, clip, item, require_label=require_all):
            has_draft = True
            continue
        result.append((ordinal, row, clip, relative, item))
    if not result and not has_draft:
        raise ValueError("没有已标注的可导出片段")
    return result


def _clean_boundary_adjust(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    left = value.get("left_delta", 0.0)
    right = value.get("right_delta", 0.0)
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return None
    if not (math.isfinite(left) and math.isfinite(right)):
        return None
    return {
        "left_delta": round(max(-30.0, min(30.0, float(left))), 4),
        "right_delta": round(max(-30.0, min(30.0, float(right))), 4),
    }


def clean_reviews(reviews: dict) -> dict:
    if not isinstance(reviews, dict):
        raise ValueError('标注格式无效')
    fields = {"ordinal", "filename", "label", "partial_start", "partial_end",
              "partial_text", "partial_intervals", "partial_texts", "notes",
              "revised_text", "boundary_adjust", "trim"}
    cleaned = {}
    for key, item in reviews.items():
        if not isinstance(item, dict):
            continue
        row = {name: value for name, value in item.items() if name in fields}
        if "boundary_adjust" in row:
            norm = _clean_boundary_adjust(row["boundary_adjust"])
            if norm is None:
                row.pop("boundary_adjust", None)
            else:
                row["boundary_adjust"] = norm
        cleaned[key] = row
    return cleaned


def export_package(batch_dir: Path, manifest: dict, reviews: dict, destination: Path,
                   *, speaker: str = 'target', language: str = 'JA') -> dict:
    validated_rows(batch_dir, manifest, reviews)
    try:
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
            result = write_material(archive, batch_dir, manifest, reviews, speaker=speaker, language=language)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return {**result, "path": destination}


def write_material(archive: zipfile.ZipFile, batch_dir: Path, manifest: dict, reviews: dict,
                   *, speaker: str = 'target', language: str = 'JA') -> dict:
    import tempfile
    from extractor.training_context import load_training_context
    rows = validated_rows(batch_dir, manifest, reviews)
    contexts, items, written, directories = {}, [], set(), {}
    records = []
    with tempfile.TemporaryDirectory(prefix='voice_material_') as scratch:
        workspace = Path(scratch)
        for ordinal, row, clip, relative, review in rows:
            # Child output folders carry their own episode and target references.
            directory = clip.parent
            while directory != batch_dir.resolve() and not (directory / '_training/context.json').is_file() and not (directory / 'manifest.json').is_file():
                directory = directory.parent
            if directory not in directories:
                context = load_training_context(directory)
                refs = []
                seen_refs = set()
                for path in context['reference_paths']:
                    checksum = digest(path)
                    if checksum in seen_refs:
                        continue
                    seen_refs.add(checksum)
                    name = f"references/{checksum}{path.suffix.lower()}"
                    if name not in written:
                        archive.write(path, name)
                        written.add(name)
                    refs.append({'audio': name, 'sha256': checksum, 'bytes': path.stat().st_size})
                ref_key = reference_key(item['sha256'] for item in refs)
                source_sha = context.get('source_sha256')
                source_name = str(context.get('source_name') or row.get('target') or batch_dir.name)
                source_name = source_name.replace('\\', '/').rsplit('/', 1)[-1]
                context_id = hashlib.sha256(f"{source_sha or source_name}:{ref_key}".encode()).hexdigest()
                contexts[context_id] = {'source_name': source_name, 'source_sha256': source_sha,
                                        'reference_key': ref_key, 'references': refs, 'speaker_name':speaker,
                                        'reference_names':context.get('reference_names', [p.name for p in context['reference_paths']]),
                                        'original_reference_paths':context.get('original_reference_paths', [])}
                if context.get('role_reference_sha256'):
                    contexts[context_id]['role_reference_sha256'] = context['role_reference_sha256']
                directories[directory] = context_id
            name = f"audio/{ordinal:06d}.wav"
            prepared = workspace / f'{ordinal:06d}.wav'
            duration = prepare_training_audio(clip, prepared)
            archive.write(prepared, name)
            text = training_text(row, review)
            archive.writestr(str(Path(name).with_suffix('.txt')).replace('\\', '/'), text)
            if review.get('label') == 'correct':
                records.append({'path': name, 'text': text, 'duration_seconds': duration, 'language': export_language(row, language)})
            items.append({'ordinal': ordinal, 'filename': clip.name, 'audio': name,
                          'sha256': digest(prepared), 'bytes': prepared.stat().st_size,
                          'context': directories[directory], 'start': row.get('start'), 'end': row.get('end'),
                          'accepted': bool(row.get('accepted')), 'review': clean_reviews({'r': review})['r']})
            # Keep partial-derived samples identifiable after package import.
            if review.get('label') == 'partial':
                pieces = []
                for label, kind, intervals in (
                        ('wrong', 'hard_neg', partial_intervals(row, review)),
                        ('correct', 'clean_pos', partial_keep_segments(row, review))):
                    for index, (start, end) in enumerate(intervals, 1):
                        word_audit = None
                        if label == 'correct':
                            from extractor.word_boundaries import partial_word_bounds
                            (start, end), word_audit = partial_word_bounds(
                                row, (start, end), partial_intervals(row, review))
                        suffix = '' if index == 1 else f'_{index:02d}'
                        name = f"audio/{ordinal:06d}_{kind}{suffix}.wav"
                        piece = _cut_to_archive(archive, clip, start, end, name, workspace)
                        if piece is not None:
                            pieces.append((name, piece, label, start, end, word_audit))
                for entry_name, piece_path, label, seg_start, seg_end, word_audit in pieces:
                    from launcher.review_export import _partial_clip_text
                    piece_text = _partial_clip_text(row, review if label == 'correct' else {},
                                                    (seg_start, seg_end))
                    archive.writestr(str(Path(entry_name).with_suffix('.txt')).replace('\\', '/'), piece_text)
                    if label == 'correct':
                        with wave.open(str(piece_path), 'rb') as wav:
                            duration = wav.getnframes() / wav.getframerate()
                        records.append({'path': entry_name, 'text': piece_text,
                                        'duration_seconds': duration, 'language': export_language(row, language)})
                    items.append({'ordinal': ordinal, 'filename': piece_path.name,
                                  'audio': entry_name, 'sha256': digest(piece_path),
                                  'bytes': piece_path.stat().st_size,
                                  'context': directories[directory],
                                  'start': float(row.get('start') or 0) + seg_start,
                                  'end': float(row.get('start') or 0) + seg_end,
                                  'accepted': label == 'correct',
                                  'derived_from': ordinal,
                                  'word_boundary_refinement': word_audit,
                                  'sample_kind': 'partial_negative' if label == 'wrong' else 'partial_positive',
                                  'review': {'label': label, 'ordinal': ordinal, 'filename': clip.name}})
    archive.writestr('material.json', json.dumps({'kind': 'voice_extractor_training_material',
        'schema': SCHEMA, 'batch_id': batch_dir.name, 'contexts': contexts, 'items': items}, ensure_ascii=False, indent=2))
    stats = write_training_manifests(archive, records, speaker)
    return {'count': len(items), 'source_count': len(contexts), **stats}


def import_packages(paths: list[Path], destination: Path) -> list[dict]:
    if not paths or any(path.suffix.lower() != '.zip' for path in paths):
        raise ValueError("请选择含标注、片段音频和参考音频的 ZIP，无需解压")
    try:
        return _import_packages(paths, destination)
    except (zipfile.BadZipFile, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("原料文件损坏或索引缺失，请重新导出原料") from exc


def _read_asset(archive, asset, destination, prefix):
    if not isinstance(asset, dict):
        raise ValueError('原料音频索引无效')
    name, checksum = asset.get('audio'), asset.get('sha256')
    if (not isinstance(name, str) or not re.fullmatch(prefix + r'/[a-zA-Z0-9_.-]+', name)
            or not isinstance(checksum, str) or not re.fullmatch(r'[a-f0-9]{64}', checksum)):
        raise ValueError('原料包中的音频路径或校验信息无效')
    info = archive.getinfo(name)
    if not 0 < info.file_size <= 256 * 1024**2 or info.file_size != asset.get('bytes'):
        raise ValueError('原料包中的音频大小无效')
    target = destination / (checksum + Path(name).suffix)
    sha = hashlib.sha256()
    with archive.open(info) as source, target.open('wb') as output:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            sha.update(block)
            output.write(block)
    if sha.hexdigest() != checksum:
        target.unlink(missing_ok=True)
        raise ValueError('原料包音频校验失败')
    return target


def _import_packages(paths: list[Path], destination: Path) -> list[dict]:
    unique, total_bytes = {}, 0
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        package_hash = digest(path)
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            total_bytes += sum(item.file_size for item in members)
            if len(members) > 20001 or total_bytes > 8 * 1024**3:
                raise ValueError('原料包超出数量或大小限制')
            names = [item.filename for item in members]
            if 'material.json' not in names:
                raise ValueError('ZIP 不含训练标注，请标注片段后勾选附带训练原料重新导出 ZIP')
            if len(set(names)) != len(names) or archive.getinfo('material.json').file_size > 16 * 1024**2:
                raise ValueError('原料包索引重复或过大')
            data = json.loads(archive.read('material.json'))
            if not isinstance(data, dict) or data.get('kind') != 'voice_extractor_training_material':
                raise ValueError('原料包格式不支持')
            if data.get('schema') == 1:
                raise ValueError('旧版原料未携带目标参考音频，请从原批次重新导出 ZIP')
            if data.get('schema') != SCHEMA or not isinstance(data.get('items'), list) or not isinstance(data.get('contexts'), dict):
                raise ValueError('原料包格式不支持')
            contexts = {}
            for key, value in data['contexts'].items():
                if not isinstance(value, dict) or not isinstance(value.get('references'), list) or not value['references']:
                    raise ValueError('原料缺少目标参考音频')
                refs = value['references']
                ref_paths = sorted(set(_read_asset(archive, asset, destination, 'references') for asset in refs))
                ref_key = reference_key(asset['sha256'] for asset in refs)
                source_sha = value.get('source_sha256')
                if source_sha is not None and (not isinstance(source_sha, str) or not re.fullmatch(r'[a-f0-9]{64}', source_sha)):
                    raise ValueError('原料来源指纹无效')
                contexts[key] = {'reference_paths': list(map(str, ref_paths)), 'reference_key': ref_key,
                    'source_name': str(value.get('source_name') or ''), 'source_sha256': source_sha}
                contexts[key]['speaker_name'] = str(value.get('speaker_name') or '未命名角色')[:128]
                for field in ('reference_names', 'original_reference_paths'):
                    names = value.get(field, [])
                    if not isinstance(names, list) or len(names) > 100 or any(not isinstance(n,str) or len(n)>4096 for n in names):
                        raise ValueError('角色参考元数据无效')
                    contexts[key][field] = names
                role_hashes = value.get('role_reference_sha256')
                if role_hashes is not None:
                    if (not isinstance(role_hashes, list) or not role_hashes
                            or any(not isinstance(v, str) or not re.fullmatch(r'[a-f0-9]{64}', v) for v in role_hashes)):
                        raise ValueError('角色参考指纹无效')
                    contexts[key]['role_key'] = reference_key(role_hashes)
                    contexts[key]['role_reference_sha256'] = sorted(set(role_hashes))
            for item in data['items']:
                if not isinstance(item, dict) or item.get('context') not in contexts:
                    raise ValueError('片段缺少对应的参考音频')
                review = item.get('review') or {}
                if not isinstance(review, dict) or review.get('label') not in LABELS:
                    raise ValueError('原料包中的标注无效')
                if review['label'] == 'partial':
                    partial_intervals(item, review)
                target = _read_asset(archive, item, destination, 'audio')
                context = contexts[item['context']]
                key = (item['sha256'], context['reference_key'], context.get('role_key'))
                source_group = context['source_sha256'] or f"{data.get('batch_id')}:{context['source_name']}"
                previous = unique.get(key)
                signature = lambda value: json.dumps({name: value.get(name) for name in ('label', 'partial_start', 'partial_end', 'partial_intervals')}, sort_keys=True)
                if previous and signature(previous['review']) != signature(review):
                    raise ValueError('相同音频针对相同参考出现冲突标签')
                if previous:
                    previous['_package_sha256'] = sorted(set(previous['_package_sha256']) | {package_hash})
                    previous['source_groups'] = sorted(set(previous['source_groups']) | {source_group})
                    if item.get('derived_from') is not None:
                        previous['derived_from'] = item['derived_from']
                    if item.get('sample_kind') in {'partial_negative', 'partial_positive'}:
                        previous['sample_kind'] = item['sample_kind']
                else:
                    unique[key] = {**item, **context, 'path': str(target), 'batch_id': data.get('batch_id'),
                                   '_package_sha256': [package_hash],
                                   'source_groups': [source_group], 'review': clean_reviews({'r': review})['r']}
    return list(unique.values())
