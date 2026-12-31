"""Compile selected batches with global decoded-PCM deduplication and LUFS mastering."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import NamedTuple
import zipfile

from launcher.audio_export import validate_export_destination
from launcher.corpus_worker import (
    _row_speaker as _row_speaker,
    parse_merge_entry as parse_merge_entry,
    resolve_batch_merge_reviews as resolve_batch_merge_reviews,
    summarize_batch_speakers as summarize_batch_speakers,
)
from launcher.review_export import (export_review_zip, _audio_identity, _dataset_report, _finite,
                                    _report_markdown, _quality, _QUALITY_RANK, save_file,
                                    _folder_export, _write_framework_manifests, VALID_EXPORT_FORMATS)
from launcher.training_material import _fade_edges, _pad_silence, write_training_manifests


def _rms_peak(samples):
    import numpy as np
    from scipy.signal import resample_poly
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError('短片段音频为空或包含非有限采样值')
    rms = float(np.sqrt(np.mean(samples ** 2)))
    peak = float(np.max(np.abs(resample_poly(samples, 8, 1, axis=0))))
    return rms, peak


def _db(value):
    return 20 * math.log10(max(value, 1e-12))


def _short_clip_rms_master(source, destination, target_lufs, true_peak):
    import numpy as np
    import soundfile as sf
    samples, rate = sf.read(source, dtype='float64', always_2d=True)
    input_rms, input_peak = _rms_peak(samples)
    ceiling = 10 ** (true_peak / 20)
    # Reserve PCM16 quantization headroom; limit linear gain rather than distort peaks.
    safe_peak = ceiling - 4 / 32768
    gain = min(10 ** ((target_lufs + .691) / 20) / input_rms,
               safe_peak / input_peak) if input_rms and input_peak else 1.
    sf.write(destination, np.clip(samples * gain, -safe_peak, safe_peak), rate, subtype='PCM_16')
    return {'input_lufs': _db(input_rms) - .691, 'method': 'short_clip_rms_fallback',
            'loudness_basis': 'rms_equivalent', 'gain_db': _db(gain)}


def master_loudness(source, destination, *, target_lufs=-23., true_peak=-1., fade_ms=0., pad_ms=0.):
    import numpy as np
    import soundfile as sf
    from extractor.config import FFMPEG
    if not (math.isfinite(target_lufs) and -36 <= target_lufs <= -12
            and math.isfinite(true_peak) and -6 <= true_peak <= -1):
        raise ValueError('响度须为 -36 至 -12 LUFS，真峰值须为 -6 至 -1 dBTP')
    info = sf.info(source)
    rate = info.samplerate
    base = f'loudnorm=I={target_lufs}:TP={true_peak}:LRA=11'
    def run(filters, output, audio=source):
        command = [str(FFMPEG), '-hide_banner', '-nostdin', '-y', '-i', str(audio),
                   '-af', filters + ':print_format=json', '-ar', str(rate), *output]
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=180)
        if result.returncode:
            raise ValueError('响度标准化失败：' + result.stderr[-1000:])
        blocks = re.findall(r'\{\s*"input_i".*?\}', result.stderr, re.S)
        if not blocks:
            raise ValueError('无法测量片段 LUFS')
        return json.loads(blocks[-1])
    measured = run(base, ['-f', 'null', '-'])
    names = {'measured_I': 'input_i', 'measured_TP': 'input_tp', 'measured_LRA': 'input_lra',
             'measured_thresh': 'input_thresh', 'offset': 'target_offset'}
    audit = None
    if all(math.isfinite(float(measured[key])) for key in names.values()):
        filters = base + ':linear=true' + ''.join(f':{name}={measured[key]}' for name, key in names.items())
        result = run(filters, ['-c:a', 'pcm_s16le', str(destination)])
        lufs, peak = float(result['output_i']), float(result['output_tp'])
        if math.isfinite(lufs) and math.isfinite(peak) and peak <= true_peak + .1:
            audit = {'input_lufs': float(measured['input_i']), 'method': result['normalization_type']}
    if audit is None:
        audit = _short_clip_rms_master(source, destination, target_lufs, true_peak)

    if fade_ms > 0 or pad_ms > 0:
        samples, rate = sf.read(destination, dtype='float64', always_2d=True)
        if fade_ms > 0:
            _fade_edges(samples, rate, fade_ms)
        ceiling = np.floor((10 ** (true_peak / 20) - 4 / 32768) * 32768) / 32768
        np.clip(samples, -ceiling, ceiling, out=samples)
        sf.write(destination, _pad_silence(samples, rate, pad_ms), rate, subtype='PCM_16')

    # Measure the delivered PCM, including quantization and any post-processing.
    final = run(base, ['-f', 'null', '-'], destination)
    lufs, peak = float(final['input_i']), float(final['input_tp'])
    if not math.isfinite(lufs) or not math.isfinite(peak):
        rms, amplitude = _rms_peak(sf.read(destination, dtype='float64', always_2d=True)[0])
        lufs, peak = _db(rms) - .691, _db(amplitude)
        audit['loudness_basis'] = 'rms_equivalent'
    else:
        audit['loudness_basis'] = 'integrated_lufs'
    if peak > true_peak + .1:
        raise ValueError('标准化成品未通过真峰值检查')
    return {**audit, 'output_lufs': lufs, 'true_peak_dbtp': peak, 'target_lufs': target_lufs,
            'target_true_peak_dbtp': true_peak, 'target_reached': abs(lufs-target_lufs) <= .5, 'sample_rate': rate}


class _MasterJob(NamedTuple):
    source: Path
    mastered: Path
    identity: str
    clip: dict
    row: dict


def _master_groups(reviewed_dir, clips, sentences, batch_id, seen, duplicates):
    jobs, pending = [], set()
    for index, clip in enumerate(clips):
        source = reviewed_dir / clip['path']
        identity, _ = _audio_identity(source, clip['duration_seconds'])
        # A previous copy only wins if it passes post-mastering QC. Resolve it
        # before deciding whether this copy needs its own speaker scores.
        if identity in pending:
            yield jobs
            jobs, pending = [], set()
        ordinal = clip['ordinal']
        if identity in seen:
            duplicates.append({'batch_id': batch_id, 'ordinal': ordinal})
            continue
        row = (sentences[ordinal-1] if isinstance(sentences, list) and isinstance(ordinal, int)
               and 0 < ordinal <= len(sentences) else {})
        mastered = reviewed_dir.parent / f'mastered_{reviewed_dir.name}_{index}.wav'
        jobs.append(_MasterJob(source, mastered, identity, clip, row if isinstance(row, dict) else {}))
        pending.add(identity)
    if jobs:
        yield jobs


def _master_clip(job, *, min_quality_grade, **options):
    import soundfile as sf

    audit = master_loudness(job.source, job.mastered, **options)
    # Mastering invalidates cached acoustics, not the original speaker scores.
    qc = _quality(job.row, job.mastered, cropped=job.clip['cropped'], recompute=True)
    grade = qc.get('quality_grade', 'Unknown')
    if min_quality_grade and _QUALITY_RANK.get(grade, -1) < _QUALITY_RANK[min_quality_grade]:
        return grade, None
    from launcher.corpus_curation import acoustic_dimensions
    return grade, {
        'duration_seconds': float(sf.info(str(job.mastered)).duration),
        'loudness': audit,
        'acoustic_qc': {k: _finite(qc.get(k)) for k in ('snr_db', 'clipping_ratio', 'effective_speech_seconds')},
        'curation_features': acoustic_dimensions(job.mastered, job.clip['text'], job.clip['language']),
    }


def _master_in_order(jobs, master, publish):
    if len(jobs) <= 1:
        for job in jobs:
            publish(job, master(job))
        return
    max_workers = min(8, max(2, os.cpu_count() or 4))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    running, ready = {}, {}
    submitted = written = 0
    try:
        while written < len(jobs):
            # Limit temporary WAVs even if the first clip is unusually slow.
            while submitted < min(len(jobs), written + 2 * max_workers) and len(running) < max_workers:
                running[pool.submit(master, jobs[submitted])] = submitted
                submitted += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                ready[running.pop(future)] = future.result()
            while written in ready:
                publish(jobs[written], ready.pop(written))
                written += 1
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def merge_datasets(batches, destination, *, speaker='target', language='JA', target_lufs=-23.,
                   true_peak=-1., min_quality_grade=None, restore_high_frequencies: bool = False,
                   export_format='standard', output_mode='zip', progress=None,
                   fade_ms: float = 20.0, pad_ms: float = 0.0, temp_root: Path | None = None):
    """Each batch contains (directory, manifest, effective reviews[, selection metadata])."""
    batches = list(batches or ())
    if not batches:
        raise ValueError('请选择至少一个批次')
    if export_format not in VALID_EXPORT_FORMATS:
        raise ValueError(f'不支持的导出格式：{export_format}')
    if output_mode not in {'zip', 'folder'}:
        raise ValueError('output_mode 必须为 zip 或 folder')
    validate_export_destination(destination, (entry[0] for entry in batches), folder=output_mode == 'folder')
    progress = progress or (lambda _: None)
    fade_ms = max(0.0, min(200.0, float(fade_ms)))
    pad_ms = max(0.0, min(500.0, float(pad_ms)))
    master = partial(_master_clip, min_quality_grade=min_quality_grade, target_lufs=target_lufs,
                     true_peak=true_peak, fade_ms=fade_ms, pad_ms=pad_ms)
    records, seen, duplicates, sources, skipped_quality = [], set(), [], [], []
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix='voice_corpus_', dir=temp_root) as tmp:
        root = Path(tmp)
        package = root / 'corpus.zip'

        def _run_merge(archive):
            def publish(job, result):
                grade, attributes = result
                batch_info = sources[-1]
                batch_id = batch_info['batch_id']
                if attributes is None:
                    ordinal = job.clip['ordinal']
                    skipped_quality.append({'batch_id': batch_id, 'ordinal': ordinal,
                                            'quality_grade': grade, 'reason': 'post_mastering_quality'})
                    batch_info['skipped_quality'].append(ordinal)
                else:
                    name = f'audio/{len(records)+1:06d}.wav'
                    archive.write(job.mastered, name)
                    archive.writestr(Path(name).with_suffix('.txt').as_posix(), job.clip['text'])
                    records.append({**job.clip, **attributes, 'path': name, 'batch_id': batch_id,
                                    'source_pcm_sha256': job.identity, 'quality_grade': grade})
                    seen.add(job.identity)
                job.mastered.unlink()

            for index, entry in enumerate(batches):
                batch, manifest, reviews, meta = (*entry, {}) if len(entry) == 3 else entry
                selection = {key: meta[key] for key in ('selected_speakers', 'trusted_main_speakers')
                             if meta and meta.get(key)}
                batch = Path(batch)
                progress(f'总装 {index+1}/{len(batches)}：{batch.name}')
                reviewed_dir = root / f'batch_{index}'
                try:
                    export_review_zip(batch, manifest, reviews, reviewed_dir, speaker=speaker, language=language,
                        min_quality_grade=min_quality_grade, allow_empty=True, output_mode='folder',
                        export_format=export_format, fade_ms=0.0, pad_ms=0.0)
                except ValueError as exc:
                    labels = '、'.join(selection.get('selected_speakers', ()))
                    scope = f'（说话人：{labels}）' if labels else ''
                    raise ValueError(f'批次「{batch.name}」{scope}导出失败：{exc}') from exc
                report = json.loads((reviewed_dir / 'dataset_report.json').read_text(encoding='utf-8'))
                sources.append({'batch_id': batch.name, 'selected': report['total_sentences'],
                                'skipped_quality': list(report['skipped_quality']),
                                'skipped_partial': report['skipped_partial'],
                                'skipped_boundary': report.get('skipped_boundary', {}),
                                'skipped_empty_text': report['skipped_empty_text'], **selection})
                skipped_quality.extend({'batch_id': batch.name, 'ordinal': ordinal}
                                       for ordinal in report['skipped_quality'])
                for jobs in _master_groups(reviewed_dir, report['clips'], manifest.get('sentences'),
                                           batch.name, seen, duplicates):
                    _master_in_order(jobs, master, publish)
                shutil.rmtree(reviewed_dir)
            skipped_boundary = [{'batch_id': source['batch_id'], 'ordinal': int(ordinal), 'error': error}
                                for source in sources for ordinal, error in source['skipped_boundary'].items()]
            if not records and skipped_boundary:
                first = skipped_boundary[0]
                raise ValueError(f"没有可导出的音频片段，批次「{first['batch_id']}」第 {first['ordinal']} 段{first['error']}")
            if not records:
                raise ValueError('没有可导出的音频片段')
            stats = write_training_manifests(archive, records, speaker, gpt_sovits_list=True)
            _write_framework_manifests(archive, records, speaker, export_format)
            skipped_empty_text = [{'batch_id': r['batch_id'], 'ordinal': r['ordinal']}
                                  for r in records if not r['valid_text']]
            skipped_partial = [{'batch_id': source['batch_id'], 'ordinal': ordinal}
                               for source in sources for ordinal in source['skipped_partial']]
            report = _dataset_report(records, {'duplicate_clips': duplicates, 'duplicate_ordinals': duplicates,
                'skipped_empty_text': skipped_empty_text, 'skipped_quality': skipped_quality,
                'skipped_partial': skipped_partial, 'skipped_boundary': skipped_boundary}, True, min_quality_grade)
            report.update(batches=sources, target_lufs=target_lufs, true_peak_dbtp=true_peak,
                          export_format=export_format, fade_ms=float(fade_ms), pad_ms=float(pad_ms),
                          lufs_min=min(r['loudness']['output_lufs'] for r in records),
                          lufs_max=max(r['loudness']['output_lufs'] for r in records),
                          loudness_target_misses=[r['path'] for r in records if not r['loudness']['target_reached']])
            from launcher.corpus_curation import write_curation
            report['curation'] = write_curation(archive,records,speaker)
            archive.writestr('dataset_report.json', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            archive.writestr('dataset_report.md', _report_markdown(report))
            return stats, skipped_empty_text, report

        if output_mode == 'folder':
            with _folder_export(destination) as sink:
                stats, skipped_empty_text, report = _run_merge(sink)
        else:
            with zipfile.ZipFile(package, 'w', zipfile.ZIP_DEFLATED) as archive:
                stats, skipped_empty_text, report = _run_merge(archive)
            save_file(package, destination)
    return {**stats, 'batch_count': len(batches), 'duplicate_count': len(duplicates),
            'audio_count': len(records), 'total_audio_duration_seconds': report['total_duration_seconds'],
            'skipped_empty_text': skipped_empty_text, 'skipped_quality': skipped_quality,
            'skipped_partial': report['skipped_partial'], 'skipped_boundary': report['skipped_boundary'],
            'loudness_target_misses': report['loudness_target_misses']}
