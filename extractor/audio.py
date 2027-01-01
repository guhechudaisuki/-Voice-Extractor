from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Callable, Iterable

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .config import FFMPEG, FFPROBE, UVR_ROOT
from .types import TimeSpan
from .stem_stitching import write_stitched_stem
from .vocal_separator import RoformerEngine, resolve_vocal_separator
try:
    from launcher.media_probe import (
        probe_media_streams as _probe_media_streams_fn,
        select_default_audio_stream,
        select_best_embedded_subtitle,
        win_cli_path as _win_cli_path,
    )
except ImportError:
    _probe_media_streams_fn = None

    def _win_cli_path(path: str | Path) -> str:
        raw = str(path)
        if os.name != "nt" or not raw or raw.startswith(("\\\\?\\", "\\\\.\\")):
            return raw
        resolved = os.path.abspath(raw)
        if len(resolved) < 240:
            return raw
        if resolved.startswith("\\\\"):
            return "\\\\?\\UNC\\" + resolved[2:]
        return "\\\\?\\" + resolved

    def select_default_audio_stream(audio_streams):
        return audio_streams[0] if audio_streams else None

    def select_best_embedded_subtitle(sub_streams):
        text = [s for s in sub_streams if s.get("is_text")]
        return text[0] if text else None


win_cli_path = _win_cli_path
LOGGER = logging.getLogger(__name__)


def probe_media_streams(path: Path) -> dict[str, list[dict]]:
    if _probe_media_streams_fn is not None:
        return _probe_media_streams_fn(path, ffprobe_path=FFPROBE)
    return {"audio": [], "subtitles": []}


def extract_embedded_subtitle(source: Path, destination_dir: Path, stream_index: int | None = None) -> Path | None:
    """Extract a text-based embedded subtitle track from a container into destination_dir."""
    info = probe_media_streams(source)
    chosen = None
    if stream_index is not None:
        for item in info.get("subtitles", ()):
            if int(item.get("stream_index", -1)) == int(stream_index) and item.get("is_text"):
                chosen = item
                break
    else:
        chosen = select_best_embedded_subtitle(info.get("subtitles", ()))
    if chosen is None:
        return None
    ext = str(chosen.get("ext") or ".srt")
    if ext not in {".ass", ".ssa", ".srt", ".vtt"}:
        ext = ".srt"
    codec = str(chosen.get("codec_name") or chosen.get("codec") or "").casefold()
    subtitle_encoder = "srt" if ext == ".srt" and codec not in {"subrip", "srt"} else "copy"
    destination_dir.mkdir(parents=True, exist_ok=True)
    out_path = destination_dir / f"embedded_sub_{int(chosen['stream_index'])}{ext}"
    try:
        _run(
            [
                str(FFMPEG),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                win_cli_path(source),
                "-map",
                f"0:{int(chosen['stream_index'])}",
                "-c:s",
                subtitle_encoder,
                win_cli_path(out_path),
            ]
        )
        from .subtitles import align_embedded_subtitles, read_subtitles
        offset = video_start_offset(source)
        if offset:
            align_embedded_subtitles(out_path, offset)
        cues = read_subtitles(out_path)
        if cues:
            return out_path
        LOGGER.warning("内封字幕没有有效条目：%s 轨道 #%s (%s)", source, chosen["stream_index"], codec)
    except Exception as exc:
        LOGGER.warning("提取内封字幕失败：%s 轨道 #%s (%s)：%s", source, chosen["stream_index"], codec, exc)
    out_path.unlink(missing_ok=True)
    return None


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"音频命令执行失败：{detail[-2000:]}")
    return result


def probe_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return info.frames / info.samplerate
    except (OSError, RuntimeError):
        pass
    result = _run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            win_cli_path(path),
        ]
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def has_video_stream(path: Path) -> bool:
    """Return whether a media file contains a video stream."""

    result = _run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            win_cli_path(path),
        ]
    )
    return bool(result.stdout.strip())


@lru_cache(maxsize=32)
def _probe_stream_starts(source: Path, mtime_ns: int, size: int) -> tuple[list[dict], dict | None, dict]:
    probe = _run([
        str(FFPROBE), "-v", "error", "-show_entries",
        "format=start_time:stream=index,codec_type,start_time,channels:stream_disposition=default,attached_pic",
        "-of", "json", win_cli_path(source),
    ])
    data = json.loads(probe.stdout)
    streams = data["streams"]
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    return streams, video, data.get("format") or {}


def _stream_starts(source: Path) -> tuple[list[dict], dict | None, dict]:
    stat = source.stat()
    return _probe_stream_starts(source.absolute(), stat.st_mtime_ns, stat.st_size)


def video_start_offset(source: Path) -> float:
    """Translate video-relative clip times to FFmpeg's container-relative seek times."""
    try:
        _, video, container = _stream_starts(source)
        if video is None:
            return 0.0
        rel = round(float(video["start_time"]) - float(container.get("start_time") or 0.0), 6)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        LOGGER.debug("无法读取视频相对容器起点，保持原切片时间：%s：%s", source, exc)
        return 0.0
    return rel if math.isfinite(rel) and rel > 0.05 else 0.0


def _audio_alignment_filter(source: Path, audio_stream_index: int | None) -> str | None:
    """Use the video origin, never the container's absolute time base."""
    if source.suffix.lower() == ".wav":
        return None
    # Repair timestamp gaps with silence, without time-stretching ordinary packet jitter.
    sync = "asetpts=PTS-STARTPTS,aresample=async=1:min_comp=0.100:min_hard_comp=0.100:first_pts=0"
    try:
        streams, video, _ = _stream_starts(source)
        if video is None:
            return sync
        audio = [s for s in streams if s.get("codec_type") == "audio"]
        if audio_stream_index is not None:
            audio = [s for s in audio if int(s["index"]) == int(audio_stream_index)]
        if not audio:
            return sync
        # With no -map FFmpeg prefers a default stream, then the most channels.
        selected = max(audio, key=lambda s: (s.get("disposition", {}).get("default", 0),
                                             int(s.get("channels") or 0)))
        delta = float(selected["start_time"]) - float(video["start_time"])
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        LOGGER.debug("无法读取音画相对起点，仅修复时间戳断层：%s：%s", source, exc)
        return sync
    if not math.isfinite(delta):
        return sync
    # ffprobe reports microseconds. Avoid rounding noise at the 50 ms boundary.
    delta = round(delta, 6)
    if delta > 0.05:
        return f"{sync},adelay={round(delta * 1000)}:all=1"
    if delta < -0.05:
        return f"{sync},atrim=start={abs(delta):.6f},asetpts=PTS-STARTPTS"
    return sync


def normalize_audio(
    source: Path,
    destination: Path,
    sample_rate: int = 44100,
    stereo: bool = True,
    *,
    audio_stream_index: int | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    channels = "2" if stereo else "1"
    cmd = [
        str(FFMPEG),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        win_cli_path(source),
    ]
    if audio_stream_index is not None:
        cmd.extend(["-map", f"0:{int(audio_stream_index)}"])
    alignment = _audio_alignment_filter(source, audio_stream_index)
    if alignment:
        cmd.extend(["-af", alignment])
    cmd.extend([
        "-vn",
        "-ac",
        channels,
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        win_cli_path(destination),
    ])
    _run(cmd)
    return destination


def extract_audio_range(
    source: Path,
    destination: Path,
    start: float,
    end: float,
    *,
    audio_stream_index: int | None = None,
) -> Path:
    """Decode one bounded range for long-audio processing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not math.isfinite(start) or not math.isfinite(end) or end <= max(0., start):
        raise ValueError("Invalid audio range")
    try:
        handle = None if audio_stream_index is not None else sf.SoundFile(str(source))
    except (OSError, RuntimeError):
        handle = None
    if handle is not None:
        with handle:
            rate = handle.samplerate
            first = max(0, round(start * rate))
            last = min(len(handle), round(end * rate))
            if last <= first:
                raise ValueError("Audio range exceeds recording")
            handle.seek(first)
            data = handle.read(last - first, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = np.repeat(data.mean(axis=1, keepdims=True), 2, axis=1)
        if rate != 44100:
            data = torchaudio.functional.resample(torch.from_numpy(data.T), rate, 44100).T.numpy()
        sf.write(str(destination), data, 44100, subtype="PCM_16")
        return destination
    cmd = [
        str(FFMPEG),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-i",
        win_cli_path(source),
        "-t",
        f"{max(0.01, end - start):.3f}",
    ]
    if audio_stream_index is not None:
        cmd.extend(["-map", f"0:{int(audio_stream_index)}"])
    cmd.extend([
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        win_cli_path(destination),
    ])
    _run(cmd)
    return destination


def pad_for_separator(path: Path, minimum_seconds: float = 6.0) -> float:
    """Pad very short files so UVR's multi-band inverse STFT has valid edges."""
    info = sf.info(str(path))
    if info.frames >= int(round(minimum_seconds * info.samplerate)):
        return info.frames / info.samplerate
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    original_duration = len(data) / sr
    minimum_frames = int(round(minimum_seconds * sr))
    if len(data) >= minimum_frames:
        return original_duration
    padding = np.zeros((minimum_frames - len(data), data.shape[1]), dtype=np.float32)
    sf.write(str(path), np.concatenate([data, padding], axis=0), sr, subtype="PCM_16")
    return original_duration


def trim_audio_in_place(path: Path, duration: float) -> Path:
    info = sf.info(str(path))
    if info.subtype == 'PCM_16' and 0 < info.frames <= int(round(duration * info.samplerate)):
        return path
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    frames = max(1, min(len(data), int(round(duration * sr))))
    sf.write(str(path), data[:frames], sr, subtype="PCM_16")
    return path


def mute_spans(
    source: Path,
    destination: Path,
    spans: Iterable[TimeSpan],
    fade_seconds: float = 0.02,
) -> Path:
    """Silence selected ranges without changing the audio timeline."""

    data, sample_rate = sf.read(str(source), always_2d=True, dtype="float32")
    total_frames = len(data)
    fade_frames = max(0, int(round(fade_seconds * sample_rate)))
    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        begin = max(0, min(total_frames, int(round(span.start * sample_rate))))
        end = max(begin, min(total_frames, int(round(span.end * sample_rate))))
        if end <= begin:
            continue
        if fade_frames:
            left = max(0, begin - fade_frames)
            if begin > left:
                data[left:begin] *= np.linspace(1.0, 0.0, begin - left, endpoint=False)[:, None]
            right = min(total_frames, end + fade_frames)
            if right > end:
                data[end:right] *= np.linspace(0.0, 1.0, right - end, endpoint=False)[:, None]
        data[begin:end] = 0.0
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), data, sample_rate, subtype="PCM_16")
    return destination


def load_mono(path: Path | BinaryIO, sample_rate: int = 16000) -> torch.Tensor:
    source = str(path) if isinstance(path, os.PathLike) else path
    try:
        samples, source_rate = sf.read(source, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        if exc.code == 2:  # SF_ERR_SYSTEM: switching decoders cannot fix file access.
            raise
        if hasattr(source, "seek"):
            source.seek(0)
        waveform, source_rate = torchaudio.load(source)
    else:
        waveform = torch.from_numpy(samples.T)
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform[0].contiguous().float()


def is_effectively_silent(path: Path, threshold_db: float = -55.0) -> bool:
    return is_silent_waveform(load_mono(path, 16000), threshold_db)


def is_silent_waveform(wav: torch.Tensor, threshold_db: float = -55.0) -> bool:
    """Check a 16 kHz mono waveform without averaging brief speech into long gaps."""
    if not wav.numel() or float(wav.abs().max()) < 1.5e-4:
        return True
    window = min(4000, wav.numel())
    power = wav.reshape(-1).square()
    max_power = power.unfold(0, window, 2000).mean(dim=-1).max()
    if (power.numel() - window) % 2000:
        max_power = torch.maximum(max_power, power[-window:].mean())
    return float(max_power) < 10.0 ** (threshold_db / 10.0)


def _k_weight_signal(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply ITU-R BS.1770 K-weighting filters using pure SciPy signal processing."""
    from scipy.signal import bilinear, lfilter

    # Stage 1: pre-filter high shelf (+4 dB around 1682 Hz)
    db = 3.999843853973347
    f0 = 1681.974450955533
    q = 0.7071752369554196
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0
    w0_1 = 2.0 * math.pi * f0
    b_a1 = np.array([vh, vb * w0_1 / q, w0_1 * w0_1], dtype=np.float64)
    a_a1 = np.array([a0, w0_1 / q, w0_1 * w0_1], dtype=np.float64)
    b1, a1 = bilinear(b_a1, a_a1, fs=float(sample_rate))

    # Stage 2: RLB high-pass (~38.14 Hz)
    f2 = 38.13547087602444
    q2 = 0.5003270373238773
    w0_2 = 2.0 * math.pi * f2
    b_a2 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a_a2 = np.array([1.0, w0_2 / q2, w0_2 * w0_2], dtype=np.float64)
    b2, a2 = bilinear(b_a2, a_a2, fs=float(sample_rate))

    y = lfilter(b1, a1, np.asarray(samples, dtype=np.float64), axis=0)
    y = lfilter(b2, a2, y, axis=0)
    return y


def normalize_lufs_waveform(
    samples: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float = -23.0,
    true_peak_db: float = -1.0,
) -> np.ndarray:
    """Fast pure-SciPy ITU-R BS.1770 LUFS loudness leveling + true-peak limiting."""
    from scipy.signal import resample_poly

    data = np.nan_to_num(np.asarray(samples, dtype=np.float32), copy=True)
    if data.size == 0:
        return data
    mono_in = data.ndim == 1
    arr = data[:, None] if mono_in else data
    weighted = _k_weight_signal(arr, sample_rate)
    block = max(1, round(0.40 * sample_rate))
    hop = max(1, round(0.10 * sample_rate))
    energies: list[float] = []
    if weighted.shape[0] >= block:
        for start in range(0, weighted.shape[0] - block + 1, hop):
            seg = weighted[start : start + block]
            ch_pow = float(np.sum(np.mean(seg * seg, axis=0)))
            if ch_pow > 0.0:
                lu = -0.691 + 10.0 * math.log10(ch_pow)
                if lu > -70.0:
                    energies.append(ch_pow)
    if energies:
        mean_abs = float(np.mean(energies))
        rel_gate_lu = -0.691 + 10.0 * math.log10(mean_abs) - 10.0
        gated = [e for e in energies if (-0.691 + 10.0 * math.log10(e)) >= rel_gate_lu]
        integrated_pow = float(np.mean(gated)) if gated else mean_abs
        measured_lufs = -0.691 + 10.0 * math.log10(max(integrated_pow, 1e-12))
    else:
        mean_pow = float(np.sum(np.mean(weighted * weighted, axis=0)))
        if mean_pow <= 1e-11:
            return data
        measured_lufs = -0.691 + 10.0 * math.log10(mean_pow)
    gain_db = float(np.clip(float(target_lufs) - measured_lufs, -18.0, 24.0))
    scaled = arr.astype(np.float64) * (10.0 ** (gain_db / 20.0))
    # True-peak check with 4x oversampling
    max_amp = float(np.max(np.abs(scaled)))
    limit = 10.0 ** (float(true_peak_db) / 20.0)
    try:
        over = resample_poly(scaled, 4, 1, axis=0)
        tp = max(max_amp, float(np.max(np.abs(over))))
    except Exception:
        tp = max_amp
    if tp > limit > 0.0:
        scaled *= limit / tp
    out = np.clip(scaled, -1.0, 1.0).astype(np.float32)
    return out[:, 0] if mono_in else out


def _process_and_write_clip(
    clip: np.ndarray,
    sr: int,
    destination: Path,
    *,
    sample_rate: int | None = None,
    normalize_level: bool = False,
    target_rms_db: float = -20.0,
    max_gain_db: float = 18.0,
    peak_db: float = -1.0,
    target_lufs: float | None = None,
) -> tuple[Path, np.ndarray, int]:
    clip = np.asarray(clip, dtype=np.float32)
    if clip.ndim == 1:
        clip = clip[:, None]
    if sample_rate is not None and sample_rate != sr:
        tensor = torch.from_numpy(clip.T.copy())
        tensor = torchaudio.functional.resample(tensor, sr, sample_rate)
        clip = tensor.T.numpy()
        sr = sample_rate
    if target_lufs is not None:
        clip = normalize_lufs_waveform(clip, sr, target_lufs=float(target_lufs), true_peak_db=float(peak_db))
        if clip.ndim == 1:
            clip = clip[:, None]
    elif normalize_level:
        # Training clips benefit from a consistent floor, but normal clips
        # should not be attenuated. Cap gain by both a conservative maximum and
        # the available peak headroom to avoid amplifying separator artifacts.
        finite = np.nan_to_num(clip.astype(np.float32, copy=False))
        rms = float(np.sqrt(np.mean(np.square(finite), dtype=np.float64)))
        if rms > 1e-5:
            current_db = 20.0 * math.log10(max(rms, 1e-8))
            gain_db = min(max_gain_db, max(0.0, target_rms_db - current_db))
            peak = float(np.max(np.abs(finite)))
            if peak > 1e-8:
                peak_headroom_db = peak_db - 20.0 * math.log10(peak)
                gain_db = min(gain_db, max(0.0, peak_headroom_db))
            if gain_db > 0.0:
                finite = finite * (10.0 ** (gain_db / 20.0))
            clip = np.clip(finite, -1.0, 1.0)
    # 3 ms half-cosine de-click at the final sample rate. Never fade a shared master in place.
    if clip.shape[0] >= math.ceil(0.030 * sr):
        fade = max(1, round(0.003 * sr))
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
        clip = clip.copy()
        clip[:fade] *= ramp[:, None]
        clip[-fade:] *= ramp[::-1][:, None]
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), clip, sr, subtype="PCM_16")
    mono = clip.mean(axis=1).astype(np.float32, copy=False) if clip.shape[1] > 1 else clip[:, 0].astype(np.float32, copy=False)
    return destination, mono, sr


def write_clip(
    source: Path,
    destination: Path,
    start: float,
    end: float,
    sample_rate: int | None = None,
    normalize_level: bool = False,
    target_rms_db: float = -20.0,
    max_gain_db: float = 18.0,
    peak_db: float = -1.0,
    target_lufs: float | None = None,
) -> Path:
    with sf.SoundFile(str(source), mode="r") as handle:
        sr = handle.samplerate
        begin = max(0, int(round(start * sr)))
        finish = min(len(handle), int(round(end * sr)))
        if finish <= begin:
            raise ValueError(f"无效裁切范围：{start:.3f}-{end:.3f}")
        handle.seek(begin)
        data = handle.read(finish - begin, dtype="float32", always_2d=True)
    out_path, _, _ = _process_and_write_clip(
        data,
        sr,
        destination,
        sample_rate=sample_rate,
        normalize_level=normalize_level,
        target_rms_db=target_rms_db,
        max_gain_db=max_gain_db,
        peak_db=peak_db,
        target_lufs=target_lufs,
    )
    return out_path


def write_clip_from_waveform(
    waveform: np.ndarray,
    source_rate: int,
    destination: Path,
    start: float,
    end: float,
    sample_rate: int | None = None,
    normalize_level: bool = False,
    target_rms_db: float = -20.0,
    max_gain_db: float = 18.0,
    peak_db: float = -1.0,
    target_lufs: float | None = None,
) -> tuple[Path, np.ndarray, int]:
    """Slice from an in-memory episode waveform, process, write PCM-16 WAV, and return mono waveform."""
    begin = max(0, int(round(start * source_rate)))
    finish = min(int(waveform.shape[0]), int(round(end * source_rate)))
    if finish <= begin:
        raise ValueError(f"无效裁切范围：{start:.3f}-{end:.3f}")
    segment = np.asarray(waveform[begin:finish], dtype=np.float32)
    if segment.ndim == 1:
        segment = segment[:, None]
    return _process_and_write_clip(
        segment,
        source_rate,
        destination,
        sample_rate=sample_rate,
        normalize_level=normalize_level,
        target_rms_db=target_rms_db,
        max_gain_db=max_gain_db,
        peak_db=peak_db,
        target_lufs=target_lufs,
    )


def write_video_clip(
    source: Path,
    destination: Path,
    start: float,
    end: float,
    *,
    audio_stream_index: int | None = None,
) -> Path:
    """Render an accurately bounded clip from a source video."""

    duration = max(0.01, end - start)
    destination.parent.mkdir(parents=True, exist_ok=True)
    audio_map = f"0:{int(audio_stream_index)}?" if audio_stream_index is not None else "0:a:0?"
    _run(
        [
            str(FFMPEG),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, start) + video_start_offset(source):.6f}",
            "-i",
            win_cli_path(source),
            "-t",
            f"{duration:.3f}",
            "-map",
            "0:V:0?",
            "-map",
            audio_map,
            "-sn",
            "-dn",
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            win_cli_path(destination),
        ]
    )
    return destination


def speech_ratio(spans: Iterable[TimeSpan], start: float, end: float) -> float:
    duration = max(1e-6, end - start)
    covered = 0.0
    for span in spans:
        covered += max(0.0, min(end, span.end) - max(start, span.start))
    return min(1.0, covered / duration)


class UVR5Separator:
    """Route the selected vocal separator through the shared model pool."""

    def __init__(self, device: str = "cuda", *, separator_spec=None, vocal_separator_model="uvr_hp2",
                 vocal_separator_path="", vocal_separator_config_path="", vocal_separator_overlap=2) -> None:
        self.device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.spec = separator_spec or resolve_vocal_separator(
            "custom" if vocal_separator_path else vocal_separator_model, vocal_separator_path,
            vocal_separator_config_path, vocal_separator_overlap,
        )

    def separate(self, source: Path, output: Path, progress: Callable[[float, str], None] | None = None) -> Path:
        return self.separate_many([(source, output)], progress=progress)[0]

    @staticmethod
    def _chunk_count(duration: float, chunk_seconds: float, overlap_seconds: float) -> int:
        if duration <= chunk_seconds:
            return 1
        step = chunk_seconds - overlap_seconds
        return 1 + int(math.ceil((duration - chunk_seconds) / step))

    def _separate_roformer(self, items, progress):
        from .model_pool import MODEL_POOL, resource_key

        spec = self.spec
        paths = [spec.model_path]
        if spec.config_path:
            paths.append(spec.config_path)
        progress(0.0, "Roformer 人声分离：正在准备常驻模型")
        engine = MODEL_POOL.get((resource_key(f"roformer-{spec.kind}", *paths), self.device),
                                lambda: RoformerEngine(spec, self.device), device=self.device)
        results = []
        for index, (source, output) in enumerate(items):
            def report(value, message):
                progress((index + value) / len(items), f"{message}：文件 {index + 1}/{len(items)}")

            results.append(engine.separate_file(source, output, progress=report, overlap=spec.overlap))
        return results

    def separate_many(
        self,
        items: list[tuple[Path, Path]],
        progress: Callable[[float, str], None] | None = None,
        chunk_seconds: float = 60.0,
        overlap_seconds: float = 2.0,
    ) -> list[Path]:
        if not items:
            return []
        progress = progress or (lambda _value, _message: None)
        if self.spec.kind != "uvr_vr":
            return self._separate_roformer(items, progress)
        if chunk_seconds <= 0:
            raise ValueError("UVR 分块时长必须大于 0 秒")
        if overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
            raise ValueError("UVR 重叠时长必须大于等于 0 且小于分块时长")
        for source, _ in items:
            if is_effectively_silent(source):
                raise ValueError(f"音频没有可分析的有效信号：{source.name}")
        uvr_path = str(UVR_ROOT)
        if uvr_path not in sys.path:
            sys.path.insert(0, uvr_path)
        from .model_pool import MODEL_POOL, resource_key
        from .uvr_memory import MemoryUVR
        progress(0.0, "UVR 分离：正在准备常驻模型")
        spec = self.spec
        key = resource_key("uvr-hp3" if spec.is_hp3 else "uvr-hp2", spec.model_path)
        engine = MODEL_POOL.get((key, self.device),
            lambda: MemoryUVR(spec.model_path, self.device, is_hp3=spec.is_hp3), device=self.device)
        durations = [probe_duration(source) for source, _ in items]
        total = sum(self._chunk_count(value, chunk_seconds, overlap_seconds) for value in durations)
        completed = 0
        results = []
        for item_index, ((source, output), duration) in enumerate(zip(items, durations), 1):
            count = self._chunk_count(duration, chunk_seconds, overlap_seconds)
            step = chunk_seconds if count == 1 else chunk_seconds - overlap_seconds
            def chunks():
                nonlocal completed
                with sf.SoundFile(str(source)) as stream:
                    for index in range(count):
                        start, end = index * step, min(duration, index * step + chunk_seconds)
                        stream.seek(round(start * stream.samplerate))
                        raw_samples = stream.read(round(end * stream.samplerate) - round(start * stream.samplerate),
                                                  dtype='float32', always_2d=True)
                        progress(completed / total, f"UVR 分离：文件 {item_index}/{len(items)}，块 {index+1}/{count}")
                        peak = float(np.max(np.abs(raw_samples))) if len(raw_samples) else 0.0
                        if peak < 1.5e-4:
                            rate = int(engine.mp.param['sr'])
                            expected = round((end - start) * rate)
                            stem = np.zeros((expected, 2), dtype=np.float32)
                        else:
                            samples = raw_samples
                            minimum = 6 * stream.samplerate
                            if len(samples) < minimum:
                                samples = np.pad(samples, ((0, minimum - len(samples)), (0, 0)))
                            stem, rate = engine.separate(samples, stream.samplerate)
                            expected = round((end - start) * rate)
                            stem = stem[:expected]
                            if len(stem) < expected:
                                stem = np.pad(stem, ((0, expected - len(stem)), (0, 0)))
                        completed += 1
                        progress(completed / total, "UVR 分离：分块完成")
                        yield start, stem, rate
            write_stitched_stem(chunks(), output, duration, [i * step for i in range(count)])
            results.append(output)
        return results
