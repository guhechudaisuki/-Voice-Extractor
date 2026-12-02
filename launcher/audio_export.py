"""Keep desktop audio operations in the installed Python worker."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import wave


def _fast_pcm_write_sequence(source: Path, destination: Path, intervals: list) -> float | None:
    """Slice standard PCM WAV directly in-process in <2ms without spawning Python."""
    try:
        with wave.open(str(source), "rb") as src:
            if src.getcomptype() != "NONE":
                return None
            n_channels = src.getnchannels()
            sampwidth = src.getsampwidth()
            rate = src.getframerate()
            n_frames = src.getnframes()
            if rate <= 0 or n_channels <= 0 or sampwidth not in (1, 2, 3, 4):
                return None
            frame_bytes = n_channels * sampwidth
            gap_frames = max(0, round(0.15 * rate))
            silence_byte = b"\x80" if sampwidth == 1 else b"\x00"
            silence_chunk = silence_byte * (gap_frames * frame_bytes)
            chunks: list[bytes] = []
            total_frames = 0
            for idx, (a, b) in enumerate(intervals):
                f0 = max(0, min(n_frames, round(float(a) * rate)))
                f1 = max(f0, min(n_frames, round(float(b) * rate)))
                if f1 <= f0:
                    continue
                if chunks and silence_chunk:
                    chunks.append(silence_chunk)
                    total_frames += gap_frames
                src.setpos(f0)
                chunks.append(src.readframes(f1 - f0))
                total_frames += f1 - f0
        if total_frames <= 0:
            raise ValueError("没有可播放的保留段")
        with wave.open(str(destination), "wb") as dst:
            dst.setnchannels(n_channels)
            dst.setsampwidth(sampwidth)
            dst.setframerate(rate)
            for chunk in chunks:
                dst.writeframesraw(chunk)
        return total_frames / rate
    except (wave.Error, EOFError):
        return None


def write_sequence(source, destination, intervals):
    """Audition all clean pieces, slicing PCM WAVs in-process and falling back only for non-PCM."""
    fast_dur = _fast_pcm_write_sequence(Path(source), Path(destination), list(intervals))
    if fast_dur is not None:
        return fast_dur
    if getattr(sys, "frozen", False):
        from launcher.portable_resources import resolve_frozen_python

        python, resource, env, preamble = resolve_frozen_python()
        script = (
            preamble
            + "import json,sys; from launcher.audio_export import write_sequence; "
            + "print(write_sequence(*json.loads(sys.stdin.read())))"
        )
        result = subprocess.run(
            [str(python), "-B", "-X", "utf8", "-c", script],
            input=json.dumps([str(source), str(destination), intervals], ensure_ascii=False),
            cwd=resource,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError("保留段试听准备失败：" + (result.stderr or result.stdout)[-1000:])
        return float(result.stdout.strip().splitlines()[-1])
    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(source, always_2d=True)
    pieces = [samples[round(a * rate) : round(b * rate)] for a, b in intervals]
    silence = np.zeros((round(0.15 * rate), samples.shape[1]))
    audio = np.concatenate([part for i, piece in enumerate(pieces) for part in ((silence, piece) if i else (piece,))])
    sf.write(destination, audio, rate, subtype="PCM_16")
    return len(audio) / rate


def write_clip(source, destination, start, end, **options):
    if not getattr(sys, "frozen", False):
        from extractor.audio import write_clip as render

        return render(source, destination, start, end, **options)
    from launcher.portable_resources import resolve_frozen_python

    python, resource, env, preamble = resolve_frozen_python()
    script = (
        preamble
        + "import json,sys; from pathlib import Path; from extractor.audio import write_clip; "
        + 'a=json.loads(sys.stdin.read()); write_clip(*[Path(p) if i<2 else p for i,p in enumerate(a["args"])], **a["options"])'
    )
    payload = json.dumps({"args": [str(source), str(destination), start, end], "options": options}, ensure_ascii=False)
    result = subprocess.run(
        [str(python), "-B", "-X", "utf8", "-c", script],
        input=payload,
        cwd=resource,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError("音频裁切失败：" + (result.stderr or result.stdout)[-1000:])


def prepare_playback_wav(
    source: Path | str,
    destination: Path | str,
    *,
    start: float = 0.0,
    end: float | None = None,
    speed: float = 1.0,
    ffmpeg_path: Path | str | None = None,
) -> float:
    """Prepare a bounded, optionally speed-scaled PCM WAV for stdlib winsound playback."""
    import os
    src_path = Path(source)
    dst_path = Path(destination)
    spd = max(0.5, min(2.0, float(speed or 1.0)))
    st = max(0.0, float(start or 0.0))

    with wave.open(str(src_path), "rb") as src:
        rate = src.getframerate()
        n_frames = src.getnframes()
        n_ch = src.getnchannels()
        width = src.getsampwidth()
        total_dur = n_frames / max(1, rate)
    en = total_dur if end is None else max(st, min(total_dur, float(end)))
    clip_dur = max(0.01, en - st)

    if abs(spd - 1.0) < 1e-3:
        dur = _fast_pcm_write_sequence(src_path, dst_path, [(st, en)])
        if dur is not None:
            return dur

    # Pitch-preserving speed adjustment via bundled FFmpeg atempo
    ff_bin: Path | None = None
    for cand in (
        Path(ffmpeg_path) if ffmpeg_path else None,
        Path(os.environ["VOICE_EXTRACT_FFMPEG"]) if os.environ.get("VOICE_EXTRACT_FFMPEG") else None,
        Path(__file__).resolve().parents[1] / "resource" / "tools" / "ffmpeg.exe",
        Path(__file__).resolve().parents[1] / "tools" / "ffmpeg.exe",
    ):
        if cand is not None and cand.is_file():
            ff_bin = cand
            break
    if ff_bin is not None:
        cmd = [
            str(ff_bin),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{st:.4f}",
            "-t",
            f"{clip_dur:.4f}",
            "-i",
            str(src_path),
            "-af",
            f"atempo={spd:.3f}",
            "-c:a",
            "pcm_s16le",
            str(dst_path),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=30,
        )
        if res.returncode == 0 and dst_path.is_file():
            try:
                with wave.open(str(dst_path), "rb") as out_w:
                    return out_w.getnframes() / max(1, out_w.getframerate())
            except (wave.Error, EOFError, OSError):
                pass

    # Stdlib fallback: slice PCM frames and scale sample rate header for speed
    f0 = max(0, min(n_frames, round(st * rate)))
    f1 = max(f0 + 1, min(n_frames, round(en * rate)))
    with wave.open(str(src_path), "rb") as src:
        src.setpos(f0)
        raw = src.readframes(f1 - f0)
    scaled_rate = max(8000, round(rate * spd))
    with wave.open(str(dst_path), "wb") as dst:
        dst.setnchannels(n_ch)
        dst.setsampwidth(width)
        dst.setframerate(scaled_rate)
        dst.writeframesraw(raw)
    return ((f1 - f0) / max(1, rate)) / spd
    return Path(destination)
