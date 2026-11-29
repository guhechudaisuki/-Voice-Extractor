"""Keep desktop audio operations in the installed Python worker."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def write_sequence(source, destination, intervals):
    """Audition all clean pieces, using the installed runtime in frozen UI builds."""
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
    return Path(destination)
