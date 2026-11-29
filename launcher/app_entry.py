"""Desktop entry point for Voice Extractor."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LAUNCHER_DIR = Path(__file__).resolve().parent

for d in (str(LAUNCHER_DIR), str(BASE_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Voice Extractor 桌面启动入口")
    parser.add_argument("--ui", choices=("desktop",), default="desktop")
    parser.parse_args(argv)
    try:
        desktop_py = LAUNCHER_DIR / "voice_extractor_desktop.py"
        return subprocess.call([sys.executable, "-B", str(desktop_py)], cwd=str(BASE_DIR))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"桌面界面启动失败：{exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
