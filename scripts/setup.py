"""Set the project up on Windows or Linux: `python scripts/setup.py` with Python 3.12 or newer.

Everything goes into this folder: libraries and Chromium into .venv/, fonts and OCR language data into
assets/ (Windows only; on Linux install the system packages listed in the README). Safe to run again.
"""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
WINDOWS = sys.platform == "win32"
PYTHON = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def run(*args: str) -> None:
    print("+", *args, flush=True)
    subprocess.run([str(PYTHON), *args], cwd=ROOT, check=True, env=os.environ | {"PLAYWRIGHT_BROWSERS_PATH": "0"})


def main() -> None:
    if sys.version_info < (3, 12):  # noqa: UP036 - the Python that runs this script may be older
        sys.exit(f"Python 3.12 or newer is needed; this is {sys.version.split()[0]}")
    if not PYTHON.exists():
        print(f"creating {VENV}", flush=True)
        venv.create(VENV, with_pip=True)
    run("-m", "pip", "install", "-q", "--upgrade", "pip")
    run("-m", "pip", "install", "-q", "-e", ".[generator,postgres,otel,dev]")
    run("-m", "playwright", "install", "chromium")
    if WINDOWS:
        run("-m", "gstract.cli", "fetch-assets")
    activate = r".venv\Scripts\activate" if WINDOWS else "source .venv/bin/activate"
    print(f"\nReady. Activate the environment with: {activate}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"setup stopped: {' '.join(e.cmd[1:])} failed with exit code {e.returncode}")
