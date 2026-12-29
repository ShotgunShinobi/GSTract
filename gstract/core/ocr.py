"""Tesseract behind one function: read(image, languages, page segmentation mode) -> words.

Two ways to reach the same engine:

- `tesserocr`, a Python library with Tesseract inside, installed by default on Windows. It runs in a helper
  process, because Tesseract can spin for many minutes on a pathological page and only a process can be
  stopped. The helper is reused, so later pages skip the start-up cost.
- `pytesseract`, which starts the system's `tesseract` program (Linux packages, Docker image, CI).

GSTRACT_OCR=tesserocr or tesseract picks one; otherwise tesserocr is used when it is installed.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import logging
import os
import struct
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import IO

import numpy as np
from PIL import Image

from gstract.core.proc import python_command
from gstract.settings import settings

log = logging.getLogger(__name__)

Word = tuple[str, float, int, int, int, int]  # text, confidence 0-100, left, top, width, height


class OcrError(Exception):
    """Tesseract could not read this image."""


class OcrTimeout(OcrError):
    pass


class OcrUnavailable(Exception):
    """No OCR engine or no language data: a setup problem, not a problem with the document."""


@lru_cache(maxsize=1)
def engine() -> str:
    choice = os.environ.get("GSTRACT_OCR", "")
    if choice not in ("", "tesserocr", "tesseract"):
        raise OcrUnavailable(f"GSTRACT_OCR={choice!r}: use tesserocr or tesseract")
    return choice or ("tesserocr" if importlib.util.find_spec("tesserocr") else "tesseract")


def tessdata_dir() -> Path:
    """Language data for tesserocr (the system tesseract brings its own)."""
    v = os.environ.get("TESSDATA_PREFIX")
    return Path(v) if v else settings().assets_dir / "tessdata"


def version() -> str:
    try:
        if engine() == "tesserocr":
            import tesserocr

            return tesserocr.tesseract_version().split("\n")[0].removeprefix("tesseract ").strip()
        import pytesseract

        return str(pytesseract.get_tesseract_version())
    except Exception:
        return "unavailable"


def read(img: np.ndarray, langs: str, psm: str, timeout_s: float) -> list[Word]:
    if engine() == "tesserocr":
        return _parse_tsv(_read_tesserocr(img, _installed(langs), psm, timeout_s))
    return _read_tesseract(img, langs, psm, timeout_s)


@lru_cache(maxsize=16)
def _installed(langs: str) -> str:
    folder = tessdata_dir()
    have = [lg for lg in langs.split("+") if (folder / f"{lg}.traineddata").exists()]
    if not have:
        raise OcrUnavailable(f"no Tesseract language data for {langs} in {folder}; run: gstract fetch-assets")
    if "+".join(have) != langs:
        log.warning("OCR reads only %s of %s: other language data is missing from %s", "+".join(have), langs, folder)
    return "+".join(have)


def _parse_tsv(tsv: str) -> list[Word]:
    words = []
    for line in tsv.split("\n"):  # level page block par line word left top width height conf text
        c = line.split("\t", 11)
        if len(c) == 12 and c[0] == "5":
            words.append((c[11], float(c[10]), int(c[6]), int(c[7]), int(c[8]), int(c[9])))
    return words


# ------------------------------------------------------------------ system tesseract


def _read_tesseract(img: np.ndarray, langs: str, psm: str, timeout_s: float) -> list[Word]:
    import pytesseract

    def run(lg: str) -> dict:
        return pytesseract.image_to_data(Image.fromarray(img), lang=lg, config=f"--psm {psm}",
                                         output_type=pytesseract.Output.DICT, timeout=timeout_s)

    try:
        try:
            d = run(langs)
        except pytesseract.TesseractError:
            d = run("eng")
    except pytesseract.TesseractNotFoundError as e:
        raise OcrUnavailable("the tesseract program is not installed or not on PATH") from e
    except pytesseract.TesseractError as e:
        raise OcrError(str(e)) from e
    except RuntimeError as e:  # how pytesseract reports a timeout
        raise OcrTimeout(str(e)) from e
    return [(str(t or ""), float(c), x, y, w, h) for t, c, x, y, w, h in
            zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"], strict=True)]


# ------------------------------------------------------------------ tesserocr helper process
# Messages both ways: 4-byte length + JSON header, then the header's `size` bytes (raw pixels, or the TSV).

_lock = threading.Lock()  # one page at a time per process
_helper: subprocess.Popen | None = None


def _send(f: IO[bytes], header: dict, body: bytes) -> None:
    head = json.dumps(header | {"size": len(body)}).encode()
    f.write(struct.pack("<I", len(head)) + head + body)
    f.flush()


def _receive(f: IO[bytes]) -> tuple[dict, bytes]:
    raw = f.read(4)
    if len(raw) < 4:
        raise EOFError
    header = json.loads(f.read(struct.unpack("<I", raw)[0]))
    body = f.read(header["size"])
    if len(body) < header["size"]:
        raise EOFError
    return header, body


def _start_helper() -> subprocess.Popen:
    exe, env = python_command()
    env["OMP_NUM_THREADS"] = "1"  # one page per process; the Windows build ignores OMP_THREAD_LIMIT
    return subprocess.Popen([exe, "-m", "gstract.core.ocr", str(tessdata_dir())], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def stop_helper() -> None:
    global _helper
    if _helper is not None:
        _helper.kill()
        _helper.communicate()
        _helper = None


atexit.register(stop_helper)


def _read_tesserocr(img: np.ndarray, langs: str, psm: str, timeout_s: float) -> str:
    global _helper
    img = np.ascontiguousarray(img)
    with _lock:
        if _helper is None or _helper.poll() is not None:
            _helper = _start_helper()
        proc, expired = _helper, threading.Event()

        def expire() -> None:
            expired.set()
            proc.kill()

        timer = threading.Timer(timeout_s, expire)
        timer.start()
        try:
            assert proc.stdin and proc.stdout
            _send(proc.stdin, {"langs": langs, "psm": psm, "shape": img.shape}, img.tobytes())
            header, body = _receive(proc.stdout)
        except (EOFError, OSError) as e:
            stop_helper()
            if expired.is_set():
                raise OcrTimeout(f"no result after {timeout_s:.0f}s") from e
            raise OcrError("the OCR process stopped unexpectedly") from e
        finally:
            timer.cancel()
    if "error" in header:
        raise OcrError(header["error"])
    return body.decode("utf-8", "replace")


def _serve(tessdata: str) -> None:
    """The helper's loop: read an image, answer with Tesseract's TSV. Ends when the parent closes the pipe."""
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # nothing a library prints may end up between messages
    import tesserocr

    apis: dict[str, tesserocr.PyTessBaseAPI] = {}
    while True:
        try:
            req, pixels = _receive(sys.stdin.buffer)
        except EOFError:
            return
        try:
            api = apis.get(req["langs"])
            if api is None:
                api = apis[req["langs"]] = tesserocr.PyTessBaseAPI(path=tessdata, lang=req["langs"])
            api.SetPageSegMode(int(req["psm"]))
            api.ClearAdaptiveClassifier()  # a page's result must not depend on the pages read before it
            api.SetImage(Image.fromarray(np.frombuffer(pixels, np.uint8).reshape(req["shape"])))
            _send(out, {}, api.GetTSVText(0).encode())
            api.Clear()
        except Exception as e:
            _send(out, {"error": f"{type(e).__name__}: {e}"}, b"")


if __name__ == "__main__":
    _serve(sys.argv[1])
