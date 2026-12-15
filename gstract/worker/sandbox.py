"""Parse an untrusted upload in a child process with memory, CPU, file-size and wall-clock limits.

The child only turns the file into a DocumentBundle (PDF parsing, rasterising, OCR). It writes the bundle
as .npz + JSON; the parent reads it back without pickle. Model calls happen in the parent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from gstract.core.bundle import DocumentBundle, load_bundle
from gstract.settings import settings


class SandboxError(RuntimeError):
    pass


def _limits(memory_mb: int, cpu_s: int):
    def apply() -> None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()

    return apply


def parse_in_sandbox(path: str, document_id: str, filename: str = "", ocr_langs: str | None = None,
                     previews: str | None = None) -> DocumentBundle:
    s = settings()
    with tempfile.TemporaryDirectory(prefix="gstract-parse-") as out:
        env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_TOKEN", "_SECRET"))}
        env.update({"OMP_THREAD_LIMIT": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        args = json.dumps({"path": path, "out": out, "document_id": document_id, "filename": filename,
                           "ocr_langs": ocr_langs, "previews": previews})
        try:
            proc = subprocess.run([sys.executable, "-m", "gstract.worker.sandbox", args], env=env,
                                  capture_output=True, text=True, timeout=s.parse_timeout_s,
                                  preexec_fn=_limits(s.parse_memory_mb, s.parse_timeout_s))
        except subprocess.TimeoutExpired as e:
            raise SandboxError(f"parsing took longer than {s.parse_timeout_s}s") from e
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            raise SandboxError(f"parsing failed: {tail[0][:300]}")
        return load_bundle(out)


def _main(argv: list[str]) -> int:
    from gstract.core.bundle import save_bundle
    from gstract.core.preprocess import IngestError, IngestOptions, load_bytes

    a = json.loads(argv[0])
    opts = IngestOptions.from_settings()
    if a.get("ocr_langs"):
        opts.ocr_langs = a["ocr_langs"]
    try:
        bundle = load_bytes(Path(a["path"]).read_bytes(), a["filename"], opts, a["document_id"])
    except IngestError as e:
        print(f"IngestError: {e}", file=sys.stderr)
        return 3
    save_bundle(bundle, a["out"])
    if a.get("previews"):
        _previews(Path(a["path"]), Path(a["previews"]))
    return 0


def _previews(src: Path, out: Path, dpi: int = 110) -> None:
    """Page images of the original upload for the review UI (evidence boxes are fractions of these)."""
    from PIL import Image, ImageOps

    out.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    if data[:4] == b"%PDF" or b"%PDF" in data[:1024]:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(data)
        for i in range(len(doc)):
            doc[i].render(scale=dpi / 72).to_pil().convert("RGB").save(out / f"page-{i + 1}.png", optimize=True)
        return
    im = Image.open(src)
    for i in range(getattr(im, "n_frames", 1)):
        im.seek(i)
        page = ImageOps.exif_transpose(im.convert("RGB"))
        page.thumbnail((1400, 1400))
        page.save(out / f"page-{i + 1}.png", optimize=True)


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
