"""The project runs on Linux and Windows; these catch what only breaks on one of them."""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gstract.settings import REPO_ROOT


def _text_calls_without_encoding(path: Path) -> list[str]:
    bad = []
    for c in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(c, ast.Call) or any(k.arg == "encoding" for k in c.keywords):
            continue
        method = isinstance(c.func, ast.Attribute)
        name = c.func.attr if method else getattr(c.func, "id", "")
        if name in ("read_text", "write_text"):
            bad.append(f"{path.name}:{c.lineno}")
        elif name == "open" and not (method and ast.unparse(c.func.value) in ("Image", "pdfplumber", "tarfile")):
            args = c.args if method else c.args[1:]
            if not (args and isinstance(args[0], ast.Constant) and "b" in str(args[0].value)):
                bad.append(f"{path.name}:{c.lineno}")
    return bad


def test_text_files_name_their_encoding():
    # Windows defaults to a legacy code page, which garbles Hindi and Tamil text and changes dataset hashes
    files = [p for d in ("gstract", "tests") for p in (REPO_ROOT / d).rglob("*.py")]
    assert files and not [b for p in files for b in _text_calls_without_encoding(p)]


def test_downloaded_fonts_are_the_ones_in_the_pdf(renderer):
    import io
    import re

    import pdfplumber

    from gstract.generator.data import build_invoice

    if not renderer._font_css:
        pytest.skip("fonts come from the system")
    used = set()
    for template in "ABDEG":
        out = renderer.render(build_invoice(5, template, f"font-{template}"))
        with pdfplumber.open(io.BytesIO(out.pdf)) as pdf:
            used |= {re.sub(r"^[A-Z]{6}\+", "", c["fontname"]) for page in pdf.pages for c in page.chars}
    for family in ("DejaVuSans", "NotoSans", "DejaVuSansMono", "DejaVuSerif", "ComicNeue"):
        assert any(name.startswith(family) for name in used), (family, used)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_closing_the_job_kills_what_the_parser_started():
    from gstract.core.proc import python_command
    from gstract.worker.winjob import Job

    exe, env = python_command()
    code = ("import subprocess, sys; sys.stdin.readline(); "
            "subprocess.Popen([sys.executable, '-c', 'import time; print(1, flush=True); time.sleep(60)']).wait()")
    proc = subprocess.Popen([exe, "-c", code], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    job = Job(memory_mb=512, cpu_s=30)
    job.add(int(proc._handle))
    proc.stdin.write(b"go\n")
    proc.stdin.flush()
    assert proc.stdout.readline().strip() == b"1"  # the grandchild runs and holds the pipe open
    t0 = time.monotonic()
    job.close()
    assert proc.stdout.read() == b"" and time.monotonic() - t0 < 10  # the pipe closes only when it is dead too
    proc.wait(10)
