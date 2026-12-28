"""The project runs on Linux and Windows; these catch what only breaks on one of them."""

from __future__ import annotations

import ast
from pathlib import Path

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
        elif name == "open" and not (method and ast.unparse(c.func.value) in ("Image", "pdfplumber")):
            args = c.args if method else c.args[1:]
            if not (args and isinstance(args[0], ast.Constant) and "b" in str(args[0].value)):
                bad.append(f"{path.name}:{c.lineno}")
    return bad


def test_text_files_name_their_encoding():
    # Windows defaults to a legacy code page, which garbles Hindi and Tamil text and changes dataset hashes
    files = [p for d in ("gstract", "tests") for p in (REPO_ROOT / d).rglob("*.py")]
    assert files and not [b for p in files for b in _text_calls_without_encoding(p)]
