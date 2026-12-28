"""Fonts and OCR language data for machines without the Linux packages (Windows): `gstract fetch-assets`.

They come from the Debian packages the Linux setup installs, so documents render with the same fonts and OCR
uses the same language models everywhere. Each package is pinned by SHA-256 and unpacked into assets/, inside
the project; nothing is installed on the system.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import httpx

from gstract.settings import settings

MIRRORS = ("https://deb.debian.org/debian/pool/main/",
           "https://snapshot.debian.org/archive/debian/20240601T000000Z/pool/main/")  # keeps old versions

# package path -> (sha256, folder in assets/, files to take)
PACKAGES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "t/tesseract-lang/tesseract-ocr-eng_4.1.0-2_all.deb": (
        "9242d054563262398f8cf41fbd96fcc72f9dde70db16de18539882a6cff74f9d", "tessdata", ("eng.traineddata",)),
    "t/tesseract-lang/tesseract-ocr-hin_4.1.0-2_all.deb": (
        "5a68e8761de9e054e6450c0beab918650e802c03124c816acaf9693d33dabd89", "tessdata", ("hin.traineddata",)),
    "t/tesseract-lang/tesseract-ocr-tam_4.1.0-2_all.deb": (
        "ddb1ada253912afc35f15c134c8570f6a9fae41067c9861e11dc9e16188097bb", "tessdata", ("tam.traineddata",)),
    "f/fonts-dejavu/fonts-dejavu-core_2.37-6_all.deb": (
        "8892669e51aab4dc56682c8e39d8ddb7d70fad83c369344e1e240bf3ca22bb76", "fonts",
        ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf",
         "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf")),
    "f/fonts-noto/fonts-noto-core_20201225-1_all.deb": (
        "58f4f0bb6720f919f92096b3508e1412a0f1544424ade6c5b5bf1eb694dd64ba", "fonts",
        ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "NotoSans-Italic.ttf", "NotoSans-BoldItalic.ttf",
         "NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Bold.ttf", "NotoSansTamil-Regular.ttf",
         "NotoSansTamil-Bold.ttf")),
    "f/fonts-lohit-deva/fonts-lohit-deva_2.95.4-4_all.deb": (
        "7a27455d2494d56e1abde9bf5d2c70fa3ca87e2cb88aca8bab1bee36c5ae271a", "fonts", ("Lohit-Devanagari.ttf",)),
    "f/fonts-lohit-taml/fonts-lohit-taml_2.91.3-2_all.deb": (
        "e3f8f8b3af81f93609e9347b7b9b54d4f22356594150ec4e7f35750c8f7f63a1", "fonts", ("Lohit-Tamil.ttf",)),
    "c/comic-neue/fonts-comic-neue_2.51-4_all.deb": (
        "6f002dc90d62fde01a2b51f333c09dc6c21ffbfc6ca22d05a84cc049b083c826", "fonts",
        ("ComicNeue-Regular.otf", "ComicNeue-Bold.otf", "ComicNeue-Italic.otf", "ComicNeue-BoldItalic.otf")),
}


def fetch_assets() -> Path:
    root = settings().assets_dir
    for path, (sha, folder, files) in PACKAGES.items():
        if all((root / folder / f).exists() for f in files):
            continue
        found = unpack(_download(path, sha), files)
        if missing := set(files) - set(found):
            raise RuntimeError(f"{path} does not contain {sorted(missing)}")
        (root / folder).mkdir(parents=True, exist_ok=True)
        for name, data in found.items():
            tmp = root / folder / f"{name}.tmp"
            tmp.write_bytes(data)
            tmp.replace(root / folder / name)
        print(f"{PurePosixPath(path).name}: {', '.join(sorted(found))}")
    return root


def _download(path: str, sha: str) -> bytes:
    problems = []
    for mirror in MIRRORS:
        try:
            r = httpx.get(mirror + path, follow_redirects=True, timeout=120)
            r.raise_for_status()
        except httpx.HTTPError as e:
            problems.append(f"{mirror}: {e}")
            continue
        if hashlib.sha256(r.content).hexdigest() == sha:
            return r.content
        problems.append(f"{mirror}: wrong checksum")
    raise RuntimeError(f"could not download {path}: " + "; ".join(problems))


def _ar_members(deb: bytes) -> Iterator[tuple[str, bytes]]:
    pos = 8  # after the "!<arch>\n" magic; each member has a 60-byte header and is padded to an even offset
    while pos < len(deb):
        name, size = deb[pos:pos + 16].decode().strip().rstrip("/"), int(deb[pos + 48:pos + 58])
        yield name, deb[pos + 60:pos + 60 + size]
        pos += 60 + size + size % 2


def unpack(deb: bytes, files: tuple[str, ...]) -> dict[str, bytes]:
    """The named files of a .deb, by base name; nothing in the archive decides where they are written."""
    data = next(body for name, body in _ar_members(deb) if name.startswith("data.tar"))
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar:
            name = PurePosixPath(m.name).name
            if m.isfile() and name in files and (f := tar.extractfile(m)):
                out[name] = f.read()
    return out
