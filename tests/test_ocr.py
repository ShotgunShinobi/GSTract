"""The OCR engine wrapper, on images drawn here."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from gstract.core import ocr, preprocess


def _page(*lines: str) -> np.ndarray:
    img = np.full((60 + 70 * len(lines), 900, 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (30, 70 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def test_reads_words_with_their_boxes():
    toks = preprocess.ocr_tokens(_page("Invoice 4711", "Total 1250.00"), 1, "eng", prepare=False)
    assert [t.text for t in toks] == ["Invoice", "4711", "Total", "1250.00"]
    x0, y0, x1, y1 = toks[0].bbox
    assert 0.02 < x0 < 0.05 and x1 < 0.3 and y1 < 0.5 and toks[0].conf > 0.8


def test_a_result_does_not_depend_on_the_pages_read_before():
    page, other = _page("GSTIN 33AABCT1234F1ZX", "Total 70800.00"), _page("Something else 99")
    first = ocr.read(page, "eng", "6", 60)
    ocr.read(other, "eng", "11", 60)
    assert ocr.read(page, "eng", "6", 60) == first


def test_a_timeout_stops_the_pass_and_the_next_page_still_works():
    big = np.random.default_rng(0).integers(0, 255, (4000, 4000, 3), np.uint8)
    with pytest.raises(ocr.OcrTimeout):
        ocr.read(big, "eng", "11", 0.5)
    assert [w[0] for w in ocr.read(_page("Total 42"), "eng", "6", 60) if w[0].strip()] == ["Total", "42"]


def test_a_failed_pass_is_not_cached(monkeypatch):
    page, real = _page("Total 77"), ocr.read

    def broken(*a):
        raise ocr.OcrTimeout("too slow")

    monkeypatch.setattr(ocr, "read", broken)
    assert preprocess.ocr_tokens(page, 1, "eng", prepare=False) == []
    monkeypatch.setattr(ocr, "read", real)
    assert [t.text for t in preprocess.ocr_tokens(page, 1, "eng", prepare=False)] == ["Total", "77"]


@pytest.mark.skipif(ocr.engine() != "tesserocr", reason="the system tesseract brings its own language data")
def test_missing_language_data_is_a_setup_error(monkeypatch, tmp_path):
    monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_path))
    ocr._installed.cache_clear()
    with pytest.raises(ocr.OcrUnavailable, match="fetch-assets"):
        ocr.read(_page("x"), "eng", "6", 60)
    ocr._installed.cache_clear()
