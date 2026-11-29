"""Unit tests for page classification and confidence-driven cascade."""

from __future__ import annotations

import io
import logging

import fitz
from PIL import Image

from parser_router import (
    BaseParser,
    NanoOCRParser,
    PageType,
    classify_page,
    count_images,
    route_and_parse,
)


class StubParser(BaseParser):
    def __init__(self, name: str, tier: int, text: str, confidence: float) -> None:
        self.name = name
        self.tier = tier
        self._text = text
        self._confidence = confidence

    def parse(self, page_or_bytes) -> tuple[str, float]:
        return self._text, self._confidence


def _pdf_with_image(tmp_path):
    path = tmp_path / "mixed_image.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(
        fitz.Rect(50, 50, 550, 400), "selectable text " * 40, fontsize=11
    )
    image = Image.new("RGB", (80, 60), (200, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    page.insert_image(fitz.Rect(60, 430, 260, 580), stream=buffer.getvalue())
    document.save(str(path))
    document.close()
    return path


def _pdf(tmp_path, body: str = "portfolio document text " * 30):
    path = tmp_path / "sample.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 700), body, fontsize=11)
    document.save(str(path))
    document.close()
    return path


def test_classify_page_rules(tmp_path):
    path = _pdf(tmp_path)
    with fitz.open(str(path)) as document:
        assert classify_page(document[0]) == PageType.TEXT_ONLY

    blank = tmp_path / "blank.pdf"
    document = fitz.open()
    document.new_page()
    document.save(str(blank))
    document.close()
    with fitz.open(str(blank)) as document:
        assert classify_page(document[0]) == PageType.BLANK


def test_low_confidence_escalates_to_gemini(tmp_path, caplog):
    path = _pdf(tmp_path)
    with caplog.at_level(logging.INFO):
        result = route_and_parse(
            str(path),
            text_parser=StubParser("PyMuPDF", 1, "thin text", 0.40),
            ocr_parser=StubParser("OCRia-nano-1 (LiteParse)", 1, "", 0.0),
            tier2_parsers=[StubParser("Marker", 2, "thin table", 0.50)],
            tier3_parser=StubParser("Gemini-VLM", 3, "VLM transcription", 0.90),
        )

    page = result.pages[0]
    assert page.parser_used == "Gemini-VLM"
    assert page.tier == 3
    assert page.escalated is True
    assert "below 0.75" in caplog.text
    assert "escalating to Gemini-VLM (Tier 3)" in caplog.text


def test_ocria_model_pull_is_skipped_when_bundled():
    """A complete model must not trigger a runtime download on Vercel."""

    class Model:
        name = "ocria-nano"
        complete = True
        path = "/var/task/liteparse_models/ocria-nano"

    class Models:
        def list(self):
            return [Model()]

        def pull(self, spec):  # pragma: no cover - failure would be a regression
            raise AssertionError("pull() must not run for an installed model")

    NanoOCRParser._ensure_model(None, Models())  # type: ignore[arg-type]


def test_inline_images_are_counted():
    """Inline images are missing from get_images() but present in text dicts."""

    class InlineImagePage:
        number = 0

        def get_text(self, mode=None):
            if mode == "dict":
                return {"blocks": [{"type": 0}, {"type": 1}, {"type": 1}]}
            return "selectable text " * 20

        def get_images(self, full=False):
            return []

    page = InlineImagePage()
    assert count_images(page) == 2  # type: ignore[arg-type]
    assert classify_page(page) == PageType.MIXED  # type: ignore[arg-type]


def test_mixed_page_runs_ocr_even_with_confident_text(tmp_path):
    """Image content must not be dropped just because the text layer is rich."""
    path = _pdf_with_image(tmp_path)
    result = route_and_parse(
        str(path),
        text_parser=StubParser("PyMuPDF", 1, "layer text", 1.0),
        ocr_parser=StubParser("OCRia-nano-1 (LiteParse)", 1, "image text", 0.99),
    )

    page = result.pages[0]
    assert page.page_type == PageType.MIXED
    assert "OCRia" in page.parser_used
    assert "layer text" in page.text
    assert "image text" in page.text
    assert "merged text layer + OCR text" in page.routing_reason
