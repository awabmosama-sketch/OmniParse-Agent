"""Automatic, page-by-page parser routing for OmniParse Agent.

Users never choose a parser.  Each PDF page is classified from its own text /
image layers and routed to the cheapest parser that can handle it.  Low
confidence results automatically cascade up the tier ladder:

    Tier 1  PyMuPDF (selectable text)  |  OCRia-nano-1 via LiteParse (scans)
    Tier 2  Marker / Docling (complex tables, layout)  [interface stubs]
    Tier 3  Gemini VLM (handwriting, charts, very complex tables)

The public entry points are :func:`route_and_parse` (returns a
:class:`DocumentResult`) and :func:`iter_route_and_parse` (yields each
:class:`PageResult` as soon as it is ready, for live UI updates).
"""

from __future__ import annotations

import importlib
import io
import logging
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

#: A result scoring above this value is accepted; no escalation.
ACCEPT_CONFIDENCE = 0.85
#: A result scoring below this value is escalated immediately.
ESCALATE_CONFIDENCE = 0.75
#: Documented placeholder used only when an OCR engine exposes no confidence.
DEFAULT_OCR_CONFIDENCE = 0.85

PageCallback = Callable[["PageResult"], None]


class PageType(str, Enum):
    TEXT_ONLY = "text_only"
    IMAGE_WITH_TEXT = "image_with_text"
    BLANK = "blank"
    MIXED = "mixed"


@dataclass
class PageResult:
    page_number: int
    page_type: PageType
    parser_used: str
    tier: int
    confidence: float
    text: str
    routing_reason: str
    escalated: bool = False


@dataclass
class DocumentResult:
    file_name: str
    pages: list[PageResult] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        """All accepted page texts, joined with explicit page markers."""
        return "\n\n".join(
            f"[Page {page.page_number}]\n{page.text}"
            for page in self.pages
            if page.text
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation used by the FastAPI status endpoint."""
        return asdict(self)


class BaseParser(ABC):
    """Pluggable parser interface."""

    name: str = "BaseParser"
    tier: int = 0

    @abstractmethod
    def parse(self, page_or_bytes: Any) -> tuple[str, float]:
        """Return ``(extracted_text, confidence_between_0_and_1)``."""


def count_images(page: fitz.Page) -> int:
    """Count visible images on a page, including inline images.

    ``page.get_images()`` only lists image XObjects in the resource table.
    Images embedded with PDF inline-image operators (common in exports from
    Word, reportlab, LaTeX, etc.) are invisible to it. ``get_text("dict")``
    describes what is actually drawn, including inline images, so take the
    larger of the two counts.
    """
    count = len(page.get_images(full=True))
    try:
        blocks = page.get_text("dict").get("blocks", [])
        drawn_images = sum(1 for block in blocks if block.get("type") == 1)
        count = max(count, drawn_images)
    except Exception as exc:  # pragma: no cover - defensive for odd PDFs
        logger.debug("Could not inspect image blocks for page %s: %s", _page_label(page), exc)
    return count


def classify_page(page: fitz.Page, image_count: int | None = None) -> PageType:
    """Classify a PDF page from its own text and image layers."""
    text_len = len(page.get_text().strip())
    if image_count is None:
        image_count = count_images(page)

    if text_len > 100 and image_count == 0:
        return PageType.TEXT_ONLY
    if text_len < 100 and image_count > 0:
        return PageType.IMAGE_WITH_TEXT
    if text_len < 100 and image_count == 0:
        return PageType.BLANK
    return PageType.MIXED


def _page_to_png_bytes(page: fitz.Page) -> bytes:
    """Render a fitz page at 2x so small scan text stays legible to OCR."""
    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    return pixmap.tobytes("png")


def _page_label(page_or_bytes: Any) -> str:
    if isinstance(page_or_bytes, fitz.Page):
        return str(page_or_bytes.number + 1)
    return "unknown"


class PyMuPDFParser(BaseParser):
    """Tier 1: free, instant extraction from the PDF text layer."""

    name = "PyMuPDF"
    tier = 1

    def parse(self, page_or_bytes: Any) -> tuple[str, float]:
        if not isinstance(page_or_bytes, fitz.Page):
            raise TypeError("PyMuPDFParser expects a fitz.Page instance.")
        text = page_or_bytes.get_text().strip()
        return text, min(1.0, len(text) / 500)


class NanoOCRParser(BaseParser):
    """Tier 1: the real OCRia-nano-1 model pipeline, hosted by LiteParse.

    OCRia-nano-1 is *not* a standalone pip package.  LiteParse ships the
    ONNX model pipeline and exposes it via ``ocr_backend="ocria-nano"``.
    Weights are downloaded once with ``models.pull("ocria-nano")`` and are
    verified by LiteParse (sha256).  Nothing is silently swapped: if the
    model cannot be pulled we raise, and if LiteParse itself is missing we
    emit a loud warning before using the demo-only Tesseract fallback.
    """

    name = "OCRia-nano-1 (LiteParse)"
    tier = 1

    def __init__(self, autopull: bool = True) -> None:
        self.backend = "ocria-nano"
        self._lite_parser: Any = None

        try:
            liteparse = importlib.import_module("liteparse")
            # liteparse uses a lazy module __getattr__: `models` must be
            # imported explicitly (the documented `from liteparse import models`).
            models = importlib.import_module("liteparse.models")
        except ImportError:
            logger.warning(
                "⚠️ LiteParse not found. OCRia-nano-1 is NOT being used. "
                "Falling back to Tesseract for demo purposes only. "
                "Install with: pip install liteparse && lit models pull ocria-nano"
            )
            self.backend = "tesseract-fallback"
            return

        if autopull:
            self._ensure_model(models)
        self._lite_parser = liteparse.LiteParse(
            ocr_backend="ocria-nano",
            output_format="json",  # per-item confidence is available here
            quiet=True,
        )
        logger.info("OCR backend ready: real OCRia-nano-1 via LiteParse.")

    def _ensure_model(self, models: Any) -> None:
        # `models.pull()` contacts the model registry even when the package is
        # already present (we measured ~32 s). On Vercel the weights are pulled
        # at BUILD time into LITEPARSE_MODEL_DIR, so skip the network entirely
        # when a complete copy is available at runtime.
        for model in models.list():
            if model.name == "ocria-nano" and model.complete:
                logger.debug("OCRia-nano-1 model already installed at %s", model.path)
                return

        try:
            models.pull("ocria-nano")
            installed = {
                model.name for model in models.list() if model.complete
            }
            if "ocria-nano" not in installed:
                raise RuntimeError("ocria-nano missing or incomplete after pull")
        except Exception as exc:
            logger.critical(
                "CRITICAL: OCRia-nano-1 (LiteParse) model download failed: %s", exc
            )
            raise RuntimeError(
                "OCRia-nano-1 (LiteParse) model download failed. The weights must "
                "be installed before OCR runs. Locally: `uv run lit models pull "
                "ocria-nano`. On Vercel the build command pulls them into "
                "LITEPARSE_MODEL_DIR; check the build log and that directory."
            ) from exc

    def parse(self, page_or_bytes: Any) -> tuple[str, float]:
        payload = (
            _page_to_png_bytes(page_or_bytes)
            if isinstance(page_or_bytes, fitz.Page)
            else page_or_bytes
        )

        if self._lite_parser is None:
            return self._parse_with_tesseract(payload, page_or_bytes)

        result = self._lite_parser.parse(payload)
        texts: list[str] = []
        confidences: list[float] = []
        for parsed_page in result.pages:
            texts.append(parsed_page.text)
            for item in parsed_page.text_items:
                if item.confidence is not None:
                    confidences.append(float(item.confidence))

        text = "\n".join(part for part in texts if part).strip()
        if confidences:
            confidence = sum(confidences) / len(confidences)
        else:
            confidence = DEFAULT_OCR_CONFIDENCE
            logger.debug(
                "No per-item confidence found for page %s — returning default 0.85.",
                _page_label(page_or_bytes),
            )
        return text, confidence

    def _parse_with_tesseract(
        self, payload: bytes, page_or_bytes: Any
    ) -> tuple[str, float]:
        """Loud, demo-only fallback. Reached only if LiteParse is absent."""
        try:
            pytesseract = importlib.import_module("pytesseract")
            pillow = importlib.import_module("PIL.Image")
        except ImportError as exc:
            raise RuntimeError(
                "LiteParse is unavailable and no OCR fallback is installed. "
                "Install LiteParse with `uv sync` and then run "
                "`uv run lit models pull ocria-nano`."
            ) from exc

        image = pillow.open(io.BytesIO(payload))
        data = pytesseract.image_to_data(
            image, output_type=pytesseract.Output.DICT
        )
        text = " ".join(
            word for word in data.get("text", []) if str(word).strip()
        ).strip()
        confidences = [
            float(value) / 100
            for value in data.get("conf", [])
            if str(value) not in {"", "-1"}
        ]
        confidence = (
            sum(confidences) / len(confidences)
            if confidences
            else DEFAULT_OCR_CONFIDENCE
        )
        if not confidences:
            logger.debug(
                "No per-item confidence found for page %s — returning default 0.85.",
                _page_label(page_or_bytes),
            )
        return text, confidence


@lru_cache(maxsize=1)
def get_default_ocr_parser() -> NanoOCRParser:
    """Share one LiteParse/OCRia-nano-1 engine across all pages."""
    return NanoOCRParser()


class MarkerParser(BaseParser):
    """Tier 2 placeholder. TODO: wire in `marker` for complex tables/layout."""

    name = "Marker"
    tier = 2

    def parse(self, page_or_bytes: Any) -> tuple[str, float]:
        raise NotImplementedError(
            "TODO: wire MarkerParser into the cascade for complex tables."
        )


class DoclingParser(BaseParser):
    """Tier 2 placeholder. TODO: wire in `docling` for multi-column layout."""

    name = "Docling"
    tier = 2

    def parse(self, page_or_bytes: Any) -> tuple[str, float]:
        raise NotImplementedError(
            "TODO: wire DoclingParser into the cascade for merged cells."
        )


class GeminiVLMParser(BaseParser):
    """Tier 3: reuses the existing Gemini multimodal call in ``main.py``."""

    name = "Gemini-VLM"
    tier = 3

    def __init__(self, caller: Callable[[str, str], str] | None = None) -> None:
        self._caller = caller

    def parse(self, page_or_bytes: Any) -> tuple[str, float]:
        caller = self._caller
        if caller is None:
            # Lazy import avoids requiring an API key just to import this module.
            from main import DataTransferLayer

            caller = DataTransferLayer().parse_via_multimodal_sdk

        temporary_path: str | None = None
        try:
            if isinstance(page_or_bytes, fitz.Page):
                single_page = fitz.open()
                target = single_page.new_page(
                    width=page_or_bytes.rect.width,
                    height=page_or_bytes.rect.height,
                )
                target.show_pdf_page(
                    target.rect, page_or_bytes.parent, page_or_bytes.number
                )
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf", delete=False
                ) as handle:
                    temporary_path = handle.name
                single_page.save(temporary_path)
                single_page.close()
                source = temporary_path
            elif isinstance(page_or_bytes, bytes):
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf", delete=False
                ) as handle:
                    handle.write(page_or_bytes)
                    temporary_path = handle.name
                source = temporary_path
            else:
                source = str(page_or_bytes)

            text = caller(
                source,
                "Transcribe this page exactly, including handwriting, charts "
                "and any complex tables. Preserve layout in plain text.",
            )
            # Gemini does not expose a numeric confidence. 0.90 is a documented
            # assumption: the VLM is the final escalation step.
            return text.strip(), 0.90
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.remove(temporary_path)


def _next_target(
    position: int,
    tier1_chain: list[BaseParser],
    tier2_parsers: list[BaseParser],
    tier3_parser: BaseParser,
) -> tuple[str, int]:
    """Name the parser and tier that will handle the escalation."""
    if position + 1 < len(tier1_chain):
        parser = tier1_chain[position + 1]
        return parser.name, parser.tier
    if tier2_parsers:
        parser = tier2_parsers[0]
        return parser.name, parser.tier
    return tier3_parser.name, tier3_parser.tier


def _looks_like_broken_tables(text: str) -> bool:
    """Cheap heuristic for collapsed table pipes / empty cell rows."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pipe_rows = [line for line in lines if "|" in line]
    if not pipe_rows:
        return False
    empty_cells = sum(1 for line in pipe_rows if "||" in line)
    return empty_cells > len(pipe_rows) / 2


def _log(
    index: int,
    total: int,
    page_type: PageType,
    parser: BaseParser | None,
    confidence: float,
    status: str,
) -> None:
    parser_name = parser.name if parser else "Skipped"
    tier = parser.tier if parser else 0
    logger.info(
        "[Page %d/%d] %s → %s (Tier %d, conf=%.2f) %s",
        index,
        total,
        page_type.name,
        parser_name,
        tier,
        confidence,
        status,
    )


def _parse_page(
    index: int,
    total: int,
    page: fitz.Page,
    text_parser: BaseParser,
    ocr_parser: BaseParser,
    tier2_parsers: list[BaseParser],
    tier3_parser: BaseParser,
) -> PageResult:
    image_count = count_images(page)
    page_type = classify_page(page, image_count)
    signals = (
        f"{page_type.value} ({len(page.get_text().strip())} chars, "
        f"{image_count} images)"
    )

    if page_type == PageType.BLANK:
        reason = f"{signals} → no text and no images — blank page."
        _log(index, total, page_type, None, 1.0, "⏭️ skipped")
        return PageResult(
            page_number=index,
            page_type=page_type,
            parser_used="Skipped",
            tier=0,
            confidence=1.0,
            text="",
            routing_reason=reason,
        )

    if page_type == PageType.TEXT_ONLY:
        tier1_chain = [text_parser]
    elif page_type == PageType.IMAGE_WITH_TEXT:
        tier1_chain = [ocr_parser]
    else:  # MIXED: try the free text layer first, then OCR if text is thin
        tier1_chain = [text_parser, ocr_parser]

    reasons: list[str] = [signals]
    best: tuple[BaseParser, str, float] | None = None
    # A page with both a text layer and visible images must not be accepted on
    # text alone — that silently drops everything inside the images.
    pending_text: str | None = None

    for position, parser in enumerate(tier1_chain):
        next_name, next_tier = _next_target(
            position, tier1_chain, tier2_parsers, tier3_parser
        )
        try:
            text, confidence = parser.parse(page)
        except Exception as exc:
            reasons.append(f"{parser.name} unavailable ({exc})")
            logger.warning(
                "[Page %d/%d] %s → %s (Tier %d) ⚠️ parser failed: %s",
                index,
                total,
                page_type.name,
                parser.name,
                parser.tier,
                exc,
            )
            continue

        best = (parser, text, confidence)

        if page_type == PageType.MIXED and parser is text_parser and image_count > 0:
            pending_text = text
            reasons.append(
                f"{parser.name} (conf={confidence:.2f}) kept, but page has "
                f"{image_count} image(s) — running OCR too"
            )
            continue

        if pending_text is not None and parser is ocr_parser:
            text = "\n".join(
                part for part in (pending_text, text) if part.strip()
            )
            pending_text = None
            reasons.append("merged text layer + OCR text")

        if confidence > ACCEPT_CONFIDENCE and not _looks_like_broken_tables(text):
            reasons.append(
                f"{parser.name} (conf={confidence:.2f}) ✅ accepted"
            )
            _log(index, total, page_type, parser, confidence, "✅ accepted")
            return PageResult(
                page_number=index,
                page_type=page_type,
                parser_used=parser.name,
                tier=parser.tier,
                confidence=confidence,
                text=text,
                routing_reason=" | ".join(reasons),
                escalated=parser is not tier1_chain[0],
            )

        if confidence < ESCALATE_CONFIDENCE:
            reasons.append(
                f"{parser.name} (conf={confidence:.2f}) ⚠️ below 0.75 → "
                f"escalating to {next_name} (Tier {next_tier})"
            )
            logger.info(
                "[Page %d/%d] %s → %s (Tier %d, conf=%.2f) "
                "⚠️ below 0.75 → escalating to %s (Tier %d)",
                index,
                total,
                page_type.name,
                parser.name,
                parser.tier,
                confidence,
                next_name,
                next_tier,
            )
        else:
            reasons.append(
                f"{parser.name} (conf={confidence:.2f}) ⚠️ below acceptance "
                f"threshold {ACCEPT_CONFIDENCE:.2f} → escalating to "
                f"{next_name} (Tier {next_tier})"
            )
            logger.info(
                "[Page %d/%d] %s → %s (Tier %d, conf=%.2f) "
                "⚠️ below 0.85 acceptance threshold → escalating to %s (Tier %d)",
                index,
                total,
                page_type.name,
                parser.name,
                parser.tier,
                confidence,
                next_name,
                next_tier,
            )
        if _looks_like_broken_tables(text):
            reasons.append("tables look broken")

    for parser in tier2_parsers:
        try:
            text, confidence = parser.parse(page)
        except NotImplementedError as exc:
            reasons.append(f"{parser.name} not wired yet ({exc})")
            logger.info(
                "[Page %d/%d] Tier 2 %s not available yet → escalating to Tier 3",
                index,
                total,
                parser.name,
            )
            continue
        except Exception as exc:
            reasons.append(f"{parser.name} unavailable ({exc})")
            logger.warning(
                "[Page %d/%d] Tier 2 %s failed: %s", index, total, parser.name, exc
            )
            continue

        best = (parser, text, confidence)
        reasons.append(f"{parser.name} (conf={confidence:.2f})")
        if confidence > ACCEPT_CONFIDENCE:
            _log(index, total, page_type, parser, confidence, "✅ accepted")
            return PageResult(
                page_number=index,
                page_type=page_type,
                parser_used=parser.name,
                tier=parser.tier,
                confidence=confidence,
                text=text,
                routing_reason=" | ".join(reasons),
                escalated=True,
            )
        reasons.append(
            f"{parser.name} (conf={confidence:.2f}) below threshold → "
            f"escalating to {tier3_parser.name} (Tier {tier3_parser.tier})"
        )
        logger.info(
            "[Page %d/%d] %s → %s (Tier %d, conf=%.2f) "
            "⚠️ below 0.85 → escalating to %s (Tier %d)",
            index,
            total,
            page_type.name,
            parser.name,
            parser.tier,
            confidence,
            tier3_parser.name,
            tier3_parser.tier,
        )

    try:
        text, confidence = tier3_parser.parse(page)
    except Exception as exc:
        reasons.append(f"Gemini-VLM unavailable ({exc})")
        logger.warning(
            "[Page %d/%d] Tier 3 Gemini-VLM failed: %s", index, total, exc
        )
    else:
        best = (tier3_parser, text, confidence)
        reasons.append(f"Gemini-VLM (conf={confidence:.2f}) ✅ accepted")
        _log(index, total, page_type, tier3_parser, confidence, "✅ accepted")
        return PageResult(
            page_number=index,
            page_type=page_type,
            parser_used=tier3_parser.name,
            tier=tier3_parser.tier,
            confidence=confidence,
            text=text,
            routing_reason=" | ".join(reasons),
            escalated=True,
        )

    if best is not None:
        parser, text, confidence = best
        reasons.append("higher tiers unavailable — using best Tier 1 result")
        return PageResult(
            page_number=index,
            page_type=page_type,
            parser_used=parser.name,
            tier=parser.tier,
            confidence=confidence,
            text=text,
            routing_reason=" | ".join(reasons),
            escalated=True,
        )

    reasons.append("no parser produced a result")
    return PageResult(
        page_number=index,
        page_type=page_type,
        parser_used="Skipped",
        tier=0,
        confidence=0.0,
        text="",
        routing_reason=" | ".join(reasons),
    )


def iter_route_and_parse(
    pdf_path: str,
    *,
    on_page: PageCallback | None = None,
    text_parser: BaseParser | None = None,
    ocr_parser: BaseParser | None = None,
    tier2_parsers: list[BaseParser] | None = None,
    tier3_parser: BaseParser | None = None,
) -> Iterator[PageResult]:
    """Yield one :class:`PageResult` per page, as soon as it is ready."""
    text_parser = text_parser or PyMuPDFParser()
    ocr_parser = ocr_parser or get_default_ocr_parser()
    tier2_parsers = tier2_parsers if tier2_parsers is not None else [
        MarkerParser(),
        DoclingParser(),
    ]
    tier3_parser = tier3_parser or GeminiVLMParser()

    with fitz.open(pdf_path) as document:
        total = document.page_count
        for index, page in enumerate(document, start=1):
            result = _parse_page(
                index, total, page, text_parser, ocr_parser,
                tier2_parsers, tier3_parser,
            )
            if on_page is not None:
                on_page(result)
            yield result


def route_and_parse(
    pdf_path: str,
    *,
    on_page: PageCallback | None = None,
    text_parser: BaseParser | None = None,
    ocr_parser: BaseParser | None = None,
    tier2_parsers: list[BaseParser] | None = None,
    tier3_parser: BaseParser | None = None,
) -> DocumentResult:
    """Parse a PDF page-by-page and return the full :class:`DocumentResult`."""
    results = list(
        iter_route_and_parse(
            pdf_path,
            on_page=on_page,
            text_parser=text_parser,
            ocr_parser=ocr_parser,
            tier2_parsers=tier2_parsers,
            tier3_parser=tier3_parser,
        )
    )
    return DocumentResult(file_name=Path(pdf_path).name, pages=results)
