"""Run the automatic page-by-page router on the three sample PDFs.

Run with: uv run python demo/run_demo.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import fitz

from parser_router import iter_route_and_parse

SAMPLE_DIR = Path(__file__).resolve().parent / "samples"
SAMPLES = ("invoice_text.pdf", "contract_scanned.pdf", "mixed.pdf")

# Human-readable per-page decision logs go to stderr; the clean report goes
# to stdout so it can be pasted straight into the mentor demo notes.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stderr,
)


def main() -> None:
    for name in SAMPLES:
        path = SAMPLE_DIR / name
        if not path.exists():
            print(f"=== {name} ===\n[missing] run: uv run python demo/generate_samples.py\n")
            continue

        print(f"=== {name} ===")
        with fitz.open(str(path)) as document:
            total = document.page_count
        for page in iter_route_and_parse(str(path)):
            marker = "✅" if page.confidence > 0.85 else "⚠️"
            print(
                f"[Page {page.page_number}/{total}] "
                f"{page.page_type.name:<17} → {page.parser_used:<25} "
                f"(Tier {page.tier}, conf={page.confidence:.2f}) {marker}"
            )
            print(f"    reason: {page.routing_reason}")
        print()


if __name__ == "__main__":
    main()
