"""Generate the three sample PDFs used in the mentor demo.

Run with: uv run python demo/generate_samples.py
"""

from __future__ import annotations

import io
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

SAMPLE_DIR = Path(__file__).resolve().parent / "samples"

INVOICE_LINES = [
    "ABDION SUPPLY CO.  -  INVOICE",
    "Bill to: Rana Zeeshan, 12 Tech Street, Lahore, Pakistan",
    "Invoice number: INV-2026-1142     Date: 28 November 2026",
    "------------------------------------------------------------",
    "Item 01   A4 Copy Paper (5 reams)               PKR  3,250.00",
    "Item 02   Laser Toner Cartridge                  PKR  8,900.00",
    "Item 03   Notebook Set (12 units)                PKR  2,400.00",
    "Item 04   Desk Organizer                         PKR  1,750.00",
    "------------------------------------------------------------",
    "Subtotal: PKR 16,300.00   Sales tax (17%): PKR 2,771.00",
    "Total due: PKR 19,071.00   Payment terms: Net 14 days",
    "Please remit to Abdion Supply Co., Bank Account PK36-ABCD-0001.",
    "This invoice was generated as selectable text for the routing demo.",
]

CONTRACT_LINES = [
    "SERVICE AGREEMENT",
    "",
    "This Service Agreement is entered into between Abdion Document",
    "Parsing Services and the undersigned client on 28 November 2026.",
    "",
    "1. SCOPE OF WORK",
    "The provider shall deliver document parsing, indexing and related",
    "technical services as described in the attached schedule of work.",
    "",
    "2. TERMS AND PAYMENT",
    "The client shall pay all undisputed invoices within fourteen days.",
    "Late amounts may accrue interest at the rate permitted by law.",
    "",
    "3. CONFIDENTIALITY",
    "Each party shall protect confidential information using reasonable",
    "care and shall not disclose it to any unauthorised third party.",
    "",
    "4. GOVERNING LAW",
    "This agreement is governed by the laws of the agreed jurisdiction.",
    "",
    "Signed: ______________________     Date: ______________________",
]


def _text_pdf(path: Path, lines: list[str], title: str) -> None:
    pdf = canvas.Canvas(str(path), pagesize=letter)
    pdf.setTitle(title)
    y = 750
    for line in lines:
        pdf.setFont("Helvetica-Bold" if "INVOICE" in line else "Helvetica", 11)
        pdf.drawString(55, y, line)
        y -= 28
    pdf.showPage()
    pdf.save()


def _font(size: int):
    for name in ("arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _scanned_pdf(path: Path) -> None:
    """Render contract text to an image, then embed it (no text layer)."""
    image = Image.new("RGB", (1400, 1800), "white")
    draw = ImageDraw.Draw(image)
    font = _font(30)
    bold = _font(38)
    y = 100
    for index, line in enumerate(CONTRACT_LINES):
        draw.text((100, y), line, fill=(15, 15, 18), font=bold if index == 0 else font)
        y += 62

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=buffer.getvalue())
    document.save(str(path))
    document.close()


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    invoice = SAMPLE_DIR / "invoice_text.pdf"
    scanned = SAMPLE_DIR / "contract_scanned.pdf"
    mixed = SAMPLE_DIR / "mixed.pdf"
    temp_page3 = SAMPLE_DIR / "_page3_text.pdf"

    _text_pdf(invoice, INVOICE_LINES, "Text-only invoice")
    _scanned_pdf(scanned)
    _text_pdf(
        temp_page3,
        [
            "ABDION SUPPLY CO.  -  INVOICE (PAGE 3)",
            "Bill to: Abdion Engineering Department, Lahore",
            "Invoice number: INV-2026-1143     Date: 28 November 2026",
            "Item 01   Premium Binding Covers              PKR  1,200.00",
            "Item 02   Lamination Film Roll                  PKR  4,600.00",
            "Item 03   Shipping and handling                  PKR    950.00",
            "Total due: PKR 6,750.00   Payment terms: Net 14 days",
            "This is the third page of the mixed routing sample document.",
        ],
        "Text-only third page",
    )

    combined = fitz.open()
    combined.insert_pdf(fitz.open(str(invoice)))
    combined.insert_pdf(fitz.open(str(scanned)))
    combined.insert_pdf(fitz.open(str(temp_page3)))
    combined.save(str(mixed))
    combined.close()
    temp_page3.unlink()

    for path in (invoice, scanned, mixed):
        with fitz.open(str(path)) as document:
            pages = document.page_count
        print(f"Created {path.relative_to(SAMPLE_DIR.parent.parent)} ({pages} page(s))")


if __name__ == "__main__":
    main()
