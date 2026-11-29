# 🤖 OmniParse Agent

## 📝 Project Description

OmniParse Agent is a multimodal document pipeline that **routes every PDF page to the right parser automatically**. Users upload a file and receive text — they never choose between PyMuPDF, OCRia-nano-1, Marker/Docling, or Gemini. The system inspects each page's text layer and image layer, picks the cheapest parser that can handle it, and escalates quietly when confidence is low.

It keeps the original Gemini multimodal support for images, audio, DOCX and other formats, plus intent-based extraction for links, contacts and portfolio sections.

## 🚀 Key Features

* **🧭 File-based routing:** no parser dropdown. The system decides per page.
* **📄 Page-by-page parsing:** a mixed PDF can use PyMuPDF on page 1, OCRia-nano-1 on page 2, and PyMuPDF again on page 3.
* **⚡ Tier 1 OCR:** real **OCRia-nano-1** (8.1M params, CPU, ~426 ms/page) hosted by LiteParse.
* **🪜 3-tier + cascade:** cheap parsers first; low confidence or broken tables escalate to Tier 2/3 with no user-visible retry.
* **📊 Live Parser Status panel:** the FastAPI UI shows parser, tier, confidence and routing reason for every page while parsing runs.
* **🧠 Gemini preserved:** images, audio and the final VLM escalation still use the existing `google-genai` path.
* **🎯 Intent extraction:** links, contact info and portfolio sections.
* **🛡️ Security-first:** no API keys in source; `.env`, `secret.py` and `config.json` are gitignored.

## 🛠️ Prerequisites

* Python **3.12+** (a `.python-version` file pins 3.12 for repeatable local runs)
* [uv](https://docs.astral.sh/uv/) — `irm https://astral.sh/uv/install.ps1 | iex` on Windows
* Optional: `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/) for image/audio and Tier 3 escalation

## 📦 Installation

```bash
git clone https://github.com/awabmosama-sketch/OmniParse-Agent.git
cd OmniParse-Agent

uv sync
uv run python app.py
```

That is the complete bootstrap — `uv sync` installs the lean runtime set (FastAPI, PyMuPDF, LiteParse/OCRia-nano-1, web parsers) and dev tools from `uv.lock`.

Heavy local-only features are opt-in:

```bash
uv sync --extra full   # + Docling, Pandas/Polars, reportlab (demo PDFs)
```

This split is deliberate: Vercel installs only the default dependency set, which keeps the function bundle well under its 500 MB limit. Without the `full` extra, large DOCX files fall back to mammoth and CSV parsing uses a stdlib reader.

> `requirements.txt` mirrors the lean runtime set for pip-based tools and Vercel. Prefer `uv sync` / `uv add` locally.

### Why uv?

* **Fast:** Rust-based resolver and installer; this project's lockfile installs in one command.
* **Reproducible:** `uv.lock` pins the exact dependency graph on every machine.
* **One-command bootstrap:** `uv sync` creates the virtualenv, installs the project editable, and prepares dev tools. No manual `venv` activation needed — prefix commands with `uv run`.

## ⚙️ Configuration

No API keys are stored in source code. Set the key in your shell before running the app:

```powershell
$env:GEMINI_API_KEY = "your_api_key_here"
uv run python app.py
```

Other useful `uv run` variants:

```powershell
uv run pytest -q                       # run tests
uv run lit models list                 # list installed LiteParse model packages
uv run python -c "from main import PortfolioAgentRouter; print('ok')"
```

Image detection counts **drawn image blocks** from `get_text("dict")` as well as image XObjects, so inline images are not missed. A page with both text and images always runs OCR and merges both outputs — rich selectable text never causes image content to be skipped.

Locally, the OCRia-nano-1 model weights are downloaded on first use by `NanoOCRParser` (and verified by LiteParse); on Vercel they are pulled at build time. To pull them ahead of time locally:

```bash
uv run lit models pull ocria-nano
```

## 🧭 Architecture — 3 tiers + cascade

```text
                         Uploaded file
                               │
                   ┌───────────┴───────────┐
                   │  PDF?                 │
                   │                       │
             YES ──┘                       └── NO → existing routes
                   │                                (images/audio/DOCX/
        page-by-page classifier                     CSV/HTML/MD → Gemini
        (fitz text_len / drawn image blocks)        or native parsers)
                   │
     ┌─────────────┼──────────────┬──────────────────┐
     │             │              │                  │
 TEXT_ONLY   IMAGE_WITH_TEXT    BLANK             MIXED
 (text>100,  (text<100,        (no text,         (some text
  images=0)   images>0)         no images)        + images)
     │             │              │                  │
 PyMuPDF      OCRia-nano-1     Skipped       PyMuPDF + OCRia
 (Tier 1)     via LiteParse                  (always merge when images)
     │             │                              │
     └─────────────┴──────────────┬───────────────┘
                                  │ confidence check
                   ┌──────────────┴──────────────┐
                   │ conf > 0.85 → accept ✅     │
                   │ conf < 0.75 or broken       │
                   │ tables → escalate ⚠️        │
                   └──────────────┬──────────────┘
                                  ▼
                  Tier 2: Marker / Docling
                  (complex tables, merged cells)
                                  │
                         still low confidence?
                                  ▼
                  Tier 3: Gemini-VLM (existing SDK)
                  (handwriting, charts, complex tables)
```

Acceptance rule: `confidence > 0.85` stops the cascade; `confidence < 0.75` or broken-looking tables escalate automatically. The user never sees a retry.

## 🧩 How OCRia-nano-1 is integrated (via LiteParse)

OCRia-nano-1 is **not** a standalone pip package. It ships as an ONNX model pipeline inside [LiteParse](https://pypi.org/project/liteparse/), with weights published on [Hugging Face](https://huggingface.co/llamaindex/OCRia-nano-1) under a modified OpenRAIL license.

`NanoOCRParser` in `parser_router.py`:

1. imports `liteparse` and `liteparse.models`;
2. calls `models.pull("ocria-nano")` once (sha256-verified weights + ONNX Runtime);
3. constructs `LiteParse(ocr_backend="ocria-nano", output_format="json", quiet=True)`;
4. renders each scanned page to PNG bytes with PyMuPDF and calls `LiteParse.parse(...)`;
5. averages `TextItem.confidence` for the page; if absent, logs a debug message and returns `0.85`.

If the model pull fails, the parser logs a **CRITICAL** error and raises a `RuntimeError` with the manual recovery command — it does **not** silently use another OCR engine. Only if LiteParse itself is not installed does it emit a loud warning and try a Tesseract fallback for demo purposes.

Verify the real backend before recording the demo:

```bash
uv run lit models list
uv run python -c "from liteparse import LiteParse, models; models.pull('ocria-nano'); print('OCRia-nano-1 model ready')"
```

Expected output (paths differ per machine):

```text
ocria-nano@1.0.0  47.8 MB  C:\Users\<you>\AppData\Local\liteparse\models\ocria-nano
...
OCRia-nano-1 model ready
```

## 💻 Usage

### Keep the existing public API

```python
from main import PortfolioAgentRouter

agent = PortfolioAgentRouter()
result = agent.route_query("resume.pdf", "Find the contact email and phone number")
print(result)

analysis = agent.route_query("project_screenshot.jpg", "Analyze this UI layout")
print(analysis["data"])
```

PDFs now go through `route_and_parse` internally; all other formats keep their original behavior.

### Use the routing engine directly

```python
from parser_router import route_and_parse, iter_route_and_parse

document = route_and_parse("demo/samples/mixed.pdf")
for page in document.pages:
    print(page.page_number, page.parser_used, page.confidence, page.routing_reason)

# Live updates: the callback fires as each page finishes.
for page in iter_route_and_parse("demo/samples/mixed.pdf"):
    print(page.page_number, page.parser_used)
```

### UI / API

```bash
uv run python app.py
# open http://127.0.0.1:8000
```

* `POST /api/parse` starts a job and returns `job_id`.
* `GET /parse/{job_id}/status` returns the accumulated `DocumentResult` page list.
* `POST /api/process` is the original endpoint, preserved for existing clients.

The **Parser Status** panel renders one row per page: Page, Detected, Parser Used, Tier, Confidence, Reason. Colored chips make the active library obvious: PyMuPDF = green, OCRia-nano-1 = blue, Marker/Docling = orange, Gemini-VLM = red.

## 🎬 Demo

Generate the three sample PDFs, then run the router. Sample generation uses reportlab, which lives in the `full` extra:

```bash
uv sync --extra full
uv run python demo/generate_samples.py
uv run python demo/run_demo.py
```

Pasted output from `uv run python demo/run_demo.py` (real OCRia-nano-1 run):

```text
=== invoice_text.pdf ===
[Page 1/1] TEXT_ONLY         → PyMuPDF                   (Tier 1, conf=1.00) ✅
    reason: text_only (757 chars, 0 images) | PyMuPDF (conf=1.00) ✅ accepted

=== contract_scanned.pdf ===
[Page 1/1] IMAGE_WITH_TEXT   → OCRia-nano-1 (LiteParse)  (Tier 1, conf=0.99) ✅
    reason: image_with_text (0 chars, 1 images) | OCRia-nano-1 (LiteParse) (conf=0.99) ✅ accepted

=== mixed.pdf ===
[Page 1/3] TEXT_ONLY         → PyMuPDF                   (Tier 1, conf=1.00) ✅
    reason: text_only (757 chars, 0 images) | PyMuPDF (conf=1.00) ✅ accepted
[Page 2/3] IMAGE_WITH_TEXT   → OCRia-nano-1 (LiteParse)  (Tier 1, conf=0.99) ✅
    reason: image_with_text (0 chars, 1 images) | OCRia-nano-1 (LiteParse) (conf=0.99) ✅ accepted
[Page 3/3] TEXT_ONLY         → PyMuPDF                   (Tier 1, conf=0.88) ✅
    reason: text_only (441 chars, 0 images) | PyMuPDF (conf=0.88) ✅ accepted
```

Per-page decision logs (stderr) look like this:

```text
[Page 2/3] IMAGE_WITH_TEXT → OCRia-nano-1 (LiteParse) (Tier 1, conf=0.99) ✅ accepted
```

Forced cascade example from the test suite (`uv run pytest -q`):

```text
[Page 1/1] TEXT_ONLY → PyMuPDF (Tier 1, conf=0.40) ⚠️ below 0.75 → escalating to Marker (Tier 2)
[Page 1/1] TEXT_ONLY → Marker (Tier 2, conf=0.50) ⚠️ below 0.85 → escalating to Gemini-VLM (Tier 3)
[Page 1/1] TEXT_ONLY → Gemini-VLM (Tier 3, conf=0.90) ✅ accepted
```

## 🧪 Tests

```bash
uv run pytest -q
```

Covers page classification and a stubbed low-confidence cascade up to Gemini-VLM.

## 📂 Project Structure

```text
OmniParse-Agent/
├── app.py              # FastAPI app + /api/parse + /parse/{job_id}/status
├── main.py             # DataTransferLayer, extraction engine, PortfolioAgentRouter
├── parser_router.py    # BaseParser, PageResult, classify_page, route_and_parse
├── make_audio.py       # Test audio tone generator
├── static/index.html   # UI with live Parser Status panel
├── demo/
│   ├── generate_samples.py
│   ├── run_demo.py
│   └── samples/        # Generated PDFs (gitignored)
├── tests/test_router.py
├── pyproject.toml      # Project metadata + lean runtime deps + `full` extra
├── uv.lock             # Exact locked dependency graph
├── requirements.txt    # Lean pip/Vercel runtime set
├── vercel.json         # Build-time OCR pull + bundle include/exclude rules
├── .python-version     # Pins Python 3.12 locally
├── .gitignore          # Secrets (.env, secret.py, config.json) & caches
└── README.md
```

## ☁️ Vercel deployment

The FastAPI app in `app.py` is deployed as a single Vercel Function. Vercel reads `pyproject.toml` + `uv.lock` (with `requirements.txt` as a pip fallback), so the heavy `full` extra is **not** installed in production — that is what keeps the bundle under the 500 MB limit instead of the old ~6.3 GB.

Notes:

* The build command pulls the real OCRia-nano-1 weights (~48 MB) into `liteparse_models/` before packaging, and `LITEPARSE_MODEL_DIR` points the runtime at that directory. No model download happens during a request — that was the cause of the earlier "model download failed" error on Vercel.
* `vercel.json` excludes tests, demos and caches from the bundle. Keep it in place.
* Uploads go to the system temp directory; static assets are resolved relative to `app.py`, so the read-only serverless filesystem is fine.
* Vercel rejects request bodies over ~4.5 MB with plain text `Request Entity Too Large`. The UI checks file size first (4 MB) and shows a clear message; for larger scans, use Railway/Render/Fly.io. This is a platform limit, not an app bug.
* On Vercel, `/api/parse` completes in-request and returns the finished page snapshots. Locally it returns a `job_id` and streams pages through `/parse/{job_id}/status`. The UI accepts both.
* OCRia-nano-1 weights are fetched by LiteParse on first OCR use. Vercel functions have limited temp space and a request timeout; for large scans or Tier 2 Docling, prefer Railway/Render/Fly.io. For the smallest cold starts, supply `GEMINI_API_KEY` for Tier 3 escalation.

## ⚖️ License

This project is open-source. Feel free to fork and adapt it for your technical portfolio or production workflows. OCRia-nano-1 model weights carry their own license — see the `LICENSE` installed alongside the LiteParse model package.
