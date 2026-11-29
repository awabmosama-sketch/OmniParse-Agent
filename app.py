import os
import shutil
import tempfile
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from main import PortfolioAgentRouter

app = FastAPI()

# Vercel's filesystem is read-only outside the system temp directory, and the
# working directory is not guaranteed to contain our folders. Resolve static
# assets relative to this file and write uploads to /tmp instead.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

IS_VERCEL = bool(os.environ.get("VERCEL"))
APP_REVISION = "ocria-build-v2"

router = PortfolioAgentRouter()


def _work_dir() -> str:
    """Writable scratch directory for both local runs and serverless functions."""
    path = Path(tempfile.gettempdir()) / "omniparse-agent"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _save_upload(file: UploadFile) -> str:
    path = os.path.join(_work_dir(), f"{uuid.uuid4().hex}_{file.filename}")
    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return path

# In-memory job status: page results are appended as each page finishes, so
# the browser can poll /parse/{job_id}/status for a live parser status table.
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def _new_job(file_name: str) -> str:
    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "status": "running",
            "file_name": file_name,
            "pages": [],
            "result": None,
            "error": None,
        }
    return job_id


def _append_page(job_id: str, page_result) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["pages"].append(asdict(page_result))


def _run_job(job_id: str, path: str, query: str, channel: str) -> None:
    try:
        result = router.route_query(
            path, query, channel=channel,
            on_page=lambda page_result: _append_page(job_id, page_result),
        )
        with _JOBS_LOCK:
            _JOBS[job_id]["result"] = result
            _JOBS[job_id]["status"] = "done"
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["error"] = str(exc)
            _JOBS[job_id]["status"] = "error"
    finally:
        if os.path.exists(path):
            os.remove(path)


def _snapshot(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        return {
            "job_id": job_id,
            "file_name": job["file_name"],
            "status": job["status"],
            "pages": list(job["pages"]),
            "result": job["result"],
            "error": job["error"],
        }


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(STATIC_DIR / "index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    """Diagnostic endpoint: confirms build revision and bundled OCR model."""
    models_seen: list[dict] = []
    try:
        from liteparse import models as liteparse_models

        models_seen = [
            {"name": m.name, "path": m.path, "complete": m.complete}
            for m in liteparse_models.list()
        ]
    except Exception as exc:
        models_seen = [{"error": str(exc)}]

    return {
        "revision": APP_REVISION,
        "vercel": IS_VERCEL,
        "model_dir": os.environ.get("LITEPARSE_MODEL_DIR"),
        "models": models_seen,
    }


@app.post("/api/process")
async def process(
    file: UploadFile = File(...),
    query: str = Form(...),
    channel: str = Form("chat")
):
    """Original synchronous endpoint. Kept for existing integrations."""
    path = _save_upload(file)
    try:
        return router.route_query(file_path=path, user_query=query, channel=channel)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(path):
            os.remove(path)


@app.post("/api/parse")
async def start_parse(
    file: UploadFile = File(...),
    query: str = Form(...),
    channel: str = Form("chat")
):
    """Start a parse job.

    Locally the page-by-page results stream into an in-memory job the browser
    can poll. On Vercel a background thread cannot survive the response, so
    we finish in-request and return the same snapshot directly; the UI accepts
    both shapes.
    """
    try:
        path = _save_upload(file)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    job_id = _new_job(file.filename)
    if IS_VERCEL:
        _run_job(job_id, path, query, channel)
        return _snapshot(job_id)

    threading.Thread(
        target=_run_job, args=(job_id, path, query, channel), daemon=True
    ).start()
    return {"job_id": job_id, "status_url": f"/parse/{job_id}/status"}


@app.get("/parse/{job_id}/status")
async def parse_status(job_id: str):
    """Return the DocumentResult page list accumulated so far."""
    return _snapshot(job_id)


def main() -> None:
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
