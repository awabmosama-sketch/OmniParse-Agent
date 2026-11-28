import os
import shutil
import threading
import uuid
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from main import PortfolioAgentRouter

app = FastAPI()

# Guarantee operational cache environments exist locally
os.makedirs("static", exist_ok=True)
os.makedirs("temp", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

router = PortfolioAgentRouter()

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


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/process")
async def process(
    file: UploadFile = File(...),
    query: str = Form(...),
    channel: str = Form("chat")
):
    """Original synchronous endpoint. Kept for existing integrations."""
    path = os.path.join("temp", f"{uuid.uuid4().hex}_{file.filename}")
    try:
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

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
    """Start an async parse job; poll /parse/{job_id}/status for live pages."""
    path = os.path.join("temp", f"{uuid.uuid4().hex}_{file.filename}")
    try:
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    job_id = _new_job(file.filename)
    threading.Thread(
        target=_run_job, args=(job_id, path, query, channel), daemon=True
    ).start()
    return {"job_id": job_id, "status_url": f"/parse/{job_id}/status"}


@app.get("/parse/{job_id}/status")
async def parse_status(job_id: str):
    """Return the DocumentResult page list accumulated so far."""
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


def main() -> None:
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
