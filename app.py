import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from main import PortfolioAgentRouter

app = FastAPI()

# Guarantee operational cache environments exist locally
os.makedirs("static", exist_ok=True)
os.makedirs("temp", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

router = PortfolioAgentRouter()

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
    # Route system file stream to local cache path parameters
    path = os.path.join("temp", file.filename)
    try:
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        return router.route_query(file_path=path, user_query=query, channel=channel)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Guarantee transient data asset destruction on workspace disk
        if os.path.exists(path):
            os.remove(path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)