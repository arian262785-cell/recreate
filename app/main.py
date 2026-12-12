"""FastAPI service for RECREATE POC.

Endpoints:
  GET  /health         -> liveness check
  POST /analyze         -> upload an image, get back a RecipeFinal JSON
  POST /scale           -> scale a RecipeDraft to target servings
  POST /shopping-list   -> build a categorized shopping list from a RecipeDraft
  POST /feedback         -> log user feedback on a result (JSONL, local only)
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import FEEDBACK_LOG_PATH
from app.pipeline.orchestrator import run_pipeline
from app.pipeline.scaling import build_shopping_list, scale_recipe
from app.schemas import FeedbackEntry, ScaleRecipeRequest

app = FastAPI(title="RECREATE", version="0.1.0")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "service": "recreate", "version": "0.1.0"}


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    ext = os.path.splitext(image.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file upload.")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        result = run_pipeline(tmp_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc
    finally:
        os.unlink(tmp_path)

    return JSONResponse(content=json.loads(result.model_dump_json()))


@app.post("/scale")
def scale(req: ScaleRecipeRequest):
    scaled = scale_recipe(req.recipe, req.target_servings)
    return JSONResponse(content=json.loads(scaled.model_dump_json()))


@app.post("/shopping-list")
def shopping_list(req: ScaleRecipeRequest):
    result = build_shopping_list(req.recipe, req.target_servings)
    return JSONResponse(content=json.loads(result.model_dump_json()))


@app.post("/feedback")
def feedback(entry: FeedbackEntry):
    os.makedirs(os.path.dirname(FEEDBACK_LOG_PATH), exist_ok=True)
    record = entry.model_dump()
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    with open(FEEDBACK_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    return {"status": "logged"}
