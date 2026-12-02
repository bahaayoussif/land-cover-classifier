"""FastAPI service: classify one tile, or map land cover across a whole scene."""
from __future__ import annotations

import io
import os
from pathlib import Path

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from . import landcover, sample

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data" / "sample"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))

app = FastAPI(title="Land Cover Classifier")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_state: dict = {}


def get_model():
    if "model" not in _state:
        if not MODEL_PATH.exists():
            if not DATA_DIR.exists():
                sample.write_sample_dataset(DATA_DIR)
            landcover.train(DATA_DIR, MODEL_PATH)
        _state["model"] = joblib.load(MODEL_PATH)
    return _state["model"]


async def read_image(file: UploadFile) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(await file.read()))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="That file is not a readable image.")


@app.get("/api/health")
def health():
    return {"status": "ok", "classes": list(get_model().classes_)}


@app.post("/api/classify")
async def classify(file: UploadFile = File(...)):
    return landcover.classify_tile(get_model(), await read_image(file))


@app.post("/api/map")
async def cover_map(file: UploadFile = File(...)):
    try:
        return landcover.classify_scene(get_model(), await read_image(file))
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))


@app.get("/api/sample-scene")
def sample_scene():
    """A synthetic scene to try the map on without finding imagery first."""
    buf = io.BytesIO()
    sample.make_scene().save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
