"""Minimal FastAPI inference API for the 90-class MobileNetV2 animal classifier."""

from __future__ import annotations

import bz2
import io
import json
import shutil
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "MCAR.keras"
MODEL_ARCHIVE = ROOT / "MCAR.keras.bz2"
CLASS_NAMES_PATH = ROOT / "class_names.json"

IMG_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}

state: dict = {"model": None, "class_names": []}


def _patch_legacy_dropout_config(keras_path: Path) -> None:
    """Fix legacy MCAR.keras config where Dropout(0, 5) stored noise_shape=5 (int)."""
    with zipfile.ZipFile(keras_path, "r") as zin:
        cfg_raw = zin.read("config.json").decode("utf-8")
        if '"noise_shape": 5' not in cfg_raw:
            return
        cfg_fixed = cfg_raw.replace('"noise_shape": 5', '"noise_shape": null')
        tmp_path = keras_path.with_suffix(".keras.tmp")
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zout:
            for item in zin.infolist():
                data = cfg_fixed.encode("utf-8") if item.filename == "config.json" else zin.read(item.filename)
                zout.writestr(item, data)
    shutil.move(str(tmp_path), str(keras_path))


def ensure_model_file() -> Path:
    if not MODEL_PATH.exists():
        if not MODEL_ARCHIVE.exists():
            raise FileNotFoundError(
                f"Missing model file. Expected {MODEL_PATH} or {MODEL_ARCHIVE}."
            )
        with bz2.open(MODEL_ARCHIVE, "rb") as src, open(MODEL_PATH, "wb") as dst:
            shutil.copyfileobj(src, dst)
    _patch_legacy_dropout_config(MODEL_PATH)
    return MODEL_PATH


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path = ensure_model_file()
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        state["class_names"] = json.load(f)
    state["model"] = load_model(str(model_path), compile=False)
    yield
    state["model"] = None


app = FastAPI(
    title="Multi-Class Animal Classification API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def preprocess_image(raw_bytes: bytes) -> tuple[np.ndarray, list[int]]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            orig_size = [rgb.width, rgb.height]
            resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            return np.expand_dims(arr, axis=0), orig_size
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail="Could not read image. Please upload a valid JPG, PNG, or WebP file."
        ) from exc


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok" if state["model"] is not None else "loading",
        "model": "MobileNetV2",
        "num_classes": len(state["class_names"]),
        "input_size": list(IMG_SIZE),
        "validation_accuracy": 0.8444,
        "top5_accuracy": 0.9556,
    }


@app.get("/api/classes")
def get_classes() -> dict:
    return {"count": len(state["class_names"]), "classes": state["class_names"]}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is still loading. Try again shortly.")

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Upload a JPG, PNG, WebP, or BMP image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB size limit.")

    batch, orig_size = preprocess_image(raw_bytes)

    start = time.perf_counter()
    probs = state["model"].predict(batch, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    class_names = state["class_names"]
    top_indices = np.argsort(probs)[::-1][:5]
    top5 = [
        {
            "rank": rank + 1,
            "class_name": class_names[int(idx)],
            "confidence": round(float(probs[int(idx)]), 6),
        }
        for rank, idx in enumerate(top_indices)
    ]

    return {
        "predicted_class": top5[0]["class_name"],
        "confidence": top5[0]["confidence"],
        "top5": top5,
        "image_size": orig_size,
        "inference_ms": round(elapsed_ms, 1),
    }
