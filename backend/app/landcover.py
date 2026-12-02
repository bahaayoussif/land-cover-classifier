"""Classify satellite tiles by land cover and turn a large scene into a cover map.

Features are colour statistics plus simple texture measures, fed to a random
forest. That is enough to separate EuroSAT's RGB classes reasonably well and
keeps the project CPU-only; replace `build_model` with a CNN for higher accuracy.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

TILE = 64
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# Display colours for the map. Unknown classes fall back to grey.
PALETTE = {
    "AnnualCrop": "#d9c56b", "Forest": "#2f6f4f", "HerbaceousVegetation": "#8fbf6a", "Highway": "#7a7a7a",
    "Industrial": "#b06f9a", "Pasture": "#b7d98b", "PermanentCrop": "#c79a4b", "Residential": "#c0564a",
    "River": "#5f9bd1", "SeaLake": "#2f5f9e",
}


def features(tile: Image.Image) -> np.ndarray:
    arr = np.asarray(tile.convert("RGB").resize((TILE, TILE)), dtype=np.float32) / 255.0
    grey = arr.mean(axis=2)
    gy, gx = np.gradient(grey)
    edges = np.hypot(gx, gy)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    greenness = (g - r) / (g + r + 1e-6)
    hist = np.concatenate([np.histogram(c, bins=6, range=(0, 1))[0] for c in (r, g, b)]) / grey.size
    stats = [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(), greenness.mean(), greenness.std(),
             edges.mean(), edges.std(), (edges > 0.08).mean(), np.abs(gx).mean(), np.abs(gy).mean()]
    return np.concatenate([hist, np.array(stats, dtype=np.float32)])


def load_dataset(data_dir: Path, limit_per_class: int | None = None):
    X, y = [], []
    for class_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        paths = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        for path in paths[:limit_per_class]:
            with Image.open(path) as img:
                X.append(features(img))
            y.append(class_dir.name)
    if not X:
        raise ValueError(f"No images found under {data_dir}")
    return np.vstack(X), y


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)


def train(data_dir: Path, model_path: Path, limit_per_class: int | None = None) -> dict:
    X, y = load_dataset(data_dir, limit_per_class)
    model = build_model()
    cv = float(cross_val_score(model, X, y, cv=min(5, min(y.count(c) for c in set(y)))).mean())
    model.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return {"images": len(y), "classes": sorted(set(y)), "cv_accuracy": cv}


def classify_tile(model, tile: Image.Image) -> dict:
    probs = model.predict_proba(features(tile).reshape(1, -1))[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda t: -t[1])
    return {"label": ranked[0][0], "confidence": float(ranked[0][1]),
            "probabilities": [{"label": c, "probability": float(p)} for c, p in ranked]}


def classify_scene(model, scene: Image.Image, tile: int = TILE) -> dict:
    """Cut a scene into tiles, label each, and report the share of each class."""
    scene = scene.convert("RGB")
    cols, rows = scene.width // tile, scene.height // tile
    if cols == 0 or rows == 0:
        raise ValueError(f"Scene must be at least {tile}x{tile} pixels.")
    feats = [features(scene.crop((c * tile, r * tile, (c + 1) * tile, (r + 1) * tile)))
             for r in range(rows) for c in range(cols)]
    labels = model.predict(np.vstack(feats)).tolist()
    counts = {c: labels.count(c) for c in sorted(set(labels))}
    return {
        "rows": rows, "cols": cols, "tile_size": tile,
        "grid": [labels[r * cols:(r + 1) * cols] for r in range(rows)],
        "shares": [{"label": c, "percent": 100.0 * n / len(labels), "color": PALETTE.get(c, "#999999")}
                   for c, n in sorted(counts.items(), key=lambda t: -t[1])],
        "palette": {c: PALETTE.get(c, "#999999") for c in model.classes_},
    }
