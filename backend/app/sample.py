"""Synthetic tiles for four EuroSAT class names, plus a mosaic scene to try the map on."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("Forest", "SeaLake", "Residential", "AnnualCrop")


def make_tile(label: str, seed: int, size: int = 64) -> Image.Image:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (size, size, 1))
    if label == "Forest":
        base = np.array([34, 78, 40]) + 14 * noise + rng.normal(0, 6, (size, size, 3))
    elif label == "SeaLake":
        ripple = np.sin(np.linspace(0, rng.uniform(4, 9), size))[None, :, None]
        base = np.array([28, 62, 120]) + 5 * ripple + rng.normal(0, 2, (size, size, 3))
    elif label == "Residential":
        base = np.full((size, size, 3), 140.0) + rng.normal(0, 8, (size, size, 3))
        step = int(rng.integers(8, 13))
        base[::step, :, :] = 70
        base[:, ::step, :] = 70
        for _ in range(12):
            x, y = (int(v) for v in rng.integers(0, size - 6, size=2))
            base[y:y + 5, x:x + 5] = rng.choice([[178, 92, 80], [200, 200, 196], [120, 104, 96]])
    else:  # AnnualCrop: striped fields
        stripes = (np.arange(size) // int(rng.integers(4, 8)) % 2)[None, :, None]
        base = np.array([186, 170, 96]) + stripes * np.array([-40, 10, -30]) + rng.normal(0, 5, (size, size, 3))
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def write_sample_dataset(out_dir: Path, per_class: int = 30) -> None:
    for k, label in enumerate(CLASSES):
        folder = out_dir / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            make_tile(label, seed=1000 * k + i).save(folder / f"{label}_{i:02d}.png")


def make_scene(rows: int = 6, cols: int = 8, seed: int = 7) -> Image.Image:
    """A mosaic: sea on the left, town in the middle, fields and forest on the right."""
    rng = np.random.default_rng(seed)
    scene = Image.new("RGB", (cols * 64, rows * 64))
    for r in range(rows):
        for c in range(cols):
            if c < 2:
                label = "SeaLake"
            elif c < 4:
                label = "Residential" if r not in (0, rows - 1) else "AnnualCrop"
            else:
                label = "Forest" if (r + c) % 3 == 0 or c == cols - 1 else "AnnualCrop"
            scene.paste(make_tile(label, seed=int(rng.integers(1, 10**6))), (c * 64, r * 64))
    return scene
