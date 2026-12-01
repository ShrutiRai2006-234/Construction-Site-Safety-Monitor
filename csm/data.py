"""Shared paths and loaders."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS, MODELS = ROOT / "reports", ROOT / "reports/figures", ROOT / "models"
CROP_NAMES = ["helmet", "no_helmet", "vest", "no_vest"]
PPE_NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person", "no_helmet", "no_goggle",
             "no_gloves", "no_boots", "forklift", "no_vest"]


def load_crops(split):
    """Returns X uint8 (N,3,64,64) RGB and y uint8 (N,) from tools/export_crops.py output."""
    raw = (ROOT / f"data/processed/ppe_crops/crops_{split}.bin").read_bytes()
    n, c, h, w = np.frombuffer(raw[:16], "<i4")
    X = np.frombuffer(raw[16:16 + n * c * h * w], np.uint8).reshape(n, c, h, w).copy()
    return X, np.frombuffer(raw[16 + n * c * h * w:], np.uint8).astype(np.int64)


def gray_features(X, size=16):
    """RGB 64x64 crops -> grayscale size x size average-pooled, flattened, in [0,1]."""
    g = X.astype(np.float32).mean(1) / 255.0
    k = g.shape[1] // size
    return g.reshape(len(g), size, k, size, k).mean((2, 4)).reshape(len(g), -1)


def ypath(p):
    """Ultralytics strips "'" from weight paths and this project folder name contains one ("SHRUTI's PROJECT").
    Work from the project root and hand YOLO a relative path instead."""
    import os
    os.chdir(ROOT)
    rel = os.path.relpath(p, ROOT)
    assert "'" not in rel, rel
    return rel


for d in (REPORTS, FIGS, MODELS):
    d.mkdir(parents=True, exist_ok=True)
