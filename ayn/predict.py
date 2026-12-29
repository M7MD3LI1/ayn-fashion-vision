"""Prediction helpers shared by the CLI and the HTTP API."""
import pickle
from pathlib import Path

import numpy as np

from .data import LABELS

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.pkl"


def load_model(path=None):
    path = Path(path) if path else MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"model artifact not found at {path}; run `python -m ayn train` first")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def validate_pixels(pixels):
    arr = np.asarray(pixels, dtype=np.float32).reshape(-1)
    if arr.size != 784:
        raise ValueError(f"expected 784 pixel values, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError("pixel values must be finite numbers")
    if arr.max() > 1.5:  # accept raw 0-255 input as well as scaled 0-1
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def format_top_k(probabilities, k=3):
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    order = np.argsort(probs)[::-1][:k]
    return [
        {"label": LABELS[int(i)], "class_index": int(i),
         "probability": round(float(probs[i]), 4)}
        for i in order
    ]


def predict_pixels(pixels, model=None):
    arr = validate_pixels(pixels)
    model = model or load_model()
    probabilities = model.predict_proba(arr.reshape(1, -1))[0]
    top = format_top_k(probabilities, k=3)
    return {"label": top[0]["label"], "class_index": top[0]["class_index"],
            "top_3": top}


def pixels_from_image(path):
    """Load an image file as a 784-vector (white garment on dark background).

    The image is converted to grayscale and resized to 28x28. If it looks
    like a dark garment on a light background (mean brightness > 0.5) it is
    inverted, matching the Fashion-MNIST convention.
    """
    from PIL import Image

    with Image.open(path) as image:
        gray = image.convert("L").resize((28, 28))
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    return arr.reshape(-1)
