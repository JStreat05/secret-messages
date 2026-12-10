"""Attacks applied to stego images (Approach step 3).

Each attack takes and returns a uint8 RGB array so they can be chained.
The phone-app / social-media round trip is done by hand; save the downloaded
file under data/attacked/ and load it with `load_image`.
"""
import io

import numpy as np
from PIL import Image, ImageEnhance


def load_image(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def save_png(img: np.ndarray, path) -> None:
    Image.fromarray(img).save(path, format="PNG")


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    """Downscale by `scale` then back up to the original size."""
    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return np.asarray(small.resize((w, h), Image.BICUBIC))


def gaussian_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def brightness(img: np.ndarray, factor: float) -> np.ndarray:
    return np.asarray(ImageEnhance.Brightness(Image.fromarray(img)).enhance(factor))


def crop(img: np.ndarray, fraction: float) -> np.ndarray:
    """Remove `fraction` of rows/cols from the bottom-right edge.

    The DCT block order is designed to survive this; top/left crops are not handled."""
    h, w = img.shape[:2]
    return img[: int(h * (1 - fraction)), : int(w * (1 - fraction))]


# Attack sweeps used by experiments/run_robustness.py
SWEEPS = {
    "jpeg": (jpeg, [90, 80, 70, 60, 50, 40, 30]),
    "resize": (resize, [0.9, 0.75, 0.5]),
    "noise": (gaussian_noise, [0.5, 1, 2, 5]),
    "brightness": (brightness, [0.8, 0.9, 1.1, 1.2]),
    "crop": (crop, [0.05, 0.1, 0.25]),
}
