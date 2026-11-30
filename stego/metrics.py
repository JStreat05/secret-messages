"""Imperceptibility, capacity, and robustness metrics (Expected outcomes)."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(original: np.ndarray, stego: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(original, stego, data_range=255))


def ssim(original: np.ndarray, stego: np.ndarray) -> float:
    return float(structural_similarity(original, stego, channel_axis=-1 if original.ndim == 3 else None, data_range=255))


def bits_per_pixel(n_payload_bits: int, shape) -> float:
    h, w = shape[:2]
    return n_payload_bits / (h * w)


def bit_error_rate(sent: np.ndarray, received: np.ndarray) -> float:
    """Fraction of payload bits wrong. Missing bits count as errors."""
    sent = np.asarray(sent, dtype=np.uint8)
    received = np.asarray(received, dtype=np.uint8)[: len(sent)]
    errors = np.count_nonzero(sent[: len(received)] != received) + (len(sent) - len(received))
    return errors / len(sent)
