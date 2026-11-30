"""DCT-domain embedding in 8x8 blocks (Approach step 2).

Plan: convert to YCbCr, work on the Y channel, split into 8x8 blocks (the same
grid JPEG uses), take the 2-D DCT of each block, and hide one bit per block by
adjusting a pair of mid-frequency coefficients (e.g. (4,1) and (3,2)) so that
their order encodes the bit, with a margin `strength` for robustness.
See Cox et al. 1997 and Wallace 1991 in the proposal references.
"""
import numpy as np
from scipy.fft import dctn, idctn

BLOCK = 8
# Candidate mid-frequency coefficient pair; tune in experiments.
COEFF_A = (4, 1)
COEFF_B = (3, 2)


def block_dct(block: np.ndarray) -> np.ndarray:
    return dctn(block, norm="ortho")


def block_idct(coeffs: np.ndarray) -> np.ndarray:
    return idctn(coeffs, norm="ortho")


def capacity_bits(shape) -> int:
    """One bit per full 8x8 block of the luminance channel."""
    h, w = shape[:2]
    return (h // BLOCK) * (w // BLOCK)


def embed(cover: np.ndarray, bits: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Return a stego image with `bits` hidden in mid-frequency DCT coefficients."""
    raise NotImplementedError("TODO: DCT embedding (proposal step 2)")


def extract(stego: np.ndarray) -> np.ndarray:
    """Recover the bit stream (header + payload) from a stego image."""
    raise NotImplementedError("TODO: DCT extraction (proposal step 2)")
