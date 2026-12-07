"""DCT-domain embedding in 8x8 blocks (Approach step 2).

Plan: convert to YCbCr, work on the Y channel, split into 8x8 blocks (the same
grid JPEG uses), take the 2-D DCT of each block, and hide one bit per block by
adjusting a pair of mid-frequency coefficients (e.g. (4,1) and (3,2)) so that
their order encodes the bit, with a margin `strength` for robustness.
See Cox et al. 1997 and Wallace 1991 in the proposal references.
"""
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

from .payload import ROBUST_HEADER_BITS, read_robust_header, robust_header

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


def _to_ycbcr(img: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("YCbCr"), dtype=np.float64)


def _to_rgb(ycc: np.ndarray) -> np.ndarray:
    ycc = np.clip(np.round(ycc), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(ycc, mode="YCbCr").convert("RGB"))


def _blocks(shape):
    """Yield (row, col) pixel corners of full 8x8 blocks in "growing square" order.

    Blocks are visited by shell k = max(block_row, block_col): first the top-left
    block, then the 2x2 square around it, then 3x3, and so on. A block's position
    in this order depends only on (row, col), never on the image width, so cropping
    the bottom or right edge leaves the start of the message where the decoder
    expects it. (Plain raster order breaks as soon as the width changes.)
    Cropping the top or left edge shifts the 8x8 grid and is still not handled.
    """
    nr, nc = shape[0] // BLOCK, shape[1] // BLOCK
    order = sorted(((max(r, c), r, c) for r in range(nr) for c in range(nc)))
    for _, r, c in order:
        yield r * BLOCK, c * BLOCK


def embed(cover: np.ndarray, bits: np.ndarray, strength: float = 25.0) -> np.ndarray:
    """Return a stego image with `bits` hidden in mid-frequency DCT coefficients.

    Each 8x8 block of the Y channel carries one bit: the two coefficients are set to
    their mean +/- strength/2, so C[A] > C[B] means 1 and C[A] < C[B] means 0.
    Larger `strength` survives harsher JPEG at the cost of PSNR.
    """
    msg = np.concatenate([robust_header(len(bits)), np.asarray(bits, dtype=np.uint8)])
    return embed_raw(cover, msg, strength)


def embed_raw(cover: np.ndarray, msg: np.ndarray, strength: float = 25.0) -> np.ndarray:
    """Embed `msg` exactly as given (no header added), one bit per block."""
    cover = np.asarray(cover, dtype=np.uint8)
    msg = np.asarray(msg, dtype=np.uint8)
    cap = capacity_bits(cover.shape)
    if len(msg) > cap:
        raise ValueError(f"payload {len(msg)} bits exceeds capacity {cap}")

    ycc = _to_ycbcr(cover)
    y = ycc[..., 0]
    for bit, (r, c) in zip(msg, _blocks(cover.shape)):
        coeffs = block_dct(y[r : r + BLOCK, c : c + BLOCK])
        mean = (coeffs[COEFF_A] + coeffs[COEFF_B]) / 2
        delta = strength / 2 if bit else -strength / 2
        coeffs[COEFF_A] = mean + delta
        coeffs[COEFF_B] = mean - delta
        y[r : r + BLOCK, c : c + BLOCK] = block_idct(coeffs)
    ycc[..., 0] = y
    return _to_rgb(ycc)


def extract_raw(stego: np.ndarray) -> np.ndarray:
    """Read one bit from every block (header + payload + unused blocks)."""
    y = _to_ycbcr(stego)[..., 0]
    out = []
    for r, c in _blocks(y.shape):
        coeffs = block_dct(y[r : r + BLOCK, c : c + BLOCK])
        out.append(1 if coeffs[COEFF_A] > coeffs[COEFF_B] else 0)
    return np.array(out, dtype=np.uint8)


def extract(stego: np.ndarray) -> np.ndarray:
    """Recover the payload bits from a stego image."""
    bits = extract_raw(stego)
    length = min(read_robust_header(bits), len(bits) - ROBUST_HEADER_BITS)
    return bits[ROBUST_HEADER_BITS : ROBUST_HEADER_BITS + length]
