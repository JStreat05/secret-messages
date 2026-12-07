"""Spatial-domain least-significant-bit (LSB) embedding (Approach step 1).

Reference implementation: writes the payload into the lowest `n_bits` of each
channel value, scanning pixels in raster order.
TODO: optional keyed pseudo-random pixel order (harder to detect, see steganalysis).
"""
import numpy as np

from .payload import HEADER_BITS, add_header, read_header


def capacity_bits(shape, n_bits: int = 1) -> int:
    """Raw capacity in bits (header included)."""
    return int(np.prod(shape)) * n_bits


def embed(cover: np.ndarray, bits: np.ndarray, n_bits: int = 1) -> np.ndarray:
    """Embed `bits` with a 32-bit length header."""
    return embed_raw(cover, add_header(bits), n_bits)


def embed_raw(cover: np.ndarray, msg: np.ndarray, n_bits: int = 1) -> np.ndarray:
    """Embed `msg` exactly as given (no header added)."""
    cover = np.asarray(cover, dtype=np.uint8)
    msg = np.asarray(msg, dtype=np.uint8)
    if len(msg) > capacity_bits(cover.shape, n_bits):
        raise ValueError(f"payload {len(msg)} bits exceeds capacity {capacity_bits(cover.shape, n_bits)}")
    pad = (-len(msg)) % n_bits
    msg = np.concatenate([msg, np.zeros(pad, dtype=np.uint8)])
    # group bits into n_bits-wide symbols, MSB first
    symbols = msg.reshape(-1, n_bits) @ (1 << np.arange(n_bits - 1, -1, -1))
    flat = cover.ravel().copy()
    mask = np.uint8(0xFF ^ ((1 << n_bits) - 1))
    flat[: len(symbols)] = (flat[: len(symbols)] & mask) | symbols.astype(np.uint8)
    return flat.reshape(cover.shape)


def extract_raw(stego: np.ndarray, n_bits: int = 1) -> np.ndarray:
    """Every embedded bit position, in embedding order (header + payload + unused)."""
    flat = np.asarray(stego, dtype=np.uint8).ravel()
    lows = flat & np.uint8((1 << n_bits) - 1)
    return ((lows[:, None] >> np.arange(n_bits - 1, -1, -1)) & 1).astype(np.uint8).ravel()


def extract(stego: np.ndarray, n_bits: int = 1) -> np.ndarray:
    bits = extract_raw(stego, n_bits)
    length = read_header(bits)
    length = min(length, len(bits) - HEADER_BITS)  # header may be corrupted by attacks
    return bits[HEADER_BITS : HEADER_BITS + length]
