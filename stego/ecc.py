"""Simple error-correcting codes (Approach step 4, extension).

Repetition is implemented as a baseline. Hamming(7,4) is left to implement.
"""
import numpy as np


def repetition_encode(bits: np.ndarray, r: int = 3) -> np.ndarray:
    return np.repeat(np.asarray(bits, dtype=np.uint8), r)


def repetition_decode(bits: np.ndarray, r: int = 3) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    bits = bits[: len(bits) - len(bits) % r].reshape(-1, r)
    return (bits.sum(axis=1) > r // 2).astype(np.uint8)


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
    """Encode groups of 4 data bits into 7-bit codewords (pad with zeros)."""
    raise NotImplementedError("TODO: Hamming(7,4) encoder")


def hamming74_decode(bits: np.ndarray) -> np.ndarray:
    """Decode 7-bit codewords, correcting up to one bit error per codeword."""
    raise NotImplementedError("TODO: Hamming(7,4) decoder")
