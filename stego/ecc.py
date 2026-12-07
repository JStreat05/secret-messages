"""Simple error-correcting codes (Approach step 4, extension).

Repetition (rate 1/r) and Hamming(7,4) (rate 4/7, fixes 1 error per 7-bit block).
`protect` / `recover` add a repeated (majority-voted) length header and code the
payload; use them with a method's `embed_raw` / `extract_raw`. The header gets the
same protection for every code, so comparisons only measure the payload code.
"""
import numpy as np

from .payload import ROBUST_HEADER_BITS, read_robust_header, robust_header

# Systematic Hamming(7,4): codeword = [d1 d2 d3 d4 p1 p2 p3]
_G = np.array([
    [1, 0, 0, 0, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 1],
    [0, 0, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
], dtype=np.uint8)
_H = np.array([
    [1, 1, 0, 1, 1, 0, 0],
    [1, 0, 1, 1, 0, 1, 0],
    [0, 1, 1, 1, 0, 0, 1],
], dtype=np.uint8)
# syndrome (as int, p1 is MSB) -> index of the flipped bit
_SYNDROME_TO_POS = {int("".join(map(str, _H[:, i])), 2): i for i in range(7)}


def repetition_encode(bits: np.ndarray, r: int = 3) -> np.ndarray:
    return np.repeat(np.asarray(bits, dtype=np.uint8), r)


def repetition_decode(bits: np.ndarray, r: int = 3) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    bits = bits[: len(bits) - len(bits) % r].reshape(-1, r)
    return (bits.sum(axis=1) > r // 2).astype(np.uint8)


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
    """Encode groups of 4 data bits into 7-bit codewords (pads with zeros)."""
    bits = np.asarray(bits, dtype=np.uint8)
    bits = np.concatenate([bits, np.zeros((-len(bits)) % 4, dtype=np.uint8)])
    return (bits.reshape(-1, 4) @ _G % 2).astype(np.uint8).ravel()


def hamming74_decode(bits: np.ndarray) -> np.ndarray:
    """Decode 7-bit codewords, correcting up to one bit error per codeword."""
    bits = np.asarray(bits, dtype=np.uint8)
    words = bits[: len(bits) - len(bits) % 7].reshape(-1, 7).copy()
    syndromes = (words @ _H.T % 2) @ np.array([4, 2, 1])
    for row in np.nonzero(syndromes)[0]:
        words[row, _SYNDROME_TO_POS[int(syndromes[row])]] ^= 1
    return words[:, :4].ravel()


CODES = {
    "none": (lambda b: np.asarray(b, dtype=np.uint8), lambda b: np.asarray(b, dtype=np.uint8)),
    "rep3": (lambda b: repetition_encode(b, 3), lambda b: repetition_decode(b, 3)),
    "ham74": (hamming74_encode, hamming74_decode),
}


def protect(bits: np.ndarray, code: str) -> np.ndarray:
    """Robust length header followed by the encoded payload."""
    return np.concatenate([robust_header(len(bits)), CODES[code][0](bits)])


def recover(raw: np.ndarray, code: str) -> np.ndarray:
    """Read the header, decode the payload, and trim it to the stated length."""
    length = read_robust_header(raw)
    decoded = CODES[code][1](raw[ROBUST_HEADER_BITS:])
    return decoded[: min(length, len(decoded))]


def coded_length(n_payload_bits: int, code: str) -> int:
    return len(protect(np.zeros(n_payload_bits, dtype=np.uint8), code))
