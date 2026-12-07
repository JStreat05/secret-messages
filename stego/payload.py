"""Convert payloads (text, small images) to and from bit arrays.

Every embedded message starts with a 32-bit header giving the payload length in
bits, so the decoder knows where to stop.
"""
import numpy as np

HEADER_BITS = 32


def text_to_bits(text: str) -> np.ndarray:
    data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    return np.unpackbits(data)


def bits_to_text(bits: np.ndarray) -> str:
    bits = np.asarray(bits, dtype=np.uint8)
    bits = bits[: len(bits) - len(bits) % 8]
    return np.packbits(bits).tobytes().decode("utf-8", errors="replace")


def image_to_bits(img: np.ndarray) -> np.ndarray:
    """Flatten a small uint8 image (H, W[, C]) to bits. Shape must be sent separately."""
    return np.unpackbits(np.asarray(img, dtype=np.uint8).ravel())


def bits_to_image(bits: np.ndarray, shape) -> np.ndarray:
    n = int(np.prod(shape)) * 8
    return np.packbits(np.asarray(bits[:n], dtype=np.uint8)).reshape(shape)


def add_header(bits: np.ndarray) -> np.ndarray:
    length = np.array([len(bits)], dtype=">u4").view(np.uint8)
    return np.concatenate([np.unpackbits(length), np.asarray(bits, dtype=np.uint8)])


def read_header(bits: np.ndarray) -> int:
    return int(np.packbits(np.asarray(bits[:HEADER_BITS], dtype=np.uint8)).view(">u4")[0])


# Robust header: each of the 32 length bits is repeated HEADER_REPEAT times and
# majority-voted on read, so one flipped header bit can't lose the whole message.
HEADER_REPEAT = 5
ROBUST_HEADER_BITS = HEADER_BITS * HEADER_REPEAT


def robust_header(n_bits: int) -> np.ndarray:
    return np.repeat(add_header(np.zeros(n_bits, dtype=np.uint8))[:HEADER_BITS], HEADER_REPEAT)


def read_robust_header(bits: np.ndarray) -> int:
    votes = np.asarray(bits[:ROBUST_HEADER_BITS], dtype=np.uint8).reshape(HEADER_BITS, HEADER_REPEAT).sum(axis=1)
    return read_header((votes > HEADER_REPEAT // 2).astype(np.uint8))
