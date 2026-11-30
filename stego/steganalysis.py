"""Detecting hidden messages (Approach step 5).

Chi-square attack of Westfeld & Pfitzmann (1999): LSB embedding equalizes the
histogram counts of each "pair of values" (2k, 2k+1). Compare observed counts
against the expected average of each pair; a p-value near 1 suggests embedding.
Also consider RS analysis (Fridrich et al. 2001) if time allows.
"""
import numpy as np


def pair_histogram(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts of even values, counts of odd values) for each pair (2k, 2k+1)."""
    hist = np.bincount(np.asarray(channel, dtype=np.uint8).ravel(), minlength=256)
    return hist[0::2], hist[1::2]


def chi_square_test(channel: np.ndarray) -> float:
    """Return the probability that the channel contains LSB-embedded data."""
    raise NotImplementedError("TODO: chi-square attack (proposal step 5)")


def chi_square_sweep(channel: np.ndarray, steps: int = 20) -> np.ndarray:
    """Run the test on growing prefixes of the image (classic embedding-probability plot)."""
    raise NotImplementedError("TODO")
