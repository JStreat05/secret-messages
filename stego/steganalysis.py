
"""Chi-square steganalysis for detecting LSB embedding.

Uses the pair-of-values method described by Westfeld and Pfitzmann.
LSB embedding tends to equalize the histogram counts of (0,1), (2,3),
(4,5), etc. A high p-value indicates that this equalization is plausible.
"""

import numpy as np
from scipy.stats import chi2


def pair_histogram(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return even and odd histogram counts for each pair (2k, 2k+1)."""
    values = np.asarray(channel, dtype=np.uint8).ravel()
    hist = np.bincount(values, minlength=256)
    return hist[0::2], hist[1::2]


def chi_square_test(channel: np.ndarray) -> float:
    """Return the chi-square p-value for LSB pair equalization.

    A p-value near 1 suggests that the even/odd histogram pairs
    have become unusually similar, which can indicate LSB embedding.
    """
    even, odd = pair_histogram(channel)

    totals = even.astype(np.float64) + odd.astype(np.float64)
    expected = totals / 2.0

    # Ignore pairs with no observations.
    valid = totals > 0

    if not np.any(valid):
        return 1.0

    even = even[valid].astype(np.float64)
    odd = odd[valid].astype(np.float64)
    expected = expected[valid]

    statistic = np.sum(
        ((even - expected) ** 2 + (odd - expected) ** 2) / expected
    )

    degrees_of_freedom = len(expected)

    return float(chi2.sf(statistic, degrees_of_freedom))


def chi_square_sweep(channel: np.ndarray, steps: int = 20) -> np.ndarray:
    """Run the chi-square test on progressively larger image prefixes."""
    values = np.asarray(channel, dtype=np.uint8).ravel()

    if steps < 1:
        raise ValueError("steps must be at least 1")

    if values.size == 0:
        raise ValueError("channel must not be empty")

    prefix_sizes = np.linspace(
        1, values.size, num=steps, dtype=int
    )

    return np.array(
        [chi_square_test(values[:size]) for size in prefix_sizes],
        dtype=np.float64,
    )
