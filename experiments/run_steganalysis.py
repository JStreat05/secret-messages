
"""Compare chi-square steganalysis across RGB channels.

Tests clean covers, LSB-1, LSB-2, and DCT embedding.
Records full-channel p-values and maximum prefix-scan p-values.

The prefix maximum is an exploratory score, not a calibrated
statistical detection probability.
"""

import csv
from pathlib import Path

import numpy as np

from stego import dct, lsb, steganalysis
from stego.attacks import load_image
from stego.payload import HEADER_BITS, ROBUST_HEADER_BITS, text_to_bits


COVERS = Path("data/covers")
OUT = Path("results/tables/steganalysis.csv")

MESSAGE = "Hidden in plain sight! " * 3
DCT_STRENGTH = 25
HIGH_EMBEDDING_RATE = 0.25

CHANNELS = {
    0: "Red",
    1: "Green",
    2: "Blue",
}

PREFIX_FRACTIONS = np.linspace(0.05, 1.0, 20)


def measure(image_name, method, image, payload_bits, capacity_bits):
    """Record chi-square results separately for each RGB channel."""
    rows = []

    for channel_index, channel_name in CHANNELS.items():
        values = image[:, :, channel_index].ravel()

        full_p = steganalysis.chi_square_test(values)

        prefix_results = [
            steganalysis.chi_square_test(
                values[:int(len(values) * fraction)]
            )
            for fraction in PREFIX_FRACTIONS
        ]

        best_index = int(np.argmax(prefix_results))

        rows.append({
            "image": image_name,
            "method": method,
            "channel": channel_name,
            "payload_bits": payload_bits,
            "usable_capacity_bits": capacity_bits,
            "embedding_rate": (
                payload_bits / capacity_bits if capacity_bits > 0 else 0
            ),
            "full_channel_p": full_p,
            "max_prefix_p": prefix_results[best_index],
            "max_prefix_fraction": PREFIX_FRACTIONS[best_index],
        })

    return rows


def main():
    common_bits = text_to_bits(MESSAGE)
    rng = np.random.default_rng(0)
    rows = []

    cover_paths = (
        sorted(COVERS.glob("*.png")) +
        sorted(COVERS.glob("*.jpg"))
    )

    if not cover_paths:
        raise FileNotFoundError("No PNG or JPG cover images found.")

    for path in cover_paths:
        cover = load_image(path)

        rows.extend(
            measure(path.name, "cover", cover, 0, 0)
        )

        # Same payload across LSB-1 and LSB-2.
        for n_bits in (1, 2):
            capacity = (
                lsb.capacity_bits(cover.shape, n_bits) - HEADER_BITS
            )
            stego = lsb.embed(cover, common_bits, n_bits)

            rows.extend(
                measure(
                    path.name,
                    f"lsb{n_bits}_same_payload",
                    stego,
                    len(common_bits),
                    capacity,
                )
            )

        # DCT comparison.
        dct_capacity = (
            dct.capacity_bits(cover.shape) - ROBUST_HEADER_BITS
        )
        dct_stego = dct.embed(
            cover, common_bits, strength=DCT_STRENGTH
        )

        rows.extend(
            measure(
                path.name,
                "dct_same_payload",
                dct_stego,
                len(common_bits),
                dct_capacity,
            )
        )

        # Higher-rate LSB experiments.
        for n_bits in (1, 2):
            capacity = (
                lsb.capacity_bits(cover.shape, n_bits) - HEADER_BITS
            )
            high_rate_length = int(capacity * HIGH_EMBEDDING_RATE)

            high_rate_bits = rng.integers(
                0, 2, high_rate_length, dtype=np.uint8
            )

            high_rate_stego = lsb.embed(
                cover, high_rate_bits, n_bits
            )

            rows.extend(
                measure(
                    path.name,
                    f"lsb{n_bits}_25_percent",
                    high_rate_stego,
                    len(high_rate_bits),
                    capacity,
                )
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image",
        "method",
        "channel",
        "payload_bits",
        "usable_capacity_bits",
        "embedding_rate",
        "full_channel_p",
        "max_prefix_p",
        "max_prefix_fraction",
    ]

    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
