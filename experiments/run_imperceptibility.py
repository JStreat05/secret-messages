
"""Compare LSB and DCT imperceptibility and payload capacity.

Usage: python -m experiments.run_imperceptibility
Writes results/tables/imperceptibility.csv
"""

import csv
from pathlib import Path

from stego import dct, lsb, metrics
from stego.attacks import load_image
from stego.payload import HEADER_BITS, ROBUST_HEADER_BITS, text_to_bits

COVERS = Path("data/covers")
OUT = Path("results/tables/imperceptibility.csv")

MESSAGE = "Hidden in plain sight! " * 3
DCT_STRENGTH = 25


def main():
    bits = text_to_bits(MESSAGE)
    rows = []

    cover_paths = (
        sorted(COVERS.glob("*.png")) +
        sorted(COVERS.glob("*.jpg"))
    )

    if not cover_paths:
        raise FileNotFoundError("No PNG or JPG cover images found.")

    for path in cover_paths:
        cover = load_image(path)

        # LSB with 1 and 2 embedded bits per channel value
        for n_bits in (1, 2):
            capacity = lsb.capacity_bits(cover.shape, n_bits) - HEADER_BITS

            stego = lsb.embed(cover, bits, n_bits)

            rows.append({
                "image": path.name,
                "method": f"lsb{n_bits}",
                "strength": "",
                "payload_bits": len(bits),
                "psnr": metrics.psnr(cover, stego),
                "ssim": metrics.ssim(cover, stego),
                "payload_bpp": metrics.bits_per_pixel(len(bits), cover.shape),
                "max_payload_bits": capacity,
                "max_capacity_bpp": metrics.bits_per_pixel(capacity, cover.shape),
            })

        # DCT with the project's default strength
        capacity = dct.capacity_bits(cover.shape) - ROBUST_HEADER_BITS

        stego = dct.embed(cover, bits, strength=DCT_STRENGTH)

        rows.append({
            "image": path.name,
            "method": "dct",
            "strength": DCT_STRENGTH,
            "payload_bits": len(bits),
            "psnr": metrics.psnr(cover, stego),
            "ssim": metrics.ssim(cover, stego),
            "payload_bpp": metrics.bits_per_pixel(len(bits), cover.shape),
            "max_payload_bits": capacity,
            "max_capacity_bpp": metrics.bits_per_pixel(capacity, cover.shape),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image", "method", "strength", "payload_bits",
        "psnr", "ssim", "payload_bpp",
        "max_payload_bits", "max_capacity_bpp"
    ]

    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
