"""PSNR / SSIM and capacity for each method on every cover image.

Usage: python -m experiments.run_imperceptibility
Writes results/tables/imperceptibility.csv
"""
import csv
from pathlib import Path

import numpy as np

from stego import lsb, metrics
from stego.attacks import load_image

COVERS = Path("data/covers")
OUT = Path("results/tables/imperceptibility.csv")


def main():
    rows = []
    rng = np.random.default_rng(0)
    for path in sorted(COVERS.glob("*.png")) + sorted(COVERS.glob("*.jpg")):
        cover = load_image(path)
        for n_bits in (1, 2):
            cap = lsb.capacity_bits(cover.shape, n_bits) - 32
            bits = rng.integers(0, 2, cap, dtype=np.uint8)  # fill to capacity
            stego = lsb.embed(cover, bits, n_bits)
            rows.append({
                "image": path.name, "method": f"lsb{n_bits}",
                "psnr": metrics.psnr(cover, stego), "ssim": metrics.ssim(cover, stego),
                "bpp": metrics.bits_per_pixel(cap, cover.shape),
            })
        # TODO: add DCT rows once stego.dct is implemented
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "method", "psnr", "ssim", "bpp"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
