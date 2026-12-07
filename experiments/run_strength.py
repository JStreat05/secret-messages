"""DCT strength tradeoff: image quality (PSNR) vs. robustness to JPEG.

Usage: python -m experiments.run_strength
Writes results/tables/strength.csv and results/figures/strength_tradeoff.png
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.run_robustness import MESSAGE, load_covers
from stego import attacks, dct, metrics
from stego.payload import text_to_bits

STRENGTHS = [5, 10, 15, 20, 25, 30, 40, 50]
QUALITIES = [70, 50, 40, 30]
TABLES = Path("results/tables")
FIGS = Path("results/figures")


def main():
    bits = text_to_bits(MESSAGE)
    covers = load_covers()
    rows = []
    for s in STRENGTHS:
        for name, cover in covers:
            stego = dct.embed(cover, bits, strength=s)
            row = {"image": name, "strength": s, "psnr": metrics.psnr(cover, stego), "ssim": metrics.ssim(cover, stego)}
            for q in QUALITIES:
                row[f"ber_q{q}"] = metrics.bit_error_rate(bits, dct.extract(attacks.jpeg(stego, q)))
            rows.append(row)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    with (TABLES / "strength.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(key, s):
        return np.mean([r[key] for r in rows if r["strength"] == s])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for q in QUALITIES:
        ax1.plot(STRENGTHS, [mean(f"ber_q{q}", s) for s in STRENGTHS], marker="o", label=f"JPEG q={q}")
    ax1.set(xlabel="DCT strength", ylabel="bit error rate", title="Robustness vs strength", ylim=(-0.02, 0.8))
    ax1.legend()
    ax2.plot(STRENGTHS, [mean("psnr", s) for s in STRENGTHS], marker="o", color="tab:purple")
    ax2.set(xlabel="DCT strength", ylabel="PSNR (dB)", title="Image quality vs strength")
    fig.tight_layout()
    fig.savefig(FIGS / "strength_tradeoff.png", dpi=150)
    plt.close(fig)
    for s in STRENGTHS:
        print(f"strength {s:>3}: PSNR {mean('psnr', s):5.1f} dB  " + "  ".join(f"q{q} {mean(f'ber_q{q}', s):.3f}" for q in QUALITIES))


if __name__ == "__main__":
    main()
