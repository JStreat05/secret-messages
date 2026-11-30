"""Bit error rate vs. attack strength for each method (and with/without ECC).

Usage: python -m experiments.run_robustness
Writes results/tables/robustness.csv and results/figures/ber_vs_<attack>.png
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from stego import lsb, metrics
from stego.attacks import SWEEPS, load_image
from stego.payload import text_to_bits

COVERS = Path("data/covers")
TABLES = Path("results/tables")
FIGS = Path("results/figures")
MESSAGE = "Hidden in plain sight! " * 20

# name -> (embed(cover, bits), extract(stego)); add DCT and ECC variants here
METHODS = {
    "lsb1": (lambda c, b: lsb.embed(c, b, 1), lambda s: lsb.extract(s, 1)),
}


def main():
    bits = text_to_bits(MESSAGE)
    rows = []
    for path in sorted(COVERS.glob("*.png")):
        cover = load_image(path)
        for mname, (emb, ext) in METHODS.items():
            stego = emb(cover, bits)
            for aname, (attack, levels) in SWEEPS.items():
                for level in levels:
                    attacked = attack(stego, level)
                    try:
                        ber = metrics.bit_error_rate(bits, ext(attacked))
                    except Exception:
                        ber = 1.0
                    rows.append({"image": path.name, "method": mname, "attack": aname, "level": level, "ber": ber})
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    with (TABLES / "robustness.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "method", "attack", "level", "ber"])
        w.writeheader()
        w.writerows(rows)
    for aname in SWEEPS:
        fig, ax = plt.subplots()
        for mname in METHODS:
            sel = [r for r in rows if r["attack"] == aname and r["method"] == mname]
            levels = sorted({r["level"] for r in sel})
            ax.plot(levels, [np.mean([r["ber"] for r in sel if r["level"] == l]) for l in levels], marker="o", label=mname)
        ax.set(xlabel=aname, ylabel="bit error rate", title=f"BER vs {aname}")
        ax.legend()
        fig.savefig(FIGS / f"ber_vs_{aname}.png", dpi=150)
        plt.close(fig)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
