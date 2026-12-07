"""Bit error rate vs. attack strength for each method (and with/without ECC).

Usage: python -m experiments.run_robustness
Writes results/tables/robustness.csv and results/figures/ber_vs_<attack>.png
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from stego import dct, ecc, lsb, metrics
from stego.attacks import SWEEPS, load_image
from stego.payload import text_to_bits

COVERS = Path("data/covers")
TABLES = Path("results/tables")
FIGS = Path("results/figures")
MESSAGE = "Hidden in plain sight! " * 3  # 552 bits: rep3-coded still fits DCT capacity on small covers

# name -> (embed(cover, bits), extract(stego)); add DCT and ECC variants here
def coded(method, code):
    """Wrap a method's raw embed/extract with an error-correcting code (header is coded too)."""
    return (lambda c, b: method.embed_raw(c, ecc.protect(b, code)),
            lambda s: ecc.recover(method.extract_raw(s), code))


METHODS = {
    "lsb1": (lambda c, b: lsb.embed(c, b, 1), lambda s: lsb.extract(s, 1)),
    "dct": (lambda c, b: dct.embed(c, b), dct.extract),
    "dct+rep3": coded(dct, "rep3"),
    "dct+ham74": coded(dct, "ham74"),
}


def load_covers():
    """PNG covers from data/covers/, or built-in sample images if that folder is empty."""
    paths = sorted(COVERS.glob("*.png"))
    if paths:
        return [(p.name, load_image(p)) for p in paths]
    from skimage import data

    print("data/covers/ has no PNGs, using scikit-image sample images")
    return [("astronaut", data.astronaut()), ("coffee", data.coffee()), ("chelsea", data.chelsea())]


def main():
    bits = text_to_bits(MESSAGE)
    rows = []
    for name, cover in load_covers():
        for mname, (emb, ext) in METHODS.items():
            stego = emb(cover, bits)
            for aname, (attack, levels) in SWEEPS.items():
                for level in levels:
                    attacked = attack(stego, level)
                    try:
                        ber = metrics.bit_error_rate(bits, ext(attacked))
                    except Exception:
                        ber = 1.0
                    rows.append({"image": name, "method": mname, "attack": aname, "level": level, "ber": ber})
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    with (TABLES / "robustness.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "method", "attack", "level", "ber"])
        w.writeheader()
        w.writerows(rows)
    xlabels = {"jpeg": "JPEG quality (lower = harsher)", "resize": "resize scale", "noise": "noise sigma",
               "brightness": "brightness factor", "crop": "fraction cropped"}
    for aname in SWEEPS:
        fig, ax = plt.subplots()
        for mname in METHODS:
            sel = [r for r in rows if r["attack"] == aname and r["method"] == mname]
            levels = sorted({r["level"] for r in sel})
            ax.plot(levels, [np.mean([r["ber"] for r in sel if r["level"] == l]) for l in levels], marker="o", label=mname)
        ax.set(xlabel=xlabels.get(aname, aname), ylabel="bit error rate", title=f"Bit error rate vs {aname}", ylim=(-0.02, 0.6))
        ax.axhline(0.5, color="gray", ls=":", lw=1)  # 0.5 = random guessing
        if aname == "jpeg":
            ax.invert_xaxis()
        ax.legend()
        fig.savefig(FIGS / f"ber_vs_{aname}.png", dpi=150)
        plt.close(fig)
    # One summary figure with every attack, for the report
    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(4 * len(SWEEPS), 3.6), sharey=True)
    for ax, aname in zip(axes, SWEEPS):
        for mname in METHODS:
            sel = [r for r in rows if r["attack"] == aname and r["method"] == mname]
            levels = sorted({r["level"] for r in sel})
            ax.plot(levels, [np.mean([r["ber"] for r in sel if r["level"] == l]) for l in levels], marker="o", label=mname)
        ax.set(xlabel=xlabels.get(aname, aname), title=aname, ylim=(-0.02, 0.6))
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        if aname == "jpeg":
            ax.invert_xaxis()
    axes[0].set_ylabel("bit error rate")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ber_summary.png", dpi=150)
    plt.close(fig)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
