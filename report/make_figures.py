"""Build the report figures.

Usage (from the repo root):
    python -m experiments.run_robustness
    python -m experiments.run_strength
    python report/make_figures.py

Copies the experiment plots into report/figures/ and draws two extra figures:
an embedding example (cover, stego, amplified difference) and the block order.
"""
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_robustness import MESSAGE, load_covers  # noqa: E402
from stego import dct, metrics  # noqa: E402
from stego.payload import text_to_bits  # noqa: E402

OUT = ROOT / "report" / "figures"


def copy_results():
    for name in ["ber_summary.png", "ber_vs_jpeg.png", "strength_tradeoff.png"]:
        shutil.copy(ROOT / "results" / "figures" / name, OUT / name)


def embedding_example():
    name, cover = load_covers()[0]
    stego = dct.embed(cover, text_to_bits(MESSAGE), strength=25)
    diff = np.abs(stego.astype(int) - cover.astype(int)).sum(axis=2)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    axes[0].imshow(cover)
    axes[0].set_title("(a) cover")
    axes[1].imshow(stego)
    axes[1].set_title(f"(b) stego, PSNR {metrics.psnr(cover, stego):.1f} dB")
    axes[2].imshow(np.clip(diff * 10, 0, 255), cmap="gray")
    axes[2].set_title("(c) |difference| x10")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "embed_example.png", dpi=200)
    plt.close(fig)


def block_order():
    n = 6
    order = sorted((max(r, c), r, c) for r in range(n) for c in range(n))
    grid = np.zeros((n, n), dtype=int)
    for i, (_, r, c) in enumerate(order):
        grid[r, c] = i
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(np.maximum.outer(np.arange(n), np.arange(n)), cmap="Blues", alpha=0.6)
    for r in range(n):
        for c in range(n):
            ax.text(c, r, str(grid[r, c]), ha="center", va="center", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Block visiting order (first 36 blocks)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "block_order.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    copy_results()
    embedding_example()
    block_order()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
