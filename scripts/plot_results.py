"""Plot the results of the original runs (figures/results.png).

The numbers below are copied from the runs made during the challenge (May 2026),
one run per configuration. The checkpoints were not kept, so they are not
recomputed here; ``results.csv`` holds the same table.

    python scripts/plot_results.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = "#4c78a8"
ACCENT = "#d9822b"
GREY = "#a5aab3"
OPEN = "#54a24b"


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "results.csv", encoding="utf-8")))
    rows = [r for r in rows if r["kaggle_top1"]]
    labels = [r["label"] for r in rows]
    kaggle = [float(r["kaggle_top1"]) for r in rows]
    colors = {"uniform": BASE, "anticipation": ACCENT, "ensemble": GREY, "open": OPEN}
    cols = [colors[r["kind"]] for r in rows]

    fig, ax = plt.subplots(figsize=(7.4, 3.5), dpi=150)
    y = range(len(rows))[::-1]
    ax.barh(list(y), kaggle, color=cols, height=0.62)
    for yi, v in zip(y, kaggle):
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=9, color="#1f2430")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("Kaggle top-1 accuracy (33 classes, chance = 0.03)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("Closed world (no external weights) vs. open world", fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "results.png")
    plt.close(fig)
    print("Wrote figures/results.png")


if __name__ == "__main__":
    main()
