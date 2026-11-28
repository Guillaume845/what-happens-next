"""Plot the results of the original runs.

The numbers come from ``results.csv``, which copies the runs made during the
challenge (May 2026), one run per configuration. The checkpoints were not kept,
so nothing is recomputed here.

    python scripts/plot_results.py

Writes figures/results.png and figures/calibration.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK = "#1f2430"
MUTED = "#6b7280"
UNIFORM = "#8aa4c8"
ANTICIP = "#d9822b"
OPEN = "#54a24b"
TEAM = "#b8bcc6"

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#c9ccd3", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK})


def load() -> list[dict]:
    with open(ROOT / "results.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def results_figure(rows: list[dict]) -> None:
    by_label = {r["label"]: r for r in rows}
    bars = [
        ("Uniform masking, run A", by_label["V1 uniform masking (run A)"], UNIFORM),
        ("Uniform masking, run B", by_label["V1 uniform masking (run B)"], UNIFORM),
        ("Anticipation-biased masking", by_label["V2 anticipation masking"], ANTICIP),
        ("V-JEPA 2 ViT-L, 4 frames", by_label["V-JEPA 2 ViT-L + attentive probe + 5-crop TTA"], OPEN),
        ("V-JEPA 2 ViT-L, 8 frames, LoRA", by_label["V-JEPA 2 ViT-L + attentive probe + LoRA r=16"], OPEN),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.3), dpi=160)
    ys = [4.6, 3.6, 2.6, 1.0, 0.0]
    for y, (name, r, c) in zip(ys, bars):
        v = float(r["kaggle_top1"])
        ax.barh(y, v, color=c, height=0.72)
        ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=9.5, color=INK,
                weight="bold" if c == ANTICIP else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars])
    ax.text(0.003, 5.25, "CLOSED WORLD  ·  no pretrained weights, 45k training clips", fontsize=8.2,
            color=MUTED, va="center")
    ax.text(0.003, 1.65, "OPEN WORLD  ·  encoder pretrained on internet video", fontsize=8.2,
            color=MUTED, va="center")
    ax.set_xlim(0, 0.72)
    ax.set_ylim(-0.6, 5.55)
    ax.set_xlabel("Kaggle top-1 accuracy, 33 classes (chance = 0.03)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "results.png")
    plt.close(fig)


def calibration_figure(rows: list[dict]) -> None:
    runs = [r for r in rows if r["group"] == "main"]
    names = {"V1 uniform masking (run A)": ("uniform, run A", UNIFORM),
             "V1 uniform masking (run B)": ("uniform, run B", "#5f7fae"),
             "V2 anticipation masking": ("anticipation-biased", ANTICIP)}
    xs = [0, 1, 2]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
    for r in runs:
        name, c = names[r["label"]]
        vals = [float(r["holdout_top1"]), float(r["val_dir_top1"]), float(r["kaggle_top1"])]
        ax.plot(xs, vals, "-o", color=c, lw=2, ms=5)
        ax.text(2.06, vals[2], name, va="center", fontsize=8.5, color=c)
    ax.annotate("", xy=(0, 0.425), xytext=(0, 0.60),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
    ax.text(0.05, 0.51, "about 20 points\nof optimism", fontsize=8.5, color=MUTED, va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels(["random hold-out\n(split of the training set)", "official\nvalidation folder",
                        "Kaggle\ntest set"])
    ax.set_xlim(-0.25, 2.75)
    ax.set_ylim(0.34, 0.66)
    ax.set_ylabel("top-1 accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "calibration.png")
    plt.close(fig)


def main() -> None:
    rows = load()
    results_figure(rows)
    calibration_figure(rows)
    print("Wrote figures/results.png and figures/calibration.png")


if __name__ == "__main__":
    main()
