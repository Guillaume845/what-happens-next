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
    test = lambda label: float(by_label[label]["test_top1"])  # noqa: E731
    runs = [test("V1 uniform masking (run A)"), test("V1 uniform masking (run B)")]
    uniform = sum(runs) / len(runs)
    anticip = test("V2 anticipation masking")
    bars = [
        ("Uniform masking\n(mean over runs)", uniform, UNIFORM),
        ("Anticipation-biased\nmasking", anticip, ANTICIP),
        ("V-JEPA 2 ViT-L,\n4 frames", test("V-JEPA 2 ViT-L + attentive probe + 5-crop TTA"), OPEN),
        ("V-JEPA 2 ViT-L,\n8 frames + LoRA", test("V-JEPA 2 ViT-L + attentive probe + LoRA r=16"), OPEN),
    ]
    xs = [0, 1, 2.5, 3.5]
    fig, ax = plt.subplots(figsize=(7.2, 4.1), dpi=160)
    for x, (name, v, c) in zip(xs, bars):
        ax.bar(x, v, color=c, width=0.62)
        top = max(runs) if x == 0 else v
        ax.text(x, top + 0.014, f"{v:.3f}", ha="center", fontsize=9.5, color=INK,
                weight="bold" if c == ANTICIP else "normal")
    # the two uniform runs, so the spread between identical recipes is visible
    ax.plot([0, 0], runs, color=INK, lw=1)
    ax.scatter([0, 0], runs, s=14, color=INK, zorder=3)
    # bracket for the gain
    y = anticip + 0.065
    ax.plot([0, 0, 1, 1], [max(runs) + 0.05, y, y, anticip + 0.04], color=ANTICIP, lw=1.2)
    ax.text(0.5, y + 0.012, f"+{100 * (anticip - uniform):.1f} points", ha="center", fontsize=9.5,
            color=ANTICIP, weight="bold")
    ax.text(0.5, -0.2, "closed world: from scratch, 45k clips", ha="center", fontsize=8.5,
            color=MUTED, transform=ax.get_xaxis_transform())
    ax.text(3.0, -0.2, "open world: pretrained on internet video", ha="center", fontsize=8.5,
            color=MUTED, transform=ax.get_xaxis_transform())
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.8)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("top-1 accuracy on the test set")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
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
        vals = [float(r["holdout_top1"]), float(r["val_dir_top1"]), float(r["test_top1"])]
        ax.plot(xs, vals, "-o", color=c, lw=2, ms=5)
        ax.text(2.06, vals[2], name, va="center", fontsize=8.5, color=c)
    ax.annotate("", xy=(0, 0.425), xytext=(0, 0.60),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
    ax.text(0.05, 0.51, "about 20 points\nof optimism", fontsize=8.5, color=MUTED, va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels(["random hold-out\n(split of the training set)", "official\nvalidation folder",
                        "challenge\ntest set"])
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
