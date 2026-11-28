"""Draw the VideoMAE and JEPA diagrams shown in the README.

Both diagrams start from a real validation clip and a real mask drawn by
``sample_token_mask`` (anticipation bias b = 0.30, base ratio 0.78), so what
the encoder sees in the figure is what it saw during pretraining.

    python simulation/make_diagrams.py              # from the repository root

Outputs:
    figures/videomae_diagram.png
    figures/jepa_diagram.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "simulation"))
from make_animation import ASSETS, GRID, NP, P, T, load_clip  # noqa: E402
from models.video_mae import sample_token_mask  # noqa: E402

FIGURES = ROOT / "figures"
CLIP = "video_69101"  # "Pulling something from left to right"

INK = "#1f2430"
MUTED = "#6b7280"
HIDDEN = np.array([38, 42, 52], dtype=np.float32)
ENC = "#4c78a8"
DEC = "#8aa4c8"
PRED = "#d9822b"
TARGET = "#54a24b"
LOSS = "#c0392b"


def masked_clip(frames: np.ndarray, mask: np.ndarray, keep: str) -> np.ndarray:
    """keep='visible': hide masked patches. keep='hidden': fade the visible ones."""
    out = frames.astype(np.float32).copy()
    for t in range(T):
        for i in range(NP):
            r, c = divmod(i, GRID)
            sl = (t, slice(r * P, (r + 1) * P), slice(c * P, (c + 1) * P))
            if keep == "visible" and mask[t, i]:
                out[sl] = HIDDEN
            if keep == "hidden" and not mask[t, i]:
                out[sl] = 0.18 * out[sl] + 0.82 * 255
    return out.astype(np.uint8)


def strip(fig, frames: np.ndarray, x: float, y: float, w: float, title: str, sub: str) -> None:
    """Four frames side by side, in figure coordinates."""
    gap = 0.004
    fw = (w - 3 * gap) / 4
    fh = fw * fig.get_figwidth() / fig.get_figheight()
    for t in range(T):
        ax = fig.add_axes([x + t * (fw + gap), y, fw, fh])
        ax.imshow(frames[t])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#d0d3da")
    fig.text(x + w / 2, y + fh + 0.035, title, ha="center", fontsize=10, color=INK, weight="bold")
    fig.text(x + w / 2, y - 0.06, sub, ha="center", fontsize=8.5, color=MUTED)


def box(ax, x, y, w, h, color, title, sub=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=color, ec="none", transform=ax.transAxes))
    ax.text(x + w / 2, y + h / 2 + (0.035 if sub else 0), title, ha="center", va="center",
            color="white", fontsize=10, weight="bold", transform=ax.transAxes)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.05, sub, ha="center", va="center", color="white",
                fontsize=8, transform=ax.transAxes)


def arrow(ax, x0, y0, x1, y1, color=INK, style="-|>", ls="-", lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12,
                                 color=color, lw=lw, ls=ls, transform=ax.transAxes))


def features(ax, x, y, w, h, color, seed):
    """Schematic feature vectors: one column per hidden token."""
    rng = np.random.default_rng(seed)
    cols, rows = 7, 6
    cw, rh = w / cols, h / rows
    base = matplotlib.colors.to_rgb(color)
    for i in range(cols):
        for j in range(rows):
            a = 0.25 + 0.75 * rng.random()
            c = tuple(1 - a * (1 - v) for v in base)
            ax.add_patch(plt.Rectangle((x + i * cw, y + j * rh), cw * 0.9, rh * 0.9, fc=c, ec="none",
                                       transform=ax.transAxes))


def get_mask() -> np.ndarray:
    torch.manual_seed(7)
    m = sample_token_mask(1, T, NP, 0.78, anticipation_bias=0.30)
    return m.view(T, NP).numpy()


def videomae(frames: np.ndarray, mask: np.ndarray) -> None:
    fig = plt.figure(figsize=(12, 3.3), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    strip(fig, masked_clip(frames, mask, "visible"), 0.015, 0.36, 0.25,
          "What the encoder sees", "63% hidden in frame 1, 93% in frame 4")
    box(ax, 0.305, 0.36, 0.13, 0.36, ENC, "Encoder", "ViT-B, 12 blocks\nvisible tokens only")
    box(ax, 0.48, 0.36, 0.13, 0.36, DEC, "Decoder", "4 blocks\n+ mask tokens")
    strip(fig, masked_clip(frames, mask, "hidden"), 0.705, 0.36, 0.25,
          "What it must rebuild", "pixels of the hidden patches")
    arrow(ax, 0.268, 0.54, 0.3, 0.54)
    arrow(ax, 0.437, 0.54, 0.477, 0.54)
    arrow(ax, 0.613, 0.54, 0.698, 0.54, color=LOSS)
    ax.text(0.655, 0.6, "MSE", ha="center", fontsize=9.5, color=LOSS, weight="bold", transform=ax.transAxes)
    fig.savefig(FIGURES / "videomae_diagram.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def jepa(frames: np.ndarray, mask: np.ndarray) -> None:
    fig = plt.figure(figsize=(12, 5.0), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    top, bot = 0.6, 0.12
    strip(fig, masked_clip(frames, mask, "visible"), 0.015, top, 0.25, "Context", "visible patches only")
    strip(fig, frames, 0.015, bot, 0.25, "Full clip", "every patch")
    h = 0.24
    box(ax, 0.305, top - 0.005, 0.13, h, ENC, "Context encoder", "trained by gradient")
    box(ax, 0.48, top - 0.005, 0.13, h, PRED, "Predictor", "+ positions of\nthe hidden patches")
    box(ax, 0.305, bot - 0.005, 0.13, h, "#7b8494", "Target encoder", "EMA copy, no gradient")
    arrow(ax, 0.268, top + 0.11, 0.3, top + 0.11)
    arrow(ax, 0.437, top + 0.11, 0.477, top + 0.11)
    arrow(ax, 0.268, bot + 0.11, 0.3, bot + 0.11)
    # EMA link between the two encoders
    arrow(ax, 0.37, top - 0.015, 0.37, bot + h + 0.005, color=MUTED, ls="--", lw=1.1)
    ax.text(0.378, (top + bot + h) / 2 - 0.005, "weights copied\nslowly (EMA)", fontsize=8, color=MUTED,
            va="center", transform=ax.transAxes)
    # feature maps
    features(ax, 0.68, top + 0.01, 0.12, 0.2, PRED, 1)
    features(ax, 0.68, bot + 0.01, 0.12, 0.2, TARGET, 2)
    ax.text(0.74, top + 0.245, "predicted features", ha="center", fontsize=9.5, color=INK, weight="bold",
            transform=ax.transAxes)
    ax.text(0.74, bot + 0.245, "target features", ha="center", fontsize=9.5, color=INK, weight="bold",
            transform=ax.transAxes)
    ax.text(0.74, bot - 0.035, "kept at the hidden positions only", ha="center", fontsize=8.5, color=MUTED,
            transform=ax.transAxes)
    arrow(ax, 0.613, top + 0.11, 0.675, top + 0.11)
    arrow(ax, 0.437, bot + 0.11, 0.675, bot + 0.11)
    # loss between the two feature maps
    ax.annotate("", xy=(0.83, top + 0.11), xytext=(0.83, bot + 0.11), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="<|-|>", color=LOSS, lw=1.6))
    ax.text(0.845, (top + bot) / 2 + 0.11, "L1 distance\nin feature space", fontsize=9.5, color=LOSS,
            weight="bold", va="center", transform=ax.transAxes)
    ax.text(0.845, (top + bot) / 2 + 0.02, "no pixels involved", fontsize=8.5, color=MUTED, va="center",
            transform=ax.transAxes)
    fig.savefig(FIGURES / "jepa_diagram.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    frames = load_clip(ASSETS / CLIP)
    mask = get_mask()
    videomae(frames, mask)
    jepa(frames, mask)
    print("Wrote figures/videomae_diagram.png and figures/jepa_diagram.png")


if __name__ == "__main__":
    main()
