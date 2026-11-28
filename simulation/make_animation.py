"""Build the masking animation shown at the top of the README.

Every mask in the animation is drawn by ``sample_token_mask`` from
``src/models/video_mae.py``, the function used during pretraining. The
random scores are re-seeded for every value of the bias ``b``, so as ``b``
grows the masks are nested: a patch hidden at a small bias stays hidden at a
larger one, and you can watch the masking slide from the first frame to the
last.

    python simulation/make_animation.py              # from the repository root

Outputs:
    figures/masking.gif         the README animation
    figures/mask_schedule.png   per-frame mask ratio as a function of b
    simulation/web/masks.js     masks for the interactive page
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.video_mae import sample_token_mask  # noqa: E402

ASSETS = ROOT / "simulation" / "assets"
FIGURES = ROOT / "figures"
WEB = ROOT / "simulation" / "web"

T, IMG, P = 4, 224, 16
GRID = IMG // P            # 14 patches per side
NP = GRID * GRID           # 196 patches per frame
SEED = 7

# Colours shared by every figure.
INK = "#1f2430"
MUTED = "#8a8f99"
MASK_RGB = np.array([38, 42, 52], dtype=np.float32)   # hidden patches
ACCENT = "#d9822b"                                     # anticipation (V2)
BASE = "#4c78a8"                                       # uniform (V1)


def load_clip(clip_dir: Path) -> np.ndarray:
    """Return the 4 frames of a clip as a (T, IMG, IMG, 3) uint8 array."""
    paths = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != T:
        raise ValueError(f"{clip_dir} should contain {T} frames, found {len(paths)}")
    frames = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        # Center crop to a square, then resize: the same geometry as evaluation.
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((IMG, IMG))
        frames.append(np.asarray(img))
    return np.stack(frames)


def masks_for(bias: float, base_ratio: float, seed: int = SEED) -> np.ndarray:
    """(T, GRID, GRID) boolean array, True = hidden from the encoder."""
    torch.manual_seed(seed)
    m = sample_token_mask(1, T, NP, mask_ratio=base_ratio, anticipation_bias=bias)
    return m.reshape(T, GRID, GRID).numpy()


def apply_mask(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Darken hidden patches and draw a faint grid, frame by frame."""
    up = np.kron(mask, np.ones((P, P), dtype=bool))[..., None]          # (T, IMG, IMG, 1)
    out = frames.astype(np.float32)
    out = np.where(up, 0.93 * MASK_RGB + 0.07 * out, out)
    out[:, ::P, :, :] *= 0.85
    out[:, :, ::P, :] *= 0.85
    return out.clip(0, 255).astype(np.uint8)


def ratio(bias: float, base: float, t: int) -> float:
    return float(np.clip(base + bias * (t / (T - 1) - 0.5), 0.0, 0.99))


def render_frame(clip: np.ndarray, label: str, bias: float, base: float) -> np.ndarray:
    mask = masks_for(bias, base)
    shown = apply_mask(clip, mask)
    fig = plt.figure(figsize=(9.6, 3.9), dpi=100)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, T, height_ratios=[4.2, 1.0], hspace=0.08, wspace=0.05,
                          left=0.02, right=0.98, top=0.86, bottom=0.06)
    mode = "uniform masking" if bias == 0 else "anticipation-biased masking"
    fig.suptitle(f"What the encoder sees during pretraining:  {mode},  b = {bias:.2f},  r0 = {base:.2f}",
                 color=INK, fontsize=12.5, x=0.02, ha="left", y=0.965)
    fig.text(0.02, 0.885, label, color=MUTED, fontsize=9.5, ha="left")
    for t in range(T):
        ax = fig.add_subplot(gs[0, t])
        ax.imshow(shown[t])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        r = mask[t].mean()
        bx = fig.add_subplot(gs[1, t])
        bx.barh([0], [r], color=ACCENT if bias > 0 else BASE, height=0.55)
        bx.barh([0], [1 - r], left=[r], color="#e6e8ec", height=0.55)
        bx.set_xlim(0, 1)
        bx.set_yticks([])
        bx.set_xticks([])
        for s in bx.spines.values():
            s.set_visible(False)
        bx.text(0.0, -0.75, f"frame {t + 1}   {100 * r:.0f}% hidden", color=INK, fontsize=9.5,
                va="center", ha="left", transform=bx.transData)
        bx.set_ylim(-1.1, 0.5)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def make_gif(clip: np.ndarray, label: str) -> None:
    base = 0.78
    # (bias, how long to show it in ms): hold on uniform, slide to the V2
    # setting b = 0.30, hold, push to 0.45, then come back.
    steps = [(0.0, 1600)]
    steps += [(float(b), 90) for b in np.linspace(0, 0.30, 16)[1:]]
    steps += [(0.30, 2200)]
    steps += [(float(b), 90) for b in np.linspace(0.30, 0.45, 6)[1:]]
    steps += [(0.45, 900)]
    steps += [(float(b), 70) for b in np.linspace(0.45, 0.0, 14)[1:-1]]
    images = [Image.fromarray(render_frame(clip, label, round(b, 3), base)) for b, _ in steps]
    images = [im.quantize(colors=192, method=Image.Quantize.MEDIANCUT) for im in images]
    FIGURES.mkdir(exist_ok=True)
    images[0].save(FIGURES / "masking.gif", save_all=True, append_images=images[1:],
                   duration=[d for _, d in steps], loop=0, optimize=True, disposal=1)


def make_schedule_plot() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    ts = np.arange(T)
    for b, c, lw in [(0.0, BASE, 2.2), (0.15, "#b9a07a", 1.4), (0.30, ACCENT, 2.6), (0.45, "#9c5a1c", 1.4)]:
        rs = [ratio(b, 0.78 if b else 0.80, t) for t in ts]
        name = "uniform, r = 0.80 (V1)" if b == 0 else f"b = {b:.2f}" + ("  (V2)" if b == 0.30 else "")
        ax.plot(ts + 1, rs, marker="o", color=c, lw=lw, label=name)
    ax.set_xticks(ts + 1)
    ax.set_xlabel("frame")
    ax.set_ylabel("fraction of patches hidden")
    ax.set_ylim(0.5, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(r"Per-frame mask ratio  $r_t = r_0 + b\,(t/(T-1) - 1/2)$,  $r_0 = 0.78$", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "mask_schedule.png")
    plt.close(fig)


def export_web(clips: list[tuple[str, Path]]) -> None:
    """Masks for every (b, r0) on a grid, plus the clips as base64 JPEGs."""
    import base64
    import io

    WEB.mkdir(parents=True, exist_ok=True)
    biases = [round(x, 2) for x in np.arange(-0.30, 0.601, 0.05)]
    bases = [0.6, 0.7, 0.78, 0.8, 0.9]
    masks = {}
    for r0 in bases:
        for b in biases:
            m = masks_for(b, r0)
            masks[f"{r0:.2f}|{b:.2f}"] = "".join("1" if v else "0" for v in m.reshape(-1))
    data_clips = []
    for label, d in clips:
        frames = load_clip(d)
        enc = []
        for f in frames:
            buf = io.BytesIO()
            Image.fromarray(f).save(buf, format="JPEG", quality=85)
            enc.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
        data_clips.append({"label": label, "frames": enc})
    payload = {"T": T, "grid": GRID, "biases": biases, "bases": bases, "masks": masks, "clips": data_clips}
    (WEB / "masks.js").write_text("window.MASK_DATA = " + json.dumps(payload) + ";\n", encoding="utf-8")


def main() -> None:
    meta = json.loads((ASSETS / "clips.json").read_text(encoding="utf-8"))
    clips = [(c["label"], ASSETS / c["folder"]) for c in meta]
    label, folder = clips[0]
    make_gif(load_clip(folder), f"Clip from the validation set, true class: “{label}”")
    make_schedule_plot()
    export_web(clips)
    print("Wrote figures/masking.gif, figures/mask_schedule.png and simulation/web/masks.js")


if __name__ == "__main__":
    main()
