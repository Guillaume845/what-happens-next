"""
Ensemble multiple checkpoints by averaging softmax logits, then write a submission CSV.

Run from ``src/``:

    python ensemble.py \
        ensemble.checkpoints=[/path/A.pt,/path/B.pt,/path/C.pt,/path/D.pt] \
        dataset.submission_output=/path/to/ensemble_submission.csv

Each checkpoint must be produced by ``train.py`` (its saved ``config`` is used to
rebuild the matching architecture).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from create_submission import discover_all_test_videos, load_manifest_video_names, resolve_video_dirs
from dataset.video_dataset import VideoFrameDataset
from train import build_model
from utils import build_transforms


def _build_from_ckpt(ckpt: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    cfg = OmegaConf.create(ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


@torch.no_grad()
def _infer_one_model(
    model: torch.nn.Module,
    test_dirs: List[Path],
    num_frames: int,
    image_size: int,
    use_imagenet_norm: bool,
    test_root: Path,
    batch_size: int,
    device: torch.device,
    num_workers: int,
    tta: bool = False,
) -> torch.Tensor:
    """
    Forward all test videos through ``model`` and return softmax probabilities.

    tta=True applies 5-crop TTA at inference (center + 4 corners of a slightly
    larger resize). Same crop is applied to all T frames of a video to keep
    temporal consistency. Final probabilities are averaged across the 5 crops.
    """
    transform = build_transforms(
        image_size=image_size, is_training=False, use_imagenet_norm=use_imagenet_norm
    )
    dataset = VideoFrameDataset(
        root_dir=test_root,
        num_frames=num_frames,
        transform=transform,
        sample_list=[(p, 0) for p in test_dirs],
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    out = []
    for video_batch, _ in loader:
        video_batch = video_batch.to(device)
        if tta:
            # 5-crop TTA: center + 4 corners. Same crop across all frames.
            # video_batch is (B, T, C, H, W). We make 5 spatial variants by zooming.
            B, T, C, H, W = video_batch.shape
            margin = max(8, H // 16)
            views = []
            big = torch.nn.functional.interpolate(
                video_batch.reshape(B * T, C, H, W),
                size=(H + margin, W + margin),
                mode="bilinear",
                align_corners=False,
            ).reshape(B, T, C, H + margin, W + margin)
            for top, left in [
                (margin // 2, margin // 2),  # center
                (0, 0),                       # top-left
                (0, margin),                  # top-right
                (margin, 0),                  # bottom-left
                (margin, margin),             # bottom-right
            ]:
                crop = big[:, :, :, top : top + H, left : left + W]
                views.append(crop)
            logits_sum = None
            for v in views:
                lo = model(v)
                p = F.softmax(lo, dim=1)
                logits_sum = p if logits_sum is None else logits_sum + p
            probs = logits_sum / len(views)
        else:
            logits = model(video_batch)
            probs = F.softmax(logits, dim=1)
        out.append(probs.cpu())
    return torch.cat(out, dim=0)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    ensemble_cfg = cfg.get("ensemble") or OmegaConf.create({})
    checkpoints = list(ensemble_cfg.get("checkpoints", []))
    if not checkpoints:
        raise SystemExit("Provide ensemble.checkpoints=[<path1>,<path2>,...] (Hydra list).")

    weights = list(ensemble_cfg.get("weights", []))
    if not weights:
        weights = [1.0] * len(checkpoints)
    if len(weights) != len(checkpoints):
        raise SystemExit("ensemble.weights must have the same length as ensemble.checkpoints.")

    # Resolve test videos once.
    test_root = Path(cfg.dataset.test_dir).resolve()
    manifest_cfg = cfg.dataset.get("test_manifest")
    if manifest_cfg:
        manifest_path = Path(str(manifest_cfg)).resolve()
        video_names = load_manifest_video_names(manifest_path)
        video_dirs = resolve_video_dirs(test_root, video_names)
    else:
        video_names, video_dirs = discover_all_test_videos(test_root)
    print(f"Test set: {len(video_dirs)} videos")

    use_tta = bool(ensemble_cfg.get("tta", False))
    print(f"TTA enabled: {use_tta}")

    # Accumulate weighted softmax probabilities.
    accum: torch.Tensor | None = None
    total_weight = 0.0
    for ckpt_path, w in zip(checkpoints, weights):
        ckpt_path = Path(ckpt_path).resolve()
        print(f"Loading {ckpt_path} (weight={w})", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = _build_from_ckpt(ckpt, device)
        num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))
        # Each ckpt knows its own image_size and norm (V-JEPA 2 at 256, VideoMAE at 224).
        saved_cfg = ckpt.get("config", {}) or {}
        saved_model_cfg = saved_cfg.get("model", {}) if isinstance(saved_cfg, dict) else {}
        image_size = int(saved_model_cfg.get("img_size", 224))
        use_imagenet_norm = bool(saved_model_cfg.get("pretrained", ckpt.get("pretrained", False)))
        print(f"  image_size={image_size}  num_frames={num_frames}  imagenet_norm={use_imagenet_norm}")
        probs = _infer_one_model(
            model,
            video_dirs,
            num_frames=num_frames,
            image_size=image_size,
            use_imagenet_norm=use_imagenet_norm,
            test_root=test_root,
            batch_size=int(cfg.training.batch_size),
            device=device,
            num_workers=int(cfg.training.num_workers),
            tta=use_tta,
        )
        accum = w * probs if accum is None else accum + w * probs
        total_weight += float(w)
        del model
        torch.cuda.empty_cache()

    accum = accum / max(total_weight, 1e-6)
    preds = accum.argmax(dim=1).tolist()

    output_path = Path(cfg.dataset.submission_output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_name", "predicted_class"])
        for name, pred in zip(video_names, preds):
            writer.writerow([name, int(pred)])
    print(f"Wrote ensemble submission ({len(preds)} rows) to {output_path}")


if __name__ == "__main__":
    main()
