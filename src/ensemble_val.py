"""
Compute top-1 / top-5 val accuracy for an ensemble of checkpoints (softmax mean).

Run from ``src/``::

    python ensemble_val.py \
        ensemble.checkpoints=[/path/A.pt,/path/B.pt,/path/C.pt,/path/D.pt]

Each checkpoint must be produced by ``train.py`` (its saved ``config`` is used to
rebuild the architecture). Per-checkpoint top-1 is also printed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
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
    val_samples: List,
    num_frames: int,
    use_imagenet_norm: bool,
    val_root: Path,
    batch_size: int,
    device: torch.device,
    num_workers: int,
):
    transform = build_transforms(is_training=False, use_imagenet_norm=use_imagenet_norm)
    dataset = VideoFrameDataset(
        root_dir=val_root,
        num_frames=num_frames,
        transform=transform,
        sample_list=val_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    probs_list = []
    labels_list = []
    for video_batch, labels in loader:
        video_batch = video_batch.to(device)
        logits = model(video_batch)
        probs_list.append(F.softmax(logits, dim=1).cpu())
        labels_list.append(labels)
    return torch.cat(probs_list, dim=0), torch.cat(labels_list, dim=0)


def _top1_top5(probs: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    top1 = (probs.argmax(dim=1) == labels).float().mean().item()
    _, top5_pred = probs.topk(5, dim=1, largest=True, sorted=True)
    top5 = top5_pred.eq(labels.view(-1, 1)).any(dim=1).float().mean().item()
    return top1, top5


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    ensemble_cfg = cfg.get("ensemble") or OmegaConf.create({})
    checkpoints = list(ensemble_cfg.get("checkpoints", []))
    if not checkpoints:
        raise SystemExit("Provide ensemble.checkpoints=[<path1>,<path2>,...] (Hydra list).")

    weights = list(ensemble_cfg.get("weights", []))
    if not weights:
        weights = [1.0] * len(checkpoints)
    if len(weights) != len(checkpoints):
        raise SystemExit("ensemble.weights length must equal ensemble.checkpoints length.")

    val_root = Path(cfg.dataset.val_dir).resolve()
    val_labels_csv = cfg.dataset.get("val_labels_csv")
    val_samples = collect_video_samples(
        val_root,
        labels_csv=Path(val_labels_csv) if val_labels_csv else None,
    )
    print(f"Val samples: {len(val_samples)}")

    accum: torch.Tensor | None = None
    labels_ref: torch.Tensor | None = None
    total_weight = 0.0
    per_model_top1 = []

    for ckpt_path, w in zip(checkpoints, weights):
        ckpt_path = Path(ckpt_path).resolve()
        print(f"\nLoading {ckpt_path.name} (weight={w})", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = _build_from_ckpt(ckpt, device)
        num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))
        use_imagenet_norm = bool(ckpt.get("pretrained", False))
        probs, labels = _infer_one_model(
            model,
            val_samples,
            num_frames=num_frames,
            use_imagenet_norm=use_imagenet_norm,
            val_root=val_root,
            batch_size=int(cfg.training.batch_size),
            device=device,
            num_workers=int(cfg.training.num_workers),
        )
        top1, top5 = _top1_top5(probs, labels)
        per_model_top1.append((ckpt_path.name, top1, top5))
        print(f"  per-model top-1={top1:.4f}  top-5={top5:.4f}")
        if labels_ref is None:
            labels_ref = labels
        accum = w * probs if accum is None else accum + w * probs
        total_weight += float(w)
        del model
        torch.cuda.empty_cache()

    accum = accum / max(total_weight, 1e-6)
    top1, top5 = _top1_top5(accum, labels_ref)

    print("\n========== Summary ==========")
    for name, t1, t5 in per_model_top1:
        print(f"  {name}: top-1={t1:.4f}  top-5={t5:.4f}")
    print(f"\n  ENSEMBLE ({len(checkpoints)} models): top-1={top1:.4f}  top-5={top5:.4f}")


if __name__ == "__main__":
    main()
