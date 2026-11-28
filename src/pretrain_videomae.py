"""
Self-supervised pretraining loop for VideoMAE / MAE-2D variants.

Run from ``src/``:

    python pretrain_videomae.py experiment=v1_uniform_pretrain
    python pretrain_videomae.py experiment=v2_anticipation_pretrain
    python pretrain_videomae.py experiment=v3_framediff_pretrain
    python pretrain_videomae.py experiment=v4_mae2d_pretrain

Saves an encoder-only checkpoint (compatible with the finetune branch in train.py).

Track A: pretraining uses ``dataset.train_dir`` only, no labels, no external data.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import hydra
import torch
import torch.nn as nn
try:
    import wandb
except ImportError:  # wandb is optional
    wandb = None
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.mae_2d_temporal import build_mae2d_pretrain
from models.video_mae import build_videomae_pretrain
from utils import build_transforms, set_seed


def build_pretrain_model(cfg: DictConfig) -> nn.Module:
    name = cfg.model.name
    if name == "video_mae":
        return build_videomae_pretrain(cfg.model)
    if name == "mae_2d_temporal":
        return build_mae2d_pretrain(cfg.model)
    raise ValueError(f"Unknown pretrain model: {name}")


def build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    lr = float(cfg.training.lr)
    wd = float(cfg.training.get("weight_decay", 0.05))
    betas = (
        float(cfg.training.get("beta1", 0.9)),
        float(cfg.training.get("beta2", 0.95)),
    )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig, iters_per_epoch: int):
    epochs = int(cfg.training.epochs)
    warmup_epochs = int(cfg.training.get("warmup_epochs", 40))
    min_lr_factor = float(cfg.training.get("min_lr_factor", 0.01))
    lr = float(cfg.training.lr)
    total_iters = max(1, epochs * iters_per_epoch)
    warmup_iters = max(1, warmup_epochs * iters_per_epoch)
    warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_iters)
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_iters - warmup_iters),
        eta_min=lr * min_lr_factor,
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_iters])


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    use_wandb = bool(cfg.wandb.enabled) and wandb is not None
    if use_wandb:
        wandb.init(
            project=cfg.wandb.project,
            name=cfg.wandb.run_name or None,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    # All training videos, no val split (SSL).
    train_dir = Path(cfg.dataset.train_dir).resolve()
    train_labels_csv = cfg.dataset.get("train_labels_csv")
    samples = collect_video_samples(
        train_dir,
        labels_csv=Path(train_labels_csv) if train_labels_csv else None,
    )
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        samples = samples[: int(max_samples)]

    # Self-supervised: do not use ImageNet stats (Track A) -> [0.5,0.5,0.5].
    transform = build_transforms(
        image_size=int(cfg.model.get("img_size", 224)),
        is_training=True,
        use_imagenet_norm=False,
        aug_strength=str(cfg.training.get("aug_strength", "basic")),
    )
    dataset = VideoFrameDataset(
        root_dir=train_dir,
        num_frames=int(cfg.dataset.num_frames),
        transform=transform,
        sample_list=samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = build_pretrain_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {cfg.model.name} | params: {n_params/1e6:.1f}M | tokens/video: see encoder")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, iters_per_epoch=len(loader))

    mask_ratio = float(cfg.training.get("mask_ratio", 0.8))
    anticipation_bias = float(cfg.training.get("anticipation_bias", 0.0))
    use_amp = bool(cfg.training.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epochs = int(cfg.training.epochs)
    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Pretrain: epochs={epochs} bs={cfg.training.batch_size} lr={cfg.training.lr} "
        f"wd={cfg.training.get('weight_decay', 0.05)} warmup={cfg.training.get('warmup_epochs', 40)} "
        f"mask={mask_ratio} anticip_bias={anticipation_bias} amp={use_amp}",
        flush=True,
    )

    last_print = time.time()
    global_step = 0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for batch_idx, (videos, _labels) in enumerate(loader):
            videos = videos.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                if cfg.model.name == "video_mae":
                    out = model(
                        videos,
                        mask_ratio=mask_ratio,
                        anticipation_bias=anticipation_bias,
                    )
                else:  # mae_2d_temporal
                    out = model(videos, mask_ratio=mask_ratio)
                loss = out["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item()) * videos.size(0)
            n_seen += videos.size(0)
            global_step += 1

            if time.time() - last_print >= 60:
                lr = optimizer.param_groups[0]["lr"]
                avg = running_loss / max(n_seen, 1)
                print(
                    f"  [pretrain] epoch {epoch + 1}/{epochs} batch {batch_idx + 1}/{len(loader)}"
                    f" | loss {avg:.4f} lr {lr:.2e}",
                    flush=True,
                )
                last_print = time.time()

        epoch_loss = running_loss / max(n_seen, 1)
        print(f"Epoch {epoch + 1}/{epochs} | pretrain loss {epoch_loss:.4f}", flush=True)
        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "pretrain/loss": epoch_loss,
                "lr": optimizer.param_groups[0]["lr"],
            })

        # Save encoder-only checkpoint each epoch (overwrite).
        encoder_state = {
            k: v for k, v in model.state_dict().items() if k.startswith("encoder.")
        }
        payload: Dict[str, Any] = {
            "encoder_state_dict": encoder_state,
            "model_name": cfg.model.name,
            "epoch": epoch + 1,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }
        torch.save(payload, checkpoint_path)

    if use_wandb:
        wandb.summary["final_pretrain_loss"] = epoch_loss
        wandb.finish()

    print(f"Done. Final pretrain loss: {epoch_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
