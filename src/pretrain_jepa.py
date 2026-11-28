"""
Self-supervised V-JEPA pretraining on the train set.

Loops over (B, T, C, H, W) batches (labels ignored). For each clip:
  - sample a random subset of frames as targets (Nt), the rest as context (Nc).
  - online encoder + transformer predictor try to reproduce the target features
    produced by an EMA copy of the encoder.
  - SmoothL1 loss; EMA momentum update after each step.

Writes a checkpoint with `online_encoder_state_dict` so VideoJEPAClassifier
can pick it up at fine-tune time.
"""

from __future__ import annotations

import time
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
try:
    import wandb
except ImportError:  # wandb is optional
    wandb = None
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.video_jepa import VideoJEPAPretrain, sample_jepa_mask
from utils import build_transforms, set_seed, split_train_val


def build_optimizer(model, cfg: DictConfig):
    name = str(cfg.training.get("optimizer", "adamw")).lower()
    lr = float(cfg.training.lr)
    wd = float(cfg.training.get("weight_decay", 0.0))
    # Only optimize parameters with requires_grad (skips the EMA target encoder).
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer, cfg: DictConfig, iters_per_epoch: int):
    epochs = int(cfg.training.epochs)
    warmup_epochs = int(cfg.training.get("warmup_epochs", 0))
    min_lr_factor = float(cfg.training.get("min_lr_factor", 0.01))
    lr = float(cfg.training.lr)

    total_iters = max(1, epochs * iters_per_epoch)
    warmup_iters = max(0, warmup_epochs * iters_per_epoch)
    if warmup_iters > 0:
        warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_iters)
        cosine = CosineAnnealingLR(
            optimizer, T_max=max(1, total_iters - warmup_iters), eta_min=lr * min_lr_factor
        )
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_iters])
    return CosineAnnealingLR(optimizer, T_max=total_iters, eta_min=lr * min_lr_factor)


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
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Pretrain reads ALL train videos (val split unused, we don't need labels here).
    train_dir = Path(cfg.dataset.train_dir).resolve()
    all_samples = collect_video_samples(train_dir)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        all_samples = all_samples[: int(max_samples)]
    train_samples, _ = split_train_val(
        all_samples, val_ratio=0.0, seed=int(cfg.dataset.seed)
    )

    # SSL: pretrained=False so we use [0.5, 0.5, 0.5] normalization
    # (matches the regime in which the from-scratch encoder will be used downstream).
    aug_strength = str(cfg.training.get("aug_strength", "basic"))
    train_transform = build_transforms(
        is_training=True, use_imagenet_norm=False, aug_strength=aug_strength
    )

    num_frames = int(cfg.dataset.num_frames)
    train_dataset = VideoFrameDataset(
        root_dir=train_dir,
        num_frames=num_frames,
        transform=train_transform,
        sample_list=train_samples,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    jepa_cfg = cfg.model
    model = VideoJEPAPretrain(
        embed_dim=int(jepa_cfg.get("embed_dim", 512)),
        max_frames=int(jepa_cfg.get("max_frames", 32)),
        predictor_layers=int(jepa_cfg.get("predictor_layers", 2)),
        predictor_heads=int(jepa_cfg.get("predictor_heads", 8)),
        ema_momentum=float(jepa_cfg.get("ema_momentum", 0.996)),
    ).to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, iters_per_epoch=len(train_loader))

    num_target = int(jepa_cfg.get("num_target", max(1, num_frames // 2)))
    print(
        f"V-JEPA pretrain | T={num_frames} Nt={num_target} "
        f"| optimizer={cfg.training.get('optimizer', 'adamw')} lr={cfg.training.lr} "
        f"wd={cfg.training.get('weight_decay', 0.0)} | EMA={jepa_cfg.get('ema_momentum', 0.996)}",
        flush=True,
    )

    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(int(cfg.training.epochs)):
        model.train()
        running_loss = 0.0
        running_var = 0.0  # track target feature variance (collapse monitor)
        total = 0
        last_print = time.time()

        bar = tqdm(train_loader, desc=f"Pretrain {epoch + 1}/{cfg.training.epochs}", leave=False)
        for batch_idx, (video_batch, _labels) in enumerate(bar):
            video_batch = video_batch.to(device, non_blocking=True)
            b = video_batch.shape[0]

            ctx_idx, tgt_idx = sample_jepa_mask(b, num_frames, num_target, device=device)

            optimizer.zero_grad(set_to_none=True)
            predicted, target = model(video_batch, ctx_idx, tgt_idx)
            loss = F.smooth_l1_loss(predicted, target)
            loss.backward()
            optimizer.step()
            scheduler.step()
            model.update_target_encoder()

            with torch.no_grad():
                # Variance across the batch+time dim of target features per coord, then averaged.
                # Drops to ~0 if the encoder collapses.
                var = target.flatten(0, 1).var(dim=0).mean().item()

            running_loss += float(loss.item()) * b
            running_var += float(var) * b
            total += b
            global_step += 1

            avg_loss = running_loss / total
            avg_var = running_var / total
            bar.set_postfix(loss=f"{avg_loss:.4f}", var=f"{avg_var:.4f}")

            if time.time() - last_print >= 60:
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  [pretrain] epoch {epoch + 1} batch {batch_idx + 1}/{len(train_loader)}"
                    f" | loss {avg_loss:.4f} feat_var {avg_var:.4f} lr {cur_lr:.2e}",
                    flush=True,
                )
                last_print = time.time()

        epoch_loss = running_loss / max(total, 1)
        epoch_var = running_var / max(total, 1)
        print(
            f"Epoch {epoch + 1}/{cfg.training.epochs} | pretrain loss {epoch_loss:.4f} "
            f"| target feat_var {epoch_var:.4f}"
        )

        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "pretrain/loss": epoch_loss,
                "pretrain/feat_var": epoch_var,
                "lr": optimizer.param_groups[0]["lr"],
            })

        # Save after every epoch, fine-tune can resume from any of them.
        torch.save({
            "online_encoder_state_dict": model.online_encoder.state_dict(),
            "target_encoder_state_dict": model.target_encoder.state_dict(),
            "predictor_state_dict": model.predictor.state_dict(),
            "epoch": epoch + 1,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }, checkpoint_path)
        print(f"  Saved encoder checkpoint to {checkpoint_path}")

    if use_wandb:
        wandb.summary["pretrain_final_loss"] = epoch_loss
        wandb.summary["pretrain_final_feat_var"] = epoch_var
        wandb.finish()

    print(f"Done. Final pretrain loss: {epoch_loss:.4f} | feat_var: {epoch_var:.4f}")


if __name__ == "__main__":
    main()
