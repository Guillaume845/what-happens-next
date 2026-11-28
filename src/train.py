"""
Train a video classifier on folders of frames.

Run from the ``src/`` directory (so ``configs/`` resolves)::

    python train.py
    python train.py experiment=resnet18_baseline

Pick an **experiment** under ``configs/experiment/`` (each one selects a model and can
add more overrides). You can still override any key, e.g. ``model.pretrained=false``.

Training uses ``dataset.train_dir`` and ``split_train_val`` for an internal train/val
split; the dedicated ``dataset.val_dir`` is for ``evaluate.py`` only.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple
import time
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
from tqdm import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.cnn_baseline import CNNBaseline
from models.cnn_lstm import CNNLSTM
from models.mae_2d_temporal import (
    build_mae2d_temporal_classifier,
    load_pretrained_encoder_weights_2d,
)
from models.video_mae import (
    build_videomae_classifier,
    load_pretrained_encoder_weights,
)
from utils import build_transforms, mixup_batch, set_seed, split_train_val


def build_model(cfg: DictConfig) -> nn.Module:
    """Create the model described by cfg.model.name."""
    name = cfg.model.name
    num_classes = int(cfg.model.num_classes)
    pretrained = bool(cfg.model.get("pretrained", False))

    if name == "cnn_baseline":
        return CNNBaseline(num_classes=num_classes, pretrained=pretrained)
    if name == "cnn_lstm":
        hidden = cfg.model.get("lstm_hidden_size", 512)
        return CNNLSTM(
            num_classes=num_classes,
            pretrained=pretrained,
            lstm_hidden_size=int(hidden),
        )
    if name == "video_mae":
        classifier = build_videomae_classifier(cfg.model, num_classes=num_classes)
        ckpt = cfg.model.get("encoder_checkpoint")
        if ckpt:
            load_pretrained_encoder_weights(classifier, str(ckpt))
        return classifier
    if name == "mae_2d_temporal":
        num_frames = int(cfg.dataset.num_frames)
        classifier = build_mae2d_temporal_classifier(
            cfg.model, num_classes=num_classes, num_frames=num_frames
        )
        ckpt = cfg.model.get("encoder_checkpoint")
        if ckpt:
            load_pretrained_encoder_weights_2d(classifier, str(ckpt))
        return classifier
    if name == "video_jepa":
        # Closed world: JEPA-lite encoder (pretrain_jepa.py) + LSTM head.
        from models.video_jepa import VideoJEPAClassifier
        ckpt = cfg.model.get("encoder_checkpoint")
        return VideoJEPAClassifier(
            num_classes=num_classes,
            encoder_checkpoint=str(ckpt) if ckpt else None,
            lstm_hidden_size=int(cfg.model.get("lstm_hidden_size", 512)),
            freeze_encoder=bool(cfg.model.get("freeze_encoder", False)),
        )
    if name == "vjepa2":
        # Track B: V-JEPA 2 from HuggingFace transformers (lazy import).
        from models.vjepa2 import build_vjepa2_classifier
        return build_vjepa2_classifier(cfg.model, num_classes=num_classes)

    raise ValueError(f"Unknown model.name: {name}")


def build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    name = str(cfg.training.get("optimizer", "adam")).lower()
    lr = float(cfg.training.lr)
    wd = float(cfg.training.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        momentum = float(cfg.training.get("momentum", 0.9))
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=wd, nesterov=True
        )
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: DictConfig,
    iters_per_epoch: int,
):
    name = str(cfg.training.get("scheduler", "none")).lower()
    if name == "none":
        return None
    if name != "cosine":
        raise ValueError(f"Unknown scheduler: {name}")

    epochs = int(cfg.training.epochs)
    warmup_epochs = int(cfg.training.get("warmup_epochs", 0))
    min_lr_factor = float(cfg.training.get("min_lr_factor", 0.01))
    lr = float(cfg.training.lr)

    total_iters = max(1, epochs * iters_per_epoch)
    warmup_iters = max(0, warmup_epochs * iters_per_epoch)

    if warmup_iters > 0:
        warmup = LinearLR(
            optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_iters
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_iters - warmup_iters),
            eta_min=lr * min_lr_factor,
        )
        return SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_iters]
        )
    return CosineAnnealingLR(optimizer, T_max=total_iters, eta_min=lr * min_lr_factor)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    mixup_alpha: float,
) -> Tuple[float, float]:
    """Returns (average loss, top-1 accuracy) on the training set for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        data_loader,
        desc=f"Train {epoch + 1}/{total_epochs}",
        leave=False,
    )

    last_print = time.time()
    for batch_idx, (video_batch, labels) in enumerate(progress_bar):
        # video_batch: (B, T, C, H, W), labels: (B,)
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if mixup_alpha > 0.0:
            video_batch, targets_a, targets_b, lam = mixup_batch(
                video_batch, labels, mixup_alpha
            )
        else:
            targets_a, targets_b, lam = labels, labels, 1.0

        optimizer.zero_grad(set_to_none=True)
        logits = model(video_batch)  # (B, num_classes)
        loss = lam * loss_fn(logits, targets_a) + (1.0 - lam) * loss_fn(logits, targets_b)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        running_loss += float(loss.item()) * labels.size(0)
        # Acc reported against the original labels (informative even with mixup)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.size(0)

        average_loss = running_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        progress_bar.set_postfix(loss=f"{average_loss:.4f}", acc=f"{accuracy:.4f}")

        if time.time() - last_print >= 60:
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"  [train] epoch {epoch + 1}/{total_epochs} batch {batch_idx + 1}/{len(data_loader)}"
                f" | loss {average_loss:.4f} acc {accuracy:.4f} lr {current_lr:.2e}",
                flush=True,
            )
            last_print = time.time()

    average_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return average_loss, accuracy


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Tuple[float, float]:
    """Returns (average loss, top-1 accuracy) on the validation loader."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        data_loader,
        desc=f"Val   {epoch + 1}/{total_epochs}",
        leave=False,
    )

    last_print = time.time()
    for batch_idx, (video_batch, labels) in enumerate(progress_bar):
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(video_batch)
        loss = loss_fn(logits, labels)

        running_loss += float(loss.item()) * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.size(0)

        average_loss = running_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        progress_bar.set_postfix(loss=f"{average_loss:.4f}", acc=f"{accuracy:.4f}")

        if time.time() - last_print >= 60:
            print(
                f"  [val]   epoch {epoch + 1}/{total_epochs} batch {batch_idx + 1}/{len(data_loader)}"
                f" | loss {average_loss:.4f} acc {accuracy:.4f}",
                flush=True,
            )
            last_print = time.time()

    average_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return average_loss, accuracy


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

    train_dir = Path(cfg.dataset.train_dir).resolve()
    train_labels_csv = cfg.dataset.get("train_labels_csv")
    all_samples = collect_video_samples(
        train_dir,
        labels_csv=Path(train_labels_csv) if train_labels_csv else None,
    )

    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        all_samples = all_samples[: int(max_samples)]

    train_samples, val_samples = split_train_val(
        all_samples,
        val_ratio=float(cfg.dataset.val_ratio),
        seed=int(cfg.dataset.seed),
    )

    use_imagenet_norm = bool(cfg.model.pretrained)
    aug_strength = str(cfg.training.get("aug_strength", "none"))
    image_size = int(cfg.model.get("img_size", 224))
    train_transform = build_transforms(
        image_size=image_size,
        is_training=True,
        use_imagenet_norm=use_imagenet_norm,
        aug_strength=aug_strength,
    )
    eval_transform = build_transforms(
        image_size=image_size,
        is_training=False,
        use_imagenet_norm=use_imagenet_norm,
    )

    sampling = str(cfg.dataset.get("sampling", "linspace"))
    tail_gamma = float(cfg.dataset.get("tail_gamma", 2.0))
    flip_pair_cfg = cfg.dataset.get("flip_pair")
    flip_pair = tuple(flip_pair_cfg) if flip_pair_cfg else None
    flip_pair_prob = float(cfg.dataset.get("flip_pair_prob", 0.5))
    train_dataset = VideoFrameDataset(
        root_dir=train_dir,
        num_frames=int(cfg.dataset.num_frames),
        transform=train_transform,
        sample_list=train_samples,
        sampling=sampling,
        tail_gamma=tail_gamma,
        flip_pair=flip_pair,
        flip_pair_prob=flip_pair_prob,
    )
    val_dataset = VideoFrameDataset(
        root_dir=train_dir,
        num_frames=int(cfg.dataset.num_frames),
        transform=eval_transform,
        sample_list=val_samples,
        sampling=sampling,
        tail_gamma=tail_gamma,
        # No flip-pair augmentation on val/eval.
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=False,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(cfg).to(device)
    label_smoothing = float(cfg.training.get("label_smoothing", 0.0))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, iters_per_epoch=len(train_loader))
    mixup_alpha = float(cfg.training.get("mixup_alpha", 0.0))

    print(
        f"Optimizer: {cfg.training.get('optimizer', 'adam')} | lr={cfg.training.lr} | "
        f"wd={cfg.training.get('weight_decay', 0.0)} | scheduler={cfg.training.get('scheduler', 'none')} | "
        f"warmup={cfg.training.get('warmup_epochs', 0)} | mixup={mixup_alpha} | "
        f"label_smoothing={label_smoothing} | aug={aug_strength}",
        flush=True,
    )

    best_val_accuracy = 0.0
    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Early stopping on validation loss.
    # Trigger: val_loss has been > (best_val_loss + delta) for `patience` consecutive
    # epochs after the warmup grace period. patience<=0 disables.
    early_stop_patience = int(cfg.training.get("early_stop_patience", 0))
    early_stop_delta = float(cfg.training.get("early_stop_delta", 0.0))
    early_stop_min_epochs = int(
        cfg.training.get("early_stop_min_epochs",
                         int(cfg.training.get("warmup_epochs", 0)) + 5)
    )
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(int(cfg.training.epochs)):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            scheduler,
            device,
            epoch,
            int(cfg.training.epochs),
            mixup_alpha=mixup_alpha,
        )
        val_loss, val_acc = evaluate_epoch(
            model, val_loader, loss_fn, device, epoch, int(cfg.training.epochs)
        )

        print(
            f"Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "train/loss": train_loss,
                "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
            })

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            payload: Dict[str, Any] = {
                "model_state_dict": model.state_dict(),
                "model_name": cfg.model.name,
                "num_classes": int(cfg.model.num_classes),
                "pretrained": bool(cfg.model.get("pretrained", False)),
                "num_frames": int(cfg.dataset.num_frames),
                "val_accuracy": val_acc,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            if cfg.model.name == "cnn_lstm":
                payload["lstm_hidden_size"] = int(
                    cfg.model.get("lstm_hidden_size", 512)
                )

            torch.save(payload, checkpoint_path)
            print(
                f"  Saved new best model to {checkpoint_path} (val acc={val_acc:.4f})"
            )

        # Early stopping on val_loss.
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
        elif val_loss > best_val_loss + early_stop_delta:
            patience_counter += 1
        else:
            # Within tolerance: don't reset, don't increment.
            pass

        if (
            early_stop_patience > 0
            and (epoch + 1) >= early_stop_min_epochs
            and patience_counter >= early_stop_patience
        ):
            print(
                f"Early stopping at epoch {epoch + 1}: "
                f"val_loss {val_loss:.4f} > best {best_val_loss:.4f} + delta {early_stop_delta} "
                f"for {patience_counter} consecutive epochs.",
                flush=True,
            )
            if use_wandb:
                wandb.summary["early_stopped_epoch"] = epoch + 1
            break

    if use_wandb:
        wandb.summary["best_val_acc"] = best_val_accuracy
        wandb.summary["best_val_loss"] = best_val_loss

    print(f"Done. Best validation accuracy (hold-out): {best_val_accuracy:.4f} | best val loss: {best_val_loss:.4f}")

    # ------------------------------------------------------------------
    # Final eval on the OFFICIAL val_dir split (the only signal that
    # correlates with the challenge test set, the hold-out random split
    # leaks because train/val come from the same SSv2 actor distribution).
    # Loads the best ckpt, runs inference, writes val_dir_top1/top5 back
    # into the ckpt + logs to wandb summary.
    # ------------------------------------------------------------------
    val_dir_cfg = cfg.dataset.get("val_dir")
    val_labels_csv_cfg = cfg.dataset.get("val_labels_csv")
    if val_dir_cfg and checkpoint_path.exists():
        try:
            print(f"\n=== Final eval on val_dir: {val_dir_cfg} ===", flush=True)
            val_dir_p = Path(val_dir_cfg).resolve()
            val_samples_final = collect_video_samples(
                val_dir_p,
                labels_csv=Path(val_labels_csv_cfg) if val_labels_csv_cfg else None,
            )
            val_ds_final = VideoFrameDataset(
                root_dir=val_dir_p,
                num_frames=int(cfg.dataset.num_frames),
                transform=eval_transform,
                sample_list=val_samples_final,
                sampling=sampling,
                tail_gamma=tail_gamma,
            )
            val_loader_final = DataLoader(
                val_ds_final,
                batch_size=int(cfg.training.batch_size),
                shuffle=False,
                num_workers=int(cfg.training.num_workers),
                pin_memory=(device.type == "cuda"),
            )
            # Reload best ckpt weights into the current model.
            best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["model_state_dict"])
            model.eval()

            correct_top1 = 0
            correct_top5 = 0
            total = 0
            with torch.no_grad():
                for video_batch, labels in tqdm(val_loader_final, desc="val_dir final"):
                    video_batch = video_batch.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    logits = model(video_batch)
                    correct_top1 += int((logits.argmax(dim=1) == labels).sum().item())
                    _, top5 = logits.topk(5, dim=1, largest=True, sorted=True)
                    correct_top5 += int(top5.eq(labels.view(-1, 1)).any(dim=1).sum().item())
                    total += labels.size(0)
            v1 = correct_top1 / max(total, 1)
            v5 = correct_top5 / max(total, 1)
            print(f"  val_dir top-1: {v1:.4f} | top-5: {v5:.4f} | n={total}", flush=True)

            # Persist into the checkpoint and wandb summary
            best_ckpt["val_dir_top1"] = v1
            best_ckpt["val_dir_top5"] = v5
            best_ckpt["val_dir_n"] = total
            torch.save(best_ckpt, checkpoint_path)
            if use_wandb:
                wandb.summary["val_dir/top1"] = v1
                wandb.summary["val_dir/top5"] = v5
                wandb.summary["val_dir/n"] = total
        except Exception as e:
            print(f"  [val_dir eval] FAILED: {type(e).__name__}: {e}", flush=True)
            if use_wandb:
                wandb.summary["val_dir/error"] = f"{type(e).__name__}: {e}"

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
