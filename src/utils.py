"""
Small helpers: reproducibility, image transforms, mixup, and metric computation.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchvision.transforms as transforms


def set_seed(seed: int) -> None:
    """Make runs reproducible (as far as CUDA allows)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(
    image_size: int = 224,
    is_training: bool = True,
    use_imagenet_norm: bool = True,
    aug_strength: str = "basic",
) -> transforms.Compose:
    """
    Frame-level transforms. Note: applied independently per frame (acceptable for
    the frame-wise mean-pool baseline; not for 3D / TSM / transformer models).

    aug_strength controls training-time augmentation:
        none   -> Resize + ToTensor + Normalize
        basic  -> RandomResizedCrop + ToTensor + Normalize
        medium -> RandomResizedCrop + ColorJitter + RandAugment + ToTensor + Normalize
        strong -> medium + RandomErasing

    Note: NO horizontal flip, SSv2 has direction-asymmetric classes
    (e.g. "pushing left to right" vs "right to left") that flipping breaks.
    """
    if use_imagenet_norm:
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    else:
        normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    if not is_training or aug_strength == "none":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ])

    ops: List = []
    if aug_strength in ("basic", "medium", "strong"):
        ops.append(
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.75, 1.3333))
        )
    else:
        raise ValueError(f"Unknown aug_strength: {aug_strength}")

    if aug_strength in ("medium", "strong"):
        ops.append(transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4))
        ops.append(transforms.RandAugment(num_ops=2, magnitude=9))

    ops.append(transforms.ToTensor())
    ops.append(normalize)

    if aug_strength == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)))

    return transforms.Compose(ops)


def mixup_batch(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Mixup on a (B, ...) batch. Returns (mixed_inputs, targets_a, targets_b, lam).
    Loss should be: lam * loss(logits, a) + (1 - lam) * loss(logits, b).
    If alpha <= 0, returns inputs unchanged with lam=1.0.
    """
    if alpha <= 0.0:
        return inputs, targets, targets, 1.0
    lam = float(np.random.beta(alpha, alpha))
    # Avoid degenerate lam values
    lam = max(lam, 1.0 - lam)
    index = torch.randperm(inputs.size(0), device=inputs.device)
    mixed = lam * inputs + (1.0 - lam) * inputs[index]
    return mixed, targets, targets[index], lam


@torch.no_grad()
def accuracy_topk(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5),
) -> Tuple[torch.Tensor, ...]:
    """
    Compute top-k correctness for each k in topk.

    logits: (batch_size, num_classes)
    targets: (batch_size,) integer class indices
    Returns a tuple of tensors, each shape (1,) with accuracy in [0, 1].
    """
    max_k = max(topk)
    batch_size = targets.size(0)

    _, predictions = logits.topk(max_k, dim=1, largest=True, sorted=True)
    predictions = predictions.t()
    correct = predictions.eq(targets.view(1, -1).expand_as(predictions))

    accuracies = []
    for k in topk:
        accuracies.append(correct[:k].reshape(-1).float().sum() / batch_size)
    return tuple(accuracies)


def split_train_val(
    samples: List[Tuple[Path, int]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """
    Shuffle then split a list of (video_path, label) into train and validation portions.
    """
    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)

    if val_ratio <= 0.0:
        return shuffled, []

    n_val = int(round(len(shuffled) * val_ratio))
    n_val = max(1, n_val) if len(shuffled) > 1 else 0

    val_samples = shuffled[:n_val]
    train_samples = shuffled[n_val:]
    if len(train_samples) == 0:
        train_samples = val_samples[:-1]
        val_samples = val_samples[-1:]

    return train_samples, val_samples
