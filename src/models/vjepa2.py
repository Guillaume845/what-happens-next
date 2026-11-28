"""
V-JEPA 2 wrapper (Track B Open World).

Uses HuggingFace `transformers.VJEPA2Model` as backbone, adds an attentive-pool
classification head. V-JEPA 2 is the SOTA self-supervised video encoder (Meta,
2025-2026); ViT-Large pretrained on a large internet video mix transfers very
well to Something-Something v2, which is exactly our dataset family.

Input contract (matches the rest of this codebase):
    videos: (B, T, C, H, W), H == W == cfg.model.img_size (256 by default)
Output:
    logits: (B, num_classes)

Token math at 256x256, 4 frames, patch_size=16, tubelet_size=2:
    spatial tokens per frame pair = 16 * 16 = 256
    temporal token pairs = 4 / 2 = 2
    total tokens = 512 (per video)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class AttentivePool(nn.Module):
    """
    Single-query cross-attention pooling. A learnable query attends over all
    space-time tokens to produce a single (B, D) summary vector. This is the
    "attentive probe" used in the V-JEPA 2 paper for classification.
    """

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.norm_kv = nn.LayerNorm(dim, eps=1e-6)
        self.norm_q = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, D)
        B = tokens.shape[0]
        q = self.norm_q(self.query.expand(B, -1, -1))
        kv = self.norm_kv(tokens)
        attended, _ = self.attn(q, kv, kv, need_weights=False)
        # Residual: query + attended (the query is learnable so just use attended directly)
        x = attended
        x = x + self.mlp(self.norm_out(x))
        return x.squeeze(1)  # (B, D)


class VJEPA2Classifier(nn.Module):
    """
    Wraps `transformers.VJEPA2Model` + attentive pool + linear head.

    Args:
        model_id: HuggingFace model identifier (e.g. "facebook/vjepa2-vitl-fpc64-256").
        num_classes: number of target classes.
        freeze_backbone: if True, only the pool + head are trained (linear/attentive probe).
        head_dropout: dropout before the final Linear.
    """

    def __init__(
        self,
        model_id: str,
        num_classes: int,
        freeze_backbone: bool = False,
        head_dropout: float = 0.0,
        attn_heads: int = 8,
    ):
        super().__init__()
        # Lazy import so the rest of the codebase doesn't require transformers
        from transformers import VJEPA2Model

        self.backbone = VJEPA2Model.from_pretrained(model_id, torch_dtype=torch.float32)
        self.dim = int(self.backbone.config.hidden_size)
        self.pool = AttentivePool(self.dim, num_heads=attn_heads)
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(self.dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep backbone in eval() when frozen (matters for any dropout/BN inside).
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        # videos: (B, T, C, H, W)
        # HF VJEPA2 expects "pixel_values_videos" with the same layout.
        if self.freeze_backbone:
            with torch.no_grad():
                out = self.backbone(pixel_values_videos=videos)
        else:
            out = self.backbone(pixel_values_videos=videos)
        tokens = out.last_hidden_state  # (B, N, D)
        pooled = self.pool(tokens)
        pooled = self.dropout(pooled)
        return self.head(pooled)


def build_vjepa2_classifier(cfg, num_classes: int) -> VJEPA2Classifier:
    """Hydra-driven factory: cfg is the `model` config node."""
    return VJEPA2Classifier(
        model_id=str(cfg.get("hf_model_id", "facebook/vjepa2-vitl-fpc64-256")),
        num_classes=int(num_classes),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        head_dropout=float(cfg.get("head_dropout", 0.0)),
        attn_heads=int(cfg.get("attn_heads", 8)),
    )
