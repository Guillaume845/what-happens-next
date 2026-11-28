"""
V-JEPA-lite for action anticipation.

Two phases:
  1) Self-supervised pretrain (no labels): mask M frames out of T, predict their
     features from the visible (T-M) frames using a small Transformer predictor.
     Target features are produced by an EMA copy of the encoder (BYOL-style)
     and stop-graded so the loss can't collapse.
  2) Supervised fine-tune: load pretrained encoder, add a temporal aggregator
     (LSTM) + linear classifier, train on (frames, label).

Forward shapes:
    Input video batch: (B, T, C, H, W)
    Frame encoder:     (B*T, 512) -> view -> (B, T, 512)
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models


class FrameEncoder(nn.Module):
    """ResNet18 producing a 512-d feature per frame. Shared by pretrain and finetune."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.backbone = backbone

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        """(B, T, C, H, W) -> (B, T, feature_dim)."""
        b, t, c, h, w = video_batch.shape
        flat = video_batch.reshape(b * t, c, h, w)
        feats = self.backbone(flat)
        feats = torch.flatten(feats, start_dim=1)
        return feats.view(b, t, -1)


class JEPAPredictor(nn.Module):
    """
    Small Transformer that, given context features + a target position query,
    predicts the target feature embedding.

    The whole sequence (context tokens + target query tokens) is fed to a stack
    of TransformerEncoder layers; we read the outputs at the target positions.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        max_frames: int = 32,
        num_layers: int = 2,
        num_heads: int = 8,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.position_embedding = nn.Embedding(max_frames, embed_dim)
        # Learned token used as the target placeholder (added to the position embed).
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * ffn_mult,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        context_features: torch.Tensor,    # (B, Nc, D)
        context_positions: torch.Tensor,   # (B, Nc) long
        target_positions: torch.Tensor,    # (B, Nt) long
    ) -> torch.Tensor:
        """Returns predicted target features: (B, Nt, D)."""
        b, nc, d = context_features.shape
        nt = target_positions.shape[1]

        ctx = context_features + self.position_embedding(context_positions)
        tgt = self.mask_token.expand(b, nt, d) + self.position_embedding(target_positions)

        seq = torch.cat([ctx, tgt], dim=1)              # (B, Nc+Nt, D)
        out = self.transformer(seq)
        out = self.norm(out)
        return out[:, nc:, :]                            # (B, Nt, D)


class VideoJEPAPretrain(nn.Module):
    """
    Wraps an online frame encoder, an EMA target encoder, and a predictor.
    Forward returns (predicted_target_features, true_target_features); the
    loss (SmoothL1) is computed in the pretrain loop.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        max_frames: int = 32,
        predictor_layers: int = 2,
        predictor_heads: int = 8,
        ema_momentum: float = 0.996,
    ) -> None:
        super().__init__()
        self.online_encoder = FrameEncoder(pretrained=False)
        assert self.online_encoder.feature_dim == embed_dim, (
            f"FrameEncoder dim {self.online_encoder.feature_dim} != embed_dim {embed_dim}"
        )

        # Target encoder is an EMA copy; never sees gradients.
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.predictor = JEPAPredictor(
            embed_dim=embed_dim,
            max_frames=max_frames,
            num_layers=predictor_layers,
            num_heads=predictor_heads,
        )
        self.ema_momentum = ema_momentum

    @torch.no_grad()
    def update_target_encoder(self) -> None:
        m = self.ema_momentum
        for p_t, p_o in zip(self.target_encoder.parameters(), self.online_encoder.parameters()):
            p_t.data.mul_(m).add_(p_o.data, alpha=1.0 - m)
        for b_t, b_o in zip(self.target_encoder.buffers(), self.online_encoder.buffers()):
            b_t.data.copy_(b_o.data)

    def forward(
        self,
        video_batch: torch.Tensor,         # (B, T, C, H, W)
        context_indices: torch.Tensor,     # (B, Nc) long
        target_indices: torch.Tensor,      # (B, Nt) long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t = video_batch.shape[:2]
        # Online sees only the context frames.
        bidx = torch.arange(b, device=video_batch.device).unsqueeze(1)
        context_video = video_batch[bidx, context_indices]   # (B, Nc, C, H, W)
        context_feats = self.online_encoder(context_video)   # (B, Nc, D)

        # Target encoder sees only the target frames (cheaper than encoding all T).
        with torch.no_grad():
            target_video = video_batch[bidx, target_indices]
            target_feats = self.target_encoder(target_video)  # (B, Nt, D)

        predicted = self.predictor(context_feats, context_indices, target_indices)
        return predicted, target_feats.detach()


class VideoJEPAClassifier(nn.Module):
    """
    Fine-tune head: pretrained FrameEncoder + 1-layer LSTM + linear classifier.
    """

    def __init__(
        self,
        num_classes: int,
        encoder_checkpoint: Optional[str] = None,
        lstm_hidden_size: int = 512,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = FrameEncoder(pretrained=False)

        if encoder_checkpoint:
            state = torch.load(encoder_checkpoint, map_location="cpu")
            sd = state["online_encoder_state_dict"] if isinstance(state, dict) else state
            missing, unexpected = self.encoder.load_state_dict(sd, strict=False)
            print(
                f"[VideoJEPAClassifier] loaded encoder from {encoder_checkpoint} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=self.encoder.feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Linear(lstm_hidden_size, num_classes)

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(video_batch)               # (B, T, D)
        lstm_out, _ = self.lstm(feats)                  # (B, T, H)
        return self.classifier(lstm_out[:, -1, :])      # (B, num_classes)


def sample_jepa_mask(
    batch_size: int,
    num_frames: int,
    num_target: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For each item in the batch, return (context_indices, target_indices).
    context = all frames not in target. Sampled uniformly without replacement.
    Same Nc/Nt across the batch (so we can stack tensors).
    """
    if not 0 < num_target < num_frames:
        raise ValueError(f"num_target must be in (0, {num_frames}), got {num_target}")

    idxs = []
    for _ in range(batch_size):
        perm = torch.randperm(num_frames, generator=generator)
        idxs.append(perm)
    perms = torch.stack(idxs, dim=0).to(device)
    target = perms[:, :num_target].contiguous()
    context = perms[:, num_target:].contiguous()
    # Sort within each row so positional encodings line up nicely (not required, but tidy).
    target, _ = torch.sort(target, dim=1)
    context, _ = torch.sort(context, dim=1)
    return context, target
