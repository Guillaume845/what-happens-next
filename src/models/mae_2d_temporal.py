"""
MAE-2D + Temporal Transformer (variant 4).

Pretrain stage: a per-frame 2D MAE (each of the 4 frames is masked and reconstructed
independently). The encoder is a plain ViT-B operating on 2D patches.

Finetune stage: the pretrained 2D encoder is applied frame-wise (shared weights),
then a small Transformer aggregates the T frame embeddings into a single video
representation.

This gives architectural diversity vs the joint space-time VideoMAE for ensembling.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from models.video_mae import (
    Block,
    PatchEmbed3D,
    _build_sincos_2d,
    sample_token_mask,
)


class MAE2DEncoder(nn.Module):
    """Per-frame ViT encoder (no temporal mixing inside)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans=3, embed_dim=embed_dim)
        grid = self.patch_embed.grid_size
        self.num_patches_per_frame = grid * grid

        # 2D pos embed only (no time component).
        pe = _build_sincos_2d(grid, embed_dim)
        self.register_buffer("pos_embed", pe.unsqueeze(0))  # (1, Hp*Wp, D)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, drop_path=drop_path) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)

    def forward_frames(self, frames: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        frames: (B*T, 1, C, H, W), caller has already collapsed time into batch.
        Returns (B*T, n_visible, D) if mask given else (B*T, Np, D).
        """
        # Reuse PatchEmbed3D with T=1, output is (B*T, Np, D).
        tokens = self.patch_embed(frames)  # (B*T, Np, D)
        tokens = tokens + self.pos_embed
        if token_mask is not None:
            BT, Np, D = tokens.shape
            keep = ~token_mask  # (B*T, Np)
            n_keep = int(keep[0].sum().item())
            assert (keep.sum(dim=1) == n_keep).all()
            idx = keep.nonzero(as_tuple=False).view(BT, n_keep, 2)[:, :, 1]
            tokens = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(-1, -1, D))
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class MAE2DPretrain(nn.Module):
    """Per-frame MAE: each frame is masked and reconstructed independently."""

    def __init__(
        self,
        encoder: MAE2DEncoder,
        decoder_dim: int = 384,
        decoder_depth: int = 4,
        decoder_heads: int = 6,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.norm_pix_loss = norm_pix_loss
        self.patch_size = encoder.patch_size
        self.num_patches_per_frame = encoder.num_patches_per_frame

        self.encoder_to_decoder = nn.Linear(encoder.embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        pe = _build_sincos_2d(encoder.patch_embed.grid_size, decoder_dim)
        self.register_buffer("decoder_pos_embed", pe.unsqueeze(0))

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_dim, decoder_heads, mlp_ratio=4.0) for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_size * self.patch_size * 3)

    def _patchify(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B*T, 1, C, H, W) -> drop time dim -> (B*T, Np, P*P*C)
        BT, T1, C, H, W = frames.shape
        assert T1 == 1
        P = self.patch_size
        Hp = H // P
        Wp = W // P
        x = frames.reshape(BT, C, Hp, P, Wp, P)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(BT, Hp * Wp, C * P * P)

    def forward(self, videos: torch.Tensor, mask_ratio: float = 0.75) -> Dict[str, torch.Tensor]:
        B, T, C, H, W = videos.shape
        frames = videos.reshape(B * T, 1, C, H, W)

        token_mask = sample_token_mask(
            B * T,
            num_frames=1,
            num_patches_per_frame=self.num_patches_per_frame,
            mask_ratio=mask_ratio,
            anticipation_bias=0.0,
            device=videos.device,
        )

        visible = self.encoder.forward_frames(frames, token_mask=token_mask)
        visible = self.encoder_to_decoder(visible)

        Np = self.num_patches_per_frame
        D = visible.shape[-1]
        full = self.mask_token.expand(B * T, Np, D).to(visible.dtype).clone()
        keep = ~token_mask
        n_keep = int(keep[0].sum().item())
        idx = keep.nonzero(as_tuple=False).view(B * T, n_keep, 2)[:, :, 1]
        full.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, D), visible)
        full = full + self.decoder_pos_embed.to(visible.dtype)

        for block in self.decoder_blocks:
            full = block(full)
        full = self.decoder_norm(full)
        pred = self.decoder_pred(full)  # (B*T, Np, P*P*C)

        target = self._patchify(frames)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            std = target.std(dim=-1, keepdim=True).clamp_min(1e-6)
            target = (target - mean) / std

        loss = (pred - target).pow(2).mean(dim=-1)
        loss = (loss * token_mask.float()).sum() / token_mask.float().sum().clamp_min(1.0)
        return {"loss": loss, "mask": token_mask, "pred": pred}


class MAE2DTemporalClassifier(nn.Module):
    """Pretrained 2D encoder applied frame-wise + small Transformer over T tokens + head."""

    def __init__(
        self,
        encoder: MAE2DEncoder,
        num_frames: int,
        num_classes: int,
        temporal_depth: int = 4,
        temporal_heads: int = 8,
        head_dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.num_frames = num_frames

        # CLS token for the temporal aggregator.
        self.temporal_cls = nn.Parameter(torch.zeros(1, 1, encoder.embed_dim))
        nn.init.trunc_normal_(self.temporal_cls, std=0.02)
        # Learned temporal positional embedding for T+1 (CLS + frames).
        self.temporal_pos = nn.Parameter(torch.zeros(1, num_frames + 1, encoder.embed_dim))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

        self.temporal_blocks = nn.ModuleList([
            Block(encoder.embed_dim, temporal_heads, mlp_ratio=4.0) for _ in range(temporal_depth)
        ])
        self.head_norm = nn.LayerNorm(encoder.embed_dim, eps=1e-6)
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(encoder.embed_dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = videos.shape
        frames = videos.reshape(B * T, 1, C, H, W)
        # Per-frame features, mean-pooled to (B*T, D).
        per_frame_tokens = self.encoder.forward_frames(frames, token_mask=None)  # (B*T, Np, D)
        per_frame = per_frame_tokens.mean(dim=1)  # (B*T, D)
        per_frame = per_frame.reshape(B, T, -1)  # (B, T, D)

        cls = self.temporal_cls.expand(B, -1, -1)  # (B, 1, D)
        seq = torch.cat([cls, per_frame], dim=1)  # (B, T+1, D)
        seq = seq + self.temporal_pos

        for block in self.temporal_blocks:
            seq = block(seq)
        cls_out = seq[:, 0]
        cls_out = self.head_norm(cls_out)
        cls_out = self.dropout(cls_out)
        return self.head(cls_out)


def _encoder_from_cfg_2d(cfg) -> MAE2DEncoder:
    return MAE2DEncoder(
        img_size=int(cfg.get("img_size", 224)),
        patch_size=int(cfg.get("patch_size", 16)),
        embed_dim=int(cfg.get("embed_dim", 768)),
        depth=int(cfg.get("depth", 12)),
        num_heads=int(cfg.get("num_heads", 12)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        drop_path=float(cfg.get("drop_path", 0.0)),
    )


def build_mae2d_pretrain(cfg) -> MAE2DPretrain:
    return MAE2DPretrain(
        _encoder_from_cfg_2d(cfg),
        decoder_dim=int(cfg.get("decoder_dim", 384)),
        decoder_depth=int(cfg.get("decoder_depth", 4)),
        decoder_heads=int(cfg.get("decoder_heads", 6)),
        norm_pix_loss=bool(cfg.get("norm_pix_loss", True)),
    )


def build_mae2d_temporal_classifier(cfg, num_classes: int, num_frames: int) -> MAE2DTemporalClassifier:
    return MAE2DTemporalClassifier(
        _encoder_from_cfg_2d(cfg),
        num_frames=num_frames,
        num_classes=num_classes,
        temporal_depth=int(cfg.get("temporal_depth", 4)),
        temporal_heads=int(cfg.get("temporal_heads", 8)),
        head_dropout=float(cfg.get("head_dropout", 0.0)),
    )


def load_pretrained_encoder_weights_2d(classifier: MAE2DTemporalClassifier, checkpoint_path: str) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("encoder_state_dict") or ckpt.get("model_state_dict")
    if state is None:
        raise ValueError(f"No encoder_state_dict or model_state_dict in {checkpoint_path}")
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            cleaned[k[len("encoder."):]] = v
        else:
            cleaned[k] = v
    missing, _unexpected = classifier.encoder.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"  [load_pretrained_encoder_2d] Missing keys: {len(missing)}")
