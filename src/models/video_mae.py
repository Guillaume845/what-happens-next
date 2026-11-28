"""
VideoMAE adapted for 4-frame clips (Track A: from-scratch, no external data).

Standard VideoMAE assumes long redundant clips (16 frames, tube=2x16x16, mask 90-95%).
With only 4 frames per video the redundancy argument breaks: every frame matters.
Adaptations:
  - Tube size 1x16x16 (one patch per frame at each spatial position) instead of 2x16x16.
    -> 4 * 14 * 14 = 784 tokens for 224x224 input.
  - Mask ratio 80% by default (less redundancy => keep more visible tokens).
  - Optional anticipation_bias: bias the masking toward later frames (frames 3-4 are
    masked more than frames 1-2). Aligns SSL with the downstream task (predicting the
    end of an action from its early frames).
  - Optional frame_diff input: replace [F1, F2, F3, F4] with [F1, F2-F1, F3-F2, F4-F3]
    along the channel axis. Encodes motion explicitly (TSM-style).

Modules:
  - PatchEmbed3D    : (B, T, C, H, W) -> (B, T*Hp*Wp, D) tokens
  - VisionTransformer (encoder/decoder blocks reused from one common Block class)
  - VideoMAEPretrain : encoder + lightweight decoder + reconstruction loss
  - VideoMAEClassifier: encoder + temporal-pool + linear classifier (for finetuning)

Reference: "VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised
Video Pre-Training" (Tong et al., NeurIPS 2022). Architecture follows the paper but
hyperparameters are adapted to T=4.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Patch embedding (factorized space + time positional encoding)
# ---------------------------------------------------------------------------


class PatchEmbed3D(nn.Module):
    """
    Splits (B, T, C, H, W) into non-overlapping (1, patch, patch) tubes.

    Output tokens are flattened with frame-major order:
        token index = frame_idx * (Hp * Wp) + spatial_idx
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size  # Hp == Wp
        self.num_patches_per_frame = self.grid_size * self.grid_size
        # Conv2d shared across frames (tube of length 1).
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W) -> (B*T, C, H, W) -> (B*T, D, Hp, Wp) -> (B, T*Hp*Wp, D)
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        x = self.proj(x)  # (B*T, D, Hp, Wp)
        x = x.flatten(2).transpose(1, 2)  # (B*T, Hp*Wp, D)
        x = x.reshape(B, T * self.num_patches_per_frame, -1)
        return x


def _build_sincos_2d(grid_size: int, embed_dim: int) -> torch.Tensor:
    """Standard sin-cos 2D positional embedding, returns (grid_size**2, embed_dim)."""
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4 for sin-cos 2D pos emb.")
    half = embed_dim // 2
    grid = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")  # (G, G)

    def emb_1d(positions: torch.Tensor, dim: int) -> torch.Tensor:
        omega = torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)
        omega = 1.0 / (10000.0 ** omega)
        out = positions.flatten()[:, None] * omega[None, :]  # (N, dim/2)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # (N, dim)

    pe_y = emb_1d(yy, half)
    pe_x = emb_1d(xx, half)
    return torch.cat([pe_y, pe_x], dim=1)  # (G*G, embed_dim)


def _build_sincos_1d(length: int, embed_dim: int) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, dtype=torch.float32) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0 ** omega)
    pos = torch.arange(length, dtype=torch.float32)
    out = pos[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def build_factorized_pos_embed(num_frames: int, grid_size: int, embed_dim: int) -> torch.Tensor:
    """Returns (num_frames * grid_size**2, embed_dim) factorized space+time encoding."""
    pe_space = _build_sincos_2d(grid_size, embed_dim)  # (Hp*Wp, D)
    pe_time = _build_sincos_1d(num_frames, embed_dim)  # (T, D)
    # Broadcast and add: token (t, s) = pe_time[t] + pe_space[s].
    pe = pe_time[:, None, :] + pe_space[None, :, :]  # (T, Hp*Wp, D)
    return pe.reshape(num_frames * grid_size * grid_size, embed_dim)


# ---------------------------------------------------------------------------
# Transformer block (shared by encoder and decoder)
# ---------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.drop_path_prob = float(drop_path)

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep) / keep
        return x * mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self._drop_path(h)
        x = x + self._drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Tube masking helpers
# ---------------------------------------------------------------------------


def sample_token_mask(
    batch: int,
    num_frames: int,
    num_patches_per_frame: int,
    mask_ratio: float,
    anticipation_bias: float = 0.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    For each sample independently, return a boolean mask of shape (B, T*Np)
    where True means MASKED (not visible to the encoder).

    anticipation_bias > 0 biases later frames toward higher mask ratios:
        per-frame mask ratio = mask_ratio + anticipation_bias * (frame_idx / (T-1) - 0.5)
        clipped to [0.0, 0.99].
    A typical setting is bias=0.30: frame 0 ratio = base - 0.15, frame T-1 = base + 0.15.
    """
    device = device or torch.device("cpu")
    masks = torch.zeros(batch, num_frames, num_patches_per_frame, dtype=torch.bool, device=device)
    for t in range(num_frames):
        if num_frames > 1:
            offset = anticipation_bias * (t / (num_frames - 1) - 0.5)
        else:
            offset = 0.0
        frame_ratio = float(min(0.99, max(0.0, mask_ratio + offset)))
        n_mask = int(round(num_patches_per_frame * frame_ratio))
        # Random per-sample permutation: mask the first n_mask after a random shuffle.
        scores = torch.rand(batch, num_patches_per_frame, device=device)
        order = scores.argsort(dim=1)
        chosen = order[:, :n_mask]
        masks[:, t].scatter_(1, chosen, True)
    return masks.reshape(batch, num_frames * num_patches_per_frame)


# ---------------------------------------------------------------------------
# Encoder (used both for pretrain and finetune)
# ---------------------------------------------------------------------------


class VideoTransformerEncoder(nn.Module):
    """
    ViT-style encoder over space-time tokens. No CLS token: classification heads
    use a global average over tokens (or temporal pooling, see VideoMAEClassifier).
    """

    def __init__(
        self,
        num_frames: int = 4,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        frame_diff: bool = False,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.img_size = img_size
        self.patch_size = patch_size
        self.frame_diff = frame_diff
        self.embed_dim = embed_dim

        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans, embed_dim)
        grid = self.patch_embed.grid_size
        self.num_patches_per_frame = self.patch_embed.num_patches_per_frame
        self.num_tokens = num_frames * self.num_patches_per_frame

        # Fixed sin-cos pos embed (factorized), saved as buffer (not learned).
        pe = build_factorized_pos_embed(num_frames, grid, embed_dim)
        self.register_buffer("pos_embed", pe.unsqueeze(0))  # (1, num_tokens, D)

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
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _maybe_frame_diff(self, x: torch.Tensor) -> torch.Tensor:
        """If frame_diff=True, replace [F1..FT] with [F1, F2-F1, F3-F2, ...] in-place semantics."""
        if not self.frame_diff:
            return x
        # x: (B, T, C, H, W). Compute differences along T.
        diffs = x.clone()
        diffs[:, 1:] = x[:, 1:] - x[:, :-1]
        return diffs

    def forward_tokens(
        self,
        videos: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (visible_token_features, all_pos_embed).

        If token_mask is given (True = masked), only visible tokens are processed.
        Otherwise all tokens are processed (used at finetuning).
        """
        videos = self._maybe_frame_diff(videos)
        tokens = self.patch_embed(videos)  # (B, N, D)
        tokens = tokens + self.pos_embed

        if token_mask is not None:
            B, N, D = tokens.shape
            # Keep the (1 - mask_ratio) tokens per sample; gather them into a
            # rectangular (B, N_keep, D) tensor (per-sample N_keep is identical
            # because frame ratios are the same across batch).
            keep = ~token_mask  # True means visible
            n_keep = int(keep[0].sum().item())
            # Sanity: every sample must keep the same count.
            assert (keep.sum(dim=1) == n_keep).all(), "Per-sample visible counts differ."
            idx = keep.nonzero(as_tuple=False)  # (B*n_keep, 2)
            idx = idx.view(B, n_keep, 2)[:, :, 1]  # (B, n_keep) token positions
            visible = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(-1, -1, D))
        else:
            visible = tokens

        for block in self.blocks:
            visible = block(visible)
        visible = self.norm(visible)
        return visible


# ---------------------------------------------------------------------------
# Pretrain wrapper: encoder + decoder + reconstruction loss
# ---------------------------------------------------------------------------


class VideoMAEPretrain(nn.Module):
    def __init__(
        self,
        encoder: VideoTransformerEncoder,
        decoder_dim: int = 384,
        decoder_depth: int = 4,
        decoder_heads: int = 6,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.norm_pix_loss = norm_pix_loss
        self.patch_size = encoder.patch_size
        self.num_frames = encoder.num_frames
        self.num_patches_per_frame = encoder.num_patches_per_frame
        self.num_tokens = encoder.num_tokens

        self.encoder_to_decoder = nn.Linear(encoder.embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Decoder positional embedding (also factorized sin-cos).
        pe = build_factorized_pos_embed(self.num_frames, encoder.patch_embed.grid_size, decoder_dim)
        self.register_buffer("decoder_pos_embed", pe.unsqueeze(0))

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_dim, decoder_heads, mlp_ratio=4.0) for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_size * self.patch_size * 3)

    def _patchify(self, videos: torch.Tensor) -> torch.Tensor:
        """(B, T, C, H, W) -> (B, T*Hp*Wp, P*P*C) ground-truth patches."""
        B, T, C, H, W = videos.shape
        P = self.patch_size
        Hp = H // P
        Wp = W // P
        x = videos.reshape(B * T, C, Hp, P, Wp, P)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()  # (B*T, Hp, Wp, C, P, P)
        x = x.reshape(B, T * Hp * Wp, C * P * P)
        return x

    def forward(
        self,
        videos: torch.Tensor,
        mask_ratio: float = 0.8,
        anticipation_bias: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict with:
            loss : MSE on masked tokens (after optional patch normalization)
            mask : (B, N) boolean mask
        """
        B = videos.shape[0]
        device = videos.device

        token_mask = sample_token_mask(
            B,
            self.num_frames,
            self.num_patches_per_frame,
            mask_ratio,
            anticipation_bias=anticipation_bias,
            device=device,
        )

        # Encode visible tokens only.
        visible = self.encoder.forward_tokens(videos, token_mask=token_mask)
        visible = self.encoder_to_decoder(visible)

        # Build full decoder input: visible tokens at their original positions,
        # mask tokens elsewhere. Add decoder positional embedding.
        N = self.num_tokens
        D = visible.shape[-1]

        full = self.mask_token.expand(B, N, D).to(visible.dtype).clone()
        keep = ~token_mask
        n_keep = int(keep[0].sum().item())
        idx = keep.nonzero(as_tuple=False).view(B, n_keep, 2)[:, :, 1]
        full.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, D), visible)
        full = full + self.decoder_pos_embed.to(visible.dtype)

        for block in self.decoder_blocks:
            full = block(full)
        full = self.decoder_norm(full)
        pred = self.decoder_pred(full)  # (B, N, P*P*C)

        target = self._patchify(videos)  # (B, N, P*P*C)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            std = target.std(dim=-1, keepdim=True).clamp_min(1e-6)
            target = (target - mean) / std

        loss = (pred - target).pow(2).mean(dim=-1)  # (B, N)
        # Average loss over masked tokens only.
        loss = (loss * token_mask.float()).sum() / token_mask.float().sum().clamp_min(1.0)
        return {"loss": loss, "mask": token_mask, "pred": pred}


# ---------------------------------------------------------------------------
# Finetune wrapper: encoder + temporal pool + linear classifier
# ---------------------------------------------------------------------------


class VideoMAEClassifier(nn.Module):
    def __init__(
        self,
        encoder: VideoTransformerEncoder,
        num_classes: int,
        drop_path: float = 0.0,
        head_dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = encoder
        if drop_path > 0.0:
            for block in self.encoder.blocks:
                block.drop_path_prob = drop_path
        self.head_norm = nn.LayerNorm(encoder.embed_dim, eps=1e-6)
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(encoder.embed_dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        # Encode all tokens (no masking at finetune).
        tokens = self.encoder.forward_tokens(videos, token_mask=None)  # (B, N, D)
        # Global mean over space-time tokens.
        pooled = tokens.mean(dim=1)
        pooled = self.head_norm(pooled)
        pooled = self.dropout(pooled)
        return self.head(pooled)


# ---------------------------------------------------------------------------
# Builders driven by Hydra config (cfg.model.*)
# ---------------------------------------------------------------------------


def _encoder_from_cfg(cfg) -> VideoTransformerEncoder:
    return VideoTransformerEncoder(
        num_frames=int(cfg.get("num_frames", 4)),
        img_size=int(cfg.get("img_size", 224)),
        patch_size=int(cfg.get("patch_size", 16)),
        embed_dim=int(cfg.get("embed_dim", 768)),
        depth=int(cfg.get("depth", 12)),
        num_heads=int(cfg.get("num_heads", 12)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        drop_path=float(cfg.get("drop_path", 0.0)),
        frame_diff=bool(cfg.get("frame_diff", False)),
    )


def build_videomae_pretrain(cfg) -> VideoMAEPretrain:
    encoder = _encoder_from_cfg(cfg)
    return VideoMAEPretrain(
        encoder,
        decoder_dim=int(cfg.get("decoder_dim", 384)),
        decoder_depth=int(cfg.get("decoder_depth", 4)),
        decoder_heads=int(cfg.get("decoder_heads", 6)),
        norm_pix_loss=bool(cfg.get("norm_pix_loss", True)),
    )


def build_videomae_classifier(cfg, num_classes: int) -> VideoMAEClassifier:
    encoder = _encoder_from_cfg(cfg)
    return VideoMAEClassifier(
        encoder,
        num_classes=num_classes,
        drop_path=float(cfg.get("drop_path", 0.1)),
        head_dropout=float(cfg.get("head_dropout", 0.0)),
    )


def load_pretrained_encoder_weights(classifier: VideoMAEClassifier, checkpoint_path: str) -> None:
    """Load encoder weights from a pretrain checkpoint into a classifier (in-place)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("encoder_state_dict") or ckpt.get("model_state_dict")
    if state is None:
        raise ValueError(f"No encoder_state_dict or model_state_dict in {checkpoint_path}")
    # Strip "encoder." prefix if present (when saved from VideoMAEPretrain.state_dict()).
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            cleaned[k[len("encoder."):]] = v
        else:
            cleaned[k] = v
    missing, unexpected = classifier.encoder.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"  [load_pretrained_encoder] Missing keys (will stay random init): {len(missing)}")
    if unexpected:
        print(f"  [load_pretrained_encoder] Unexpected keys (ignored): {len(unexpected)}")
