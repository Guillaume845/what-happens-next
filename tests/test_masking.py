"""Tests for the anticipation-biased token mask and the VideoMAE forward pass.

Run from the repository root:  python -m pytest tests
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.video_mae import (  # noqa: E402
    VideoMAEClassifier,
    VideoMAEPretrain,
    VideoTransformerEncoder,
    sample_token_mask,
)

NP = 196  # 14 x 14 patches per 224 x 224 frame


def per_frame_ratio(mask: torch.Tensor, num_frames: int) -> torch.Tensor:
    return mask.reshape(mask.shape[0], num_frames, -1).float().mean(dim=-1)


def test_uniform_mask_has_same_ratio_in_every_frame():
    mask = sample_token_mask(8, 4, NP, mask_ratio=0.8, anticipation_bias=0.0)
    assert mask.shape == (8, 4 * NP)
    expected = round(0.8 * NP) / NP
    assert torch.allclose(per_frame_ratio(mask, 4), torch.full((8, 4), expected))


def test_anticipation_bias_masks_the_end_harder():
    mask = sample_token_mask(8, 4, NP, mask_ratio=0.78, anticipation_bias=0.30)
    ratios = per_frame_ratio(mask, 4)[0]
    # r_t = 0.78 + 0.30 (t/3 - 1/2): 0.63, 0.73, 0.83, 0.93
    targets = [round(NP * (0.78 + 0.30 * (t / 3 - 0.5))) / NP for t in range(4)]
    assert ratios.tolist() == pytest.approx(targets)
    assert torch.all(ratios[1:] > ratios[:-1])


def test_mean_ratio_is_unchanged_by_the_bias():
    # The bias moves masking from the start to the end of the clip without
    # changing how much is hidden overall (up to rounding).
    uniform = sample_token_mask(4, 4, NP, 0.78, 0.0).float().mean()
    biased = sample_token_mask(4, 4, NP, 0.78, 0.30).float().mean()
    assert abs(uniform.item() - biased.item()) < 2 / NP


def test_ratios_are_clipped():
    mask = sample_token_mask(2, 4, NP, mask_ratio=0.95, anticipation_bias=1.0)
    ratios = per_frame_ratio(mask, 4)
    assert ratios.max() <= 0.99 + 1e-6
    assert ratios.min() >= 0.0


def test_every_sample_keeps_the_same_number_of_visible_tokens():
    # The encoder gathers visible tokens into a dense (B, N_vis, D) tensor,
    # which only works if N_vis is identical across the batch.
    mask = sample_token_mask(16, 4, NP, 0.78, 0.30)
    visible = (~mask).sum(dim=1)
    assert torch.all(visible == visible[0])


def test_masks_differ_between_samples_but_are_seedable():
    torch.manual_seed(0)
    a = sample_token_mask(2, 4, NP, 0.8, 0.3)
    torch.manual_seed(0)
    b = sample_token_mask(2, 4, NP, 0.8, 0.3)
    assert torch.equal(a, b)
    assert not torch.equal(a[0], a[1])


def tiny_encoder(**kw) -> VideoTransformerEncoder:
    return VideoTransformerEncoder(
        num_frames=4, img_size=64, patch_size=16, embed_dim=64, depth=2, num_heads=4, **kw
    )


@pytest.mark.parametrize("frame_diff", [False, True])
def test_pretrain_forward_returns_finite_loss(frame_diff):
    torch.manual_seed(0)
    model = VideoMAEPretrain(tiny_encoder(frame_diff=frame_diff), decoder_dim=32,
                             decoder_depth=1, decoder_heads=4)
    videos = torch.randn(2, 4, 3, 64, 64)
    out = model(videos, mask_ratio=0.78, anticipation_bias=0.30)
    assert out["mask"].shape == (2, 4 * 16)
    assert out["pred"].shape == (2, 4 * 16, 16 * 16 * 3)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_classifier_outputs_one_logit_per_class():
    model = VideoMAEClassifier(tiny_encoder(), num_classes=33)
    logits = model(torch.randn(3, 4, 3, 64, 64))
    assert logits.shape == (3, 33)
