"""Every experiment file must compose into a valid config and name a known model."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"
EXPERIMENTS = sorted(p.stem for p in (CONFIGS / "experiment").glob("*.yaml"))
KNOWN_MODELS = {"cnn_baseline", "cnn_lstm", "video_mae", "mae_2d_temporal", "video_jepa", "vjepa2"}


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_experiment_composes(experiment):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}"])
    assert cfg.model.name in KNOWN_MODELS
    assert cfg.dataset.num_frames in (4, 8, 12, 16)  # JEPA-lite resamples 4 frames to 12
    assert cfg.wandb.run_name == experiment


def test_v1_and_v2_finetune_differ_only_by_name():
    """The V1/V2 comparison is fair only if the fine-tuning recipes are identical."""
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        v1 = compose(config_name="config", overrides=["experiment=v1_uniform_finetune"])
        v2 = compose(config_name="config", overrides=["experiment=v2_anticipation_finetune"])
    assert v1.training == v2.training
    assert v1.model == v2.model


def test_v2_pretrain_uses_the_reported_schedule():
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        v1 = compose(config_name="config", overrides=["experiment=v1_uniform_pretrain"])
        v2 = compose(config_name="config", overrides=["experiment=v2_anticipation_pretrain"])
    assert v1.training.get("anticipation_bias", 0.0) == 0.0
    assert v2.training.mask_ratio == pytest.approx(0.78)
    assert v2.training.anticipation_bias == pytest.approx(0.30)


@pytest.mark.parametrize("experiment", [e for e in EXPERIMENTS if "vjepa2" not in e and "pretrain" not in e])
def test_train_builds_every_finetune_model(experiment):
    """train.py must know every model an experiment asks for (V-JEPA 2 needs a download, skipped)."""
    import sys

    sys.path.insert(0, str(CONFIGS.parent))
    from omegaconf import open_dict
    from train import build_model

    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}"])
    with open_dict(cfg):
        cfg.model.encoder_checkpoint = None
    model = build_model(cfg)
    assert sum(p.numel() for p in model.parameters()) > 0
