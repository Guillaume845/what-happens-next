# What Happens Next?

Predicting an action from its first four frames, with a VideoMAE written from scratch and a masking schedule that hides the end of the clip more than the beginning.

![Anticipation-biased masking](figures/masking.gif)

*The masks above are drawn by `sample_token_mask` from [`src/models/video_mae.py`](src/models/video_mae.py), the function used in pretraining. As `b` grows, the hidden patches move from the first frame to the last. An interactive version with sliders is in [`simulation/web/index.html`](simulation/web/index.html) (open it in a browser, no server needed).*

## Context

This was the final challenge of the deep learning for computer vision course at École polytechnique (spring 2026), done in a pair with Kristen Boitier. Each clip is the start of an action from [Something-Something v2](https://developer.qualcomm.com/software/ai-datasets/something-something), cut to 4 frames: "pulling something from left to right", "pretending to pick something up", and so on. The model has to guess which of 33 actions is happening before it is finished. There are 45,132 training clips and 6,746 validation clips.

There were two tracks. In the closed world, no pretrained weights or outside data were allowed, so any self-supervised pretraining had to run on the 45k training clips. In the open world, anything public was allowed. The closed world is where the modelling choices really mattered, and it is the main subject of this repository.

## VideoMAE on four frames

[VideoMAE](https://arxiv.org/abs/2203.12602) hides 90 to 95% of a clip's space-time tubes and trains a ViT to rebuild the missing pixels. That ratio makes sense for 16-frame clips, where neighbouring frames are almost identical. With 4 frames it does not, so I rewrote the model ([`video_mae.py`](src/models/video_mae.py)) with tubes one frame long (1×16×16, so $4 \times 14 \times 14 = 784$ tokens at 224 px), 80% masking, and fixed sin-cos position embeddings split into a spatial and a temporal part. The encoder is a ViT-B (86M parameters). A 4-block decoder rebuilds per-patch normalized pixels, and the loss is the MSE on hidden patches only.

## Masking the future

The downstream task is "you see the beginning, guess the rest", but standard masking hides patches anywhere in the clip. So I made the ratio depend on time. Frame $t$ out of $T$ is masked with ratio

$$r_t = \mathrm{clip}_{[0,\,0.99]}\Big(r_0 + b\,\big(\tfrac{t}{T-1} - \tfrac12\big)\Big).$$

With $r_0 = 0.78$ and $b = 0.30$, the first frame is 63% hidden and the last one 93%. The total amount hidden is the same as uniform masking, but rebuilding the clip now mostly means predicting how the motion continues. I called this anticipation-biased tube masking.

![Per-frame mask ratio](figures/mask_schedule.png)

I pretrained four encoders with the same budget (400 epochs, batch 64, AdamW at $1.5 \times 10^{-4}$, cosine schedule):

| Variant | Pretraining |
|---|---|
| V1 | uniform masking, 80% |
| V2 | anticipation-biased masking, $r_0 = 0.78$, $b = 0.30$ |
| V3 | uniform masking on frame differences $[F_1, F_2 - F_1, F_3 - F_2, F_4 - F_3]$ |
| V4 | image MAE on each frame, plus a small temporal Transformer at fine-tuning |

All four were fine-tuned the same way: mean-pooled tokens and a linear head, 50 epochs, learning rate $10^{-4}$ (the best value of a small sweep), label smoothing 0.1, mixup 0.8, drop path 0.2. No horizontal flips, since flipping turns "left to right" into "right to left".

## Results

Top-1 accuracy over 33 classes. Each configuration was run once.

| Model | val | Kaggle |
|---|---|---|
| V1, uniform masking (run A) | 0.396 | 0.369 |
| V1, uniform masking (run B) | 0.418 | 0.403 |
| **V2, anticipation-biased masking** | 0.416 | **0.423** |
| Ensemble of the three, with 5-crop TTA | | 0.377 |
| V-JEPA 2 ViT-L, open world | 0.640 | 0.630 |

![Results](figures/results.png)

V2 was my best closed-world model, more than 3 points above uniform masking on the leaderboard. How much more depends on which V1 run you compare it to: the two V1 runs use the same recipe and still ended 3.4 points apart. V3 and V4 never got past local validation, so they have no leaderboard score.

Two things surprised me. Averaging the three VideoMAE models did worse than V2 alone, which I put down to their errors being too correlated (same backbone, same data, same fine-tuning). And the hold-out split I carved from the training set overestimated accuracy by about 20 points, so for most of the project the only local number I could trust was the official validation folder.

For the open world I fine-tuned [V-JEPA 2](https://arxiv.org/abs/2506.09985) ViT-L end to end ([`vjepa2.py`](src/models/vjepa2.py)), with an attentive probe (one learned query attending over the 512 output tokens) instead of mean pooling, and 5-crop test-time augmentation. It reached 0.63, 21 points above anything I trained from scratch.

## Limits

Every number here comes from a single run, done in a 48-hour compute window, and the gap between the two V1 runs shows that a single run can move by a few points. What I would do with more GPU time is rerun V1 and V2 with several seeds and sweep $b$, including negative values (hiding the past instead of the future) as a control.

I also wrote a small JEPA for the closed world ([`video_jepa.py`](src/models/video_jepa.py)): ResNet18 frame encoder, EMA target, latent prediction. It is in the repo, but I never took it to a submission.

## Running it

The checkpoints from the challenge were not kept, so the numbers above (also in [`results.csv`](results.csv)) are those of the original runs.

```bash
pip install -r requirements.txt
python scripts/download_data.py        # challenge frames, not redistributed here
python -m pytest tests                 # masking and model tests, CPU only
```

Training runs from `src/` with [Hydra](https://hydra.cc/) experiment files (a 24 GB GPU was used for the original runs):

```bash
cd src
python pretrain_videomae.py experiment=v2_anticipation_pretrain
python train.py experiment=v2_anticipation_finetune model.encoder_checkpoint=checkpoints/v2_anticipation_pretrain.pt
```

The animation and figures regenerate on a CPU in a few seconds:

```bash
python simulation/make_animation.py
python scripts/plot_results.py
```

## Layout

```
src/models/      video_mae.py (V1 to V3), mae_2d_temporal.py (V4), video_jepa.py, vjepa2.py, ResNet18 baseline
src/             pretraining, fine-tuning, evaluation, submission and ensembling scripts
src/configs/     one Hydra file per run
simulation/      animation script, four sample clips, interactive page
tests/           masking, model and config tests
report/          report (PDF and LaTeX)
```

## Credits

Kristen Boitier worked on other architectures (Video Swin, iBOT, a VL-JEPA variant), which are not in this repository. The data loading and the ResNet18 baseline started from the course template by Lucas Degeorge. The course was taught by Pascal Vanier. The full write-up is in [`report/report.pdf`](report/report.pdf).

## References

- Z. Tong et al. [VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training](https://arxiv.org/abs/2203.12602). NeurIPS 2022.
- K. He et al. [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377). CVPR 2022.
- M. Assran et al. [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985). 2025.
- R. Goyal et al. [The "something something" video database for learning and evaluating visual common sense](https://arxiv.org/abs/1706.04261). ICCV 2017.

Code under the MIT license. The 16 sample frames in `simulation/assets/` come from the Something-Something v2 validation set and remain under its license.
