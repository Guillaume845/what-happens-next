# What Happens Next?

Four frames of a video, and the model has to say which action is under way before it is finished. I wrote a VideoMAE from scratch for these four-frame clips and changed one thing in its pretraining: it hides the future more than the past.

![Anticipation-biased masking](figures/masking.gif)

*Masks drawn by the real pretraining code on a validation clip. As the bias `b` grows, the hidden patches move from the first frame to the last, and rebuilding the clip turns into predicting how the motion continues. Try it with sliders in [`simulation/web/index.html`](simulation/web/index.html) (opens in any browser).*

## The idea

Masked autoencoders learn by rebuilding hidden patches. Standard VideoMAE hides them uniformly in time, but the task here is "see the beginning, guess the rest". So the masking ratio of frame $t$ grows with time:

$$r_t = r_0 + b\,\Big(\frac{t}{T-1} - \frac12\Big)$$

With $r_0 = 0.78$ and $b = 0.30$, the first frame is 63% hidden and the last 93%, for the same total amount of masking as the uniform version. The pretext task now looks like the downstream one.

![Per-frame mask ratio](figures/mask_schedule.png)

## Results

![Results](figures/results.png)

Under the closed-world rules (no pretrained weights, 45k clips of 4 frames, 33 classes), anticipation-biased masking gave my best model: **+3.7 points of top-1 on the challenge test set** over uniform masking, with everything else identical. The uniform baseline is the mean of two runs with the same recipe, which themselves ended 3.4 points apart (the two dots), so the gain is a clear signal rather than a settled number.

In the open world, V-JEPA 2 ViT-L pretrained by Meta reaches 0.63 to 0.65. The 20-point gap is roughly what pretraining on millions of videos buys over pretraining on 45k clips.

### Every model we tested

| | Model | Validation | Test |
|---|---|---|---|
| **Closed world** | ResNet18 from scratch (course baseline) | 0.405 | |
| | VideoMAE, uniform masking (2 runs) | 0.396 / 0.418 | 0.369 / 0.403 |
| | **VideoMAE, anticipation-biased masking** | 0.416 | **0.423** |
| | VideoMAE on frame differences | 0.43 * | |
| | Image MAE per frame + temporal Transformer | 0.41 * | |
| | Ensemble of the four VideoMAE variants | 0.45 * | |
| | Final team ensemble, trained on train + validation | | 0.476 |
| **Open world** | Video Swin-S, Kinetics-400 weights (Kristen Boitier) | 0.434 | |
| | VideoMAE-B, SSv2 weights from HuggingFace | | 0.51 |
| | V-JEPA 2 ViT-L + attentive probe, 4 frames | 0.640 | 0.630 |
| | **V-JEPA 2 ViT-L + attentive probe + LoRA, 8 frames** | | **0.65** |

Top-1 accuracy over 33 classes, one run per line. Validation is the official validation folder; test is the challenge's hidden test set. Scores marked * come from the team's own evaluation script and are not directly comparable with the rest of the column. Empty cells were not measured.

![Calibration](figures/calibration.png)

One lesson worth keeping: a random hold-out carved from the training set overestimated accuracy by about 20 points, while the official validation folder stayed within 3 points of the test set. Once I saw it, every run was evaluated on the validation folder.

The [report](report/report.pdf) has the full architecture, every experiment (learning-rate sweep, frame-difference and 2D variants, JEPA, ensembles, test-time augmentation, the Track B variants) and the other directions the team explored.

## Running it

The checkpoints from the challenge were not kept; the scores above come from the original runs and are listed in [`results.csv`](results.csv).

```bash
pip install -r requirements.txt
python scripts/download_data.py      # challenge frames
python -m pytest tests               # CPU only

cd src
python pretrain_videomae.py experiment=v2_anticipation_pretrain
python train.py experiment=v2_anticipation_finetune model.encoder_checkpoint=checkpoints/v2_anticipation_pretrain.pt
```

`python simulation/make_animation.py` and `python scripts/plot_results.py` rebuild every figure on a CPU in a few seconds.

```
src/models/     VideoMAE (V1 to V3), MAE-2D + temporal Transformer (V4), JEPA-lite, V-JEPA 2
src/configs/    one Hydra file per run
simulation/     animation, sample clips, interactive page
report/         full write-up (PDF and LaTeX)
```

## Credits

Done with Kristen Boitier for the deep learning for computer vision course at École polytechnique (Pascal Vanier, spring 2026); Kristen led the Video Swin side, described in the report. Data loading and the ResNet18 baseline started from the course template by Lucas Degeorge. Clips from [Something-Something v2](https://arxiv.org/abs/1706.04261). Main references: [VideoMAE](https://arxiv.org/abs/2203.12602), [MAE](https://arxiv.org/abs/2111.06377), [V-JEPA 2](https://arxiv.org/abs/2506.09985).

Code under the MIT license; the 16 sample frames in `simulation/assets/` remain under the Something-Something v2 license.
