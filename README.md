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

Under the closed-world rules (no pretrained weights, 45k clips of 4 frames, 33 classes), anticipation-biased masking gave my best model: **+3.7 points of top-1 on the challenge test set** over uniform masking, with everything else identical. Uniform masking is averaged over its runs (the dots show their spread).

In the open world, V-JEPA 2 ViT-L pretrained by Meta reaches 0.63 to 0.65. The gap of more than 20 points is roughly what pretraining on millions of videos buys over pretraining on 45k clips.

### Every model we tested

| | Model | Top-1 |
|---|---|---|
| **Closed world** | ResNet18 from scratch (course baseline) | 0.405 † |
| | VideoMAE, uniform masking | 0.386 |
| | **VideoMAE, anticipation-biased masking** | **0.423** |
| **Open world** | Video Swin-S, Kinetics-400 weights (Kristen Boitier) | 0.434 † |
| | VideoMAE-B, SSv2 weights from HuggingFace | 0.51 |
| | V-JEPA 2 ViT-L + attentive probe, 4 frames | 0.630 |
| | **V-JEPA 2 ViT-L + attentive probe + LoRA, 8 frames** | **0.65** |

Top-1 accuracy over 33 classes on the challenge's hidden test set; † measured on the official validation folder. Two other pretraining variants, VideoMAE on frame differences and an image MAE per frame followed by a temporal Transformer, stayed below anticipation-biased masking.

![Calibration](figures/calibration.png)

One lesson worth keeping: a random hold-out carved from the training set overestimated accuracy by about 20 points, while the official validation folder stayed within 3 points of the test set. Once I saw it, every run was evaluated on the validation folder.

## What else we tried

**Pretraining.**
- *Frame differences as input.* Feeding $[F_1, F_2 - F_1, F_3 - F_2, F_4 - F_3]$ makes motion explicit, a cheap stand-in for optical flow. It matched uniform masking but did not beat the anticipation bias.
- *Space and time split apart.* An image MAE on each frame, then a small Transformer over the four frame embeddings. Weaker on its own, built mostly to bring diversity to an ensemble.
- *Masking ratio.* Image MAE works best around 75%, VideoMAE around 90%. Four frames sit in between, and 80% beat both ends.
- *Predicting in latent space.* A small JEPA written from scratch (ResNet18 encoder, EMA target, Transformer predictor) predicts the features of hidden frames instead of their pixels. It is in the repository but never reached a submission.

**Fine-tuning.**
- *Learning rate.* At $5 \times 10^{-4}$, a standard value for ViTs, all four pretrained encoders collapsed to about 15% accuracy. At $10^{-4}$ the same encoders reach 40%: with little data, the learning rate decides whether pretraining survives at all.
- *Pooling.* Per-frame pooling with temporal attention and max pooling were tried against a plain mean over tokens; neither did better.
- *Horizontal flips.* Flipping a clip turns "left to right" into "right to left", so flips were first banned, then re-enabled with the two mirrored labels swapped.
- *Ensembles and test-time augmentation.* Averaging three VideoMAE models did worse than the best one alone: same backbone, same data, same fine-tuning, so they make the same mistakes. Five-crop TTA helped V-JEPA 2 by about a point and hurt VideoMAE.

**Open world.**
- *Attentive probe.* A single learned query attending over V-JEPA 2's 512 tokens replaces mean pooling, so the model chooses which space-time regions matter.
- *Eight frames and LoRA.* Resampling to 8 frames alone changed nothing (0.63). Freezing the backbone and training rank-16 LoRA adapters, 0.5% of the weights, reached 0.65.
- *Video Swin* (Kristen Boitier). Kinetics-400 weights, frames repeated to 32 to fit the pretrained model, lower learning rate for the backbone than for the head. Best variant at 0.434.
- *An off-the-shelf VideoMAE.* The SSv2 checkpoint from HuggingFace expects 16 frames, and its position embeddings break on shorter clips. Even resampled to 16 frames it stopped at 0.51.

**Reading the errors.** The confusion matrix shows four families of mistakes, and each one suggested an idea:

| Confusion | Example | Idea tried |
|---|---|---|
| Inverse actions | opening / closing | auxiliary head predicting whether the clip plays forward or backward |
| Direction of motion | moving up / down | second branch fed with motion maps $\lvert I_{t+1} - I_t \rvert$ |
| Real or pretended | picking up / pretending to pick up | less regularization to catch finer cues (no gain) |
| Final spatial relation | putting into / onto / next to | auxiliary loss on the object relation, more weight on the last frames |

These families remain the main source of errors: with four frames, the end of the action that would separate them is often not in the clip at all, which is exactly why the task is about anticipation.

The [report](report/report.pdf) covers the architecture in detail, every number behind this list, and the full results tables.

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
