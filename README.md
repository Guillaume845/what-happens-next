# What Happens Next?

Four frames of a video, and the model has to say which action is under way before it is finished. I wrote a VideoMAE from scratch for these four-frame clips and changed one thing in its pretraining: it hides the future more than the past.

![Anticipation-biased masking](figures/masking.gif)

*Masks drawn by the real pretraining code on a validation clip. As the bias `b` grows, the hidden patches move from the first frame to the last, and rebuilding the clip turns into predicting how the motion continues. Try it with sliders in [`simulation/web/index.html`](simulation/web/index.html) (opens in any browser).*

## Two ways to learn from unlabeled video

Only 45k labeled clips, and no pretrained weights allowed in the closed world: the encoder first has to learn what video looks like on its own. Both methods below hide most of the clip and ask the network to fill it in. They differ in *what* has to be filled in.

### VideoMAE: rebuild the missing pixels

![VideoMAE](figures/videomae_diagram.png)

Each frame is cut into $14 \times 14$ patches of $16 \times 16$ pixels, so a clip is $N = 784$ tokens. A random set $M$ of them is hidden. A ViT-B encoder $f_\theta$ only sees the visible tokens, about 20% of the clip, which makes pretraining cheap. A light decoder $d_\psi$ puts a learned mask token at every hidden position and predicts the pixels there. The loss is the squared error on hidden patches only:

$$\mathcal{L}_{\text{MAE}} = \frac{1}{|M|} \sum_{i \in M} \big\lVert d_\psi\big(f_\theta(x_{\text{visible}})\big)_i - \tilde{x}_i \big\rVert_2^2$$

where $\tilde{x}_i$ is patch $i$ normalized by its own mean and standard deviation, so that a flat wall costs as much as a textured hand. After pretraining the decoder is thrown away, and the encoder is fine-tuned with a linear head on the mean of its tokens.

### JEPA: predict the missing meaning

![JEPA](figures/jepa_diagram.png)

Pixels carry a lot of detail that does not matter for recognizing an action (lighting, texture, sensor noise). A JEPA predicts *representations* instead. A context encoder $f_\theta$ reads the visible patches, and a predictor $g_\phi$, told the positions of the hidden ones, predicts their features. The targets come from a second encoder $f_{\bar\theta}$ that sees the full clip:

$$\mathcal{L}_{\text{JEPA}} = \frac{1}{|M|} \sum_{i \in M} \big\lVert g_\phi\big(f_\theta(x_{\text{visible}}),\, i\big) - \mathrm{sg}\big(f_{\bar\theta}(x)\big)_i \big\rVert_1, \qquad \bar\theta \leftarrow \tau\,\bar\theta + (1 - \tau)\,\theta$$

With both encoders trained freely, the trivial solution is to map every clip to the same vector, which makes the loss zero. Two choices prevent it: the target encoder gets no gradient ($\mathrm{sg}$, stop-gradient) and only follows the context encoder slowly, as an exponential moving average with $\tau$ close to 1. V-JEPA 2, pretrained this way by Meta on over a million hours of video, is the open-world model here; on top of it, a single learned query attends over its tokens to classify the clip.

In the closed world I built on VideoMAE, whose main selling point is data efficiency (its paper reaches good accuracy from a few thousand videos), and also wrote a small JEPA from scratch (see below).

## The idea

Masked autoencoders learn by rebuilding hidden patches. Standard VideoMAE hides them uniformly in time, but the task here is "see the beginning, guess the rest". So the masking ratio of frame $t$ grows with time:

$$r_t = r_0 + b\,\Big(\frac{t}{T-1} - \frac12\Big)$$

With $r_0 = 0.78$ and $b = 0.30$, the first frame is 63% hidden and the last 93%, for the same total amount of masking as the uniform version. The pretext task now looks like the downstream one.

![Per-frame mask ratio](figures/mask_schedule.png)

## Results

![Results](figures/results.png)

Under the closed-world rules (no pretrained weights, 45k clips of 4 frames, 33 classes), anticipation-biased masking gave my best model: **+3.7 points of top-1 on the challenge test set** over uniform masking, with everything else identical. Uniform masking is averaged over its runs (the dots show their spread).

In the open world, V-JEPA 2 ViT-L pretrained by Meta reaches 0.63 to 0.65. The gap of more than 20 points is roughly what pretraining on millions of videos buys over pretraining on 45k clips.

### Best models we tested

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

## The engineering toolkit

The masking idea is one lever among many. Getting the most out of four frames and 45k clips took a whole set of standard tools from the literature, each tested on the official validation folder; the numbers behind every choice are in the report.

**Pretraining.**
- *Masking ratio sweep.* Image MAE works best around 75%, VideoMAE around 90%. Four frames sit in between, and the sweep settled on 80%, used for every run.
- *Explicit motion input.* Feeding $[F_1, F_2 - F_1, F_3 - F_2, F_4 - F_3]$ makes motion explicit, a cheap stand-in for optical flow, as in the RGB-difference stream of [TSN](https://arxiv.org/abs/1608.00859). It matches uniform masking; the anticipation bias stays ahead.
- *Factorized space and time.* An image MAE on each frame, then a small Transformer over the four frame embeddings. Weaker alone, it was built as a different kind of model to bring diversity to an ensemble.
- *Latent prediction.* Following [I-JEPA](https://arxiv.org/abs/2301.08243) and [V-JEPA](https://arxiv.org/abs/2404.08471), a small JEPA written from scratch (ResNet18 encoder, EMA target, Transformer predictor) predicts the features of hidden frames instead of their pixels. It ships in the repository as a second pretraining route.

**Fine-tuning.**
- *Learning-rate sweep.* With little data, the learning rate decides whether pretraining survives at all. At $5 \times 10^{-4}$, a standard value for ViTs, all four pretrained encoders collapsed to about 15% accuracy; at $10^{-4}$ the same encoders reach 40%, and that value was kept.
- *Pooling heads.* A plain mean over tokens, per-frame pooling with temporal attention and max pooling were compared; the mean is as good as the others and was kept.
- *Label-aware augmentation.* Flipping a clip turns "left to right" into "right to left", so horizontal flips are used with the two mirrored labels swapped.
- *Ensembles and test-time augmentation.* Five-crop TTA adds about a point to V-JEPA 2. For VideoMAE, three models trained the same way make the same mistakes, so the single best model is used instead of their average.

**Open world.**
- *Attentive probe*, from [V-JEPA](https://arxiv.org/abs/2404.08471). A single learned query attending over V-JEPA 2's 512 tokens replaces mean pooling, so the model chooses which space-time regions matter.
- *Parameter-efficient fine-tuning.* With the backbone frozen, rank-16 [LoRA](https://arxiv.org/abs/2106.09685) adapters, 0.5% of the weights, together with 8 resampled frames take V-JEPA 2 from 0.63 to 0.65 (8 frames alone give 0.63).
- *Transfer from other backbones.* [Video Swin](https://arxiv.org/abs/2106.13230) (Kristen Boitier) with Kinetics-400 weights, frames repeated to 32 to fit the pretrained model, and a lower learning rate for the backbone than for the head: 0.434. The SSv2 VideoMAE checkpoint from HuggingFace, clips resampled to the 16 frames its position embeddings expect: 0.51.

**Error analysis.** The confusion matrix shows four families of mistakes, and each one got a targeted fix:

| Confusion | Example | Targeted fix |
|---|---|---|
| Inverse actions | opening / closing | auxiliary head predicting whether the clip plays forward or backward, as in [Shuffle and Learn](https://arxiv.org/abs/1603.08561) |
| Direction of motion | moving up / down | second branch fed with motion maps $\lvert I_{t+1} - I_t \rvert$ |
| Real or pretended | picking up / pretending to pick up | lighter regularization to keep finer cues |
| Final spatial relation | putting into / onto / next to | auxiliary loss on the object relation, more weight on the last frames |

These families remain the main source of errors: with four frames, the end of the action that would separate them is often not in the clip at all, which is exactly why the task is about anticipation.

**Closest recent papers, and what they would add.** Anticipation-biased masking belongs to a family of work on *where* to mask. None of the papers below was reproduced here; they are the next steps I would take.
- [*MGMAE*](https://arxiv.org/abs/2308.10794) (Huang et al., ICCV 2023) moves the mask along optical flow so that the model cannot copy a patch from the next frame. Our bias shapes the mask in time, theirs along motion; the two combine naturally.
- [*AdaMAE*](https://arxiv.org/abs/2211.09120) (Bandara et al., CVPR 2023) learns the masking distribution with a small sampling network instead of fixing it by hand. It would tell whether the 63% to 93% schedule is close to what a learned policy picks.
- [*Masked Motion Encoding*](https://arxiv.org/abs/2210.06096) (Sun et al., CVPR 2023) reconstructs motion trajectories instead of pixels, which targets exactly the "direction of motion" confusions above.
- [*VideoMAE V2*](https://arxiv.org/abs/2303.16727) (Wang et al., CVPR 2023) also masks the decoder input, which cuts pretraining cost enough to train much longer. Longer pretraining is the main lever left in the closed world.
- [*Anticipative Video Transformer*](https://arxiv.org/abs/2106.02036) (Girdhar and Grauman, ICCV 2021) adds a loss that predicts the features of future frames during supervised training: an anticipation objective at fine-tuning time, complementary to ours at pretraining time.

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

`python simulation/make_animation.py`, `python simulation/make_diagrams.py` and `python scripts/plot_results.py` rebuild every figure on a CPU in a few seconds.

```
src/models/     VideoMAE (V1 to V3), MAE-2D + temporal Transformer (V4), JEPA-lite, V-JEPA 2
src/configs/    one Hydra file per run
simulation/     animation, diagrams, sample clips, interactive page
report/         full write-up (PDF and LaTeX)
```

## Credits

Done with Kristen Boitier for the deep learning for computer vision course at École polytechnique (Pascal Vanier, spring 2026); Kristen led the Video Swin side, described in the report. Data loading and the ResNet18 baseline started from the course template by Lucas Degeorge. Clips from [Something-Something v2](https://arxiv.org/abs/1706.04261). Main references: [VideoMAE](https://arxiv.org/abs/2203.12602), [MAE](https://arxiv.org/abs/2111.06377), [V-JEPA 2](https://arxiv.org/abs/2506.09985).

Code under the MIT license; the 16 sample frames in `simulation/assets/` remain under the Something-Something v2 license.

## References

**Masked autoencoders and latent prediction**
- K. He et al., [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377), CVPR 2022.
- Z. Tong et al., [VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training](https://arxiv.org/abs/2203.12602), NeurIPS 2022.
- M. Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (I-JEPA), CVPR 2023.
- A. Bardes et al., [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) (V-JEPA), TMLR 2024.
- M. Assran et al., [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985), 2025.

**Where to mask, and anticipation**
- B. Huang et al., [MGMAE: Motion Guided Masking for Video Masked Autoencoding](https://arxiv.org/abs/2308.10794), ICCV 2023.
- W. G. C. Bandara et al., [AdaMAE: Adaptive Masking for Efficient Spatiotemporal Learning with Masked Autoencoders](https://arxiv.org/abs/2211.09120), CVPR 2023.
- X. Sun et al., [Masked Motion Encoding for Self-Supervised Video Representation Learning](https://arxiv.org/abs/2210.06096), CVPR 2023.
- L. Wang et al., [VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking](https://arxiv.org/abs/2303.16727), CVPR 2023.
- R. Girdhar and K. Grauman, [Anticipative Video Transformer](https://arxiv.org/abs/2106.02036), ICCV 2021.

**Toolkit**
- L. Wang et al., [Temporal Segment Networks: Towards Good Practices for Deep Action Recognition](https://arxiv.org/abs/1608.00859), ECCV 2016.
- I. Misra, C. L. Zitnick and M. Hebert, [Shuffle and Learn: Unsupervised Learning using Temporal Order Verification](https://arxiv.org/abs/1603.08561), ECCV 2016.
- E. J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
- Z. Liu et al., [Video Swin Transformer](https://arxiv.org/abs/2106.13230), CVPR 2022.

**Data**
- R. Goyal et al., [The "something something" video database for learning and evaluating visual common sense](https://arxiv.org/abs/1706.04261), ICCV 2017.
