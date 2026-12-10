# AIAA 3201 — Project 1 (Video Super-Resolution, ×4): final submission

**Group members:** Yu Mingyang, Yanshun Wang

## Deliverables

| What | Where |
|---|---|
| Report, CVPR two-column style, within the course 6–8 page range | `results/report/AIAA3201_VSR_report.pdf` |
| Report source (HTML, generator) | `results/report/AIAA3201_VSR_report.html`, `scripts/make_report.py` |
| Code + run instructions | this repository, `README.md` |
| Processed videos (mandatory clips) | `results/videos/{sintel_b,wild}_*.mp4`, `{sintel_b,wild}_compare.mp4` |
| Full metric dump | `results/metrics/master_table.csv` / `.md` |
| Midterm checkpoint video (already submitted) | `results/videos/AIAA3201_midterm_checkpoint.mp4` |

Public GitHub repository: https://github.com/ymyymy-666/aiaa3201-vsr
The same link appears at the end of the report abstract and in the Canvas comment.

## 1. Current approach

The three project parts train from scratch on 88 high-resolution frames. A released
OpenMMLab EDVR REDS-pretrained checkpoint is evaluated separately as an external
reference; it is not trained, tuned, or shipped by this project:

| Part | Content |
|---|---|
| 1 | bicubic / Lanczos, temporal 1-2-1 average, Farneback-aligned fusion, unsharp masking, and **EDSR-lite** (12 residual blocks, 96 channels, 2.75 M params, predicts a residual over bicubic with a zero-initialised last conv) |
| 2 | **EDVR-lite** (3-level PCD deformable alignment with modulation masks, TSA fusion over a 5-frame window, 1.33 M params) and **TecoGAN-lite** (recurrent generator 0.17 M + PatchGAN 2.77 M + ping-pong loss), both re-implemented from the papers at reduced width/depth |
| 3 | **Uncertainty-aware hybrid (Direction C)**: test-time photometric-confidence and temporal-instability maps drive a per-pixel gate that chooses *pre*-upsampling (LR) or *post*-upsampling (HR) fusion, plus a learned 3.6 k-parameter blender |

## 2. Evaluation data

Training data: 88 HR frames (Big Buck Bunny 1080p start 24 + Sintel trailer start 124).

Test and external data:

- Held-out Sintel segment B: 40 frames, synthetic bicubic ×4 degradation.
- Self-captured handheld 720p clip `wild`: 48 frames, the mandatory in-the-wild video.
- Public Vid4: calendar, city, foliage, walk; 34–49 frames each.
- Official REDS validation: all 30 held-out clips 000–029; 100 frames each, HR
  1280×720 and LR 320×180, bicubic ×4. Used for test-time scoring only; no validation
  frame trains or tunes any model.
- Vimeo-90K triplet proxy: 24 evenly spaced public held-out triplets, HR 448×256, LR
  112×64 synthesized locally with the MATLAB-style ×4 bicubic kernel.

No external benchmark or proxy frame trains or tunes any model. The official septuplet
Vimeo-90K SR test archive returned HTTP 403 in this environment; the proxy numbers must
therefore not be described as official Vimeo SR test results.

## 3. Results

All numbers are ×4 upsampling against HR ground truth, computed on lossless PNG
predictions. The full in-house table with FD and flicker, plus Vid4, the official REDS
validation set and proxy aggregates, is in `results/metrics/master_table.md` and in the report.

| Dataset | Best PSNR | Best SSIM | Best LPIPS | Lowest tLPIPS | Lowest flicker |
|---|---|---|---|---|---|
| Sintel B | EDVR-lite, 34.07 | EDSR/blender, 0.9641 | EDVR-lite, 0.0648 | Pre-fusion LR, 0.0298 | Pre-fusion LR, 0.0128 |
| Wild handheld | EDVR/pre+post, 26.60 | EDVR-lite, 0.8888 | EDVR-lite, 0.2218 | Pre-fusion LR, 0.0132 | Pre-fusion LR, 0.0049 |
| Vid4 | Official EDVR, 24.76 | Official EDVR, 0.7876 | Official EDVR, 0.2808 | Pre-fusion LR, 0.0744 | Pre-fusion LR, 0.0316 |
| Official REDS validation | Official EDVR, 29.47 | Official EDVR, 0.8475 | Official EDVR, 0.2486 | Pre-fusion LR, 0.2701 | Pre-fusion LR, 0.0753 |
| Vimeo triplet proxy | EDVR-lite, 27.84 | EDVR-lite, 0.8382 | EDVR-lite, 0.2029 | Pre-fusion LR, 0.0769 | Pre-fusion LR, 0.0266 |

Reading of the ablation:

- Residual learning is what makes the CNN trainable on 88 frames: patch-level validation
  30.8 → 36.4 dB with the same budget.
- Learned alignment (EDVR-lite) improves both in-house clips on distortion and
  perceptual metrics (+0.11 dB / −0.0020 LPIPS on Sintel, +0.09 dB / −0.0055 LPIPS on wild).
- Temporal fusion is conditional. Pre-upsampling fusion is best on the noisy clip
  (tLPIPS 0.0468 → 0.0132 and still +0.10 dB) but costs 0.65 dB on the clean clip,
  where post-upsampling fusion is better.
- Negative results, reported as such: both TecoGAN schedules lose to the L1 baseline;
  the learned blender collapses to `w ≈ 0.95` because the two branches share their
  dominant error. A gate needs two independently trained branches to be useful.

## 4. Limitations

- 88 training frames and 0.2–2.8 M-parameter project models; no published paper metric
  is copied. The local OpenMMLab EDVR REDS checkpoint is run directly and reported as an
  external pretrained reference.
- The large Vimeo-90K training split and the official septuplet SR test archive were
  unavailable; the Vimeo table is a proxy with locally synthesized LR. The main REDS
  evaluation uses the full official 30-clip validation set for test-time scoring only;
  the older four-clip REDS4 numbers remain in the metric CSV as a historical subset.
- The released TecoGAN checkpoint is a TF1/FRVSR recurrent checkpoint and was not
  converted to this PyTorch codebase; no official TecoGAN metric is copied or claimed.
- FID is reported as a diagonal-covariance Fréchet distance on PCA-24 ResNet-18
  features, because a full covariance is not estimable from 40–48 frames; the value is
  not comparable to published FID.
- Farneback flow is used instead of a learned flow estimator; there is no joint
  recurrent training of the temporal module.

## File map

```
results/report/AIAA3201_VSR_report.pdf     CVPR-style report
results/metrics/master_table.csv/.md        in-house methods, official EDVR reference, Vid4 / REDS validation / proxy aggregates
results/metrics/fid_sintel_b.csv, fid_wild.csv
results/figures_final/                      report figures (Pareto, bars, qualitative, architecture)
results/videos/                             per-method videos + 6-column comparisons + midterm video
checkpoints/                                edsr_lite, edvr_lite, tecogan (6k/24k), blender
```

The source code (`src/`, `scripts/`) lives in the public GitHub repository
(https://github.com/ymyymy-666/aiaa3201-vsr); per the course requirement, raw code
files are not included in this ZIP. Lossless prediction frame dumps are regenerated by
the evaluation scripts and are likewise not packed.
