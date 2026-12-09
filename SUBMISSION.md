# AIAA 3201 鈥?Project 1 (Video Super-Resolution, 脳4): final submission

**Group members:** Yu Mingyang, Yanshun Wang
**Deliverables**

| What | Where |
|---|---|
| Report, 6 pages, CVPR two-column style | `results/report/AIAA3201_VSR_report.pdf` |
| Report source (HTML, generator) | `results/report/AIAA3201_VSR_report.html`, `scripts/make_report.py` |
| Code + run instructions | this repository, `README.md` |
| Processed videos (mandatory clips) | `results/videos/{sintel_b,wild}_*.mp4`, `{sintel_b,wild}_compare.mp4` |
| Full metric dump (16 in-house variants, official EDVR reference, Vid4 / REDS4 aggregates) | `results/metrics/master_table.csv` / `.md` |
| Midterm checkpoint video (already submitted) | `results/videos/AIAA3201_midterm_checkpoint.mp4` |

Public GitHub repository: https://github.com/ymyymy-666/aiaa3201-vsr
The same link appears at the end of the report abstract and in the Canvas comment.

## 1. Current approach

The three project parts train from scratch on 88 high-resolution frames. A released
OpenMMLab EDVR REDS-pretrained checkpoint is evaluated separately as an external
reference; it is not trained, tuned, or shipped by this project:

| Part | Content |
|---|---|
| 1 | bicubic / Lanczos, temporal 1-2-1 average, Farneback-aligned fusion, unsharp masking, and **EDSR-lite** (12 residual blocks, 96 ch, 2.75 M params, predicts a residual over bicubic with a zero-initialised last conv) |
| 2 | **EDVR-lite** (3-level PCD deformable alignment with modulation masks, TSA fusion over a 5-frame window, 1.33 M params) and **TecoGAN-lite** (recurrent generator 0.17 M + PatchGAN 2.77 M + ping-pong loss), both re-implemented from the papers at reduced width/depth |
| 3 | **Uncertainty-aware hybrid (Direction C)**: test-time photometric-confidence and temporal-instability maps drive a per-pixel gate that chooses *pre*-upsampling (LR) or *post*-upsampling (HR) fusion, plus a learned 3.6 k-parameter blender |

## 2. Baseline implementation (what actually runs)

- `src/models/edsr.py`, `src/train_edsr.py` 鈥?Part 1 model + training (L1, Adam,
  cosine 1e-4, 12 000 iters, patch 128 HR, batch 16).
- `src/baselines/interp.py`, `src/baselines/flow_fusion.py` 鈥?bicubic, Lanczos,
  1-2-1 averaging, Farneback alignment, USM.
- `src/models/edvr.py`, `src/train_edvr.py` 鈥?PCD alignment (`torchvision.ops.deform_conv2d`
  with masks), TSA fusion, 14 000 iters at patch 256 HR, batch 4, 41 min on one GPU.
- `src/models/tecogan.py`, `src/train_tecogan.py` 鈥?generator + PatchGAN +
  ping-pong; two schedules (6 k and 24 k iters).
- `src/baselines/uncertainty.py`, `src/run_part3.py`, `src/run_prefusion.py`,
  `src/models/blender.py`, `src/train_blender.py`, `src/apply_blender.py` 鈥?Part 3.
- `src/run_baselines.py`, `src/run_vsr_models.py`, `src/eval_methods.py`,
  `src/fid_eval.py`, `scripts/make_master_table.py`, `scripts/make_final_figures.py`,
  `scripts/make_sr_videos.py`, `scripts/make_report.py` 鈥?evaluation and delivery.

Training data: 88 HR frames (Big Buck Bunny 1080p start 24 + Sintel trailer start 124).
Test: held-out Sintel segment B (40 frames, synthetic bicubic x4), a self-captured
handheld 720p clip `wild` (48 frames, the mandatory in-the-wild video), and the external
standard Vid4 benchmark (calendar, city, foliage, walk; 34-49 frames each), and the
REDS4 benchmark (000, 011, 015, 020; 100 frames each, 720p). Jellyfish was rejected as a
test clip because bicubic already reaches 39 dB there. No external benchmark frame trains
or tunes any model.

## 3. Results

All numbers are 脳4 upsampling against HR ground truth, computed on lossless PNG
predictions (`results/frames_png/`). The full 16-variant in-house table with FD and
flicker, plus the Vid4 and REDS4 aggregates, is in `results/metrics/master_table.md` and in the report.

**Sintel B (synthetic degradation)**

| Method | PSNR | SSIM | LPIPS | tLPIPS |
|---|---|---|---|---|
| Bicubic | 29.45 | 0.9318 | 0.2072 | 0.0401 |
| EDSR-lite (Part 1) | 33.96 | 0.9641 | 0.0668 | 0.0387 |
| EDVR-lite (Part 2a) | **34.07** | 0.9632 | **0.0648** | 0.0396 |
| TecoGAN-lite 6k (Part 2b) | 31.34 | 0.9407 | 0.1147 | 0.0397 |
| TecoGAN-lite 24k | 30.96 | 0.9224 | 0.1233 | 0.0463 |
| Pre-fusion in LR 蟿=0.06 (Part 3) | 33.31 | 0.9584 | 0.0829 | **0.0298** |

**Wild handheld clip**

| Method | PSNR | SSIM | LPIPS | tLPIPS |
|---|---|---|---|---|
| Bicubic | 25.82 | 0.8725 | 0.3424 | 0.0481 |
| EDSR-lite | 26.48 | 0.8864 | 0.2273 | 0.0468 |
| EDVR-lite | 26.57 | **0.8888** | **0.2218** | 0.0460 |
| Pre-fusion in LR 蟿=0.06 | 26.58 | 0.8848 | 0.2399 | **0.0132** |
| Pre + post fusion 蟿=0.06 | **26.60** | 0.8860 | 0.2392 | 0.0166 |

Reading of the ablation:

- Residual learning is what makes the CNN trainable on 88 frames: patch-level
  validation 30.8 鈫?36.4 dB with the same budget.
- Learned alignment (EDVR-lite) is the only mechanism that improves **both** clips on
  both distortion and perceptual metrics (+0.11 dB / 鈭?.0020 LPIPS on Sintel,
  +0.09 dB / 鈭?.0055 LPIPS on wild).
- Temporal fusion is conditional. Pre-upsampling fusion is best on the noisy clip
  (tLPIPS 0.0468 鈫?0.0132 and still +0.10 dB) but costs 0.65 dB on the clean clip,
  where post-upsampling fusion is better. The direction is set by whether the noise is
  structured (bicubic kernel) or unstructured (sensor noise).
- Negative results, reported as such: both TecoGAN schedules lose to the L1 baseline;
  the learned blender collapses to `w 鈮?0.95` (copies the base image) because the two
  branches share their dominant error. A gate needs two *independently* trained
  branches to be useful 鈥?this is the main lesson of Part 3.

## 4. Limitations and next stage

- 88 training frames and 0.2-2.8 M-parameter project models; no published paper metric
  is copied. The local OpenMMLab EDVR REDS checkpoint is run directly and reported as an
  external pretrained reference. The released TecoGAN checkpoint is a TF1/FRVSR recurrent
  checkpoint and was not converted to this PyTorch codebase.
- The course REDS-sample/Vimeo-LR clips and large Vimeo-90K training split remain behind
  SSO. The public Vid4 and REDS4 held-out benchmarks were added as external test data,
  but all project models were still trained only on the 88 local frames.
- FID is reported as a diagonal-covariance Frechet distance on PCA-24 ResNet-18
  features, because a full covariance is not estimable from 40鈥?8 frames; the value
  is not comparable to published FID.
- Farneback flow instead of a learned flow estimator; no joint (recurrent) training of
  the temporal module.
- Next: learn the flow, retrain EDVR wider on a real benchmark, and feed the Part 3
  gate with an L1 branch and a perceptual branch trained independently.

## File map

```
results/report/AIAA3201_VSR_report.pdf     6-page report (CVPR style)
results/metrics/master_table.csv/.md       16 in-house methods, official EDVR reference, Vid4 / REDS4 aggregates, all metrics
results/metrics/fid_sintel_b.csv, fid_wild.csv
results/frames_png/<clip>/<method>/        lossless predictions used for every number
results/figures_final/                     report figures (pareto, bars, qualitative, architecture)
results/videos/                            per-method videos + 6-column comparisons + midterm video
checkpoints/                               edsr_lite, edvr_lite, tecogan (6k/24k), blender
```

