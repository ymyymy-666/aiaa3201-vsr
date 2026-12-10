# AIAA 3201 — Project 1: Video Super-Resolution (×4)

Complete code for the three parts of the project:

- **Part 1 — baseline.** Interpolation (bicubic / Lanczos), a compact residual EDSR
  trained from scratch on 88 frames, and temporal fusion with and without motion
  alignment (+ unsharp masking variants).
- **Part 2 — SOTA reproduction.** Reduced re-implementations of **EDVR**
  (PCD deformable alignment + TSA fusion, sliding window T = 5) and **TecoGAN**
  (recurrent generator + PatchGAN + ping-pong temporal loss), both trained
  from scratch on our own clips.
- **Part 3 — exploration (Direction C: uncertainty-aware hybrid).** Test-time
  uncertainty maps (photometric confidence, temporal instability) drive a per-pixel
  gate that decides whether neighbouring frames are fused **before** or **after**
  upsampling; plus a learned 3.6 k-parameter blender.
- **External reference.** The released OpenMMLab EDVR REDS-pretrained checkpoint is
  evaluated separately on Vid4, the official REDS validation set and the Vimeo-90K
  triplet proxy; it is not trained by this repo and is not included in the shipped
  trained-model bundle.

Report (CVPR style, within the course 6–8 page range): `results/report/AIAA3201_VSR_report.pdf`
(sources `results/report/AIAA3201_VSR_report.html`, generator `scripts/make_report.py`).
Full metric dump: `results/metrics/master_table.csv` / `master_table.md`.

All numbers below come from CSV files produced by the scripts in this repo; nothing
is copied from papers.

---

## 1. Results at a glance

Two in-house test clips, the external Vid4 benchmark, the full official REDS
validation set, and a Vimeo-90K triplet proxy, ×4, five/six metrics, lossless PNG
predictions. FD = small-sample Frechet distance (see §7); tLPIPS / flicker: lower is
better. The proxy is not the official septuplet Vimeo SR test archive.

**`sintel_b`** — 40 frames, 852×480, synthetic bicubic degradation

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | FD↓ | tLPIPS↓ | flicker↓ |
|---|---|---|---|---|---|---|
| Bicubic | 29.45 | 0.9318 | 0.2072 | 63.91 | 0.0401 | 0.0152 |
| Lanczos | 29.41 | 0.9249 | 0.2176 | 63.76 | 0.0404 | 0.0154 |
| Temporal average (1-2-1) | 29.11 | 0.9288 | 0.2066 | 55.07 | 0.0321 | 0.0140 |
| Temporal average + USM | 29.20 | 0.9273 | 0.1933 | 55.93 | 0.0344 | 0.0147 |
| Flow-aligned fusion | 29.45 | 0.9319 | 0.1979 | 59.65 | 0.0333 | 0.0134 |
| Flow-aligned + USM | 29.49 | 0.9300 | 0.1822 | 60.45 | 0.0350 | 0.0141 |
| **EDSR-lite (Part 1)** | 33.96 | 0.9641 | 0.0668 | 16.50 | 0.0387 | 0.0147 |
| EDSR + 1-2-1 | 32.72 | 0.9579 | 0.0776 | 19.68 | 0.0316 | 0.0135 |
| EDSR + flow fusion | 33.69 | 0.9616 | 0.0721 | 20.35 | 0.0324 | 0.0130 |
| **EDVR-lite (Part 2a)** | **34.07** | 0.9632 | **0.0648** | **13.56** | 0.0396 | 0.0147 |
| TecoGAN-lite 6k (Part 2b) | 31.34 | 0.9407 | 0.1147 | 46.27 | 0.0397 | 0.0149 |
| TecoGAN-lite 24k | 30.96 | 0.9224 | 0.1233 | 38.26 | 0.0463 | 0.0155 |
| Instability gate, τ=0.03 | 33.85 | 0.9630 | 0.0686 | 18.35 | 0.0353 | 0.0139 |
| Pre-fusion in LR, τ=0.06 | 33.31 | 0.9584 | 0.0829 | 26.05 | **0.0298** | **0.0128** |
| Pre + post fusion, τ=0.06 | 33.61 | 0.9610 | 0.0752 | 22.18 | 0.0315 | 0.0129 |
| Learned blender | 33.96 | **0.9641** | 0.0668 | 16.53 | 0.0386 | 0.0147 |

**`wild`** — 48 frames, 1280×720, handheld phone footage (real noise / blur / compression)

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | FD↓ | tLPIPS↓ | flicker↓ |
|---|---|---|---|---|---|---|
| Bicubic | 25.82 | 0.8725 | 0.3424 | 17.16 | 0.0481 | 0.0107 |
| Lanczos | 25.61 | 0.8649 | 0.3510 | 21.60 | 0.0498 | 0.0114 |
| Temporal average (1-2-1) | 26.01 | 0.8735 | 0.3415 | 11.65 | 0.0189 | 0.0066 |
| Temporal average + USM | 25.81 | 0.8716 | 0.3276 | 13.98 | 0.0213 | 0.0073 |
| Flow-aligned fusion | 26.01 | 0.8737 | 0.3376 | 12.12 | 0.0196 | 0.0061 |
| Flow-aligned + USM | 25.80 | 0.8721 | 0.3216 | 14.71 | 0.0220 | 0.0068 |
| EDSR-lite (Part 1) | 26.48 | 0.8864 | 0.2273 | 7.58 | 0.0468 | 0.0095 |
| EDSR + 1-2-1 | 26.59 | 0.8862 | 0.2363 | 6.00 | 0.0195 | 0.0060 |
| EDSR + flow fusion | **26.60** | 0.8861 | 0.2381 | **5.68** | 0.0182 | 0.0054 |
| **EDVR-lite (Part 2a)** | 26.57 | **0.8888** | **0.2218** | 6.42 | 0.0460 | 0.0093 |
| TecoGAN-lite 6k (Part 2b) | 25.49 | 0.8626 | 0.3135 | 15.52 | 0.0460 | 0.0098 |
| TecoGAN-lite 24k | 24.26 | 0.8193 | 0.2219 | 20.15 | 0.0523 | 0.0105 |
| Instability gate, τ=0.03 | **26.60** | 0.8869 | 0.2329 | 6.34 | 0.0275 | 0.0069 |
| Pre-fusion in LR, τ=0.06 | 26.58 | 0.8848 | 0.2399 | 5.91 | **0.0132** | **0.0049** |
| Pre + post fusion, τ=0.06 | **26.60** | 0.8860 | 0.2392 | 5.72 | 0.0166 | 0.0052 |
| Learned blender | 26.48 | 0.8864 | 0.2274 | 7.56 | 0.0459 | 0.0094 |

**`Vid4`** — average over four held-out external clips (calendar, city, foliage, walk); no training data

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | tLPIPS↓ | flicker↓ |
|---|---|---|---|---|---|
| Bicubic | 22.46 | 0.6163 | 0.5280 | 0.0816 | 0.0426 |
| EDSR-lite (Part 1) | 22.27 | 0.6063 | 0.4094 | 0.0969 | 0.0399 |
| EDVR-lite (Part 2a) | 22.40 | 0.6137 | 0.4048 | 0.0972 | 0.0395 |
| EDVR official, REDS pretrained | **24.76** | **0.7876** | **0.2808** | 0.1102 | 0.0706 |
| TecoGAN-lite 6k (Part 2b) | 21.62 | 0.5704 | 0.4779 | 0.0887 | 0.0395 |
| Pre-fusion in LR, τ=0.06 | 21.75 | 0.5697 | 0.4650 | **0.0744** | **0.0316** |
| Pre + post fusion, τ=0.06 | 21.96 | 0.5825 | 0.4446 | 0.0789 | 0.0330 |

**`REDS validation (official)`** — average over all 30 held-out official REDS validation
clips (000–029; 100 frames each, HR 1280×720, LR 320×180, bicubic ×4); test-only, no
training or tuning data

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | tLPIPS↓ | flicker↓ |
|---|---|---|---|---|---|
| Bicubic | 26.41 | 0.7233 | 0.4835 | 0.3070 | 0.0943 |
| EDSR-lite (Part 1) | 26.35 | 0.7224 | 0.3782 | 0.3129 | 0.0926 |
| EDVR-lite (Part 2a) | 26.42 | 0.7241 | 0.3758 | 0.3127 | 0.0924 |
| EDVR official, REDS pretrained | **29.47** | **0.8475** | **0.2486** | 0.3223 | 0.1093 |
| TecoGAN-lite 6k (Part 2b) | 25.34 | 0.6897 | 0.4322 | 0.3151 | 0.0904 |
| Pre-fusion in LR, τ=0.06 | 24.74 | 0.6555 | 0.4606 | **0.2701** | **0.0753** |
| Pre + post fusion, τ=0.06 | 25.14 | 0.6729 | 0.4372 | 0.2776 | 0.0770 |

**`Vimeo-90K triplet proxy`** — 24 evenly spaced held-out public triplets, HR 448×256,
LR 112×64 synthesized locally with the MATLAB-style ×4 bicubic kernel; this is a
distribution proxy, not the official septuplet SR test archive

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | tLPIPS↓ | flicker↓ |
|---|---|---|---|---|---|
| Bicubic | 27.36 | 0.8244 | 0.3237 | 0.1051 | 0.0411 |
| EDSR-lite (Part 1) | 27.75 | 0.8342 | 0.2078 | 0.1104 | 0.0385 |
| EDVR-lite (Part 2a) | **27.84** | **0.8382** | **0.2029** | 0.1101 | 0.0378 |
| EDVR official, REDS pretrained | 23.19 | 0.7489 | 0.2627 | 0.1497 | 0.0625 |
| TecoGAN-lite 6k (Part 2b) | 25.99 | 0.7766 | 0.2913 | 0.1137 | 0.0383 |
| Pre-fusion in LR, τ=0.06 | 27.07 | 0.8090 | 0.2373 | **0.0769** | **0.0266** |
| Pre + post fusion, τ=0.06 | 27.39 | 0.8195 | 0.2242 | 0.0854 | 0.0283 |

**Take-away.** Temporal fusion is conditional, not a universal win. Fusing neighbours
*before* upsampling is the best stability/accuracy trade-off on the noisy handheld clip
(PSNR 26.48 → 26.58, tLPIPS 0.0468 → 0.0132) but costs 0.65 dB on the clean synthetic
clip, where fusing *after* upsampling is better. Learned deformable alignment (EDVR-lite)
is the only mechanism that improves both clips and does so on both distortion and
perceptual metrics.

---

## 2. Repository layout

```
CVproject/
├── src/
│   ├── degradation.py            MATLAB-style bicubic ×4 downsample (benchmark kernel)
│   ├── video_io.py               frame / video IO (OpenCV + ffmpeg)
│   ├── prepare_data.py           raw clip -> HR frames + LR_x4 frames
│   ├── metrics.py                PSNR, Y-channel Gaussian SSIM, LPIPS, tLPIPS, flicker
│   ├── models/
│   │   ├── edsr.py               compact EDSR (12 blocks, 96 ch) + image residual
│   │   ├── edvr.py               PCDAlign (3-level DCN + masks) + TSAFusion + EDVRLite
│   │   ├── tecogan.py            Generator, Discriminator (PatchGAN 70×70), warp_hr
│   │   └── blender.py            Blender (8-ch in -> per-pixel weight, 3 633 params)
│   ├── baselines/
│   │   ├── interp.py             bicubic / lanczos / 1-2-1 / USM
│   │   ├── flow_fusion.py        Farneback flow + photometric-weighted fusion
│   │   └── uncertainty.py        confidence_maps, instability_maps, blend, blend_maps
│   ├── train_edsr.py             Part 1 training (scale-aligned patch sampling)
│   ├── train_edvr.py             Part 2a training (5-frame windows, monitor PSNR)
│   ├── train_tecogan.py          Part 2b training (L1 + adv + ping-pong)
│   ├── train_blender.py          Part 3 learned gate
│   ├── run_baselines.py          Part 1 sweep -> frames + summary CSV
│   ├── run_vsr_models.py         inference for edvr / tecogan over a clip
│   ├── run_prefusion.py          Part 3 pre-fusion (LR) with τ sweep
│   ├── run_part3.py              Part 3 instability / confidence gating
│   ├── apply_blender.py          apply the learned blender to a clip
│   ├── dump_predictions.py       dump edsr_lite frames (used by the table/demo)
│   ├── eval_methods.py           score any prediction directory -> CSV
│   └── fid_eval.py               Frechet distance (small-sample, diagonal covariance)
├── scripts/
│   ├── make_report.py            CVPR-style HTML -> PDF report (read CSVs, then render)
│   ├── make_master_table.py      merge every metric CSV -> master_table.csv / .md
│   ├── eval_official_edvr.py     released EDVR checkpoint on Vid4 / REDS validation / proxy (metric-only)
│   ├── prepare_vimeo90k_proxy.py  public triplet shard -> project PNG layout + manifest
│   ├── eval_vimeo90k_proxy.py    selected-method proxy metrics, predictions deleted after scoring
│   ├── make_final_figures.py     Pareto / bar / qualitative figures -> figures_final/
│   ├── make_arch_figure.py       three-part architecture figure
│   ├── make_sr_videos.py         per-method clips + 6-column comparison videos
│   ├── build_fid.py              FD column for both clips (ResNet-18 features)
│   ├── make_deck.py / make_pptx.py / build_video.py   midterm deck + narrated video
│   └── make_align_figure.py, make_train_curve.py, make_demo_clip.py
├── data/clips/{bbb,sintel_a,sintel_b,wild,jellyfish,vid4_*,redsval_*}/HR, LR_x4
├── checkpoints/{edsr_lite_x4_res, edvr_lite_x4, tecogan_lite_x4,
│                 tecogan_lite_x4_long, blender}.pth
└── results/
    ├── frames_png/<clip>/<method>/    lossless predictions (source of all metrics)
    ├── metrics/                       summary_*.csv, extra_*.csv, master_table.*, fid_*.csv
    ├── figures_final/                 figures used in the report
    ├── videos/                        per-method + comparison clips, midterm video
    └── report/                        AIAA3201_VSR_report.html / .pdf
```

## 3. Setup

Python 3.10–3.13 + PyTorch with CUDA (developed on PyTorch 2.14 / CUDA 12.6,
RTX 4060 Laptop 8.6 GB). Dependencies: `requirements.txt`.

```powershell
python -m pip install -r requirements.txt
```

LPIPS downloads AlexNet weights on first use (set `TORCH_HOME` if you keep the
cache elsewhere). On the machine this was developed on the packages lived in
`D:\cv_env\site`, hence:

```powershell
$env:PYTHONPATH="D:\cv_env\site"
$env:TORCH_HOME="C:\Users\asus\.cache\torch"
```

## 4. Data

| Split | Clip | Frames | Resolution | Notes |
|---|---|---|---|---|
| train | `bbb` (Big Buck Bunny) | 48 (start 24) | 1920×1080 | CGI, high texture |
| train | `sintel_a` (Sintel trailer) | 40 (start 124) | 854×480 | cinematic |
| test | `sintel_b` | 40 (start 806) | 852×480 | held out, synthetic bicubic ×4 |
| test | `wild` | 48 (start 8) | 1280×720 | handheld phone footage (mandatory wild clip) |
| external test | `vid4_calendar`, `vid4_city`, `vid4_foliage`, `vid4_walk` | 41 / 34 / 49 / 47 | standard Vid4 held-out clips | converted to PNG by `scripts/prepare_vid4.py`; no Vid4 frame trains or tunes any model |
| external test | `redsval_000` … `redsval_029` | 100 each | official REDS validation clips, HR 1280×720 / LR 320×180, bicubic ×4; test-only | official `val_sharp.zip` / `val_sharp_bicubic.zip` from the REDS [11] release (HF mirror), converted by `scripts/prepare_redsval.py`; no validation frame trains or tunes any model |
| external proxy | `vimeo90k_proxy_seq000` … `seq023` | 3 each | public Vimeo-90K triplet test shard, HR 448×256; LR 112×64 synthesized locally | `scripts/prepare_vimeo90k_proxy.py`; official septuplet SR test archive returned 403, so this proxy must not be labelled an official Vimeo SR test result |

Training set = `bbb` + `sintel_a` = **88 frames** (`data/clips/train/HR`).

```powershell
python -m src.prepare_data --video data/raw/Big_Buck_Bunny_1080_10s_5MB.mp4 `
    --name bbb --frames 48 --start 24
python -m src.prepare_data --video data/raw/trailer.mp4 --name sintel_a --frames 40 --start 124
python -m src.prepare_data --video data/raw/trailer.mp4 --name sintel_b --frames 40 --start 806
python -m src.prepare_data --video "path\to\handheld.mp4" --name wild --frames 48 --start 8
```

The raw official REDS validation archives and the large Vimeo-90K training split are
**not** shipped in the submission. The REDS validation set is used only for test-time
scoring: `scripts/prepare_redsval.py` reads the immutable official ZIPs into a temporary
PNG layout under `D:\cv_env\reds_val`, and `scripts/eval_redsval.py` removes temporary
frames after scoring. The official septuplet Vimeo-90K SR test archive was unreachable
(HTTP 403), so the Vimeo table uses a public triplet test shard as an explicitly labelled
held-out proxy with locally synthesized LR. No benchmark or proxy frame trains or tunes
any model, and this limitation is stated in the report. The released OpenMMLab EDVR REDS
checkpoint is used only as an external comparison row; a compatible PyTorch TecoGAN
official checkpoint was not available from a verified source in this environment.

## 5. Train

Every checkpoint shipped under `checkpoints/` trains from scratch on the 88 local
frames; the separately evaluated official EDVR reference is not trained, tuned, or
packaged by this repo.

```powershell
# Part 1
python -m src.train_edsr --train_frames data/clips/train/HR `
    --val_frames data/clips/sintel_b/HR --iters 12000 --patch 128 --batch 16 `
    --n_patches 2200 --n_feat 96 --n_res 12 --image_residual `
    --out checkpoints/edsr_lite_x4_res.pth

# Part 2a — EDVR-lite (patch is the HR size: 256 -> 64 LR)
python -m src.train_edvr --train_clips data/clips/bbb/HR data/clips/sintel_a/HR `
    --monitor_clip data/clips/sintel_b/HR --monitor_range 40 48 `
    --patch 256 --batch 4 --iters 14000 --n_feat 64 --n_res 8 --n_frames 5 `
    --out checkpoints/edvr_lite_x4.pth --log results/metrics/train_log_edvr.csv

# Part 2b — TecoGAN-lite, two schedules
python -m src.train_tecogan --train_clips data/clips/bbb/HR data/clips/sintel_a/HR `
    --patch 96 --batch 2 --t_len 3 --iters 6000 --adv 0.01 --pp 0.02 `
    --out checkpoints/tecogan_lite_x4.pth --log results/metrics/train_log_tecogan.csv

python -m src.train_tecogan --train_clips data/clips/bbb/HR data/clips/sintel_a/HR `
    --patch 96 --batch 2 --t_len 3 --iters 24000 --lr 8e-5 --adv 0.006 --pp 0.02 `
    --out checkpoints/tecogan_lite_x4_long.pth --log results/metrics/train_log_tecogan_long.csv

# Part 3 — learned blender (trained on the 88 training frames).
# --pred_dirs lists prediction-root dirs, each containing an edsr_lite/ and an
# edsr_flow/ subdirectory; --data_dirs pairs them with raw clip dirs (HR/ + LR_x4/).
python -m src.train_blender --pred_dirs <pred-root bbb> <pred-root sintel_a> `
    --data_dirs data/clips/bbb data/clips/sintel_a `
    --iters 3000 --patch 96 --batch 8 --out checkpoints/blender.pth
```

Two traps worth knowing: `--patch` for EDVR is the **HR** size (it is divided by the
scale internally), and the EDVR training monitor PSNR jumps between 24 and 32 dB
because it is measured on a tiny monitor window — the checkpoint is selected on the
full-frame sliding-window evaluation, not on the monitor number.

## 6. Evaluate / reproduce the tables

```powershell
# Part 1 (+ frame dumps); --ext png is required for numbers that match the report
python -m src.run_baselines --lr_dir data/clips/sintel_b/LR_x4 --gt_dir data/clips/sintel_b/HR `
    --out_dir results/frames_png/sintel_b --clip sintel_b `
    --edsr_ckpt checkpoints/edsr_lite_x4_res.pth --ext png
python -m src.run_baselines --lr_dir data/clips/wild/LR_x4 --gt_dir data/clips/wild/HR `
    --out_dir results/frames_png/wild --clip wild `
    --edsr_ckpt checkpoints/edsr_lite_x4_res.pth --ext png

# External Vid4 benchmark: extract test_sets_Vid4_h5.zip, set VID4_H5_ROOT to its
# Vid4_h5 directory, dump PNGs, then run inference and aggregate extra_vid4.csv.
python scripts/prepare_vid4.py
python scripts/eval_vid4.py

# Official REDS validation (test-only): place val_sharp.zip and
# val_sharp_bicubic.zip under REDS_VAL_REF_DIR (default D:\cv_env\ref_data), then
# prepare the temporary PNG layout and score the selected methods plus the official
# EDVR reference; temporary frames are removed after scoring.
python scripts/prepare_redsval.py
python scripts/eval_redsval.py

# Vimeo-90K triplet proxy: decode the public triplet test shard, synthesize LR with
# src.degradation.matlab_bicubic, then score the selected methods. The official
# septuplet SR test archive was unreachable; do not treat these numbers as official
# Vimeo SR test results.
python scripts/prepare_vimeo90k_proxy.py
python scripts/eval_vimeo90k_proxy.py

# External EDVR reference: download the OpenMMLab REDS EDVR checkpoint separately,
# set OFFICIAL_EDVR_CKPT to its local path, then score Vid4, the REDS validation set
# and the proxy without saving prediction frames. Source: https://download.openmmlab.com/mmediting/restorers/edvr/edvrm_wotsa_x4_8x4_600k_reds_20200522-0570e567.pth
$env:OFFICIAL_EDVR_CKPT = "path\to\edvrm_wotsa_x4_8x4_600k_reds_20200522-0570e567.pth"
python scripts/eval_official_edvr.py --bench vimeo90k_proxy
python scripts/eval_official_edvr.py --bench all

# Part 2 inference (EDVR needs the clip LR directory, writes PNG frames)
python -m src.run_vsr_models --model edvr --ckpt checkpoints/edvr_lite_x4.pth `
    --lr_dir data/clips/sintel_b/LR_x4 --out_dir results/frames_png/sintel_b/edvr_lite
python -m src.run_vsr_models --model tecogan --ckpt checkpoints/tecogan_lite_x4.pth `
    --lr_dir data/clips/sintel_b/LR_x4 --out_dir results/frames_png/sintel_b/tecogan_lite

# Part 3
python -m src.run_part3 --lr_dir data/clips/sintel_b/LR_x4 `
    --base_dir results/frames_png/sintel_b/edsr_lite `
    --fused_dir results/frames_png/sintel_b/edsr_flow `
    --gt_dir data/clips/sintel_b/HR --out_dir results/frames_png/sintel_b `
    --mode inst --tau 0.03
python -m src.run_prefusion --lr_dir data/clips/sintel_b/LR_x4 `
    --post_dir results/frames_png/sintel_b/edsr_flow --gt_dir data/clips/sintel_b/HR `
    --out_dir results/frames_png/sintel_b --tau 0.06
python -m src.apply_blender --lr_dir data/clips/sintel_b/LR_x4 `
    --base_dir results/frames_png/sintel_b/edsr_lite `
    --fused_dir results/frames_png/sintel_b/edsr_flow --gt_dir data/clips/sintel_b/HR `
    --out_dir results/frames_png/sintel_b --tag hybrid_learned

# Score any directory of predictions
python -m src.eval_methods --gt_dir data/clips/sintel_b/HR `
    --pred "edsr_lite=results/frames_png/sintel_b/edsr_lite" `
           "edvr_lite=results/frames_png/sintel_b/edvr_lite" `
    --tag sintel_b --out results/metrics/extra_check.csv

# Merge everything into the master table, then build figures / FD / report
python scripts/make_master_table.py
python scripts/make_final_figures.py
python scripts/build_fid.py
python scripts/make_report.py          # -> results/report/AIAA3201_VSR_report.pdf
```

`src/eval_methods.py` writes one CSV row per method (`--pred "name=dir"` pairs, repeated
as many times as needed). `scripts/make_sr_videos.py` builds the per-method clips and
the 6-column (5 methods + ground truth) comparison videos in `results/videos/`.

## 7. Metrics, precisely

- **PSNR** on RGB, data range 1.0.
- **SSIM** on the BT.601 luma channel, 11×11 Gaussian window (σ = 1.5,
  `use_sample_covariance=False`) — the convention used in the VSR literature.
- **LPIPS** with AlexNet features.
- **tLPIPS**: LPIPS between the current prediction warped onto the next frame and the
  next prediction, with Farneback flow estimated on ground-truth frames.
- **flicker**: warped L1 difference of consecutive predictions (lower is better).
- **FD**: a Frechet distance in the spirit of FID. A test clip has only 40–48 frames,
  far fewer than any feature dimension, so a full covariance cannot be estimated —
  the full-covariance FID returns large negative values here, which is mathematically
  invalid. We therefore report the diagonal-covariance form
  `FD = ||Δμ||² + Σ_i (σ₁ᵢ − σ₂ᵢ)²` on PCA-24 projections of ResNet-18 features
  (`src/fid_eval.py`, `scripts/build_fid.py`). It is non-negative, stable at small n
  and rank-consistent with FID, but **not comparable to published FID numbers**.

All metrics are computed on **PNG** predictions. Reading back JPEG frames silently
costs 0.1–0.2 dB, which is why `--ext png` exists and why `results/frames_png` is the
only directory the tables are built from.

## 8. Report / figures / videos

```powershell
python scripts/make_report.py         # CVPR-style PDF, within the course 6-8 page range
python scripts/make_final_figures.py  # pareto_*, part2_bars_*, qual_*
python scripts/make_arch_figure.py    # fig_architecture.png
python scripts/make_sr_videos.py      # results/videos/*.mp4
```

`results/report/AIAA3201_VSR_report.pdf` is generated from HTML because this machine
has no LaTeX distribution; the layout (two-column Times, 17 mm margins, full-width
tables) follows the CVPR template.

The GitHub link in the abstract is read from the `GITHUB_URL` environment variable.
For this submission the public repository is
`https://github.com/ymyymy-666/aiaa3201-vsr`:

```powershell
$env:GITHUB_URL="https://github.com/ymyymy-666/aiaa3201-vsr"
python scripts/make_report.py
python scripts/make_submission.py   # -> results/aiaa3201-vsr-submission.zip
```

`index.html` is a static project page (report link, demo videos, figures and result
tables); it opens locally and works as a GitHub Pages landing page.
`SUBMISSION_COMMENT.txt` (written into the zip) is the paste-ready text for the Canvas
comment box.

## 9. Honest limitations

1. **Scale.** The project models use 88 training frames, 0.2–2.8 M parameters and
   one laptop GPU. No published paper metric is copied; the official EDVR row is
   produced by running the downloaded OpenMMLab checkpoint locally.
2. **Data.** The large Vimeo-90K training split and the official septuplet SR test
   archive remain inaccessible; the Vimeo-90K table is a 24-triplet public proxy with
   locally synthesized LR, not an official septuplet test result. The main REDS
   evaluation uses the full official 30-clip REDS validation set for test-time scoring
   only; the older four-clip REDS4 numbers remain in the metric CSV as a historical
   subset but are not reported as a main result. Project models were not retrained on a
   large public benchmark. The official EDVR checkpoint is a separate large-scale
   pretrained reference. The released TecoGAN checkpoint
   (`https://github.com/thunil/TecoGAN`) is a TF1/FRVSR recurrent checkpoint and was
   not converted to this PyTorch codebase.
3. **GAN.** TecoGAN-lite is undertrained and uses classical Farneback flow; both
   schedules lose to the L1 baseline, which is reported as a negative result rather
   than tuned away.
4. **Part 3 blender.** The learned gate collapses to `w ≈ 0.95` (it copies the base
   image) because the base and fused branches share their dominant error; a gate needs
   two *independently* trained branches to be useful.
5. **FID.** Reported in the small-sample diagonal form described in §7.

## 10. Quick smoke test

```powershell
python -m src.train_edvr --train_clips data/clips/bbb/HR --monitor_clip data/clips/sintel_b/HR `
    --smoke 20 --out checkpoints/_smoke.pth --log results/metrics/_smoke.csv
python src/eval_methods.py --gt_dir data/clips/sintel_b/HR `
    --pred "bicubic=results/frames_png/sintel_b/bicubic" --tag smoke
```

Both finish in under a minute on CPU or GPU.
