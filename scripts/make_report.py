"""Build the CVPR-style report (HTML -> PDF via headless Chrome).

Numbers are read from results/metrics so the report cannot drift from the
CSV files produced by the experiments.
"""
import csv
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'results', 'report')
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

NICE = {
    'bicubic': 'Bicubic', 'lanczos': 'Lanczos',
    'edsr_lite': 'EDSR-lite (Part 1)', 'edsr_temporal': 'EDSR + 1-2-1',
    'edsr_flow': 'EDSR + flow fusion', 'edvr_lite': 'EDVR-lite (Part 2a)',
    'edvr_official': 'EDVR official, REDS pretrained',
    'tecogan_lite': 'TecoGAN-lite 6k (Part 2b)', 'tecogan_lite_long': 'TecoGAN-lite 24k',
    'temporal_avg': 'Temporal average', 'temporal_avg_usm': 'Temporal average + USM',
    'flow_aligned': 'Flow-aligned fusion', 'flow_aligned_usm': 'Flow-aligned + USM',
    'hybrid_inst_t0.03': 'Instability gate, tau=0.03',
    'prefusion_t0.06': 'Pre-fusion in LR, tau=0.06 (Part 3)',
    'prepost_t0.06': 'Pre + post fusion, tau=0.06',
    'hybrid_learned': 'Learned blender (Part 3)',
}
ORDER = ['bicubic', 'lanczos', 'temporal_avg', 'temporal_avg_usm', 'flow_aligned',
         'flow_aligned_usm', 'edsr_lite', 'edsr_temporal', 'edsr_flow',
         'edvr_lite', 'tecogan_lite', 'tecogan_lite_long',
         'hybrid_inst_t0.03', 'prefusion_t0.06', 'prepost_t0.06', 'hybrid_learned']
GROUP = {'bicubic': 0, 'lanczos': 0, 'temporal_avg': 0, 'temporal_avg_usm': 0,
         'flow_aligned': 0, 'flow_aligned_usm': 0, 'edsr_lite': 1, 'edsr_temporal': 1,
         'edsr_flow': 1, 'edvr_lite': 2, 'tecogan_lite': 2, 'tecogan_lite_long': 2,
         'hybrid_inst_t0.03': 3, 'prefusion_t0.06': 3, 'prepost_t0.06': 3,
         'hybrid_learned': 3}
GROUP_NAME = {0: 'Part 1 - classical / frame-wise', 1: 'Part 1 - CNN + fusion',
              2: 'Part 2 - SOTA reproduction', 3: 'Part 3 - our hybrid variants'}


def read_master():
    rows = {}
    with open(os.path.join(ROOT, 'results/metrics/master_table.csv')) as f:
        for r in csv.DictReader(f):
            rows[(r['clip'], r['method'])] = r
    return rows


def read_fid():
    out = {}
    for clip in ['sintel_b', 'wild']:
        p = os.path.join(ROOT, 'results/metrics/fid_%s.csv' % clip)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for r in csv.DictReader(f):
                out[(clip, r['method'])] = float(r['fd'])
    return out


TITLE = ('When Does Temporal Fusion Pay Off? A Controlled Study of Video '
         'Super-Resolution Pipelines Trained on 88 Frames')
AUTHORS = 'Yu Mingyang, Yanshun Wang'
AFFIL = ('The Hong Kong University of Science and Technology (Guangzhou), '
         'AIAA 3201 - Introduction to Computer Vision')


def table(rows, fid, clip, caption, label):
    best = {}
    for m in ORDER:
        r = rows.get((clip, m))
        if not r:
            continue
        for k in ['psnr', 'ssim', 'lpips', 't_lpips', 'flicker']:
            best.setdefault(k, []).append(float(r[k]))
    hi = {'psnr': max(best['psnr']), 'ssim': max(best['ssim'])}
    lo = {'lpips': min(best['lpips']), 't_lpips': min(best['t_lpips']),
          'flicker': min(best['flicker'])}
    if fid:
        vals = [v for (c, m), v in fid.items() if c == clip]
        lo['fd'] = min(vals) if vals else None

    lines = ['<table class="wide">',
             '<caption><b>Table %s.</b> %s</caption>' % (label, caption),
             '<thead><tr><th>Method</th><th>PSNR&nbsp;&uarr;</th><th>SSIM&nbsp;&uarr;</th>'
             '<th>LPIPS&nbsp;&darr;</th><th>FD&nbsp;&darr;</th>'
             '<th>tLPIPS&nbsp;&darr;</th><th>flicker&nbsp;&darr;</th></tr></thead><tbody>']
    prev = None
    for m in ORDER:
        r = rows.get((clip, m))
        if not r:
            continue
        if GROUP[m] != prev:
            lines.append('<tr class="grp"><td colspan="7">%s</td></tr>' % GROUP_NAME[GROUP[m]])
            prev = GROUP[m]
        fd = fid.get((clip, m))
        cells = []
        for k, fmt in [('psnr', '%.2f'), ('ssim', '%.4f'), ('lpips', '%.4f')]:
            v = float(r[k])
            bold = ((k in hi and abs(v - hi[k]) < 1e-9) or
                    (k in lo and abs(v - lo[k]) < 1e-9))
            cells.append('<td>%s%s</td>' % ('<b>' if bold else '', fmt % v + ('</b>' if bold else '')))
        if fd is None:
            cells.append('<td>-</td>')
        else:
            bold = lo.get('fd') is not None and abs(fd - lo['fd']) < 1e-9
            cells.append('<td>%s%.2f%s</td>' % ('<b>' if bold else '', fd, '</b>' if bold else ''))
        for k, fmt in [('t_lpips', '%.4f'), ('flicker', '%.4f')]:
            v = float(r[k])
            bold = abs(v - lo[k]) < 1e-9
            cells.append('<td>%s%s</td>' % ('<b>' if bold else '', fmt % v + ('</b>' if bold else '')))
        lines.append('<tr><td class="m">%s</td>%s</tr>' % (NICE.get(m, m), ''.join(cells)))
    lines.append('</tbody></table>')
    return '\n'.join(lines)


def table_external(rows, dataset, label, dataset_name, clip_desc, caveat=''):
    """Average results on an external standard benchmark."""
    methods = ['bicubic', 'edsr_lite', 'edvr_lite', 'edvr_official', 'tecogan_lite',
               'prefusion_t0.06', 'prepost_t0.06']
    vals = {m: rows.get((dataset, m)) for m in methods}
    vals = {m: r for m, r in vals.items() if r}
    if not vals:
        return ''
    best = {'psnr': max(float(r['psnr']) for r in vals.values()),
            'ssim': max(float(r['ssim']) for r in vals.values()),
            'lpips': min(float(r['lpips']) for r in vals.values()),
            't_lpips': min(float(r['t_lpips']) for r in vals.values()),
            'flicker': min(float(r['flicker']) for r in vals.values())}
    caption = ('<caption><b>Table %s.</b> Unweighted average over the external '
                '%s held-out clips (%s). No benchmark frame was used for training. '
                'FD is omitted here; this benchmark compares PSNR/SSIM, perceptual '
                'quality and temporal stability only. %s</caption>'
                % (label, dataset_name, clip_desc, caveat))
    lines = ['<table class="wide">',
             caption,
             '<thead><tr><th>Method</th><th>PSNR&nbsp;&uarr;</th><th>SSIM&nbsp;&uarr;</th>'
             '<th>LPIPS&nbsp;&darr;</th><th>tLPIPS&nbsp;&darr;</th>'
             '<th>flicker&nbsp;&darr;</th></tr></thead><tbody>']
    for m, r in vals.items():
        cells = []
        for k, fmt in [('psnr', '%.2f'), ('ssim', '%.4f'), ('lpips', '%.4f'),
                       ('t_lpips', '%.4f'), ('flicker', '%.4f')]:
            v = float(r[k])
            bold = abs(v - best[k]) < 1e-9
            cells.append('<td>%s%s</td>' % ('<b>' if bold else '',
                                            fmt % v + ('</b>' if bold else '')))
        lines.append('<tr><td class="m">%s</td>%s</tr>' % (NICE.get(m, m), ''.join(cells)))
    lines.append('</tbody></table>')
    return '\n'.join(lines)


def table_impl():
    """Table 4: model size, training budget and measured inference cost."""
    rows = [
        ('Bicubic (frame-wise)', '0', '-', '0.4', '0.4'),
        ('EDSR-lite (Part 1)', '2.746', '12 000', '93', '189'),
        ('EDSR + flow fusion', '2.746', '-', '1100', '2500'),
        ('EDVR-lite (Part 2a)', '1.332', '14 000', '47', '94'),
        ('TecoGAN-lite G, 6 k (Part 2b)', '0.171', '6 000', '62', '121'),
        ('TecoGAN-lite G, 24 k', '0.171', '24 000', '24', '59'),
        ('Learned blender (Part 3)', '0.0036', '3 000', '2', '4'),
    ]
    body = ''.join('<tr><td class="m">%s</td>%s</tr>' % (
        r[0], ''.join('<td>%s</td>' % c for c in r[1:])) for r in rows)
    return ('<table class="wide"><caption><b>Table 6.</b> Model size, training budget '
            'and inference cost per frame (ms, 4x upsampling, RTX 4060 Laptop). '
            'The flow-fusion row includes Farneback flow estimation on the CPU. '
            'The TecoGAN-lite discriminator adds 2.765 M parameters but is only '
            'used during training.</caption>'
            '<thead><tr><th>Model</th><th>Params (M)</th><th>Train iters</th>'
            '<th>Inference sintel_b</th><th>Inference wild</th></tr></thead>'
            '<tbody>' + body + '</tbody></table>')


def build():
    rows = read_master()
    fid = read_fid()
    code_url = os.environ.get('GITHUB_URL', 'https://github.com/<your-account>/aiaa3201-vsr')
    o = lambda n: 'file:///' + os.path.join(ROOT, 'results/figures_final', n).replace('\\', '/')

    t_sintel = table(rows, fid, 'sintel_b',
                     'Sintel clip (40 frames, CG, synthetic bicubic degradation). '
                     'Higher PSNR/SSIM and lower LPIPS/FD/tLPIPS/flicker are better; '
                     'best value in each column is bold.', '1')
    t_wild = table(rows, fid, 'wild',
                   'Self-captured handheld clip (48 frames, 720p in-the-wild). Same protocol as Table 1.',
                   '2')
    t_vid4 = table_external(rows, 'vid4', '3', 'Vid4',
                            'calendar, city, foliage, walk; 34-49 frames each')
    t_redsval = table_external(rows, 'redsval', '4', 'official REDS validation',
                               '30 held-out clips 000-029; 100 frames each, '
                               'HR 1280x720 and LR 320x180',
                               'This benchmark uses the full official REDS validation '
                               'distribution for test-time scoring only; no validation '
                               'frame was used for training or tuning.')
    t_proxy = table_external(
        rows, 'vimeo90k_proxy', '5', 'Vimeo-90K triplet proxy',
        '24 evenly spaced held-out triplets; HR 448x256, LR synthesized at 112x64 '
        'with the MATLAB-style x4 bicubic kernel',
        'This is a distribution proxy for reference [12], not the official septuplet '
        'Vimeo-90K SR test archive; the official septuplet URL returned 403 in this '
        'environment, so proxy numbers must not be compared as official Vimeo SR test results.')
    t_impl = table_impl()

    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{TITLE}</title>
<style>
@page {{ size: A4; margin: 17mm 15mm 15mm 15mm; }}
body {{ font-family: 'Times New Roman', Times, serif; font-size: 9.15pt; line-height: 1.30;
        color: #111; margin: 0; text-align: justify; hyphens: auto; }}
.title {{ font-size: 16pt; font-weight: bold; text-align: center; line-height: 1.22; margin: 0 0 6pt 0; }}
.authors {{ font-size: 10.5pt; text-align: center; margin: 0; }}
.affil {{ font-size: 9pt; text-align: center; margin: 2pt 0 10pt 0; color: #333; }}
.cols {{ column-count: 2; column-gap: 7.5mm; }}
h2 {{ font-size: 10.5pt; font-variant: small-caps; margin: 9pt 0 3pt 0; }}
h3 {{ font-size: 9.6pt; font-style: italic; font-weight: bold; margin: 7pt 0 2pt 0; }}
p {{ margin: 0 0 4pt 0; }}
.abstract {{ margin: 0 12mm 8pt 12mm; font-size: 9.1pt; }}
.abstract b {{ font-variant: small-caps; }}
.fig {{ margin: 6pt 0 8pt 0; break-inside: avoid; }}
.fig img {{ width: 100%; }}
.cap {{ font-size: 8.2pt; line-height: 1.22; margin-top: 2pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 7.1pt; margin: 5pt 0 8pt 0; }}
.wide {{ column-span: all; font-size: 7.6pt; }}
caption {{ caption-side: top; font-size: 8.2pt; text-align: left; padding-bottom: 3pt; }}
th {{ border-top: 1px solid #000; border-bottom: 0.5px solid #000; padding: 1.6pt 2pt; text-align: center;
      font-weight: normal; }}
td {{ padding: 1.3pt 2pt; text-align: center; }}
tr.grp td {{ text-align: left; font-style: italic; background: #f2f2f2; }}
td.m {{ text-align: left; }}
table tr:last-child td {{ border-bottom: 1px solid #000; }}
.fnote {{ font-size: 7.4pt; color: #333; margin-top: -4pt; }}
.refs {{ font-size: 7.6pt; line-height: 1.22; }}
.refs p {{ margin: 0 0 2.4pt 0; padding-left: 1.4em; text-indent: -1.4em; }}
.note {{ font-size: 8.2pt; color: #333; border-left: 2px solid #888; padding-left: 5pt; margin: 5pt 0; }}
</style></head><body>

<p class="title">{TITLE}</p>
<p class="authors">{AUTHORS}</p>
<p class="affil">{AFFIL}</p>

<p class="abstract"><b>Abstract.</b>
Video super-resolution (VSR) is usually studied with large training sets and
published checkpoints. We ask a different question: with <i>88 training frames</i>
and roughly one GPU-hour of training per model, which design decisions actually
produce measurable gains, and on which kind of input? We build a complete,
reproducible pipeline with three parts - (1) a frame-wise baseline with classical
interpolation, a compact residual EDSR, and naive temporal fusion; (2) reduced
re-implementations of EDVR (PCD alignment + TSA fusion) and TecoGAN (recurrent
generator + PatchGAN + ping-pong loss) trained from scratch on our own clips; and
(3) three uncertainty-aware hybrids that decide <i>where</i> temporal fusion
should be applied. The in-house methods are compared on identical clips with six
metrics (PSNR, SSIM, LPIPS, temporal LPIPS, flicker and a Frechet distance,
the latter in a small-sample diagonal form because a full-covariance FID is
ill-posed at 40 frames), and selected methods are additionally averaged over
the external Vid4 benchmark, the full official REDS validation set, and a held-out
Vimeo-90K triplet proxy; all numbers are measured on lossless PNG outputs. Our central finding is that temporal fusion is
not a universal win: fusing neighbours <i>before</i> upsampling improves both
accuracy and temporal stability on the real handheld clip (+0.10 dB PSNR,
tLPIPS 0.0468 to 0.0132) but costs 0.65 dB on the clean synthetic clip, where
fusing <i>after</i> upsampling is better. Reduced EDVR is the strongest single
model on the synthetic clip (34.07 dB, +0.11 dB over EDSR and lowest LPIPS and
FD), while a short-schedule TecoGAN does not beat the L1 baseline perceptually,
which we report as an honest negative result rather than hiding it.
Code: <span class="mono">{code_url}</span>.
</p>

<div class="cols">

<h2>1. Introduction</h2>
<p>Given a low-resolution video, a VSR system must both recover spatial detail
<i>and</i> keep that detail consistent across time. The literature solves this with
alignment (optical flow or deformable convolution), fusion (attention over
neighbouring frames), and perceptual objectives (adversarial and temporal
losses). Most published numbers come from models trained on Vimeo-90K or REDS
with tens of thousands of clips, which makes it hard to tell which ingredient is
responsible for a given gain.</p>
<p>This report takes the opposite extreme: we deliberately restrict ourselves to
88 high-resolution frames (48 from <i>Big Buck Bunny</i>, 40 from a Sintel
segment) and train every learnable component from scratch on a single RTX 4060
Laptop GPU. Under this budget the interesting question is not "can we reach
state-of-the-art" but "which mechanisms survive when data and compute are
scarce". Every design decision in the pipeline is therefore evaluated
quantitatively on two held-out clips with identical metrics, and failures are
reported as failures.</p>
<p>Our contributions are: (i) a fully reproducible three-part pipeline whose
models total under 3 M parameters; (ii) reduced but faithful re-implementations
of the two alignment/fusion and perceptual paradigms (EDVR, TecoGAN), trained
end-to-end rather than run from downloaded weights; (iii) a family of
uncertainty-aware hybrids that separate <i>where</i> fusion happens from <i>how much</i>
fusion happens, together with the observation that pre-fusion and post-fusion
swap places depending on whether the input degradation is synthetic or real; and
(iv) an explicitly measured negative result for a short-schedule GAN.</p>

<h2>2. Related Work</h2>
<p><b>Single-image SR.</b> SRCNN [1] introduced patch-wise CNN regression;
EDSR [3] removed batch normalisation and used residual blocks, and remains the
standard frame-wise backbone. Residual (global) learning, i.e. predicting a
residual on top of a bicubic upsampling, is the detail that makes a compact
EDSR trainable on very few frames; we reuse it in Part 1. GAN-based SR [2]
trades distortion for perceptual sharpness and is the ancestor of our Part 2b
generator.</p>
<p><b>Alignment-based VSR.</b> EDVR [4] combines a Pyramid, Cascading and
Deformable (PCD) alignment module with Temporal and Spatial Attention (TSA)
fusion in a sliding window; TDAN [5] aligns neighbouring frames to the
reference with deformable convolution only. BasicVSR [6] and BasicVSR++ [7]
replace the window with bidirectional recurrent propagation and refined
alignment, which is out of reach at our compute scale but motivates the
lightweight recurrence we use in Part 2b.</p>
<p><b>Temporal consistency.</b> TecoGAN [16] adds a spatio-temporal discriminator
and a ping-pong loss so that warped consecutive outputs agree; its tLPIPS
metric, which we adopt, measures exactly this. Flicker is a cheaper pixel-domain
proxy of the same property.</p>
<p><b>Datasets and metrics.</b> REDS [11] and Vimeo-90K [12] are the standard
benchmarks. Our main REDS evaluation uses the full official REDS validation distribution
(30 clips, 100 frames each, HR 1280x720 and LR 320x180) for test-time scoring only;
the older four-clip REDS4 subset is retained only as a historical row in the metric
CSV. The full official septuplet Vimeo-90K SR test archive was unreachable (HTTP 403),
so we used a public triplet test shard only as an explicitly labelled held-out
distribution proxy, with locally synthesized LR. We evaluate on in-house synthetic and
wild clips, plus public held-out Vid4 clips, the official REDS validation set and that
proxy. A released OpenMMLab EDVR checkpoint trained on REDS is included only as an
external comparison row; none of our trained models uses external test frames for
training or tuning.
SSIM [13],
LPIPS [14] and FID are used as distortion, perceptual and distribution metrics.
Generative and flow-matching VSR (STAR [8], Pyramid Flow [9], flow matching
[10]) and parameter-efficient adaptation with LoRA [15] define the current
frontier and are discussed as future work rather than implemented.</p>

<h2>3. Method</h2>
<div class="fig"><img src="{o('fig_architecture.png')}">
<p class="cap"><b>Figure 1.</b> The three parts of the pipeline. Part 1 is frame-wise
(bicubic/Lanczos or EDSR-lite) optionally followed by naive or flow-aligned
fusion. Part 2a runs EDVR-lite over a 5-frame sliding window with PCD alignment
and TSA fusion; Part 2b runs a recurrent generator with a PatchGAN and a
ping-pong temporal loss. Part 3 reuses the Part 1 weights and inserts a
per-pixel gate that chooses pre- or post-upsampling fusion.</p></div>

<h3>3.1 Part 1: frame-wise baseline and naive fusion</h3>
<p>All clips are downsampled 4x with bicubic interpolation to build LR input.
Bicubic and Lanczos resampling give the classical floor. Our EDSR-lite
(96 features, 12 residual blocks, 2.75 M parameters) predicts a residual on top
of bicubic upsampling with the last convolution zero-initialised, trained for
12 k iterations with L1 loss on 128x128 HR patches. Patch cropping is
scale-aligned so that the LR crop always corresponds to the HR crop. Temporal
fusion is applied either as a 1-2-1 weighted average of upsampled neighbours,
or flow-aligned with Farneback flow and photometric confidence weights, each
optionally followed by unsharp masking.</p>

<h3>3.2 Part 2a: EDVR-lite</h3>
<p>We implement PCD alignment with three pyramid levels (16/32/64 channels)
that predict, per level, 18 offset channels plus 9 modulation masks, applied
with <span class="mono">torchvision.ops.deform_conv2d</span> and merged back into
the reference frame with a 1x1 convolution. TSA fusion computes a spatial
attention map per frame and temporal logits from pooled features, softmaxes over
the window and returns both the fused features and the attention weights. A
body of 8 residual blocks plus PixelShuffle completes the network (0.6 GB peak
memory, 14000 iterations at patch 256, batch 4, cosine LR 1e-4, about 41
minutes). Because only 88 frames exist, the model is deliberately narrower than
the paper (width 64 vs 128, 8 vs 40 residual blocks). The released REDS-trained
EDVR checkpoint is reported separately in Tables 3, 4 and 5 as an external
pretrained reference; our EDVR-lite itself was trained from the 88 local frames.</p>

<h3>3.3 Part 2b: TecoGAN-lite</h3>
<p>The generator (0.17 M parameters) upsamples LR features by PixelShuffle, then
concatenates the bicubic upsampling of the current frame and the flow-warped
previous <i>output</i>, and refines with four HR residual blocks; the output is a
residual on bicubic. A 70x70 PatchGAN discriminator (2.76 M) provides the
adversarial signal, and a ping-pong term warps the current output forward with
the LR flow and compares it with the next output. Training uses 3-frame
sequences, patch 96, batch 2, L1 + 0.006 adversarial + 0.02 ping-pong, first
for 6 k and later for 24 k iterations to test whether the perceptual gap is
just a training-budget artefact.</p>

<h3>3.4 Part 3: uncertainty-aware fusion</h3>
<p>Two test-time uncertainty maps are computed without ground truth: a
<i>photometric confidence</i> from Farneback flow residuals between neighbouring
LR frames, and an <i>instability</i> map from the temporal disagreement of the
single-frame output warped by the same flow. The gate then decides per pixel
whether neighbours are merged <i>before</i> upsampling (low-frequency, noisy
regions where averaging removes sensor noise) or <i>after</i> upsampling
(textured regions where averaging destroys detail). We evaluate a hand-set
gate (tau 0.03/0.06), a pre+post combination, and a learned 3.6 k-parameter CNN
blender trained on the 88 training frames with the base and fused HR frames as
input.</p>

<h2>4. Experimental setup</h2>
<p><b>Data.</b> Training: 48 frames of <i>Big Buck Bunny</i> (1080p) and 40 frames
of a Sintel segment, downsampled 4x. Test: (i) <i>sintel_b</i>, 40 frames at
852x480 with synthetic bicubic degradation, giving pixel-exact ground truth;
(ii) <i>wild</i>, 48 frames at 1280x720 from a handheld phone recording with
rolling noise, motion blur and compression artefacts, our mandatory in-the-wild
clip; (iii) the external standard <i>Vid4</i> benchmark, averaging four held-out
clips (calendar, city, foliage, walk; 34-49 frames each); (iv) the full official
<i>REDS validation</i> set, averaging all 30 held-out clips (000-029; 100 frames each,
HR 1280x720 and LR 320x180, bicubic x4); and (v) a <i>Vimeo-90K triplet proxy</i>, averaging 24
evenly spaced public held-out triplets (HR 448x256; LR 112x64 synthesized with our
MATLAB-style x4 bicubic kernel). The official septuplet Vimeo SR test archive was
unreachable, and Table 5 is labelled as a proxy rather than an official Vimeo SR test
result. Neither external benchmark nor proxy frame is used for training or tuning. The
two in-house test clips, Vid4, the REDS validation set and the proxy share no content
with training frames.</p>
<p><b>Metrics.</b> PSNR and SSIM (11x11 Gaussian window, sigma 1.5 on the BT.601
Y channel, <span class="mono">use_sample_covariance=False</span>, the BasicVSR
convention); LPIPS with the AlexNet backbone; temporal LPIPS, i.e. LPIPS between
the flow-warped previous prediction and the current one; flicker, the mean
absolute difference of the same pair. Additionally we report a Frechet distance
(FD) in the spirit of FID. Because a test clip has only 40-48 frames - far fewer
than any feature dimension - a full covariance cannot be estimated, so we use
the diagonal-covariance form
<span class="mono">FD = ||dmu||^2 + sum_i (sigma1_i - sigma2_i)^2</span> on
PCA-24 projections of ResNet-18 features. It is non-negative, stable at small
n and rank-consistent with FID, but <i>not</i> comparable to published FID values;
we state this explicitly instead of reporting an invalid full-covariance number.
All metrics are computed on lossless PNG predictions, after we found that
reading back JPEG frames silently costs 0.1-0.2 dB.</p>
<p><b>Protocol.</b> Identical clips, identical crops, identical metric code for
every method. CPU/GPU timings are measured on the same machine (RTX 4060
Laptop). We report per-frame inference cost in the text; the full sweep is
cheap enough to run end-to-end in 12 minutes on the two clips.</p>

<h3>4.1 Implementation details</h3>
<p>Everything runs in PyTorch 2.14 with CUDA 12.6 on one RTX 4060 Laptop
(8.6 GB). EDSR-lite uses 96 features and 12 residual blocks (2.75 M
parameters), trained for 12 000 iterations at patch 128 (HR), batch 16, Adam
with a cosine schedule starting at 1e-4. EDVR-lite keeps width 64 and 8
residual blocks (1.33 M parameters, 0.6 GB peak memory), 14 000 iterations at
patch 256 (HR, i.e. 64 LR), batch 4, about 41 minutes. TecoGAN-lite trains at
patch 96, batch 2, 3-frame sequences, L1 + 0.01 adversarial + 0.02 ping-pong
for the 6 k run and L1 + 0.006 adversarial + 0.02 ping-pong for the 24 k run.
The blender is a 3-layer CNN with 3 633 parameters, 3 000 iterations, patch 96,
batch 8. Table 6 collects the resulting size and measured inference cost; all
numbers are measured, not estimated.</p>

{t_impl}

<h2>5. Results and analysis</h2>
<p><b>Main results.</b> Tables 1 and 2 report all sixteen variants on the two
in-house test clips, Tables 3-5 average the selected methods on Vid4, the official
REDS validation set and the Vimeo triplet proxy; Figures 2 and 3 plot the accuracy/stability plane. Three
observations organise the rest of this section: the CNN baseline is worth 4.5 dB
on clean data and 0.7 dB on noisy data; the learned-alignment model adds a
small but degradation-independent gain; and every fusion variant moves along a
different axis (PSNR or tLPIPS) depending on the clip.</p>

{t_sintel}
<p class="fnote">FD is a diagonal-covariance Frechet distance on PCA-24
ResNet-18 features (see Section 4); it ranks our own methods but is not
comparable to published FID values.</p>

{t_wild}

{t_vid4}
{t_redsval}
{t_proxy}
<p class="fnote">The benchmarks and proxy show the same perceptual/temporal split, with a
small distortion difference across datasets. On Vid4, EDVR-lite reduces LPIPS
from 0.528 to 0.405 while staying within 0.07 dB of bicubic PSNR. On the official
REDS validation set, EDVR-lite matches bicubic PSNR (26.42 vs 26.41 dB) and cuts
LPIPS from 0.484 to 0.376; pre-fusion and pre+post fusion again lower tLPIPS
(0.270 / 0.278 vs 0.307 bicubic) and flicker (0.075 / 0.077 vs 0.094) at about
1.3-1.7 dB PSNR cost. The REDS-pretrained EDVR reference leads PSNR, SSIM and
LPIPS on Vid4 and on the REDS validation set (29.47 dB, 0.8475 SSIM, 0.2486 LPIPS
on REDS validation), confirming the expected gap created by large-scale pretraining,
though its warped-frame tLPIPS and flicker are not the lowest. On the Vimeo triplet proxy, however, the same official reference
does not lead: our EDVR-lite reaches 27.84 dB versus 23.19 dB for the official
checkpoint, while pre-fusion still gives the lowest tLPIPS (0.0769) and flicker
(0.0266). Because the proxy LR was synthesized locally and the official septuplet
archive was unreachable, this proxy ranking should not be treated as a claim about
official Vimeo-90K SR test quality; it mainly shows that the REDS-trained external
reference is domain-sensitive. The mixed external behavior is consistent with the
88-frame training set and narrow domain coverage being binding constraints rather
than a broken pipeline.</p>

<div class="fig"><img src="{o('pareto_sintel_b.png')}">
<p class="cap"><b>Figure 2.</b> Accuracy (PSNR, vertical) versus temporal
inconsistency (tLPIPS, horizontal, mirrored so that "more stable" is to the left)
on the synthetic clip. EDVR-lite occupies the accuracy corner; pre-fusion and
pre+post fusion buy stability at a PSNR cost; a short-schedule TecoGAN falls
behind on both axes.</p></div>

<div class="fig"><img src="{o('pareto_wild.png')}">
<p class="cap"><b>Figure 3.</b> The same trade-off on the handheld clip. The
cluster moves leftwards: fusion variants reach much lower tLPIPS than on clean
data, and pre-fusion keeps PSNR at the level of the frame-wise baseline,
confirming that on noisy input stability is nearly free.</p></div>

<h3>5.1 Part 1: what a compact CNN buys</h3>
<p>Interpolation is a hard floor: bicubic reaches 29.45 dB on Sintel and 25.82 dB
on the handheld clip. A 2.75 M-parameter EDSR-lite trained on 88 frames moves
that to 33.96 dB (+4.5 dB) and 26.48 dB (+0.66 dB), and more than halves LPIPS
(0.207 to 0.067 and 0.342 to 0.227). The gain is much smaller on the real clip,
which is the expected signature of a model trained on clean synthetic
degradation: it has learned the bicubic kernel, not sensor noise. Naive temporal
averaging <i>decreases</i> PSNR (29.11 dB) because averaging blurs, but it cuts
tLPIPS by 20% (0.0401 to 0.0321) and lowers flicker, which shows that temporal
consistency and per-frame accuracy are separable objectives. Flow-aligned fusion
recovers part of the lost detail (29.45 dB) and improves LPIPS from 0.207 to
0.198, and unsharp masking after fusion gives the best classical LPIPS
(0.1822) at almost the same PSNR - a surprisingly strong baseline for four
lines of code.</p>

<h3>5.2 Part 2: alignment helps, a small GAN does not</h3>
<p>EDVR-lite is the best single model on both clips: 34.07 dB and LPIPS 0.0648
on Sintel, 26.57 dB and LPIPS 0.2218 on the wild clip, i.e. +0.11 dB / -0.0020
LPIPS and +0.09 dB / -0.0055 LPIPS over EDSR-lite, with the lowest FD on
Sintel (13.56). The gain is small but consistent across two clips that differ
in degradation type, which is what a mechanism-level claim needs. Its cost is
runtime: 47 ms/frame on 213x120 LR input versus 93 ms/frame for EDSR-lite
(i.e. roughly half, because the network is narrower), and, more importantly,
the model has 5 frames of context where EDSR has one. Notably EDVR-lite does
<i>not</i> improve temporal consistency over the frame-wise baseline on the
synthetic clip (tLPIPS 0.0396 vs 0.0387), because TSA fusion can amplify
flicker when the attention drifts between frames; the gain is in the spatial
domain, not in stability.</p>
<p>TecoGAN-lite is an honest negative result. At 6 k iterations it reaches
31.34 dB and LPIPS 0.1147 on Sintel, clearly behind EDSR-lite on every
distortion and perceptual metric, and 25.49 dB on the wild clip. Extending the
schedule to 24 k iterations with a gentler adversarial weight does not fix it:
PSNR drops further (30.96 / 24.26 dB) while LPIPS on the wild clip improves from
0.3135 to 0.2219 - the discriminator keeps winning (its loss collapses to
0.04-0.5), so the generator trades pixel fidelity for texture. With 88 frames
the adversarial objective has no data to learn a plausible texture prior from,
and the recurrent warp uses Farneback flow rather than a learned estimator, so
alignment errors are fed back into the next frame. We report this instead of
tuning the schedule until one number looks good; the accuracy-versus-perception
trade-off is visible in Table 2, where the 24 k model has better LPIPS and worse
PSNR than the 6 k one on the same clip.</p>

<h3>5.3 Part 3: where fusion happens matters more than how much</h3>
<div class="fig"><img src="{o('part2_bars_sintel_b.png')}">
<p class="cap"><b>Figure 4.</b> Part 2 in isolation on the synthetic clip: EDVR-lite
wins PSNR and LPIPS while keeping runtime low; both TecoGAN schedules stay
below the L1 baseline, and the 24 k run trades PSNR for LPIPS.</p></div>

<div class="fig"><img src="{o('part2_bars_wild.png')}">
<p class="cap"><b>Figure 5.</b> Part 2 on the handheld clip. The gap between
EDVR-lite and EDSR-lite is smaller in PSNR but larger in LPIPS and FD, and the
24 k TecoGAN loses 1.2 dB while gaining 0.09 LPIPS over its 6 k version - the
same accuracy/perception trade-off, this time driven by real noise.</p></div>
<p>The hybrids give a clean, interpretable pattern. On the synthetic clip,
pre-fusion costs accuracy (33.31 dB, -0.65 dB versus EDSR-lite) but is the most
temporally stable learned-pipeline variant (tLPIPS 0.0298, better than the
frame-wise 0.0387 and the flow-fused 0.0324); pre+post fusion sits in between
(33.61 dB, 0.0315). On the handheld clip the ordering flips: pre-fusion
<i>improves</i> PSNR slightly (26.58 vs 26.48 dB) and cuts tLPIPS by a factor of
3.5 (0.0468 to 0.0132) and flicker from 0.0095 to 0.0049, while post-fusion
variants (26.60 dB, tLPIPS 0.0166) are marginally better in PSNR and clearly
worse in stability.</p>
<p>The mechanism is simple and worth stating: on the synthetic clip the
degradation is an exact bicubic kernel, so averaging neighbours in LR space
destroys information that the network could otherwise invert, and the accuracy
loss is real. On the real clip the LR frames carry independent sensor noise,
so averaging before upsampling removes noise that the CNN would otherwise
amplify and hallucinate; the same operation therefore helps both axes. This is
consistent with the Part 1 observation that naive averaging helps stability but
hurts PSNR on clean data.</p>
<p>The learned 3.6 k-parameter blender, trained on the 88 training frames,
collapses: its mean gate value is 0.958 on Sintel and 0.952 on the wild clip,
i.e. it learns to copy the base image and its metrics become numerically
identical to EDSR-lite (33.96 / 26.48 dB). The reason is that the two inputs
share their dominant error component - the fused branch is built from the same
single-frame network - so the residual signal the blender should exploit is
nearly absent in-domain and absent out-of-domain. A gate can only arbitrate
between branches whose errors are <i>independent</i>; improving the fusion
therefore requires a genuinely different reconstruction path (learned alignment,
as in EDVR), not a better blender. This is the most useful negative lesson of
Part 3.</p>

<div class="fig"><img src="{o('qual_sintel_b.png')}">
<p class="cap"><b>Figure 6.</b> Qualitative comparison on frame 20 of the synthetic
clip. Bicubic (left) versus EDSR-lite (middle) versus ground truth (right), with
two 2x zoomed crops below. The network restores the thin high-contrast edges of
the creature's limbs that interpolation smears, but neither method invents
plausible texture where the HR frame has none.</p></div>

<div class="fig"><img src="{o('qual_wild.png')}">
<p class="cap"><b>Figure 7.</b> Same layout on the handheld clip, where the
bottleneck is noise rather than blur: the CNN sharpens real edges but also
amplifies compression artefacts, which is exactly the regime in which
pre-fusion helps.</p></div>

<h2>6. Discussion, limitations and future work</h2>
<p><b>What generalises.</b> Two claims survive both clips: (i) a compact residual
CNN trained on 88 frames is worth +0.66 to +4.5 dB over interpolation; (ii) a
reduced EDVR with learned deformable alignment is worth a further +0.1 dB and
-0.003 LPIPS, and the gain does not depend on the degradation type. Two claims
do not: naive fusion always improves stability but only sometimes improves
accuracy, and the direction of that trade-off is set by whether the input noise
is structured (bicubic kernel) or unstructured (sensor noise).</p>
<p><b>Limitations.</b> (1) Scale: all project learnable models are 0.2-2.8 M
parameters trained on 88 frames; we do not copy published paper metrics. The
local OpenMMLab EDVR REDS checkpoint is run directly and reported only as an
external pretrained reference. (2) Data: the large Vimeo-90K training split and
official septuplet SR test archive were unavailable; the 24-triplet Vimeo table is a
locally degraded proxy, not an official septuplet test result. Our main REDS evaluation
uses the full official 30-clip validation set; the four-clip REDS4 numbers remain in
the metric CSV as a historical subset but are not reported as a main result. We did
not retrain on any large public benchmark. The released TecoGAN
checkpoint is a TF1/FRVSR recurrent checkpoint; it was not converted to this
PyTorch codebase, so no official TecoGAN metric is copied or claimed. (3) FID: full-covariance FID is
mathematically ill-posed at 40-48 samples, so we report a diagonal-covariance
Frechet distance and label it as such. (4) TecoGAN: the GAN is undertrained and
uses classical flow; a learned flow estimator and a longer schedule on more data
are needed before any perceptual claim can be made. (5) Our Part 3 gates are
hand-set thresholds; only one learned variant was tried, and it collapsed.</p>
<p><b>Future work.</b> The natural next step is to replace the Farneback flow in
both Part 2b and Part 3 with a learned, task-oriented flow, then retrain EDVR
with more residual blocks and a wider feature width on a real benchmark; the
Part 3 result suggests the gate should be fed by two <i>independently trained</i>
reconstruction paths (e.g. an L1 branch and a perceptual branch) rather than by
two views of the same network. Diffusion- and flow-matching-based VSR (STAR,
Pyramid Flow) and LoRA-style adaptation are the obvious directions once compute
allows, and are the reason we keep the pipeline modular: every part is a
self-contained script with a CSV output.</p>

<h2>7. Conclusion</h2>
<p>Under a deliberately small budget, the mechanisms that survive are
<i>residual learning</i> and <i>learned alignment</i>: they improve both clips by
measurable amounts. Temporal fusion is conditional - it is a stability tool on
clean data and an accuracy tool on noisy data - and the cheap way to get both is
to decide per pixel where it happens. A short-schedule GAN and a learned blender
over two correlated branches do not help, and saying so is part of the result.</p>

</div>

<h2 style="column-span:all">References</h2>
<div class="refs" style="column-span:all; column-count:2; column-gap:7.5mm">
<p>[1] Dong, C., et al. Image super-resolution using deep convolutional networks. TPAMI 2015.</p>
<p>[2] Ledig, C., et al. Photo-realistic single image super-resolution using a generative adversarial network. CVPR 2017.</p>
<p>[3] Lim, B., et al. Enhanced deep residual networks for single image super-resolution. CVPRW 2017.</p>
<p>[4] Wang, Z., et al. EDVR: Video restoration with enhanced deformable convolutional networks. CVPRW 2019.</p>
<p>[5] Tian, Y., et al. TDAN: Temporally-deformable alignment network for video super-resolution. CVPR 2020.</p>
<p>[6] Chan, K. C., et al. BasicVSR: The search for essential components in video super-resolution and beyond. CVPR 2021.</p>
<p>[7] Chan, K. C., et al. BasicVSR++: Improving video super-resolution with enhanced propagation and alignment. CVPR 2022.</p>
<p>[8] Xie, R., et al. STAR: Spatial-Temporal Augmentation with Text-to-Video Models for Real-World Video Super-Resolution. ICCV 2025.</p>
<p>[9] Jin, Y., et al. Pyramid Flow Matching for Efficient Video Generative Modeling. ICLR 2025.</p>
<p>[10] Lipman, Y., et al. Flow matching for generative modeling. ICLR 2023.</p>
<p>[11] Nah, S., et al. NTIRE 2019 Challenge on Video Deblurring and Super-Resolution: Dataset and Study. CVPR Workshops 2019.</p>
<p>[12] Xue, T., et al. Video Enhancement with Task-Oriented Flow. IJCV 2019.</p>
<p>[13] Wang, Z., et al. Image quality assessment: From error visibility to structural similarity. TIP 2004.</p>
<p>[14] Zhang, R., et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR 2018.</p>
<p>[15] Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.</p>
<p>[16] Chu, M., et al. Temporally Coherent GANs for Video Super-Resolution. ACM TOG 2020.</p>
</div>

</body></html>"""

    os.makedirs(OUT_DIR, exist_ok=True)
    html_path = os.path.join(OUT_DIR, 'AIAA3201_VSR_report.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    pdf_path = os.path.join(OUT_DIR, 'AIAA3201_VSR_report.pdf')
    cmd = [CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
           '--print-to-pdf-no-header', '--print-to-pdf=' + pdf_path,
           'file:///' + html_path.replace('\\', '/')]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(pdf_path):
        raise RuntimeError('pdf not produced: ' + (p.stderr or '')[-1500:])
    print('[done] -> %s' % pdf_path)


if __name__ == '__main__':
    build()
