"""Build the 11 checkpoint slides as HTML and render them to PNG with headless Chrome."""
import base64
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def img_b64(path):
    with open(path, 'rb') as f:
        return 'data:image/png;base64,' + base64.b64encode(f.read()).decode('ascii')


def img_b64_trim(path, pad=10):
    """Same as img_b64 but crops the white margin matplotlib leaves behind."""
    from PIL import Image, ImageChops
    im = Image.open(path).convert('RGB')
    bg = Image.new('RGB', im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        box = (max(0, x0 - pad), max(0, y0 - pad),
               min(im.width, x1 + pad), min(im.height, y1 + pad))
        im = im.crop(box)
    tmp = path + '.trim.png'
    im.save(tmp)
    return img_b64(tmp)


def read_summary(clip):
    p = os.path.join(ROOT, 'results', 'metrics', f'summary_{clip}.csv')
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            out[r['method']] = {k: float(v) for k, v in r.items() if k != 'method'}
    return out


CSS = """
@page { size: 1920px 1080px; margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body { width: 1920px; height: 1080px; overflow: hidden;
       font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; color: #16233f;
       background: #ffffff; }
.slide { position: relative; width: 1920px; height: 1080px; padding: 62px 90px 70px 90px; }
.bar { position: absolute; left: 0; top: 0; width: 10px; height: 1080px;
       background: linear-gradient(180deg, #16233f 0%, #2f9e9e 100%); }
.kicker { font-size: 21px; letter-spacing: 0.14em; text-transform: uppercase;
          color: #8c8c8c; margin-bottom: 14px; }
h1 { font-size: 58px; line-height: 1.12; font-weight: 700; letter-spacing: -0.01em; }
h2 { font-size: 46px; font-weight: 700; margin-bottom: 30px; letter-spacing: -0.01em; }
.rule { width: 120px; height: 6px; background: #e07b39; margin: 22px 0 30px 0; }
.footer { position: absolute; left: 90px; right: 90px; bottom: 30px; display: flex;
          justify-content: space-between; font-size: 19px; color: #9aa3b2;
          border-top: 1px solid #e6e9f0; padding-top: 12px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 46px; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 34px; }
.card { background: #f7f9fc; border-radius: 14px; padding: 30px 32px; }
.card h3 { font-size: 26px; margin-bottom: 14px; color: #16233f; }
.card p, .card li { font-size: 22px; line-height: 1.5; color: #3d4759; }
ul { list-style: none; }
li { font-size: 25px; line-height: 1.62; margin-bottom: 12px; }
li::before { content: '—'; color: #2f9e9e; margin-right: 14px; }
.small li { font-size: 21px; }
table { border-collapse: collapse; width: 100%; font-size: 22px; }
th { text-align: left; font-weight: 600; color: #8c8c8c; font-size: 19px;
     text-transform: uppercase; letter-spacing: 0.06em; padding: 10px 12px;
     border-bottom: 2px solid #e6e9f0; }
td { padding: 11px 12px; border-bottom: 1px solid #eff2f7; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.best td { background: #fff5ec; font-weight: 600; }
img.shot { width: 100%; max-width: 100%; height: auto; border-radius: 10px; display: block; }
.note { font-size: 19px; color: #8c8c8c; margin-top: 12px; }
.pill { display: inline-block; padding: 6px 16px; border-radius: 999px; font-size: 18px;
        background: #fff5ec; color: #e07b39; font-weight: 600; margin-right: 10px; }
.pill.teal { background: #eaf7f5; color: #2f9e9e; }
.pill.grey { background: #f1f3f7; color: #5d6675; }
"""


def slide(title, kicker, body, footer_right, dark=False, extra_class=''):
    cls = 'slide' + (' dark' if dark else '') + (' ' + extra_class if extra_class else '')
    tone = ('color:#fff;background:#16233f;' if dark else '')
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}
.slide.dark {{ background:#16233f; color:#fff; }}
.slide.dark .kicker {{ color:#7f8ca3; }}
.slide.dark .footer {{ color:#5b6a85; border-top:1px solid #2b3a58; }}
.slide.dark li {{ color:#dfe6f1; }}
</style></head><body style="{tone}">
<div class="{cls}"><div class="bar"></div>
<div class="kicker">{kicker}</div>
<h2>{title}</h2>
<div class="rule"></div>
{body}
<div class="footer">
  <span>AIAA 3201 · Mid-term Checkpoint · Video super-resolution</span>
  <span>{footer_right}</span>
</div>
</div></body></html>"""


def title_slide():
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}
body {{ background:#16233f; color:#fff; }}
.kicker2 {{ font-size:20px; letter-spacing:.16em; color:#7f8ca3; text-transform:uppercase; }}
</style></head><body>
<div class="slide" style="display:flex; flex-direction:column; justify-content:center;">
<div class="bar" style="background:linear-gradient(180deg,#e07b39,#2f9e9e);"></div>
<div class="kicker2">AIAA 3201 · Introduction to Computer Vision</div>
<div style="font-size:74px; font-weight:700; line-height:1.1; margin:26px 0 18px 0;">
Video Super-Resolution:<br>From Frame-wise Interpolation<br>to Temporal Fusion</div>
<div style="font-size:30px; color:#b9c4d6; margin-bottom:12px;">
Mid-term checkpoint · Project 1</div>
<div style="font-size:24px; color:#7f8ca3; margin-top:40px;">
Yu Mingyang &nbsp;·&nbsp; Yanshun Wang &nbsp;·&nbsp; Group presentation video &nbsp;·&nbsp; 17 Nov 2026</div>
</div></body></html>"""


def build():
    out = os.path.join(ROOT, 'results', 'slides')
    os.makedirs(out, exist_ok=True)
    figs = os.path.join(ROOT, 'results', 'figures')
    s = read_summary('sintel_b')
    w = read_summary('wild')

    def f(clip, m, k, nd=2):
        v = clip.get(m, {}).get(k)
        return ('—' if v is None else (f'{v:.{nd}f}'))

    order = ['bicubic', 'lanczos', 'edsr_lite', 'edsr_temporal', 'edsr_flow',
             'temporal_avg_usm', 'flow_aligned_usm']
    names = {'bicubic': 'Bicubic', 'lanczos': 'Lanczos', 'edsr_lite': 'EDSR-lite (ours)',
             'edsr_temporal': 'EDSR-lite + 1-2-1 avg', 'edsr_flow': 'EDSR-lite + aligned fusion',
             'temporal_avg_usm': 'Avg on bicubic + USM', 'flow_aligned_usm': 'Aligned on bicubic + USM'}

    slides = []

    # 1 title
    slides.append(title_slide())

    # 2 what is being asked
    body = f"""
<div class="grid2">
  <div>
    <div class="card" style="margin-bottom:26px;">
      <h3>What the checkpoint asks for</h3>
      <ul class="small">
        <li>Current approach and overall plan</li>
        <li>A baseline that actually runs</li>
        <li>Visualisations and preliminary results</li>
        <li>Limitations and next-stage plan</li>
      </ul>
    </div>
    <div class="card">
      <h3>What this video shows</h3>
      <ul class="small">
        <li>A working x4 VSR pipeline, trained on our own GPU</li>
        <li>Eight variants compared on two unseen clips</li>
        <li>PSNR / SSIM / LPIPS / tLPIPS + zoom-in evidence</li>
        <li>An explicit alignment ablation</li>
      </ul>
    </div>
  </div>
  <div>
    <img class="shot" src="{img_b64(os.path.join(figs, 'fig_qualitative_full.png'))}" alt="qualitative">
    <div class="note">Top: LR input, bicubic, Lanczos. Middle: EDSR-lite, temporal fusion on the CNN output. Bottom: aligned variants and ground truth.</div>
  </div>
</div>"""
    slides.append(slide('Where we are at the checkpoint', 'Status', body, '2 / 11'))

    # 3 plan
    body = f"""
<img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_pipeline.png'))}" style="max-height:470px;width:auto;margin:0 auto;">
<div class="grid3" style="margin-top:26px;">
  <div class="card"><h3>Part 1 — done</h3><p>Interpolation, EDSR-lite, temporal averaging, flow-aligned fusion, full metric suite.</p></div>
  <div class="card"><h3>Part 2 — next 1 week</h3><p>EDVR (PCD alignment + TSA) and TecoGAN with official weights; distortion vs. perception.</p></div>
  <div class="card"><h3>Part 3 — candidate</h3><p>Uncertainty-aware hybrid: BasicVSR++ where confident, generative prior where uncertain.</p></div>
</div>"""
    slides.append(slide('Technical plan and what is already implemented', 'Approach', body, '3 / 11'))

    # 4 interpolation
    body = f"""
<div class="grid2">
  <div>
    <table>
      <tr><th>Method</th><th>Kernel</th><th class="num">PSNR (dB)</th></tr>
      <tr><td>Bicubic</td><td>Cubic, a = −0.5</td><td class="num">{f(s,'bicubic','psnr')}</td></tr>
      <tr><td>Lanczos</td><td>sinc, 4 lobes</td><td class="num">{f(s,'lanczos','psnr')}</td></tr>
    </table>
    <ul class="small" style="margin-top:28px;">
      <li>Fixed kernels cannot invent missing high frequencies</li>
      <li>Sharper kernels trade ringing for detail — and lose on PSNR</li>
      <li>Cost: ~0.4 ms / frame at 852×480; quality saturates</li>
    </ul>
  </div>
  <div>
    <img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_zoom_patches.png'))}" style="max-height:430px;width:auto;">
    <div class="note">Zoomed crops: the gap between kernels is visible but small.</div>
  </div>
</div>"""
    slides.append(slide('Baseline A — classic interpolation', 'Part 1', body, '4 / 11'))

    # 5 EDSR
    body = f"""
<img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_edsr.png'))}" style="max-height:420px;width:auto;margin:0 auto;">
<div class="grid2" style="margin-top:20px;align-items:start;">
  <div><img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_train.png'))}" style="max-height:290px;width:auto;"></div>
  <div class="card"><h3>Training protocol (honest numbers)</h3>
  <ul class="small" style="font-size:19px;">
    <li>88 HR frames, 2 200 patches of 128×128, LR from the MATLAB bicubic kernel</li>
    <li>Predicts the <b>residual</b> on a bicubic upsample (last conv zero-init)</li>
    <li>12 000 iters, L1, cosine LR 1e-4 → 5e-6, ≈ 20 min on one RTX 4060</li>
    <li>Run 1 predicted the image itself and plateaued at 30.8 dB; the residual target reaches 36.4 dB</li>
  </ul></div>
</div>"""
    slides.append(slide('Baseline B — EDSR-lite, trained from scratch', 'Part 1', body, '5 / 11'))

    # 6 temporal + alignment
    body = f"""
<div class="grid2" style="grid-template-columns:0.75fr 1.3fr;align-items:start;">
  <div>
    <ul style="font-size:22px;">
      <li><b>1-2-1 average</b> of neighbouring frames: cheap denoising, moving objects ghost</li>
      <li><b>Flow-aligned fusion</b>: dense flow to frame t, warp neighbours, weight by post-warp photometric error</li>
      <li><b>USM</b> puts back the high-frequency energy that averaging removes</li>
    </ul>
    <div class="card" style="margin-top:18px;padding:22px 24px;">
      <h3 style="font-size:22px;">Why alignment matters — measured</h3>
      <p style="font-size:20px;">Averaging costs 1.24 dB (33.96 → 32.72). Warping first recovers 0.97 dB (→ 33.69) at the same tLPIPS, with the lowest flicker of all methods.</p>
    </div>
  </div>
  <div>
    <img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_align_demo.png'))}">
    <div class="note">Same frame, same neighbours: unaligned average vs. flow-aligned fusion.</div>
  </div>
</div>"""
    slides.append(slide('Baseline C — temporal fusion, with and without alignment', 'Part 1', body, '6 / 11'))

    # 7 setup
    body = f"""
<div class="grid2">
  <div>
    <table>
      <tr><th>Split</th><th>Clip</th><th class="num">Frames</th><th class="num">Resolution</th></tr>
      <tr><td>Train</td><td>Big Buck Bunny (CGI)</td><td class="num">48</td><td class="num">1920×1080</td></tr>
      <tr><td>Train</td><td>Sintel, segment A</td><td class="num">40</td><td class="num">854×480</td></tr>
      <tr><td>Test</td><td>Sintel, segment B (centre-cropped)</td><td class="num">40</td><td class="num">852×480</td></tr>
      <tr><td>Test</td><td>Wild — handheld phone footage</td><td class="num">48</td><td class="num">1280×720</td></tr>
    </table>
    <div class="note">Degradation: MATLAB bicubic ×4 (the benchmark-standard kernel), no noise added.</div>
    <ul class="small" style="margin-top:26px;">
      <li>PSNR / SSIM on RGB, range 1.0</li>
      <li>LPIPS (AlexNet) for perception</li>
      <li>tLPIPS + flow-warped L1 for temporal consistency</li>
      <li>Runtime measured on the same machine</li>
    </ul>
  </div>
  <div class="card">
    <h3>Why these two test clips</h3>
    <p>Segment B of Sintel is cinematic, high-frequency and unseen. The wild clip is real handheld footage, which is what the project ultimately cares about.</p>
    <p style="margin-top:18px;">A first attempt used an underwater stock clip, but it was so smooth that bicubic already reached 39 dB — nothing left to improve. We replaced it: <b>a test set must leave room for the method to matter.</b></p>
  </div>
</div>"""
    slides.append(slide('Experimental setup', 'Setup', body, '7 / 11'))

    # 8 quantitative
    rows = ''.join(
        f'<tr class="{"best" if m == "edsr_flow" else ""}"><td>{names[m]}</td>'
        f'<td class="num">{f(s,m,"psnr")}</td><td class="num">{f(s,m,"ssim",4)}</td>'
        f'<td class="num">{f(s,m,"lpips",4)}</td><td class="num">{f(s,m,"t_lpips",4)}</td>'
        f'<td class="num">{f(s,m,"flicker",4)}</td></tr>'
        for m in order)
    body = f"""
<div class="grid2">
  <div>
    <table>
      <tr><th>Method (Sintel-B)</th><th class="num">PSNR</th><th class="num">SSIM</th><th class="num">LPIPS</th><th class="num">tLPIPS</th><th class="num">flicker</th></tr>
      {rows}
    </table>
    <div class="note">Wild clip (real handheld footage): bicubic {f(w,'bicubic','psnr')} dB → EDSR-lite {f(w,'edsr_lite','psnr')} dB,
    and tLPIPS {f(w,'bicubic','t_lpips',3)} → {f(w,'edsr_flow','t_lpips',3)} with aligned fusion.</div>
  </div>
  <div><img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_metrics_sq.png'))}" style="max-height:640px;width:auto;"></div>
</div>"""
    slides.append(slide('Preliminary quantitative results', 'Results', body, '8 / 11'))

    # 9 qualitative
    body = f"""
<img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_zoom_patches.png'))}" style="max-height:520px;width:auto;margin:0 auto;">
<div class="grid2" style="margin-top:14px;">
  <div class="note">Red boxes mark the two zoom regions; every panel is a ×2 nearest-neighbour blow-up of the same crop.</div>
  <div class="note">EDSR-lite restores edges without the halo visible in Lanczos; flow-aligned fusion is the only variant that keeps texture while removing the flicker.</div>
</div>"""
    slides.append(slide('Qualitative comparison', 'Results', body, '9 / 11'))

    # 10 temporal + spectrum
    body = f"""
<div class="grid2" style="grid-template-columns:1fr 1fr;align-items:start;">
  <div>
    <img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_psnr_curve.png'))}" style="max-height:470px;width:auto;margin:0 auto;">
    <div class="note" style="text-align:center;">tLPIPS 0.0387 (EDSR) → 0.0324 fused; flicker 0.0147 → <b>0.0130</b></div>
  </div>
  <div><img class="shot" src="{img_b64_trim(os.path.join(figs, 'fig_spectrum.png'))}" style="max-height:470px;width:auto;margin:0 auto;"></div>
</div>
<div class="note" style="margin-top:14px;">Frame-wise methods win on static regions but flicker; averaging kills flicker and takes detail with it. The spectrum shows why: bicubic-based outputs lose the top octave, EDSR-lite sits closest to the ground-truth curve.</div>"""
    slides.append(slide('Temporal behaviour and frequency analysis', 'Analysis', body, '10 / 11'))

    # 11 limitations + plan
    body = f"""
<div class="grid2">
  <div class="card"><h3>Current limitations</h3>
  <ul class="small">
    <li>Tiny training set (88 frames): on the real handheld clip the gain is only +0.65 dB</li>
    <li>Frame-wise CNN has no temporal prior — flicker on static texture</li>
    <li>Farneback flow breaks on large motion; no learned alignment (PCD) yet</li>
    <li>Bicubic-only degradation ≠ real sensor blur and compression</li>
    <li>No perceptual / generative branch yet: LPIPS is still 0.067</li>
  </ul></div>
  <div class="card"><h3>Next stage</h3>
  <ul class="small">
    <li><b>Part 2:</b> EDVR / TecoGAN with official checkpoints on the same two clips</li>
    <li><b>Part 2:</b> add Vimeo-90K / REDS for training, report FID</li>
    <li><b>Part 3:</b> uncertainty-aware hybrid (BasicVSR++ vs. generative prior)</li>
    <li><b>Report:</b> CVPR template, 6–8 pages, code + rendered videos</li>
  </ul></div>
</div>
<div style="margin-top:40px;font-size:34px;color:#16233f;font-weight:600;">
What we can already claim: a working, reproducible x4 VSR pipeline with an explicit alignment ablation — and a measured answer to “is alignment worth it?”
</div>"""
    slides.append(slide('Limitations and what comes next', 'Wrap-up', body, '11 / 11'))

    html_paths = []
    for i, html in enumerate(slides, start=1):
        p = os.path.join(out, f'slide_{i:02d}.html')
        with open(p, 'w', encoding='utf-8') as f:
            f.write(html)
        html_paths.append(p)
    print(f'[deck] {len(html_paths)} html files -> {out}')
    return html_paths


def render(html_paths, scale=1):
    chrome = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
    out = os.path.join(ROOT, 'results', 'slides')
    for i, p in enumerate(html_paths, start=1):
        png = os.path.join(out, f'slide_{i:02d}.png')
        cmd = [chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars',
               '--no-sandbox', '--force-device-scale-factor=1',
               '--window-size=1920,1080', f'--screenshot={png}',
               'file:///' + p.replace('\\', '/')]
        subprocess.run(cmd, check=False, timeout=90,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('[png]', png, os.path.exists(png), os.path.getsize(png) if os.path.exists(png) else 0)


if __name__ == '__main__':
    paths = build()
    if '--render' in sys.argv:
        render(paths)
