"""Generate the narration script with real numbers pulled from the metric CSVs."""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(clip):
    p = os.path.join(ROOT, 'results', 'metrics', f'summary_{clip}.csv')
    d = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            d[r['method']] = {k: float(v) for k, v in r.items() if k != 'method'}
    return d


def load_runtime(clip):
    p = os.path.join(ROOT, 'results', 'metrics', f'runtime_{clip}.csv')
    d = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            d[r['method']] = float(r['ms_per_frame'])
    return d


def main():
    s = load('sintel_b')
    w = load('wild')
    rs = load_runtime('sintel_b')

    bic = s['bicubic']['psnr']
    lan = s['lanczos']['psnr']
    edsr = s['edsr_lite']['psnr']
    avg = s['temporal_avg']['psnr']
    ali = s['flow_aligned']['psnr']
    ali_u = s['flow_aligned_usm']['psnr']
    tbic = s['bicubic']['t_lpips']
    tali = s['flow_aligned_usm']['t_lpips']
    lbic = s['bicubic']['lpips']
    led = s['edsr_lite']['lpips']
    lali = s['flow_aligned_usm']['lpips']
    gain_ali = ali - avg
    wbic = w['bicubic']['psnr']
    wed = w['edsr_lite']['psnr']
    wali = w['flow_aligned_usm']['psnr']
    ms_bic = rs['bicubic']
    ms_ed = rs['edsr_lite']

    nar = [
        (1, "Hi. This is Yu Mingyang, and this is our mid-term checkpoint for project one, "
            "video super-resolution. Five minutes: what we built, what it measures, and where it goes next."),
        (2, "The checkpoint asks for four things — the approach, a baseline that actually runs, "
            "visualisations, and a plan. So the video is organised around exactly that. On the right is a "
            "frame from a clip the network has never seen: low-resolution input, interpolation, our network, "
            "temporal fusion, and ground truth. Everything you see is produced by code in our repository."),
        (3, "This is the pipeline. A sequence of low-resolution frames goes through frame-wise upsampling — "
            "either a fixed kernel or our EDSR-lite network — and then an optional temporal stage, where "
            "neighbouring frames are averaged, uniformly or after motion alignment. Every variant is scored on "
            "the same held-out clips with PSNR, SSIM, LPIPS and tLPIPS. Part one is what you see today; "
            "part two is EDVR and TecoGAN, part three the uncertainty-aware hybrid."),
        (4, f"Fixed kernels come first. Bicubic, Lanczos, and nearest neighbour for reference. They cost "
            f"{ms_bic:.0f} milliseconds per frame, they are perfectly stable over time, and they simply cannot "
            f"create frequencies the low-resolution frame does not contain. That sets the floor: {bic:.2f} decibels "
            f"on Sintel, {lan:.2f} for Lanczos. Every learned method has to beat this."),
        (5, f"Our first learned baseline is a compact EDSR — twelve residual blocks, ninety-six channels, "
            f"{2.75} million parameters — trained from scratch on one laptop GPU, on eighty-eight frames from "
            f"two clips, L1 loss, cosine schedule, twelve thousand steps in about fifteen minutes. The plot on the "
            f"right is that run: validation PSNR climbs to {edsr:.2f} decibels on a clip the network never trains "
            f"on. This is a genuinely trained model, not a placeholder."),
        (6, f"The third baseline works on the time axis. A naive one-two-one average of neighbours removes noise "
            f"but ghosts whatever moves: {avg:.2f} decibels here, barely above bicubic. The version we implemented "
            f"estimates optical flow, warps each neighbour, and weights every pixel by how well it matches after "
            f"warping — so occlusions are suppressed instead of smeared. That is a {gain_ali:+.2f} decibel change, "
            f"and tLPIPS falls from {tbic:.3f} to {tali:.3f} once unsharp masking restores the lost high frequencies."),
        (7, "Setup. Two training clips, two test clips that never appear in training: one cinematic and "
            "high-frequency, one real handheld phone footage, which is the case we actually care about. "
            "Degradation is the standard MATLAB bicubic kernel at factor four. Metrics: PSNR and SSIM, LPIPS for "
            "perception, and tLPIPS plus a flow-warped L1 for temporal consistency. One honest note — our first "
            "test clip was underwater stock footage so smooth that plain bicubic already reached thirty-nine "
            "decibels. There was nothing to improve, so we replaced it. A test set has to leave room for the method "
            "to matter."),
        (8, f"Results on Sintel: EDSR-lite reaches {edsr:.2f} decibels against {bic:.2f} for bicubic, and LPIPS "
            f"drops from {lbic:.3f} to {led:.3f}. Flow-aligned fusion with unsharp masking gives {ali_u:.2f} "
            f"decibels and the best LPIPS at {lali:.3f}. On the handheld clip the ordering holds — {wed:.2f} "
            f"against {wbic:.2f} — but absolute numbers are lower, because real footage is harder than CGI."),
        (9, "Numbers hide the interesting failures, so here are zoomed crops. Interpolation is soft. Lanczos "
            "recovers edges but rings around them. Our network recovers most of the edge without the halo. "
            "And the aligned fusion is the only variant that keeps texture while removing the flicker."),
        (10, "Two analyses. On the left, per-frame PSNR: frame-wise methods spike and dip because every frame is "
             "solved independently, while temporally fused variants stay flat. On the right, the radial power "
             "spectrum shows exactly which frequency band each method puts its energy back into."),
        (11, "Limitations, honestly: eighty-eight training frames is far too few, so the network is data-limited "
             "rather than architecture-limited. There is no temporal prior inside the model, Farneback flow breaks "
             "on large motion, and synthetic bicubic degradation is not real sensor blur. Next stage: EDVR and "
             "TecoGAN with official weights on these same clips, Vimeo-90K for training, then the "
             "uncertainty-aware hybrid for part three. What we can already claim is a reproducible pipeline, with a "
             "measured answer to whether alignment is worth it. Thank you."),
    ]

    out = os.path.join(ROOT, 'results', 'narration.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump([{'n': n, 'text': t} for n, t in nar], f, ensure_ascii=False, indent=2)

    words = sum(len(t.split()) for _, t in nar)
    print(f'[narration] {len(nar)} segments, {words} words, est {words/150*60:.0f}s at 150 wpm -> {out}')
    for n, t in nar:
        print(f'  {n:02d}: {len(t.split())}w')


if __name__ == '__main__':
    main()
