"""Collate every metric CSV into one master table (CSV + Markdown)."""
import argparse
import csv
import glob
import os

FAMILY = {
    'bicubic': 'interpolation', 'lanczos': 'interpolation',
    'temporal_avg': 'classical temporal', 'temporal_avg_usm': 'classical temporal',
    'flow_aligned': 'classical temporal', 'flow_aligned_usm': 'classical temporal',
    'edsr_lite': 'single-frame CNN',
    'edsr_temporal': 'CNN + naive fusion', 'edsr_flow': 'CNN + aligned fusion',
    'edvr_lite': 'Part 2: EDVR-lite', 'edvr_official': 'Official EDVR, REDS pretrained',
    'tecogan_lite': 'Part 2: TecoGAN-lite',
    'tecogan_lite_long': 'Part 2: TecoGAN-lite',
}
ORDER = list(FAMILY)


def family(name):
    if name in FAMILY:
        return FAMILY[name]
    if name.startswith('hybrid_') or name.startswith('prefusion') or name.startswith('prepost'):
        return 'Part 3: hybrid / pre-fusion'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/metrics/master_table.csv')
    ap.add_argument('--md', default='results/metrics/master_table.md')
    args = ap.parse_args()

    rows = {}
    clips = ['sintel_b', 'wild', 'vid4', 'reds4', 'redsval', 'vimeo90k_proxy']
    for clip in clips:
        paths = ([f'results/metrics/summary_{clip}.csv']
                 + glob.glob(f'results/frames_png/{clip}/*.csv')
                 + glob.glob(f'results/metrics/extra_*_{clip}.csv'))
        if clip in ('vid4', 'reds4', 'redsval', 'vimeo90k_proxy'):
            paths.append(f'results/metrics/extra_{clip}.csv')
            paths.append(f'results/metrics/extra_official_edvr_{clip}.csv')
        for path in paths:
            if not os.path.exists(path):
                continue
            with open(path) as f:
                rd = csv.DictReader(f)
                for r in rd:
                    name = r['method']
                    if name in ('edsr_recheck', 'edvr_chk'):
                        continue
                    rows[(clip, name)] = {k: float(r[k]) for k in
                                          ('psnr', 'ssim', 'lpips', 't_lpips', 'flicker')}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['clip', 'method', 'family', 'psnr', 'ssim', 'lpips', 't_lpips', 'flicker'])
        for clip in clips:
            for key in ORDER:
                if (clip, key) in rows:
                    r = rows[(clip, key)]
                    w.writerow([clip, key, family(key), f'{r["psnr"]:.3f}',
                                f'{r["ssim"]:.4f}', f'{r["lpips"]:.4f}',
                                f'{r["t_lpips"]:.4f}', f'{r["flicker"]:.4f}'])
            extra = sorted(k for k in rows if k[0] == clip and k[1] not in ORDER)
            for _, name in extra:
                r = rows[(clip, name)]
                w.writerow([clip, name, family(name), f'{r["psnr"]:.3f}',
                            f'{r["ssim"]:.4f}', f'{r["lpips"]:.4f}',
                            f'{r["t_lpips"]:.4f}', f'{r["flicker"]:.4f}'])

    lines = []
    for clip in clips:
        lines.append(f'### {clip}\n')
        lines.append('| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |')
        lines.append('|---|---|---|---|---|---|---|')
        for (c, name), r in sorted(rows.items()):
            if c != clip:
                continue
            lines.append(f'| {name} | {family(name)} | {r["psnr"]:.2f} | {r["ssim"]:.4f} | '
                         f'{r["lpips"]:.4f} | {r["t_lpips"]:.4f} | {r["flicker"]:.4f} |')
        lines.append('')
    with open(args.md, 'w') as f:
        f.write('\n'.join(lines))
    print(f'[done] {args.out} + {args.md}')


if __name__ == '__main__':
    main()
