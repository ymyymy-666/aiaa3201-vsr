"""Evaluate selected project methods and official EDVR on official REDS validation.

This benchmark is test-only: no official REDS validation frame is used to train or
tune a project model. Prediction PNGs are removed after per-clip metrics are written;
only small CSV results and the source manifest are kept in the repository.
"""
import csv
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP_ROOT = os.environ.get('REDS_VAL_CLIP_ROOT', r'D:\cv_env\reds_val')
PRED_ROOT = os.environ.get('REDS_VAL_PRED_ROOT', r'D:\cv_env\redsval_frames')
CLIPS = [f'{i:03d}' for i in range(30)]
SELECTED = ['bicubic', 'edsr_lite', 'edvr_lite', 'tecogan_lite',
            'prefusion_t0.06', 'prepost_t0.06']
METRICS = ('psnr', 'ssim', 'lpips', 't_lpips', 'flicker')

env = os.environ.copy()
env['PYTHONPATH'] = os.pathsep.join(
    x for x in [r'D:\cv_env\site', env.get('PYTHONPATH', '')] if x
)
env['TORCH_HOME'] = env.get('TORCH_HOME', r'C:\Users\asus\.cache\torch')
env['PYTHONIOENCODING'] = 'utf-8'
env['BENCH_DATA_ROOT'] = CLIP_ROOT
env['OFFICIAL_EDVR_CKPT'] = env.get(
    'OFFICIAL_EDVR_CKPT', r'D:\cv_env\official\edvr_official_reds.pth')
env['SKIP_BASE_RECHECK'] = '1'
env['SKIP_PRED_SAVE'] = '1'


def run(cmd):
    print('[run]', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def read_csv(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r['method']] = {k: float(r[k]) for k in METRICS}
    return out


def main():
    # Prepare official REDS validation PNGs from the immutable local archives.
    manifest = os.path.join(ROOT, 'results', 'metrics', 'redsval_manifest.csv')
    if not os.path.exists(manifest):
        run([sys.executable, os.path.join(ROOT, 'scripts', 'prepare_redsval.py')])

    for clip in CLIPS:
        tag = f'redsval_{clip}'
        extra_csv = os.path.join(ROOT, 'results', 'metrics', f'extra_{tag}.csv')
        if os.path.exists(extra_csv):
            print(f'[skip] {tag} already evaluated', flush=True)
            continue

        lr = os.path.join(CLIP_ROOT, tag, 'LR_x4')
        gt = os.path.join(CLIP_ROOT, tag, 'HR')
        out = os.path.join(PRED_ROOT, tag)
        shutil.rmtree(out, ignore_errors=True)

        run([sys.executable, os.path.join(ROOT, 'scripts', 'run_reds4_baselines.py'),
             '--lr_dir', lr, '--gt_dir', gt, '--out_dir', out, '--clip', tag,
             '--edsr_ckpt', 'checkpoints/edsr_lite_x4_res.pth'])
        run([sys.executable, '-m', 'src.run_vsr_models',
             '--model', 'edvr', '--ckpt', 'checkpoints/edvr_lite_x4.pth',
             '--lr_dir', lr, '--out_dir', f'{out}/edvr_lite'])
        run([sys.executable, '-m', 'src.run_vsr_models',
             '--model', 'tecogan', '--ckpt', 'checkpoints/tecogan_lite_x4.pth',
             '--lr_dir', lr, '--out_dir', f'{out}/tecogan_lite'])
        run([sys.executable, '-m', 'src.run_prefusion',
             '--lr_dir', lr, '--gt_dir', gt,
             '--post_dir', f'{out}/edsr_flow',
             '--edsr_ckpt', 'checkpoints/edsr_lite_x4_res.pth',
             '--out_dir', out, '--tau', '0.06'])
        # EDVR/TecoGAN predictions are scored here; pre/post-fusion metrics are
        # already written by src.run_prefusion, so they are not scored twice.
        preds = [
            f'edvr_lite={out}/edvr_lite',
            f'tecogan_lite={out}/tecogan_lite',
        ]
        run([sys.executable, '-m', 'src.eval_methods',
             '--gt_dir', gt, '--tag', tag, '--pred', *preds,
             '--out', extra_csv])
        rows = read_csv(extra_csv)
        for method in ('prefusion_t0.06', 'prepost_t0.06'):
            pref_csv = os.path.join(out, method + '.csv')
            rows.update(read_csv(pref_csv))
        with open(extra_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method', *METRICS])
            for method in ('edvr_lite', 'tecogan_lite',
                           'prefusion_t0.06', 'prepost_t0.06'):
                r = rows[method]
                w.writerow([method, *(f'{r[k]:.4f}' for k in METRICS)])
        shutil.rmtree(out, ignore_errors=True)

    # Official external reference: metric-only inference, checkpoint is not packaged.
    run([sys.executable, os.path.join(ROOT, 'scripts', 'eval_official_edvr.py'),
         '--bench', 'redsval'])

    per_clip = []
    for clip in CLIPS:
        tag = f'redsval_{clip}'
        rows = read_csv(os.path.join(ROOT, 'results', 'metrics', f'summary_{tag}.csv'))
        rows.update(read_csv(os.path.join(ROOT, 'results', 'metrics',
                                          f'extra_{tag}.csv')))
        per_clip.append(rows)

    aggregated = {m: {k: 0.0 for k in METRICS} for m in SELECTED}
    for rows in per_clip:
        for m in SELECTED:
            if m not in rows:
                continue
            for k in METRICS:
                aggregated[m][k] += rows[m][k] / len(per_clip)

    os.makedirs(os.path.join(ROOT, 'results', 'metrics'), exist_ok=True)
    out_csv = os.path.join(ROOT, 'results', 'metrics', 'extra_redsval.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'psnr', 'ssim', 'lpips', 't_lpips', 'flicker'])
        for m in SELECTED:
            r = aggregated[m]
            w.writerow([m, f"{r['psnr']:.3f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}",
                        f"{r['t_lpips']:.4f}", f"{r['flicker']:.4f}"])
            print(f"{m:20s} PSNR={r['psnr']:6.2f} SSIM={r['ssim']:.4f} "
                  f"LPIPS={r['lpips']:.4f} tLPIPS={r['t_lpips']:.4f} "
                  f"flicker={r['flicker']:.4f}", flush=True)
    print(f'[done] {out_csv}')

    if os.environ.get('KEEP_REDSVAL_DATA') != '1':
        shutil.rmtree(CLIP_ROOT, ignore_errors=True)
        shutil.rmtree(PRED_ROOT, ignore_errors=True)
        print('[cleanup] removed temporary REDS validation frames and predictions')


if __name__ == '__main__':
    main()
