"""Evaluate the released methods on REDS4 and average per-clip metrics.

Reuses the same Part 1 baselines, Part 2 lite models, and Part 3 fusion variants as
the Vid4 evaluation. Prediction PNGs are removed after metrics are written; only
the small CSV results are kept in the repository.
"""
import csv
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS = ["000", "011", "015", "020"]
SELECTED = ["bicubic", "edsr_lite", "edvr_lite", "tecogan_lite",
            "prefusion_t0.06", "prepost_t0.06"]
METRICS = ("psnr", "ssim", "lpips", "t_lpips", "flicker")

env = os.environ.copy()
_local_site = r"D:\cv_env\site"
env["PYTHONPATH"] = os.pathsep.join(
    x for x in [_local_site, env.get("PYTHONPATH", "")] if x
)
env["TORCH_HOME"] = env.get("TORCH_HOME", r"C:\Users\asus\.cache\torch")
env["PYTHONIOENCODING"] = "utf-8"


def run(module, args):
    cmd = [sys.executable, "-m", module] + args
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_script(rel, args):
    cmd = [sys.executable, os.path.join(ROOT, rel)] + args
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def read_csv(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["method"]] = {k: float(r[k]) for k in METRICS}
    return out


def main():
    for clip in CLIPS:
        tag = f"reds4_{clip}"
        extra_csv = os.path.join(ROOT, "results", "metrics", f"extra_reds4_{clip}.csv")
        if os.path.exists(extra_csv):
            continue

        lr = f"data/clips/{tag}/LR_x4"
        gt = f"data/clips/{tag}/HR"
        out = os.path.join(r"D:\cv_env\reds4_frames", tag)
        shutil.rmtree(out, ignore_errors=True)

        run_script(os.path.join('scripts', 'run_reds4_baselines.py'), [
            "--lr_dir", lr, "--gt_dir", gt, "--out_dir", out, "--clip", tag,
            "--edsr_ckpt", "checkpoints/edsr_lite_x4_res.pth",
        ])

        run("src.run_vsr_models", [
            "--model", "edvr", "--ckpt", "checkpoints/edvr_lite_x4.pth",
            "--lr_dir", lr, "--out_dir", f"{out}/edvr_lite",
        ])
        run("src.run_vsr_models", [
            "--model", "tecogan", "--ckpt", "checkpoints/tecogan_lite_x4.pth",
            "--lr_dir", lr, "--out_dir", f"{out}/tecogan_lite",
        ])
        run("src.run_prefusion", [
            "--lr_dir", lr, "--gt_dir", gt,
            "--post_dir", f"{out}/edsr_flow",
            "--edsr_ckpt", "checkpoints/edsr_lite_x4_res.pth",
            "--out_dir", out, "--tau", "0.06",
        ])
        preds = [
            f"edvr_lite={out}/edvr_lite",
            f"tecogan_lite={out}/tecogan_lite",
            f"prefusion_t0.06={out}/prefusion_t0.06",
            f"prepost_t0.06={out}/prepost_t0.06",
        ]
        run("src.eval_methods", [
            "--gt_dir", gt, "--tag", tag, "--pred", *preds,
            "--out", f"results/metrics/extra_reds4_{clip}.csv",
        ])
        shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)

    per_clip = []
    for clip in CLIPS:
        tag = f"reds4_{clip}"
        rows = read_csv(os.path.join(ROOT, "results", "metrics", f"summary_{tag}.csv"))
        rows.update(read_csv(os.path.join(ROOT, "results", "metrics",
                                          f"extra_reds4_{clip}.csv")))
        per_clip.append(rows)

    aggregated = {m: {k: 0.0 for k in METRICS} for m in SELECTED}
    for rows in per_clip:
        for m in SELECTED:
            if m not in rows:
                continue
            for k in METRICS:
                aggregated[m][k] += rows[m][k] / len(per_clip)

    os.makedirs(os.path.join(ROOT, "results", "metrics"), exist_ok=True)
    out_csv = os.path.join(ROOT, "results", "metrics", "extra_reds4.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "psnr", "ssim", "lpips", "t_lpips", "flicker"])
        for m in SELECTED:
            r = aggregated[m]
            w.writerow([m, f"{r['psnr']:.3f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}",
                        f"{r['t_lpips']:.4f}", f"{r['flicker']:.4f}"])
            print(f"{m:20s} PSNR={r['psnr']:6.2f} SSIM={r['ssim']:.4f} "
                  f"LPIPS={r['lpips']:.4f} tLPIPS={r['t_lpips']:.4f} "
                  f"flicker={r['flicker']:.4f}")
    print(f"[done] {out_csv}")


if __name__ == "__main__":
    main()
