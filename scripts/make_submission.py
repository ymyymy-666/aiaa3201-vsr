"""Assemble the final Canvas submission zip.

Layout inside the zip (a folder named ``aiaa3201-vsr``):

  README.md, SUBMISSION.md, SUBMISSION_COMMENT.txt, LICENSE, requirements.txt,
  .gitignore, index.html            project page + submission instructions
  src/  scripts/                     all training / inference / evaluation code
  checkpoints/                      five trained weights (final, not ablation)
  results/metrics/                  CSV metrics + master table
  results/figures_final/             report figures
  results/report/                    CVPR-style report (PDF + HTML source)
  results/videos/                    comparison videos, per-method clips, midterm video

Heavy regenerable material (frame dumps, audio, slides, old jpg figures, raw clips,
preview cache) is deliberately excluded.

Usage:
  $env:GITHUB_URL="https://github.com/<your-account>/aiaa3201-vsr"
  python scripts/make_submission.py
"""
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE = os.path.join(ROOT, 'release', 'aiaa3201-vsr')
ZIP = os.path.join(ROOT, 'results', 'aiaa3201-vsr-submission.zip')

ROOT_FILES = ['README.md', 'SUBMISSION.md', 'LICENSE', 'requirements.txt',
              '.gitignore', 'index.html']

CHECKPOINTS = ['edsr_lite_x4_res.pth', 'edvr_lite_x4.pth', 'tecogan_lite_x4.pth',
               'tecogan_lite_x4_long.pth', 'blender.pth']

VIDEO_GROUPS = {
    'results/videos': [
        'AIAA3201_midterm_checkpoint.mp4', 'wild_compare.mp4', 'sintel_b_compare.mp4',
        'wild_bicubic.mp4', 'wild_edsr_lite.mp4', 'wild_edvr_lite.mp4',
        'wild_tecogan_lite.mp4', 'wild_prefusion_t0.06.mp4',
        'sintel_b_bicubic.mp4', 'sintel_b_edsr_lite.mp4', 'sintel_b_edvr_lite.mp4',
        'sintel_b_tecogan_lite.mp4', 'sintel_b_prefusion_t0.06.mp4',
    ]
}

METRIC_EXCLUDE = ('_chk.csv', '_smoke_')


def copytree(src, dst, skip=()):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name in skip:
            continue
        s = os.path.join(src, name)
        d = os.path.join(dst, name)
        if os.path.isdir(s):
            shutil.copytree(s, d, ignore=shutil.ignore_patterns(*skip) if skip else None)
        elif not any(name.endswith(x) or x in name for x in skip):
            shutil.copy2(s, d)


def main():
    url = os.environ.get('GITHUB_URL', 'https://github.com/<your-account>/aiaa3201-vsr')
    if os.path.exists(STAGE):
        # Preserve the staged public repository's .git directory; refresh every
        # other working-tree file from the current project sources.
        for name in os.listdir(STAGE):
            if name == '.git':
                continue
            p = os.path.join(STAGE, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
    os.makedirs(STAGE, exist_ok=True)

    for f in ROOT_FILES:
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(STAGE, f))

    copytree(os.path.join(ROOT, 'src'), os.path.join(STAGE, 'src'))
    copytree(os.path.join(ROOT, 'scripts'), os.path.join(STAGE, 'scripts'))

    # checkpoints: final models only
    os.makedirs(os.path.join(STAGE, 'checkpoints'))
    for f in CHECKPOINTS:
        p = os.path.join(ROOT, 'checkpoints', f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(STAGE, 'checkpoints', f))

    # metrics: drop scratch / smoke CSVs
    os.makedirs(os.path.join(STAGE, 'results', 'metrics'))
    msrc = os.path.join(ROOT, 'results', 'metrics')
    for name in os.listdir(msrc):
        if name.endswith('.csv') and any(x in name for x in METRIC_EXCLUDE):
            continue
        if name.endswith(('.csv', '.md')):
            shutil.copy2(os.path.join(msrc, name), os.path.join(STAGE, 'results', 'metrics', name))

    copytree(os.path.join(ROOT, 'results', 'figures_final'),
             os.path.join(STAGE, 'results', 'figures_final'),
             skip=('_vidcheck.png',))
    copytree(os.path.join(ROOT, 'results', 'report'),
             os.path.join(STAGE, 'results', 'report'))

    os.makedirs(os.path.join(STAGE, 'results', 'videos'), exist_ok=True)
    for _dir, names in VIDEO_GROUPS.items():
        for f in names:
            s = os.path.join(ROOT, _dir, f)
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(STAGE, 'results', 'videos', f))

    comment = f"""AIAA 3201 - Project 1: Video Super-Resolution (x4)
Group: Yu Mingyang, Yanshun Wang
GitHub repository (public): {url}

The report is results/report/AIAA3201_VSR_report.pdf (CVPR two-column style, within the
course 6-8 page range); the repository link is repeated at the end of the abstract, as required.

- Source code: public GitHub repository above (src/ and scripts/, setup, training,
  evaluation and metric definitions in README.md). Per the course requirement, raw code
  files are NOT included in this ZIP; the archive contains the report, metrics, figures,
  videos and trained weights only.
- Trained weights: checkpoints/ (EDSR-lite, EDVR-lite, TecoGAN-lite 6k and 24k, learned blender)
- Metrics: results/metrics/master_table.md (16 in-house methods, separately evaluated official
  EDVR reference, Vid4 / official REDS validation / Vimeo triplet-proxy aggregates: PSNR, SSIM, LPIPS, FD, tLPIPS, flicker)
- The Vimeo row is a locally degraded 24-triplet proxy; the official septuplet SR test archive
  was unreachable, so proxy numbers are not claimed as official Vimeo SR test results.
- Processed SR videos: results/videos/ (per-method clips plus 6-column comparison videos
  wild_compare.mp4 and sintel_b_compare.mp4, each including the ground-truth column)
- Project page: index.html (open locally or serve from GitHub Pages)
- Midterm checkpoint video: results/videos/AIAA3201_midterm_checkpoint.mp4
"""
    with open(os.path.join(STAGE, 'SUBMISSION_COMMENT.txt'), 'w', encoding='utf-8') as f:
        f.write(comment)

    # Course requirement: code lives in the public GitHub repository; raw source
    # files are not packed into the submission ZIP. The staged repository keeps
    # src/ and scripts/ for Git, but the archive excludes them and any script.
    CODE_DIRS = ('src', 'scripts')
    CODE_SUFFIX = ('.py', '.ps1', '.sh')

    if os.path.exists(ZIP):
        os.remove(ZIP)
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for base, dirs, files in os.walk(STAGE):
            dirs[:] = [d for d in dirs if d != '.git']
            for name in files:
                p = os.path.join(base, name)
                rel = os.path.relpath(p, STAGE).replace('\\', '/')
                top = rel.split('/')[0]
                if top in CODE_DIRS or name.endswith(CODE_SUFFIX):
                    continue
                arc = os.path.relpath(p, os.path.dirname(STAGE))
                z.write(p, arc)

    size = os.path.getsize(ZIP) / 1e6
    n = sum(len(files) for _, _, files in os.walk(STAGE))
    print(f'[done] {ZIP}')
    print(f'       {n} files, {size:.1f} MB')
    print(f'       GitHub URL in report/comment: {url}')


if __name__ == '__main__':
    main()
