# Reproduce the whole midterm pipeline from raw clips.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "D:\cv_env\site"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

Write-Host "[1/5] prepare data"
python -m src.prepare_data --video "data\raw\Big_Buck_Bunny_1080_10s_5MB.mp4" --name bbb --frames 48 --start 24
python -m src.prepare_data --video "data\raw\Jellyfish_1080_10s_5MB.mp4" --name jellyfish --frames 48 --start 0

Write-Host "[2/5] train EDSR-lite"
python -m src.train_edsr --train_frames "data\clips\bbb\HR" --val_frames "data\clips\jellyfish\HR" --iters 3000

Write-Host "[3/5] run baselines"
python -m src.run_baselines --lr_dir "data\clips\jellyfish\LR_x4" --gt_dir "data\clips\jellyfish\HR" --out_dir "results\frames\jellyfish" --clip jellyfish

Write-Host "[4/5] figures"
python -m src.make_figures --clip jellyfish --frame 12

Write-Host "[5/5] comparison videos"
python -m src.make_comparison_video --clip jellyfish --out "results\videos\comparison_full.mp4"
Write-Host "done"
