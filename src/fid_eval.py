"""Frechet distance between prediction and ground-truth feature sets.

Reference FID uses Inception-v3 pool3 features. This machine has no reliable
access to the Inception weights, so the script accepts any ImageNet backbone
and records which one was used; ResNet-50 avgpool features (2048-d) are used
as the offline fallback. The number is therefore a *relative* fidelity score
across our own methods, not comparable to published FID values.
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZE = {'inception': 299, 'resnet50': 224, 'resnet18': 224}


def load_frames(d):
    files = sorted(glob.glob(os.path.join(d, '*.png')) + glob.glob(os.path.join(d, '*.jpg')))
    return [cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for f in files]


def build(backbone, device):
    if backbone == 'inception':
        from torchvision.models import inception_v3, Inception_V3_Weights
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        m.fc = torch.nn.Identity()
    else:
        from torchvision.models import resnet50, resnet18, ResNet50_Weights, ResNet18_Weights
        if backbone == 'resnet50':
            m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
    return m.to(device).eval()


@torch.no_grad()
def features(model, frames, device, size, bs=8):
    feats = []
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    for i in range(0, len(frames), bs):
        chunk = frames[i:i + bs]
        x = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
                      for f in chunk]).astype(np.float32) / 255.0
        x = (x - mean) / std
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device).float()
        f = model(x)
        if f.ndim > 2:
            f = f.flatten(1) if f.shape[-1] == 1 else torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, 0)


def frechet(a, b, mode='diag'):
    """Frechet distance between two feature distributions.

    Our clips contain only ~45 frames, far fewer than the feature dimension, so
    a full covariance cannot be estimated (the matrix square root of the
    product then yields negative distances). We therefore use the
    diagonal-covariance form, i.e. mean shift plus per-dimension variance
    mismatch, which is exactly what FID measures when features are decorrelated:

        FD_diag = ||mu1 - mu2||^2 + sum_i (sigma1_i - sigma2_i)^2

    It is non-negative, stable at small n, and keeps the same ranking behaviour
    as FID for features of the same backbone. Values are NOT comparable with
    published FID numbers computed on thousands of images.
    """
    mu1, mu2 = a.mean(0), b.mean(0)
    if mode == 'diag':
        v1, v2 = a.var(0, ddof=1), b.var(0, ddof=1)
        return float(((mu1 - mu2) ** 2).sum() + ((np.sqrt(v1) - np.sqrt(v2)) ** 2).sum())
    d = a.shape[1]
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    diff = mu1 - mu2
    s, u, vt = np.linalg.svd(c1.dot(c2), full_matrices=False)
    covmean = (u * np.sqrt(np.clip(s, 0, None))).dot(vt)
    return float(diff.dot(diff) + np.trace(c1) + np.trace(c2) - 2 * np.trace(covmean))


def pca_project(gt, preds, k):
    pooled = np.concatenate([gt] + preds, 0)
    mu = pooled.mean(0)
    x = pooled - mu
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    k = min(k, vt.shape[0] - 1)
    basis = vt[:k]
    return (gt - mu).dot(basis.T), [ (p - mu).dot(basis.T) for p in preds ]



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--pred', nargs='+', required=True, help='name=dir pairs')
    ap.add_argument('--backbone', default='auto', choices=['auto', 'inception', 'resnet50', 'resnet18'])
    ap.add_argument('--pca', type=int, default=24, help='PCA subspace dimension for the distance')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backbone = args.backbone
    if backbone == 'auto':
        ck = os.path.join(os.environ.get('TORCH_HOME', os.path.expanduser('~/.cache/torch')),
                          'hub', 'checkpoints', 'inception_v3_google-0cc3c7bd.pth')
        backbone = 'inception' if os.path.exists(ck) else 'resnet50'
    model = build(backbone, device)
    size = SIZE[backbone]
    gts = load_frames(args.gt_dir)
    f_gt = features(model, gts, device, size)
    print('backbone = %s, gt frames = %d' % (backbone, len(gts)))

    rows = []
    pred_feats = []
    names = []
    for spec in args.pred:
        name, d = spec.split('=', 1)
        preds = load_frames(d)[:len(gts)]
        pred_feats.append(features(model, preds, device, size))
        names.append(name)

    f_gt_p, pred_p = pca_project(f_gt, pred_feats, args.pca)
    for name, fp in zip(names, pred_p):
        fid = frechet(f_gt_p, fp)
        rows.append((name, fid))
        print('%-24s FD=%.3f' % (name, fid))

    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'tag', 'backbone', 'fd'])
        for name, fid in rows:
            w.writerow([name, args.tag, backbone, '%.4f' % fid])
    print('[done] -> %s' % args.out)


if __name__ == '__main__':
    main()
