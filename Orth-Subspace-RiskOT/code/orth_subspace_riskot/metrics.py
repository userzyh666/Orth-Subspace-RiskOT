"""Evaluation metrics for industrial anomaly detection (Image AUROC/AP, Pixel AUROC, AUPRO@0.3)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label as cc_label
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F


def image_auroc_ap(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Compute image-level AUROC and Average Precision."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan"), float("nan")
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def upsample_anomaly_maps(
    patch_maps: np.ndarray,
    grid_hw: tuple[int, int],
    out_hw: tuple[int, int],
    smooth_sigma: float = 4.0,
) -> np.ndarray:
    """Bilinearly upsample (N, C) patch maps to (N, H_out, W_out) and apply Gaussian smoothing."""
    n_imgs = patch_maps.shape[0]
    gh, gw = grid_hw
    t = torch.from_numpy(patch_maps.reshape(n_imgs, 1, gh, gw).astype(np.float32))
    up = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False).squeeze(1).numpy()
    if smooth_sigma > 0.0:
        for i in range(n_imgs):
            up[i] = gaussian_filter(up[i], sigma=smooth_sigma)
    return up


def pixel_auroc_aupro(
    gt_masks: np.ndarray,
    pred_maps: np.ndarray,
    fpr_limit: float = 0.30,
    n_thresholds: int = 200,
) -> tuple[float, float]:
    """Compute Pixel-AUROC and exact connected-component AUPRO up to FPR = fpr_limit."""
    gt = (np.asarray(gt_masks) > 0).astype(np.uint8)
    pr = np.asarray(pred_maps, dtype=np.float32)
    if gt.max() == 0 or gt.min() == 1:
        return float("nan"), float("nan")

    pix_auroc = float(roc_auc_score(gt.ravel(), pr.ravel()))

    neg_scores = pr[gt == 0]
    regions: list[np.ndarray] = []
    for i in range(gt.shape[0]):
        if gt[i].max() == 0:
            continue
        labeled, n_cc = cc_label(gt[i])
        for cid in range(1, n_cc + 1):
            regions.append(pr[i][labeled == cid])

    if not regions:
        return pix_auroc, float("nan")

    lo, hi = float(pr.min()), float(pr.max())
    thresholds = np.linspace(hi, lo, n_thresholds)
    fprs = np.empty(n_thresholds, dtype=np.float64)
    pros = np.empty(n_thresholds, dtype=np.float64)
    n_neg = float(max(1, neg_scores.size))
    for ti, thr in enumerate(thresholds):
        fprs[ti] = float((neg_scores >= thr).sum()) / n_neg
        pros[ti] = float(np.mean([(reg >= thr).mean() for reg in regions]))

    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]
    mask = fprs <= fpr_limit
    if not np.any(mask):
        return pix_auroc, 0.0
    f_clip = np.concatenate([[0.0], fprs[mask], [fpr_limit]])
    p_at_lim = float(np.interp(fpr_limit, fprs, pros))
    p_clip = np.concatenate([[0.0], pros[mask], [p_at_lim]])
    aupro = float(np.trapezoid(p_clip, f_clip) / fpr_limit) if hasattr(np, "trapezoid") else float(np.trapz(p_clip, f_clip) / fpr_limit)
    return pix_auroc, aupro
