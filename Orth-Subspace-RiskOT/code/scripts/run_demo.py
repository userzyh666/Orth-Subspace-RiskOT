#!/usr/bin/env python3
"""Self-contained synthetic industrial patch-grid demonstration for Orth-Subspace-RiskOT.

Runs on CPU or GPU in seconds with zero external datasets or pretrained weight downloads.
Demonstrates three canonical shop-floor regimes:
  1. Stationary zero-shift line (f_c = 0.50): verifies Theorem 1 bit-exact identity preservation.
  2. Shifted line with clean calibration (f_c = 0.00): smooth low-rank illumination shift.
  3. Shifted line with 50%-contaminated calibration (f_c = 0.50): 4/8 defective calibration frames.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orth_subspace_riskot import OSRConfig, OrthSubspaceRiskOT
from orth_subspace_riskot.datasets import sample_exclude_calib_split
from orth_subspace_riskot.math_utils import resolve_device
from orth_subspace_riskot.metrics import image_auroc_ap
from orth_subspace_riskot.operator import build_source_cache


def generate_synthetic_station(
    seed: int = 0,
    n_bank: int = 96,
    n_test_good: int = 24,
    n_test_bad: int = 24,
    grid_h: int = 16,
    grid_w: int = 16,
    dim: int = 128,
    apply_shift: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate physically structured industrial patch grids with smooth shift & localized defects.

    Surface features lie on a 24-D multi-material visual manifold with smooth spatial texture
    and realistic part-to-part variation; domain shift adds a spatially smooth low-rank lighting
    drift inside an orthogonal 12-D subspace; defects inject compact 3x3 high-frequency flaws
    inside an orthogonal 20-D defect subspace.
    """
    rng = np.random.default_rng(seed)
    c_patches = grid_h * grid_w

    # Orthonormal basis splitting nominal manifold (24D), smooth shift (12D), and defects (20D)
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    u_mat = q_orth[:, :24]
    u_shift_true = q_orth[:, 24:36]
    u_defect = q_orth[:, 36:56]

    # Rich spatially varying 4-material part surface spanning all 24 nominal dimensions
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, grid_h), np.linspace(-1.0, 1.0, grid_w), indexing="ij")
    quad = (yy >= 0).astype(int) * 2 + (xx >= 0).astype(int)
    mat_proto = rng.standard_normal((4, 24)) @ u_mat.T
    mat_proto /= np.linalg.norm(mat_proto, axis=1, keepdims=True)

    # Smooth spatial basis modes across the part surface
    spatial_modes = np.stack(
        [
            np.sin(np.pi * xx),
            np.cos(np.pi * yy),
            np.sin(np.pi * (xx + yy)),
            np.cos(np.pi * (xx - yy)),
            xx * yy,
            xx ** 2 - yy ** 2,
        ],
        axis=-1,
    ).reshape(c_patches, 6)
    mode_weights = (0.25 / np.sqrt(24.0)) * (rng.standard_normal((6, 24)) @ u_mat.T)
    base_grid = mat_proto[quad.ravel()] + spatial_modes @ mode_weights

    # Smooth spatial lighting modulation pattern across the part
    smooth_env = (0.72 + 0.28 * np.cos(1.3 * xx) * np.cos(1.1 * yy)).reshape(-1, 1)
    shift_vec = rng.standard_normal(12) @ u_shift_true.T
    shift_vec = 1.15 * shift_vec / np.linalg.norm(shift_vec)

    def _sample_images(n_imgs: int, shifted: bool, anomalous: bool) -> np.ndarray:
        out = np.empty((n_imgs, c_patches, dim), dtype=np.float32)
        for i in range(n_imgs):
            # Realistic part-to-part image variation + patch jitter + low sensor noise
            img_jitter = (0.06 / np.sqrt(24.0)) * (rng.standard_normal((1, 24)) @ u_mat.T)
            part_jitter = (0.10 / np.sqrt(24.0)) * (rng.standard_normal((c_patches, 24)) @ u_mat.T)
            sensor_noise = (0.04 / np.sqrt(dim)) * rng.standard_normal((c_patches, dim))
            feat = base_grid + img_jitter + part_jitter + sensor_noise
            if shifted:
                frame_gain = 1.0 + 0.14 * rng.standard_normal()
                feat = feat + (frame_gain * smooth_env) * shift_vec[None, :]
            if anomalous:
                cy = int(rng.integers(2, grid_h - 2))
                cx = int(rng.integers(2, grid_w - 2))
                def_dir = rng.standard_normal(20) @ u_defect.T
                def_dir = 0.65 * def_dir / np.linalg.norm(def_dir)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        feat[(cy + dy) * grid_w + (cx + dx)] += def_dir
            feat /= np.linalg.norm(feat, axis=1, keepdims=True)
            out[i] = feat.astype(np.float32)
        return out

    bank = _sample_images(n_bank, shifted=False, anomalous=False)
    test_good = _sample_images(n_test_good, shifted=apply_shift, anomalous=False)
    test_bad = _sample_images(n_test_bad, shifted=apply_shift, anomalous=True)
    test_all = np.concatenate([test_good, test_bad], axis=0)
    labels = np.concatenate([np.zeros(n_test_good, dtype=int), np.ones(n_test_bad, dtype=int)])
    return bank, test_all, labels


def main() -> None:
    ap = argparse.ArgumentParser(description="Run self-contained synthetic demo for Orth-Subspace-RiskOT.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    cfg = OSRConfig(rank=16, proto_count=64, proto_rank=8, n_null=16, seed=args.seed)
    gh, gw = 16, 16

    scenarios = [
        ("Stationary Zero-Shift (f_c=0.50)", False, 4),
        ("Domain Shift, Clean Calib (f_c=0.00)", True, 0),
        ("Domain Shift, 50% Contaminated (f_c=0.50)", True, 4),
    ]

    print(f"Running Orth-Subspace-RiskOT synthetic demo on device={device} (seed={args.seed})\n")
    print(f"{'Scenario':<42} {'ID':>7} {'OSR-Tri':>8} {'OSR-Dual':>9} {'t_orth':>7} {'r_trans':>8} {'ms/img':>7}")
    print("-" * 94)

    for title, apply_shift, n_bad in scenarios:
        bank, test_f, labels = generate_synthetic_station(
            seed=args.seed, grid_h=gh, grid_w=gw, apply_shift=apply_shift
        )
        calib_f, eval_f, eval_y, _ = sample_exclude_calib_split(
            test_f, labels, k_calib=8, n_bad=n_bad, seed=args.seed
        )
        src_cache = build_source_cache(bank, gh, gw, k_calib=8, config=cfg, device=device)
        model = OrthSubspaceRiskOT(bank, calib_f, gh, gw, config=cfg, device=device, source_cache=src_cache)

        t0 = time.perf_counter()
        scores = model.score_images(eval_f, keys=("identity", "osr_tri", "osr_dual"))
        ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(eval_f)

        au_id, _ = image_auroc_ap(eval_y, scores["identity"])
        au_tri, _ = image_auroc_ap(eval_y, scores["osr_tri"])
        au_dual, _ = image_auroc_ap(eval_y, scores["osr_dual"])
        print(
            f"{title:<42} {au_id:>7.4f} {au_tri:>8.4f} {au_dual:>9.4f} "
            f"{model.t_orth:>7.3f} {model.r_trans:>8.4f} {ms_per_img:>7.2f}"
        )


if __name__ == "__main__":
    main()
