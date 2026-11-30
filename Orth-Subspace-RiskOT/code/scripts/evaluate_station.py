#!/usr/bin/env python3
"""Reproducible CLI evaluator for Orth-Subspace-RiskOT on industrial visual datasets.

Enforces strict zero-leakage EXCLUDE-calib splits and independent single-image scoring.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orth_subspace_riskot import OSRConfig, OrthSubspaceRiskOT
from orth_subspace_riskot.backbones import build_backbone, extract_image_features
from orth_subspace_riskot.datasets import (
    discover_station_files,
    load_binary_mask,
    sample_exclude_calib_split,
)
from orth_subspace_riskot.math_utils import enable_fast_cuda, resolve_device
from orth_subspace_riskot.metrics import image_auroc_ap, pixel_auroc_aupro, upsample_anomaly_maps
from orth_subspace_riskot.operator import build_source_cache


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate Orth-Subspace-RiskOT on an industrial inspection station."
    )
    ap.add_argument("--data-root", type=Path, required=True, help="Root directory of the industrial dataset.")
    ap.add_argument("--category", type=str, required=True, help="Station / object category name.")
    ap.add_argument(
        "--backbone",
        type=str,
        default="dinov2_vits14",
        choices=("dinov2_vits14", "dinov2_vitb14", "wrn50_2", "dinov3_vitl16"),
        help="Frozen visual backbone.",
    )
    ap.add_argument("--weights", type=str, default=None, help="Optional local checkpoint path.")
    ap.add_argument("--repo-dir", type=str, default=None, help="Optional local DINOv2/DINOv3 repository path.")
    ap.add_argument("--res", type=int, default=448, help="Input image resolution.")
    ap.add_argument("--batch-size", type=int, default=16, help="Feature extraction batch size.")
    ap.add_argument("--bank-limit", type=int, default=128, help="Maximum commissioning reference frames (n <= 128).")
    ap.add_argument("--k", type=int, default=8, help="Unlabeled target calibration batch size k.")
    ap.add_argument("--nb-list", nargs="+", type=int, default=[0, 3, 4], help="Contaminated calibration frame counts.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="Random split seeds.")
    ap.add_argument("--eval-pixel", action="store_true", help="Also compute Pixel-AUROC and AUPRO@0.3 if masks exist.")
    ap.add_argument("--device", type=str, default=None, help="Compute device (e.g., cuda:0 or cpu).")
    ap.add_argument("--output-json", type=Path, default=None, help="Optional path to save evaluation summary JSON.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    enable_fast_cuda()
    device = resolve_device(args.device)
    cfg = OSRConfig()

    train_paths, test_samples = discover_station_files(args.data_root, args.category, bank_limit=args.bank_limit)
    print(
        f"[station] category={args.category} train_n={len(train_paths)} "
        f"test_n={len(test_samples)} backbone={args.backbone} device={device}",
        flush=True,
    )

    backbone = build_backbone(args.backbone, device=device, weights_path=args.weights, repo_dir=args.repo_dir)
    bank_feats, (gh, gw) = extract_image_features(
        backbone, train_paths, resolution=args.res, batch_size=args.batch_size
    )
    test_feats, _ = extract_image_features(
        backbone, [s.image_path for s in test_samples], resolution=args.res, batch_size=args.batch_size
    )
    labels = np.asarray([int(s.is_anomalous) for s in test_samples], dtype=int)

    t0 = time.perf_counter()
    src_cache = build_source_cache(bank_feats, gh, gw, k_calib=args.k, config=cfg, device=device)
    src_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[commissioning] grid={gh}x{gw} dim={bank_feats.shape[-1]} init_ms={src_ms:.1f}", flush=True)

    records: list[dict] = []
    envelopes = ("identity", "osr_sub_trans", "osr_tri_cert", "osr_tri", "osr_dual")

    for nb in args.nb_list:
        for seed in args.seeds:
            calib_f, eval_f, eval_y, eval_idx = sample_exclude_calib_split(
                test_feats, labels, k_calib=args.k, n_bad=nb, seed=seed
            )
            t_fit = time.perf_counter()
            model = OrthSubspaceRiskOT(
                bank_feats, calib_f, gh, gw, config=cfg, device=device, source_cache=src_cache
            )
            fit_ms = (time.perf_counter() - t_fit) * 1000.0

            t_inf = time.perf_counter()
            maps = model.score_maps(eval_f, keys=envelopes)
            inf_ms_per_img = (time.perf_counter() - t_inf) * 1000.0 / max(1, len(eval_f))

            k_top = max(1, int(eval_f.shape[1] * cfg.top_frac))
            img_auroc: dict[str, float] = {}
            for name in envelopes:
                part = np.partition(maps[name], -k_top, axis=1)[:, -k_top:]
                scores = part.mean(axis=1)
                au, _ = image_auroc_ap(eval_y, scores)
                img_auroc[name] = au

            rec: dict = {
                "category": args.category,
                "backbone": args.backbone,
                "k": args.k,
                "n_bad": nb,
                "f_c": nb / args.k,
                "seed": seed,
                "n_eval": int(len(eval_y)),
                "fit_ms": round(fit_ms, 2),
                "ms_per_img": round(inf_ms_per_img, 3),
                "image_auroc": {k: round(v, 5) for k, v in img_auroc.items()},
                "delta_auroc": {
                    k: round(v - img_auroc["identity"], 5) for k, v in img_auroc.items() if k != "identity"
                },
                "diagnostics": {k: round(v, 4) for k, v in model.diagnostics().items()},
            }

            if args.eval_pixel:
                eval_samples = [test_samples[int(idx)] for idx in eval_idx]
                if any(s.mask_path is not None for s in eval_samples):
                    out_hw = (args.res, args.res)
                    gt_masks = np.stack([load_binary_mask(s.mask_path, out_hw) for s in eval_samples], axis=0)
                    pix_metrics = {}
                    for name in ("identity", "osr_tri", "osr_dual"):
                        up = upsample_anomaly_maps(maps[name], (gh, gw), out_hw, smooth_sigma=cfg.pixel_smooth_sigma)
                        p_au, pro = pixel_auroc_aupro(gt_masks, up)
                        pix_metrics[name] = {"pixel_auroc": round(p_au, 5), "aupro_03": round(pro, 5)}
                    rec["pixel"] = pix_metrics

            records.append(rec)
            print(
                f"  fc={nb/args.k:.3f} seed={seed} | ID={img_auroc['identity']:.4f} "
                f"OSR-Tri={img_auroc['osr_tri']:.4f} ({img_auroc['osr_tri']-img_auroc['identity']:+.4f}) "
                f"OSR-Dual={img_auroc['osr_dual']:.4f} ({img_auroc['osr_dual']-img_auroc['identity']:+.4f}) "
                f"| t_orth={model.t_orth:.2f} r_trans={model.r_trans:.3f} ({inf_ms_per_img:.2f} ms/img)",
                flush=True,
            )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"[saved] {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
