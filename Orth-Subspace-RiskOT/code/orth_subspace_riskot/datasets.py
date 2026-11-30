"""Strict zero-leakage EXCLUDE-calib dataset loading and split utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class TestSample:
    """Metadata for a single industrial inspection test image."""

    image_path: Path
    defect_type: str
    is_anomalous: bool
    mask_path: Optional[Path] = None


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _find_mask(gt_root: Path, defect_type: str, stem: str) -> Optional[Path]:
    if not gt_root.is_dir():
        return None
    sub = gt_root / defect_type
    if not sub.is_dir():
        return None
    for candidate in (f"{stem}_mask.png", f"{stem}.png", f"{stem}_mask.tif", f"{stem}.tif"):
        path = sub / candidate
        if path.is_file():
            return path
    return None


def discover_station_files(
    data_root: Path,
    category: str,
    bank_limit: int = 128,
) -> tuple[list[Path], list[TestSample]]:
    """Discover commissioning normal images and labeled test images for an inspection station."""
    cat_dir = Path(data_root) / category
    train_dir = cat_dir / "train" / "good"
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training nominal directory not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    train_paths = _list_images(train_dir)[:bank_limit]
    if not train_paths:
        raise FileNotFoundError(f"No reference images found under {train_dir}")

    samples: list[TestSample] = []
    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect = defect_dir.name
        is_anom = defect.lower() not in ("good", "normal")
        for img_path in _list_images(defect_dir):
            mask_path = _find_mask(gt_dir, defect, img_path.stem) if is_anom else None
            samples.append(
                TestSample(
                    image_path=img_path,
                    defect_type=defect,
                    is_anomalous=is_anom,
                    mask_path=mask_path,
                )
            )
    if not samples:
        raise FileNotFoundError(f"No test images found under {test_dir}")
    return train_paths, samples


def load_binary_mask(mask_path: Optional[Path], target_size: tuple[int, int]) -> np.ndarray:
    """Load ground-truth pixel mask resized to (H_out, W_out) with nearest interpolation."""
    h_out, w_out = target_size
    if mask_path is None or not mask_path.is_file():
        return np.zeros((h_out, w_out), dtype=np.uint8)
    with Image.open(mask_path) as m:
        arr = np.asarray(m.convert("L").resize((w_out, h_out), Image.Resampling.NEAREST))
    return (arr > 127).astype(np.uint8)


def sample_exclude_calib_split(
    test_features: np.ndarray,
    labels: np.ndarray,
    k_calib: int = 8,
    n_bad: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a strict zero-leakage EXCLUDE-calib split."""
    if n_bad < 0 or n_bad > k_calib:
        raise ValueError(f"n_bad={n_bad} must satisfy 0 <= n_bad <= k_calib={k_calib}.")

    rng = np.random.default_rng(seed)
    good_idx = np.where(labels == 0)[0]
    bad_idx = np.where(labels == 1)[0]
    n_good = k_calib - n_bad

    if len(good_idx) <= n_good:
        raise ValueError(f"Need >{n_good} good test images for EXCLUDE-calib split; found {len(good_idx)}.")
    if n_bad > 0 and len(bad_idx) <= n_bad:
        raise ValueError(f"Need >{n_bad} anomalous test images for EXCLUDE-calib split; found {len(bad_idx)}.")

    pick_good = rng.choice(good_idx, size=n_good, replace=False) if n_good > 0 else np.empty((0,), dtype=int)
    pick_bad = rng.choice(bad_idx, size=n_bad, replace=False) if n_bad > 0 else np.empty((0,), dtype=int)
    calib_idx = np.concatenate([pick_good, pick_bad])
    rng.shuffle(calib_idx)

    mask = np.ones(len(labels), dtype=bool)
    mask[calib_idx] = False
    eval_idx = np.where(mask)[0]
    return test_features[calib_idx], test_features[eval_idx], labels[eval_idx], eval_idx
