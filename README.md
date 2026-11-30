# Orth-Subspace-RiskOT

Official reference implementation for the IEEE Open Journal of the Industrial Electronics Society (IEEE OJIES) manuscript:

> **Orthogonal Subspace Risk-Certified Optimal Transport for Safe Test-Time Adaptation in Industrial Visual Inspection**  
> Yehui Zheng, Jiaming Gu, Li Yuxiang, Shu Gong\*, and Gao Tianjian  
> \*Corresponding author: Shu Gong (`gongshu@gdust.edu.cn`)

---

## 1. Overview

`Orth-Subspace-RiskOT` is a training-free, zero-switch test-time adaptation (TTA) front-end for safety-critical industrial visual inspection. Given a frozen commissioning memory bank $\mathcal{B}_S$ of defect-free parts and a small unlabeled target calibration batch $\mathcal{C}$ ($k=8$, potentially up to $50\%$ contaminated with defective parts), the framework decouples smooth low-rank domain drift from localized high-frequency surface defects via four pillars:

1. **Pillar 1 — Decoupled Unbiased Frozen Source-PCA Certification (`U_src`)**: Tests global and $K=4$ material-atlas Bures–Wasserstein displacement inside a frozen source PCA basis ($r=64$) to eliminate post-selection inference bias under stationary operation.
2. **Pillar 2 — Defect-Orthogonal Spatially Smooth Shift Subspace (`U_shift`)**: Applies scale-adaptive Huber + spike-trimmed 2D Gaussian low-pass filtering to source-anchored residuals to extract an orthonormal shift basis $U_{\mathrm{shift}}\in\mathbb{R}^{D\times 64}$ orthogonal to localized defects.
3. **Pillar 3 — Low-Rank Subspace-Atlas Transport & `Proto-SALR`**: Solves global and $K=4$ material-atlas bi-Lipschitz Bures–Wasserstein Monge maps strictly inside $\mathbb{R}^{64}$ (preserving exact Euclidean isometry on $\mathcal{V}_{\mathrm{shift}}^\perp$), followed by fast per-image prototype-anchored exposure removal ($J=256$ frozen prototypes).
4. **Pillar 4 — Floor-Centered Closed-Loop Hierarchical Risk-OT**: Computes a parameter-free post-transport residual floor $r_{\mathrm{trans}}$ and $50\%$-breakdown image-to-patch unmasked risk certificates, outputting both `OSR-Tri` (default safety-first envelope) and `OSR-Dual` (uncapped high-sensitivity envelope) in one forward pass.

> **Release Policy:** In accordance with IEEE DataPort and Code Ocean archival guidelines, this archive contains **pure executable source code only**. No precomputed experimental CSVs, checkpoints, or benchmark datasets are included.

---

## 2. Repository Structure

```text
Orth-Subspace-RiskOT/
├── LICENSE                             # MIT License
├── README.md                           # Documentation & reproduction instructions
├── requirements.txt                    # Python dependencies
├── run.sh                              # Single-click Code Ocean verification script
└── code/
    ├── orth_subspace_riskot/
    │   ├── __init__.py                 # Public API exports
    │   ├── config.py                   # Fixed zero-switch hyperparameters (Table S1)
    │   ├── math_utils.py               # IRLS Student-t Gaussian, BW-OT, tiling NN, Huber smoothing
    │   ├── operator.py                 # Core OrthSubspaceRiskOT implementation (Algorithm 1)
    │   ├── backbones.py                # Frozen DINOv2, DINOv3, and WideResNet-50-2 extractors
    │   ├── datasets.py                 # Strict zero-leakage EXCLUDE-calib dataset loader
    │   └── metrics.py                  # Image AUROC/AP, Pixel AUROC, and AUPRO@0.3
    ├── scripts/
    │   ├── run_demo.py                 # Self-contained synthetic patch-grid benchmark (CPU/GPU)
    │   └── evaluate_station.py         # End-to-end CLI evaluation on industrial image datasets
    └── tests/
        └── test_guarantees.py          # Unit tests for Theorems 1-2, Proposition 1 & zero-leakage
```

---

## 3. Quick Start (Code Ocean / Local Verification)

### Installation

```bash
pip install -r requirements.txt
```

### One-Command Verification (`run.sh`)

Runs the automated mathematical guarantee test suite and the self-contained synthetic industrial benchmark (works on CPU or GPU with zero external downloads):

```bash
bash run.sh
```

The test suite verifies:
- **Theorem 1**: Bit-exact zero-shift identity preservation ($d_{\mathrm{Tri}}(q) \equiv d_{\mathrm{id}}(q)$ whenever $t_{\mathrm{orth}} \le \delta_0$).
- **Theorem 2**: $50\%$-breakdown contamination robustness ($4/8$ defective calibration images flagged via $\pi_i$ and penalized via $e_{\mathrm{maj}}$ while clean frames incur zero penalty).
- **Proposition 1**: Exact Euclidean isometry on the orthogonal defect complement $\mathcal{V}_{\mathrm{shift}}^\perp$.
- **Zero-Leakage Invariance**: Bit-exact determinism of calibration fitting and strict single-image inference independence across test batch sizes.

---

## 4. Running on Real Industrial Inspection Datasets

Prepare any standard industrial anomaly detection dataset (MVTec AD, MVTec AD 2, MVTec-Shift, VisA, or AeBAD) following the standard directory hierarchy:

```text
<DATA_ROOT>/
└── <CATEGORY>/
    ├── train/
    │   └── good/                # Defect-free commissioning reference images
    ├── test/
    │   ├── good/                # Nominal test images
    │   └── <defect_type>/       # Defective test images (one or more subfolders)
    └── ground_truth/            # Optional binary pixel masks for AUPRO@0.3
        └── <defect_type>/
```

### Example Evaluation Command

Evaluate a station with frozen DINOv2 ViT-S/14 (`dinov2_vits14`) or WideResNet-50-2 (`wrn50_2`) under strict `EXCLUDE-calib` splits ($k=8$, $f_c \in \{0.00, 0.375, 0.50\}$, $5$ seeds):

```bash
PYTHONPATH=code python3 code/scripts/evaluate_station.py \
    --data-root /path/to/mvtec_shift \
    --category bottle \
    --backbone dinov2_vits14 \
    --res 448 \
    --k 8 \
    --nb-list 0 3 4 \
    --seeds 0 1 2 3 4 \
    --device cuda:0
```

Add `--eval-pixel` to also compute Pixel-AUROC and AUPRO@0.3 whenever `ground_truth/` masks are present, and `--output-json results.json` to save evaluation metrics locally.

### Supported Frozen Backbones

| `--backbone` | Patch Stride | Feature Dim $D$ | Source |
| :--- | :---: | :---: | :--- |
| `dinov2_vits14` | 14 | 384 | `torch.hub` (`facebookresearch/dinov2`) or `--weights` |
| `dinov2_vitb14` | 14 | 768 | `torch.hub` (`facebookresearch/dinov2`) or `--weights` |
| `wrn50_2` | 8 | 1,536 | `torchvision.models.wide_resnet50_2` (`layer2`+`layer3`) |
| `dinov3_vitl16` | 16 | 1,024 | Local DINOv3 repo (`--repo-dir`) + `--weights` |

---

## 5. Citation

If you find this code useful in your research or industrial inspection systems, please cite:

```bibtex
@article{zheng2026orthsubspaceriskot,
  author  = {Zheng, Yehui and Gu, Jiaming and Li, Yuxiang and Gong, Shu and Gao, Tianjian},
  title   = {Orthogonal Subspace Risk-Certified Optimal Transport for Safe Test-Time Adaptation in Industrial Visual Inspection},
  journal = {IEEE Open Journal of the Industrial Electronics Society},
  year    = {2026},
  note    = {Under review}
}
```
