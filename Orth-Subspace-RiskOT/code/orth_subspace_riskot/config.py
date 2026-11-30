"""Fixed zero-switch hyperparameter configuration for Orth-Subspace-RiskOT.

All defaults match Table S1 of the IEEE OJIES manuscript and Supplementary Material.
No dataset-specific flags or backbone-specific overrides are used.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OSRConfig:
    """Immutable hyperparameter bundle for Orth-Subspace-RiskOT."""

    # Offline null calibration
    n_null: int = 16
    seed: int = 0

    # Pillar 1 & 2: Subspace ranks and material atlas
    rank: int = 64
    proto_count: int = 256
    proto_rank: int = 16
    atlas_k: int = 4
    atlas_temp: float = 0.10

    # Pillar 3: Robust Student-t IRLS covariance & bi-Lipschitz spectral clipping
    student_nu: float = 5.0
    shrink: float = 0.05
    atlas_shrink: float = 0.08
    gmin: float = 0.70
    gmax: float = 2.50
    atlas_gmin: float = 0.75
    atlas_gmax: float = 2.20
    use_proto_salr: bool = True

    # Pillar 4: Floor-centered closed-loop hierarchical risk manifold
    beta_maj: float = 2.0
    beta_spike: float = 3.0
    tau_src_q: float = 0.88
    gate_dead: float = 0.10
    gate_span: float = 0.70

    # Anomaly pooling & pixel localization
    top_frac: float = 0.01
    pixel_smooth_sigma: float = 4.0

    # Streaming tiling parameters for zero-OOM execution
    nn_query_chunk: int = 2048
    nn_bank_chunk: int = 32768
