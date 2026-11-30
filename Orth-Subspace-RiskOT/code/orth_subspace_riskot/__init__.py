"""Orthogonal Subspace Risk-Certified Optimal Transport (Orth-Subspace-RiskOT).

A training-free, zero-switch test-time adaptation front-end for safety-critical
industrial visual inspection.
"""
from __future__ import annotations

from .config import OSRConfig
from .operator import OrthSubspaceRiskOT, SourceCommissioningCache

__all__ = [
    "OSRConfig",
    "OrthSubspaceRiskOT",
    "SourceCommissioningCache",
]
__version__ = "1.0.0"
