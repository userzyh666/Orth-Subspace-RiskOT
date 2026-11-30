"""Automated verification suite for theoretical & zero-leakage guarantees of Orth-Subspace-RiskOT.

Verifies:
  1. Theorem 1: Bit-exact zero-shift identity preservation (d_Tri == d_id when t_orth <= delta_0).
  2. Theorem 2: 50%-breakdown contamination screening (4/8 defective calibration frames flagged).
  3. Proposition 1: Exact Euclidean isometry on the orthogonal defect complement V_shift^perp.
  4. Zero-Leakage Red-Line: Deterministic calibration + bit-exact single-image inference independence.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from orth_subspace_riskot import OSRConfig, OrthSubspaceRiskOT
from orth_subspace_riskot.datasets import sample_exclude_calib_split
from orth_subspace_riskot.math_utils import resolve_device
from orth_subspace_riskot.operator import build_source_cache
from run_demo import generate_synthetic_station


class TestOrthSubspaceRiskOTGuarantees(unittest.TestCase):
    """Formal unit tests validating core mathematical theorems and zero-leakage protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = resolve_device(None)
        cls.gh, cls.gw = 16, 16
        cls.cfg = OSRConfig(rank=16, proto_count=64, proto_rank=8, n_null=16, seed=0)

    def test_theorem1_zero_shift_bit_exact_identity(self) -> None:
        """Theorem 1: Under stationary zero-shift, t_orth <= delta_0 and d_Tri == d_id bit-identically."""
        bank, test_f, labels = generate_synthetic_station(
            seed=11, grid_h=self.gh, grid_w=self.gw, apply_shift=False
        )
        calib_f, eval_f, _, _ = sample_exclude_calib_split(test_f, labels, k_calib=8, n_bad=0, seed=11)
        src_cache = build_source_cache(bank, self.gh, self.gw, k_calib=8, config=self.cfg, device=self.device)
        model = OrthSubspaceRiskOT(
            bank, calib_f, self.gh, self.gw, config=self.cfg, device=self.device, source_cache=src_cache
        )
        self.assertLessEqual(
            model.t_orth,
            self.cfg.gate_dead,
            msg=f"Expected unbiased certificate t_orth <= {self.cfg.gate_dead} under H0, got {model.t_orth:.4f}",
        )
        self.assertEqual(model.shift_gate, 0.0)
        maps = model.score_maps(eval_f[:6], keys=("identity", "osr_tri", "osr_sub_trans"))
        np.testing.assert_array_equal(maps["identity"], maps["osr_tri"])
        np.testing.assert_array_equal(maps["identity"], maps["osr_sub_trans"])

    def test_theorem2_fifty_percent_contamination_screening(self) -> None:
        """Theorem 2: Under f_c=50% (4/8 defective frames), LOIO flags defective frames and protects clean ones."""
        bank, test_f, labels = generate_synthetic_station(
            seed=23, grid_h=self.gh, grid_w=self.gw, apply_shift=True
        )
        good_idx = np.where(labels == 0)[0]
        bad_idx = np.where(labels == 1)[0]
        calib_f = np.concatenate([test_f[good_idx[:4]], test_f[bad_idx[:4]]], axis=0)
        src_cache = build_source_cache(bank, self.gh, self.gw, k_calib=8, config=self.cfg, device=self.device)
        model = OrthSubspaceRiskOT(
            bank, calib_f, self.gh, self.gw, config=self.cfg, device=self.device, source_cache=src_cache
        )
        pi = model.pi_img.cpu().numpy()
        e_maj_max = model.e_maj_cal.max(dim=1).values.cpu().numpy()
        self.assertLess(float(pi[:4].max()), float(pi[4:].min()))
        self.assertGreater(float(e_maj_max[4:].min()), float(e_maj_max[:4].max()))
        self.assertGreater(float(e_maj_max[4:].min()), 0.0)

    def test_proposition1_defect_complement_isometry(self) -> None:
        """Proposition 1: P_perp (T_glob(q1) - T_glob(q2)) == P_perp (q1 - q2) to floating-point precision."""
        bank, test_f, labels = generate_synthetic_station(
            seed=7, grid_h=self.gh, grid_w=self.gw, apply_shift=True
        )
        calib_f, eval_f, _, _ = sample_exclude_calib_split(test_f, labels, k_calib=8, n_bad=4, seed=7)
        src_cache = build_source_cache(bank, self.gh, self.gw, k_calib=8, config=self.cfg, device=self.device)
        model = OrthSubspaceRiskOT(
            bank, calib_f, self.gh, self.gw, config=self.cfg, device=self.device, source_cache=src_cache
        )
        self.assertGreater(model.t_sub, 0.0, msg="Shift should activate global subspace transport.")

        u = model.u_shift
        eye_d = torch.eye(u.shape[0], device=u.device, dtype=u.dtype)
        p_perp = eye_d - u @ u.t()

        q1 = torch.as_tensor(eval_f[0], dtype=torch.float32, device=self.device)
        q2 = torch.as_tensor(eval_f[-1], dtype=torch.float32, device=self.device)
        lhs = (model.transport_global(q1) - model.transport_global(q2)) @ p_perp
        rhs = (q1 - q2) @ p_perp
        max_err = float((lhs - rhs).abs().max())
        self.assertLess(max_err, 1e-5, msg=f"Defect-complement isometry violated: max_err={max_err:.2e}")

    def test_zero_leakage_determinism_and_frame_independence(self) -> None:
        """Zero-Leakage Audit: identical inputs fit identical state; frame 0 score is invariant to batch size."""
        bank, test_f, labels = generate_synthetic_station(
            seed=19, grid_h=self.gh, grid_w=self.gw, apply_shift=True
        )
        calib_f, eval_f, _, _ = sample_exclude_calib_split(test_f, labels, k_calib=8, n_bad=4, seed=19)
        src_cache = build_source_cache(bank, self.gh, self.gw, k_calib=8, config=self.cfg, device=self.device)
        m1 = OrthSubspaceRiskOT(bank, calib_f, self.gh, self.gw, config=self.cfg, device=self.device, source_cache=src_cache)
        m2 = OrthSubspaceRiskOT(bank, calib_f, self.gh, self.gw, config=self.cfg, device=self.device, source_cache=src_cache)

        for attr in ("u_shift", "u_psalr", "a_r", "pi_img", "r_raw_half", "r_raw_full", "w_spike"):
            self.assertTrue(torch.equal(getattr(m1, attr), getattr(m2, attr)), msg=f"Non-deterministic {attr}")
        for attr in ("t_orth", "t_bw_src", "t_kimg_src", "t_smooth", "t_sub", "t_psalr_use", "r_trans"):
            self.assertEqual(getattr(m1, attr), getattr(m2, attr), msg=f"Non-deterministic {attr}")

        single = m1.score_maps(eval_f[:1])
        batched = m1.score_maps(eval_f[:8])
        for key in single:
            np.testing.assert_array_equal(
                single[key][0],
                batched[key][0],
                err_msg=f"Cross-test-image coupling detected in envelope '{key}'",
            )


if __name__ == "__main__":
    unittest.main()
