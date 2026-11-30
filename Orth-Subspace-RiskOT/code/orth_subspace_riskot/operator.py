"""Core Orth-Subspace-RiskOT operator (Algorithm 1 & Eqs. 1-21).

Implements all four decoupled pillars in a single zero-switch, streaming-memory operator:
  - Pillar 1: Decoupled unbiased frozen source-PCA shift certification (U_src).
  - Pillar 2: Defect-orthogonal spatially smooth shift subspace decomposition (U_shift).
  - Pillar 3: Low-rank R^r global + K=4 material-atlas bi-Lipschitz BW-OT & Proto-SALR.
  - Pillar 4: Floor-centered closed-loop hierarchical Risk-OT returning OSR-Tri & OSR-Dual.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch

from .config import OSRConfig
from .math_utils import (
    bures_wasserstein_distance,
    bures_wasserstein_map,
    cosine_kmeans,
    img_relative_excess,
    l2_normalize,
    mad_zscore,
    proto_anchored_residual,
    resolve_bank_dtype,
    resolve_device,
    robust_spatial_smooth,
    robust_student_t_gaussian,
    source_anchored_residual,
    spectral_clip,
    tiled_cosine_nn,
)


@dataclass
class SourceCommissioningCache:
    """Reusable offline source-only state cached across calibration batches.

    Built strictly from defect-free commissioning bank B_S without touching any target data.
    """

    bank_t: torch.Tensor
    source_pool: torch.Tensor
    null_batches: list[torch.Tensor]
    tau_src: float
    src_q75: float
    tau_maj: float
    tau_z: float
    tau_img: float
    proto_u: torch.Tensor
    atlas_centroids: torch.Tensor
    source_atlas_posteriors: torch.Tensor
    u_src: torch.Tensor
    mu_s_src: torch.Tensor
    sigma_s_src: torch.Tensor
    tau_null_src: float
    src_cluster_cert: list[Optional[tuple[torch.Tensor, torch.Tensor, float]]]
    e_sub_q75: float
    e_psalr_null: float


def _loio_sorted_distances(
    batch_3d: torch.Tensor,
    bank_dtype: torch.dtype,
    query_chunk: int = 2048,
) -> torch.Tensor:
    """Compute sorted leave-one-image-out (LOIO) patch cosine distances inside a k-frame batch."""
    k_frames, n_patches, _ = batch_3d.shape
    xn = [l2_normalize(batch_3d[j]).to(bank_dtype) for j in range(k_frames)]
    out = torch.empty((k_frames, n_patches, k_frames - 1), dtype=torch.float32, device=batch_3d.device)
    for i in range(k_frames):
        qi = xn[i]
        col = 0
        for j in range(k_frames):
            if j == i:
                continue
            best = torch.empty((n_patches,), dtype=torch.float32, device=batch_3d.device)
            xt = xn[j].t()
            for qs in range(0, n_patches, query_chunk):
                qe = min(qs + query_chunk, n_patches)
                best[qs:qe] = (1.0 - (qi[qs:qe] @ xt).max(dim=1).values.float()).clamp_min(0.0)
            out[i, :, col] = best
            col += 1
    return torch.sort(out, dim=-1).values


def build_source_cache(
    bank_3d: np.ndarray,
    height: int,
    width: int,
    k_calib: int = 8,
    config: Optional[OSRConfig] = None,
    device: str | torch.device | None = None,
    bank_dtype: torch.dtype | None = None,
) -> SourceCommissioningCache:
    """Run offline commissioning once per station using defect-free source images only."""
    cfg = config or OSRConfig()
    dev = resolve_device(device)
    b_dtype = resolve_bank_dtype(dev, bank_dtype)
    n_bank, n_patches, dim = bank_3d.shape
    if height * width != n_patches:
        raise ValueError(f"Grid mismatch: H*W={height}*{width} != C={n_patches}")

    rng = np.random.default_rng(cfg.seed)
    scale = max(1.0, min(height, width) / 32.0)
    sigma_sub = 1.5 * scale
    sigma_salr = 4.0 * scale
    m_maj = min(max(1, k_calib - 2), k_calib // 2) + 1
    m_z = min(3, max(1, k_calib - 1))

    # 1. Preallocate single-copy transposed unit-sphere memory bank
    bank_t = torch.empty((dim, n_bank * n_patches), dtype=b_dtype, device=dev)
    step_b = max(1, min(16, cfg.nn_bank_chunk // max(1, n_patches)))
    for i in range(0, n_bank, step_b):
        ie = min(i + step_b, n_bank)
        blk = torch.as_tensor(bank_3d[i:ie], dtype=torch.float32, device=dev).reshape(-1, dim)
        bank_t[:, i * n_patches : ie * n_patches] = l2_normalize(blk).to(b_dtype).t()

    # 2. Stratified source patch pool and exchangeable k-frame null batches
    sub_imgs = rng.choice(n_bank, min(n_bank, 32), replace=False)
    xs_np = bank_3d[sub_imgs].reshape(-1, dim)
    if xs_np.shape[0] > 16384:
        xs_np = xs_np[rng.choice(xs_np.shape[0], 16384, replace=False)]
    source_pool = torch.as_tensor(xs_np, dtype=torch.float32, device=dev)

    null_batches: list[torch.Tensor] = []
    for _ in range(cfg.n_null):
        sn = bank_3d[rng.choice(n_bank, min(k_calib, n_bank), replace=False)].reshape(-1, dim)
        if sn.shape[0] > 4096:
            sn = sn[:: max(1, sn.shape[0] // 4096)]
        null_batches.append(torch.as_tensor(sn, dtype=torch.float32, device=dev))

    # 3. Exact leave-one-image-out (LOO) source distance quantiles tau_src & Q_0.75
    pick = rng.choice(n_bank, min(16, n_bank), replace=False)
    pidx = rng.choice(n_patches, min(512, n_patches), replace=False)
    d_src_list = []
    for j in pick:
        qj = torch.as_tensor(bank_3d[j, pidx, :], dtype=torch.float32, device=dev)
        if n_bank > 1:
            dj = tiled_cosine_nn(
                qj, bank_t, cfg.nn_query_chunk, cfg.nn_bank_chunk,
                excl_lo=int(j) * n_patches, excl_hi=(int(j) + 1) * n_patches,
            )
        else:
            dj = tiled_cosine_nn(qj, bank_t, cfg.nn_query_chunk, cfg.nn_bank_chunk)
        d_src_list.append(dj)
    d_loo_all = torch.cat(d_src_list)
    tau_src = float(torch.quantile(d_loo_all, cfg.tau_src_q))
    src_q75 = float(torch.quantile(d_loo_all, 0.75))

    # 4. Offline LOIO null thresholds (tau_maj, tau_z, tau_img) across 6 random k-frame draws
    m_maj_idx = min(m_maj - 1, max(0, k_calib - 2))
    m_z_idx = min(m_z - 1, max(0, k_calib - 2))
    tm_list, tz_list, ex_img_list = [], [], []
    for bi in range(6):
        idx_k = rng.choice(n_bank, min(k_calib, n_bank), replace=False)
        sub3 = torch.as_tensor(bank_3d[idx_k], dtype=torch.float32, device=dev)
        ke = sub3.shape[0]
        lo_s = _loio_sorted_distances(sub3, b_dtype, cfg.nn_query_chunk)
        lm_s = lo_s[:, :, min(m_maj_idx, lo_s.shape[-1] - 1)]
        ex_img_list.append(img_relative_excess(lm_s))
        if bi < 2:
            lz_s = lo_s[:, :, min(m_z_idx, lo_s.shape[-1] - 1)]
            tm_list.append(float(torch.quantile(lm_s.reshape(-1), 0.60)))
            d_loc = torch.stack(
                [
                    tiled_cosine_nn(
                        sub3[i], bank_t, cfg.nn_query_chunk, cfg.nn_bank_chunk,
                        excl_lo=int(idx_k[i]) * n_patches, excl_hi=(int(idx_k[i]) + 1) * n_patches,
                    )
                    if n_bank > 1
                    else lo_s[i, :, 0]
                    for i in range(ke)
                ],
                dim=0,
            )
            zb = torch.cat([torch.minimum(mad_zscore(d_loc[i]), mad_zscore(lz_s[i])) for i in range(ke)])
            tz_list.append(float(torch.quantile(zb, 0.98)))
    tau_maj = float(np.median(tm_list))
    tau_z = float(np.median(tz_list))
    tau_img = float(torch.quantile(torch.cat(ex_img_list), 0.95).clamp_min(0.05))

    # 5. Frozen J prototypes, K material-atlas centroids, and frozen source PCA basis U_src
    xp = source_pool[:: max(1, source_pool.shape[0] // 8192)]
    j_eff = min(cfg.proto_count, max(32, xp.shape[0] // 16))
    s_cen = cosine_kmeans(l2_normalize(xp.detach()), j_eff, iters=6, seed=0)
    p_sp = torch.softmax((l2_normalize(xp) @ s_cen.t()) / 0.08, dim=1)
    ws = p_sp.sum(dim=0)
    valid = ws > 2.0
    if int(valid.sum()) >= 16:
        proto_u = l2_normalize((p_sp[:, valid].t() @ xp) / ws[valid].unsqueeze(1))
    else:
        proto_u = s_cen
    atlas_centroids = cosine_kmeans(l2_normalize(source_pool.detach()), max(1, cfg.atlas_k), iters=10, seed=0)

    xp_centered = xp - xp.mean(dim=0, keepdim=True)
    _, _, vt_src = torch.linalg.svd(xp_centered, full_matrices=False)
    u_src = vt_src[: min(cfg.rank, vt_src.shape[0])].t().contiguous()

    zs_src = source_pool @ u_src
    mu_s_src, sigma_s_src = robust_student_t_gaussian(zs_src, shrink=cfg.shrink, nu=cfg.student_nu)
    ds_src_null = [
        bures_wasserstein_distance(
            *robust_student_t_gaussian(nb_t @ u_src, shrink=cfg.shrink, nu=cfg.student_nu, iters=2),
            mu_s_src,
            sigma_s_src,
        )
        for nb_t in null_batches
    ]
    tau_null_src = float(np.median(ds_src_null))

    p_s_all = torch.softmax((l2_normalize(source_pool) @ atlas_centroids.t()) / cfg.atlas_temp, dim=1)
    src_cluster_cert: list[Optional[tuple[torch.Tensor, torch.Tensor, float]]] = []
    if cfg.atlas_k > 1:
        for ki in range(atlas_centroids.shape[0]):
            ws_k = p_s_all[:, ki]
            if float(ws_k.sum()) < 64.0:
                src_cluster_cert.append(None)
                continue
            msk, ssk = robust_student_t_gaussian(
                zs_src, shrink=cfg.atlas_shrink, nu=cfg.student_nu, iters=3, w0=ws_k
            )
            nk_vals = []
            for nb_t in null_batches:
                pn = torch.softmax((l2_normalize(nb_t) @ atlas_centroids.t()) / cfg.atlas_temp, dim=1)[:, ki]
                if float(pn.sum()) >= 120.0:
                    mj, sj = robust_student_t_gaussian(
                        nb_t @ u_src, shrink=cfg.atlas_shrink, nu=cfg.student_nu, iters=2, w0=pn
                    )
                    nk_vals.append(bures_wasserstein_distance(mj, sj, msk, ssk))
            tau_k_img = float(np.quantile(nk_vals, 0.65)) if len(nk_vals) >= 4 else 1e9
            src_cluster_cert.append((msk, ssk, tau_k_img))

    # 6. Offline LOO smooth residual energy null calibration
    e_sub_vals, e_ps_vals = [], []
    for j in rng.choice(n_bank, min(8, n_bank), replace=False):
        qj = l2_normalize(torch.as_tensor(bank_3d[j], dtype=torch.float32, device=dev))
        dj, dcos = source_anchored_residual(
            qj, bank_t, cfg.nn_query_chunk, cfg.nn_bank_chunk,
            excl_lo=int(j) * n_patches, excl_hi=(int(j) + 1) * n_patches,
        )
        sj = robust_spatial_smooth(dj, dcos, height, width, sigma=sigma_sub)
        e_sub_vals.append(float((sj ** 2).sum(dim=1).mean()))
        dp, dcp = proto_anchored_residual(qj, proto_u)
        sp = robust_spatial_smooth(dp, dcp, height, width, sigma=sigma_salr)
        e_ps_vals.append(float((sp ** 2).sum(dim=1).mean()))

    return SourceCommissioningCache(
        bank_t=bank_t,
        source_pool=source_pool,
        null_batches=null_batches[:12],
        tau_src=tau_src,
        src_q75=src_q75,
        tau_maj=tau_maj,
        tau_z=tau_z,
        tau_img=tau_img,
        proto_u=proto_u,
        atlas_centroids=atlas_centroids,
        source_atlas_posteriors=p_s_all,
        u_src=u_src,
        mu_s_src=mu_s_src,
        sigma_s_src=sigma_s_src,
        tau_null_src=tau_null_src,
        src_cluster_cert=src_cluster_cert,
        e_sub_q75=float(np.quantile(e_sub_vals, 0.75)),
        e_psalr_null=float(np.median(e_ps_vals)),
    )


class OrthSubspaceRiskOT:
    """Orthogonal Subspace Risk-Certified Optimal Transport front-end.

    Strict zero-leakage guarantee: all calibration parameters are fitted solely in
    ``__init__`` from (bank_3d, calib_3d). Subsequent calls to ``transport``,
    ``score_maps``, and ``score_images`` are strictly stateless and frame-independent.
    """

    ENVELOPE_KEYS = (
        "identity",
        "osr_sub_trans",
        "osr_tri_cert",
        "osr_tri",
        "osr_dual",
        "osr_dual_full",
    )

    def __init__(
        self,
        bank_3d: np.ndarray,
        calib_3d: np.ndarray,
        height: int,
        width: int,
        config: Optional[OSRConfig] = None,
        device: str | torch.device | None = None,
        source_cache: Optional[SourceCommissioningCache] = None,
        bank_dtype: torch.dtype | None = None,
    ) -> None:
        self.cfg = config or OSRConfig()
        self.device = resolve_device(device)
        self.bank_dtype = resolve_bank_dtype(self.device, bank_dtype)
        self.height = int(height)
        self.width = int(width)

        self.k, self.n_patches, self.dim = calib_3d.shape
        if self.height * self.width != self.n_patches:
            raise ValueError(f"Grid mismatch: H*W={self.height}*{self.width} != C={self.n_patches}")

        self.m_maj = min(max(1, self.k - 2), self.k // 2) + 1
        self.m_z = min(3, max(1, self.k - 1))

        scale = max(1.0, min(self.height, self.width) / 32.0)
        self.sigma_sub = 1.5 * scale
        self.sigma_salr = 4.0 * scale

        self.calib_3d = torch.as_tensor(calib_3d, dtype=torch.float32, device=self.device)
        self.calib_flat = self.calib_3d.reshape(-1, self.dim)

        # Offline source commissioning cache (built once per station if not supplied)
        if source_cache is None:
            source_cache = build_source_cache(
                bank_3d,
                self.height,
                self.width,
                k_calib=self.k,
                config=self.cfg,
                device=self.device,
                bank_dtype=self.bank_dtype,
            )
        self.source_cache = source_cache
        self.bank_t = source_cache.bank_t
        self.proto_u = source_cache.proto_u
        self.atlas_centroids = source_cache.atlas_centroids

        # Step 1: Calibration batch 50%-breakdown LOIO screening and spike weights
        lo_all = _loio_sorted_distances(self.calib_3d, self.bank_dtype, self.cfg.nn_query_chunk)
        lo_maj = lo_all[:, :, min(self.m_maj - 1, lo_all.shape[-1] - 1)]
        lo_z = lo_all[:, :, min(self.m_z - 1, lo_all.shape[-1] - 1)]
        ex_cal = img_relative_excess(lo_maj)
        self.pi_img = ((ex_cal - source_cache.tau_img) / max(source_cache.tau_img, 1e-4)).clamp(0.0, 1.0)
        self.clean_idx = torch.argsort(ex_cal)[: max(1, self.k // 2)]

        d_id_2d = torch.empty((self.k, self.n_patches), dtype=torch.float32, device=self.device)
        deltas_raw: list[torch.Tensor] = []
        for i in range(self.k):
            di, dcos = source_anchored_residual(
                l2_normalize(self.calib_3d[i]),
                self.bank_t,
                self.cfg.nn_query_chunk,
                self.cfg.nn_bank_chunk,
            )
            d_id_2d[i] = dcos
            deltas_raw.append(di)
        self.d_id_cal = d_id_2d.reshape(-1)

        w_sp_2d = torch.empty((self.k, self.n_patches), dtype=torch.float32, device=self.device)
        for i in range(self.k):
            zb = torch.minimum(mad_zscore(d_id_2d[i]), mad_zscore(lo_z[i]))
            w_sp_2d[i] = torch.exp(-2.0 * (zb - source_cache.tau_z).clamp_min(0.0))
        self.w_spike = w_sp_2d.reshape(-1)

        # Step 2 (Pillar 2): Defect-orthogonal smooth shift basis U_shift & exposure basis U_psalr
        sub_step = max(1, self.n_patches // 512)
        ps_step = max(1, self.n_patches // 256)
        res_sub_list, res_ps_list, e_sub_cal = [], [], []
        for i in range(self.k):
            si = robust_spatial_smooth(
                deltas_raw[i], d_id_2d[i], self.height, self.width, sigma=self.sigma_sub, extra_w=w_sp_2d[i]
            )
            e_sub_cal.append(float((si ** 2).sum(dim=1).mean()))
            res_sub_list.append(si[::sub_step])

            dp, dcp = proto_anchored_residual(l2_normalize(self.calib_3d[i]), self.proto_u)
            sp = robust_spatial_smooth(
                dp, dcp, self.height, self.width, sigma=self.sigma_salr, extra_w=w_sp_2d[i]
            )
            res_ps_list.append(sp[::ps_step])

        r_sub = torch.cat(res_sub_list, dim=0)
        r_ps = torch.cat(res_ps_list, dim=0)
        _, _, vt_sub = torch.linalg.svd(r_sub, full_matrices=False)
        r_eff = min(self.cfg.rank, vt_sub.shape[0])
        self.u_shift = vt_sub[:r_eff].t().contiguous()
        _, _, vt_ps = torch.linalg.svd(r_ps, full_matrices=False)
        self.u_psalr = vt_ps[: min(self.cfg.proto_rank, vt_ps.shape[0])].t().contiguous()

        e_clean_med = float(np.median([e_sub_cal[int(idx)] for idx in self.clean_idx.tolist()]))
        self.t_smooth = float(np.clip(1.0 - source_cache.e_sub_q75 / max(e_clean_med, 1e-12), 0.0, 1.0))
        e_cal_ps = float((r_ps ** 2).sum(dim=1).mean())
        t_psalr_raw = float(np.clip(1.0 - source_cache.e_psalr_null / max(e_cal_ps, 1e-12), 0.0, 1.0))

        # Step 3 (Pillar 1): Unbiased shift certification inside frozen source PCA basis U_src
        idx_cert = torch.arange(
            0, self.calib_flat.shape[0], max(1, self.calib_flat.shape[0] // 4096), dtype=torch.long
        )
        xc_cert = self.calib_flat[idx_cert]
        w_cert_sp = self.w_spike[idx_cert]
        zc_src = xc_cert @ source_cache.u_src
        mt_src, sigma_t_src = robust_student_t_gaussian(
            zc_src, shrink=self.cfg.shrink, nu=self.cfg.student_nu, iters=2, w0=w_cert_sp
        )
        d_bw_src = bures_wasserstein_distance(
            mt_src, sigma_t_src, source_cache.mu_s_src, source_cache.sigma_s_src
        )
        self.t_bw_src = float(
            np.clip(1.0 - (source_cache.tau_null_src / max(d_bw_src, 1e-12)) ** 2, 0.0, 1.0)
        )

        self.t_kimg_src = 0.0
        if self.cfg.atlas_k > 1 and source_cache.src_cluster_cert:
            p_c_cert = torch.softmax(
                (l2_normalize(xc_cert) @ self.atlas_centroids.t()) / self.cfg.atlas_temp, dim=1
            )
            for ki, info in enumerate(source_cache.src_cluster_cert):
                if info is None:
                    continue
                msk, ssk, tau_k_img = info
                wc_k = p_c_cert[:, ki] * w_cert_sp
                if float(wc_k.sum()) < 120.0:
                    continue
                mtk, stk = robust_student_t_gaussian(
                    zc_src, shrink=self.cfg.atlas_shrink, nu=self.cfg.student_nu, iters=2, w0=wc_k
                )
                dk = bures_wasserstein_distance(mtk, stk, msk, ssk)
                tk_i = float(np.clip(1.0 - (tau_k_img / max(dk, 1e-12)) ** 2, 0.0, 1.0))
                if tk_i > self.t_kimg_src:
                    self.t_kimg_src = tk_i

        self.t_orth = max(self.t_bw_src, self.t_kimg_src, self.t_smooth)
        self.shift_gate = float(np.clip((self.t_orth - self.cfg.gate_dead) / 0.25, 0.0, 1.0))
        self.t_psalr_use = (self.shift_gate * t_psalr_raw) if self.cfg.use_proto_salr else 0.0

        # Step 4 (Pillar 3): Low-rank R^r global + K-cluster bi-Lipschitz BW transport
        xs = source_cache.source_pool
        zs = xs @ self.u_shift
        self.mu_sr, self.sigma_sr = robust_student_t_gaussian(
            zs, shrink=self.cfg.shrink, nu=self.cfg.student_nu
        )
        ds_null_u = [
            bures_wasserstein_distance(
                *robust_student_t_gaussian(
                    nb_t @ self.u_shift, shrink=self.cfg.shrink, nu=self.cfg.student_nu, iters=2
                ),
                self.mu_sr,
                self.sigma_sr,
            )
            for nb_t in source_cache.null_batches
        ]
        tau_null_u = float(np.median(ds_null_u))

        idx_c = torch.arange(
            0, self.calib_flat.shape[0], max(1, self.calib_flat.shape[0] // 8192), dtype=torch.long
        )
        xc = self.calib_flat[idx_c]
        w_sp_c = self.w_spike[idx_c]
        zc = xc @ self.u_shift
        self.mu_tr, self.sigma_tr = robust_student_t_gaussian(
            zc, shrink=self.cfg.shrink, nu=self.cfg.student_nu, w0=w_sp_c
        )
        d_bw_u = bures_wasserstein_distance(self.mu_tr, self.sigma_tr, self.mu_sr, self.sigma_sr)
        t_bw_u = float(np.clip(1.0 - (tau_null_u / max(d_bw_u, 1e-12)) ** 2, 0.0, 1.0))
        self.t_sub = self.shift_gate * t_bw_u

        eye_r = torch.eye(r_eff, device=self.device)
        w_r = spectral_clip(bures_wasserstein_map(self.sigma_sr, self.sigma_tr), self.cfg.gmin, self.cfg.gmax)
        self.a_r = (1.0 - self.t_sub) * eye_r + self.t_sub * w_r

        self.ak_r: list[torch.Tensor] = []
        self.mu_skr: list[torch.Tensor] = []
        self.mu_tkr: list[torch.Tensor] = []
        self.tk_r: list[float] = []
        if self.cfg.atlas_k > 1 and self.shift_gate > 1e-6:
            p_s = source_cache.source_atlas_posteriors
            xc_g = self.transport_global(xc)
            p_c = torch.softmax((l2_normalize(xc_g) @ self.atlas_centroids.t()) / self.cfg.atlas_temp, dim=1)
            zc_g = xc_g @ self.u_shift
            for ki in range(self.atlas_centroids.shape[0]):
                ws_k = p_s[:, ki]
                wc_k = p_c[:, ki] * w_sp_c
                if float(ws_k.sum()) < 64.0 or float(wc_k.sum()) < 160.0:
                    self.mu_skr.append(self.mu_sr)
                    self.mu_tkr.append(self.mu_sr)
                    self.ak_r.append(eye_r)
                    self.tk_r.append(0.0)
                    continue
                msk, ssk = robust_student_t_gaussian(
                    zs, shrink=self.cfg.atlas_shrink, nu=self.cfg.student_nu, iters=3, w0=ws_k
                )
                mtk, stk = robust_student_t_gaussian(
                    zc_g, shrink=self.cfg.atlas_shrink, nu=self.cfg.student_nu, iters=3, w0=wc_k
                )
                nk_vals = []
                for nb_t in source_cache.null_batches[:6]:
                    pn = torch.softmax(
                        (l2_normalize(nb_t) @ self.atlas_centroids.t()) / self.cfg.atlas_temp, dim=1
                    )[:, ki]
                    if float(pn.sum()) >= 120.0:
                        mj, sj = robust_student_t_gaussian(
                            nb_t @ self.u_shift,
                            shrink=self.cfg.atlas_shrink,
                            nu=self.cfg.student_nu,
                            iters=2,
                            w0=pn,
                        )
                        nk_vals.append(bures_wasserstein_distance(mj, sj, msk, ssk))
                tau_k = float(np.median(nk_vals)) if nk_vals else 1e9
                dk = bures_wasserstein_distance(mtk, stk, msk, ssk)
                tk = self.shift_gate * float(np.clip(1.0 - (tau_k / max(dk, 1e-12)) ** 2, 0.0, 1.0))
                wk = spectral_clip(bures_wasserstein_map(ssk, stk), self.cfg.atlas_gmin, self.cfg.atlas_gmax)
                self.mu_skr.append(msk)
                self.mu_tkr.append(mtk)
                self.ak_r.append((1.0 - tk) * eye_r + tk * wk)
                self.tk_r.append(tk)

        # Step 5 (Pillar 4): Parameter-free post-transport residual floor & closed-loop hierarchical risk
        d_tr_c = torch.empty((self.k, self.n_patches), dtype=torch.float32, device=self.device)
        for i in range(self.k):
            d_tr_c[i] = tiled_cosine_nn(
                self.transport(self.calib_3d[i]),
                self.bank_t,
                self.cfg.nn_query_chunk,
                self.cfg.nn_bank_chunk,
            )
        self.r_trans = max(0.0, float(torch.median(d_tr_c[self.clean_idx])) - source_cache.src_q75)

        e_maj = self.cfg.beta_maj * (lo_maj - source_cache.tau_maj).clamp_min(0.0)
        self.e_maj_cal = e_maj.detach().clone()
        p_sp = torch.empty((self.k, self.n_patches), dtype=torch.float32, device=self.device)
        for i in range(self.k):
            zb = torch.minimum(mad_zscore(d_tr_c[i]), mad_zscore(lo_z[i]))
            madi = 1.4826 * (lo_z[i] - lo_z[i].median()).abs().median().clamp_min(1e-6)
            p_sp[i] = self.cfg.beta_spike * (zb - source_cache.tau_z).clamp_min(0.0) * madi

        def _build_raw_risk(eta: float) -> torch.Tensor:
            e_src = (d_tr_c - (source_cache.tau_src + eta * self.r_trans)).clamp_min(0.0)
            e_hier = (
                (1.0 - self.pi_img.unsqueeze(1)) * torch.minimum(e_src, e_maj)
                + self.pi_img.unsqueeze(1) * e_maj
            )
            return (e_hier + p_sp).reshape(-1)

        self.r_raw_half = _build_raw_risk(0.5)
        self.r_raw_full = _build_raw_risk(1.0)

    def transport_global(self, q: torch.Tensor) -> torch.Tensor:
        """Apply global R^r subspace Monge map (Eq. 12), leaving V_shift^perp strictly isometric."""
        if self.t_sub <= 0.0:
            return q
        z = q @ self.u_shift
        z_new = (z - self.mu_tr) @ self.a_r.t() + (1.0 - self.t_sub) * self.mu_tr + self.t_sub * self.mu_sr
        return q + (z_new - z) @ self.u_shift.t()

    def transport(self, q: torch.Tensor) -> torch.Tensor:
        """Apply full stateless single-image defect-orthogonal transport T_OSR (Eqs. 12-13)."""
        xg = self.transport_global(q)
        if self.tk_r:
            p = torch.softmax((l2_normalize(xg) @ self.atlas_centroids.t()) / self.cfg.atlas_temp, dim=1)
            z = xg @ self.u_shift
            dz = torch.zeros_like(z)
            for ki, tk in enumerate(self.tk_r):
                if tk > 0.0:
                    zk = (
                        (z - self.mu_tkr[ki]) @ self.ak_r[ki].t()
                        + (1.0 - tk) * self.mu_tkr[ki]
                        + tk * self.mu_skr[ki]
                    )
                    dz = dz + p[:, ki : ki + 1] * (zk - z)
            xg = xg + dz @ self.u_shift.t()
        qu = l2_normalize(xg)
        if self.t_psalr_use <= 0.02:
            return qu
        dp, dcp = proto_anchored_residual(qu, self.proto_u)
        sf = robust_spatial_smooth(dp, dcp, self.height, self.width, sigma=self.sigma_salr)
        proj = (sf @ self.u_psalr) @ self.u_psalr.t()
        return l2_normalize(qu - self.t_psalr_use * proj)

    @torch.inference_mode()
    def score_maps(
        self,
        feats_3d: np.ndarray,
        keys: Optional[Iterable[str]] = None,
    ) -> dict[str, np.ndarray]:
        """Compute per-patch anomaly maps (N, C) independently for each query image."""
        n_ev, n_patches, _ = feats_3d.shape
        need = set(keys) if keys is not None else set(self.ENVELOPE_KEYS)
        maps = {k: np.empty((n_ev, n_patches), dtype=np.float32) for k in self.ENVELOPE_KEYS if k in need}

        w_blend = float(math.sqrt(float(np.clip((self.t_orth - self.cfg.gate_dead) / self.cfg.gate_span, 0.0, 1.0))))
        w_cert = float(math.sqrt(float(np.clip((self.t_orth - self.cfg.gate_dead) / 0.90, 0.0, 1.0))))
        zero_shift_exact = self.t_orth <= self.cfg.gate_dead

        r_cert = (1.0 - w_cert) * self.d_id_cal + w_cert * self.r_raw_full
        r_full = (1.0 - w_blend) * self.d_id_cal + w_blend * self.r_raw_full
        r_half = (1.0 - w_blend) * self.d_id_cal + w_blend * self.r_raw_half
        r_list = [r_cert, r_full, r_half]

        need_risk = bool(need & {"osr_tri_cert", "osr_tri", "osr_dual", "osr_dual_full"})
        cal_t = (
            l2_normalize(self.calib_flat).to(self.bank_dtype).t().contiguous()
            if (need_risk and not zero_shift_exact)
            else None
        )

        for i in range(n_ev):
            q = torch.as_tensor(feats_3d[i], dtype=torch.float32, device=self.device)
            d_id = tiled_cosine_nn(q, self.bank_t, self.cfg.nn_query_chunk, self.cfg.nn_bank_chunk)
            if zero_shift_exact:
                d_id_np = d_id.cpu().numpy()
                for k in maps:
                    maps[k][i] = d_id_np
                continue

            d_tr = tiled_cosine_nn(
                self.transport(q), self.bank_t, self.cfg.nn_query_chunk, self.cfg.nn_bank_chunk
            )
            d_tr_fl = d_tr + self.r_trans

            if "identity" in need:
                maps["identity"][i] = d_id.cpu().numpy()
            if "osr_sub_trans" in need:
                maps["osr_sub_trans"][i] = d_tr.cpu().numpy()

            if need_risk and cal_t is not None:
                qn = l2_normalize(q).to(self.bank_dtype)
                rks = [torch.full((n_patches,), 1e9, dtype=torch.float32, device=self.device) for _ in r_list]
                n_cal = cal_t.shape[1]
                for qs in range(0, n_patches, 1024):
                    qe = min(qs + 1024, n_patches)
                    for cs in range(0, n_cal, 8192):
                        ce = min(cs + 8192, n_cal)
                        db = (1.0 - (qn[qs:qe] @ cal_t[:, cs:ce]).float()).clamp_min(0.0)
                        for ri, rv in enumerate(r_list):
                            rks[ri][qs:qe] = torch.minimum(rks[ri][qs:qe], (db + rv[cs:ce]).min(dim=1).values)
                d_min_id_tr = torch.minimum(d_id, d_tr_fl)
                if "osr_tri_cert" in need:
                    maps["osr_tri_cert"][i] = torch.minimum(d_min_id_tr, rks[0]).cpu().numpy()
                if "osr_tri" in need:
                    maps["osr_tri"][i] = torch.minimum(d_min_id_tr, rks[1]).cpu().numpy()
                if "osr_dual" in need:
                    maps["osr_dual"][i] = torch.minimum(d_tr_fl, rks[2]).cpu().numpy()
                if "osr_dual_full" in need:
                    maps["osr_dual_full"][i] = torch.minimum(d_tr_fl, rks[1]).cpu().numpy()

        return maps

    def score_images(
        self,
        feats_3d: np.ndarray,
        keys: Optional[Iterable[str]] = None,
        top_frac: Optional[float] = None,
    ) -> dict[str, np.ndarray]:
        """Pool per-patch anomaly maps via MeanTop_{1%} into image-level anomaly scores."""
        frac = self.cfg.top_frac if top_frac is None else float(top_frac)
        maps = self.score_maps(feats_3d, keys=keys)
        k_top = max(1, int(feats_3d.shape[1] * frac))
        out: dict[str, np.ndarray] = {}
        for name, m in maps.items():
            part = np.partition(m, -k_top, axis=1)[:, -k_top:]
            out[name] = part.mean(axis=1).astype(np.float64)
        return out

    def diagnostics(self) -> dict[str, float]:
        """Return scalar calibration diagnostics for logging and auditing."""
        return {
            "t_orth": float(self.t_orth),
            "t_bw_src": float(self.t_bw_src),
            "t_kimg_src": float(self.t_kimg_src),
            "t_smooth": float(self.t_smooth),
            "shift_gate": float(self.shift_gate),
            "t_sub": float(self.t_sub),
            "t_psalr": float(self.t_psalr_use),
            "r_trans": float(self.r_trans),
            "pi_img_mean": float(self.pi_img.mean()),
        }
