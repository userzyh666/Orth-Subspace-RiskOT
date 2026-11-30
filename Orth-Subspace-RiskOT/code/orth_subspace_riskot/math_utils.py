"""Core numerical, geometric, and streaming-memory primitives for Orth-Subspace-RiskOT."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve target compute device, falling back gracefully to CPU."""
    if device is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def resolve_bank_dtype(device: torch.device, bank_dtype: torch.dtype | None = None) -> torch.dtype:
    """Use bfloat16 on CUDA for compact streaming memory and float32 on CPU."""
    if bank_dtype is not None:
        return bank_dtype
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def enable_fast_cuda() -> None:
    """Enable TF32 matmul acceleration on Ampere/Ada/Hopper CUDA GPUs."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Project vectors onto the unit hypersphere S^{D-1}."""
    return F.normalize(x, dim=-1)


def mad_zscore(v: torch.Tensor) -> torch.Tensor:
    """Compute robust within-image MAD z-score."""
    med = v.median()
    mad = (v - med).abs().median()
    return (v - med) / (1.4826 * mad + 1e-4)


def _sym(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.transpose(-1, -2))


def eigh_safe(
    mat: torch.Tensor,
    jitter_tries: tuple[float, ...] = (0.0, 1e-8, 1e-6, 1e-4, 1e-2),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically guarded symmetric eigendecomposition with progressive ridge jitter."""
    dim = mat.shape[-1]
    eye = torch.eye(dim, device=mat.device, dtype=mat.dtype)
    scale = torch.diagonal(mat, dim1=-2, dim2=-1).mean(-1, keepdim=True).clamp_min(1e-12)
    for eps in jitter_tries:
        try:
            eigvals, eigvecs = torch.linalg.eigh(_sym(mat + eps * scale.unsqueeze(-1) * eye))
            if torch.isfinite(eigvals).all() and torch.isfinite(eigvecs).all():
                return eigvals.clamp_min(0.0), eigvecs
        except RuntimeError:
            continue
    eigvals = torch.diagonal(mat, dim1=-2, dim2=-1).clamp_min(1e-12)
    eigvecs = eye.expand_as(mat).clone()
    return eigvals, eigvecs


def psd_power(mat: torch.Tensor, power: float) -> torch.Tensor:
    """Compute symmetric PSD matrix power S^p with eigenvalue floor."""
    tr = torch.diagonal(mat).mean().clamp_min(1e-12)
    reg = _sym(mat + 1e-9 * tr * torch.eye(mat.shape[-1], device=mat.device, dtype=mat.dtype))
    eigvals, eigvecs = eigh_safe(reg)
    eigvals = eigvals.clamp_min(max(1e-10, float(eigvals.max()) * 1e-10))
    return _sym((eigvecs * eigvals.pow(power).unsqueeze(0)) @ eigvecs.t())


def robust_student_t_gaussian(
    x: torch.Tensor,
    shrink: float = 0.05,
    nu: float = 5.0,
    iters: int = 3,
    w0: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit IRLS Student-t robust Gaussian with Ledoit-Wolf trace shrinkage."""
    n_samples, dim = x.shape
    eye = torch.eye(dim, device=x.device, dtype=x.dtype)
    if w0 is not None:
        w = w0.to(device=x.device, dtype=x.dtype).clamp_min(0.0)
        w = w / w.sum().clamp_min(1e-12)
        mu = (w[:, None] * x).sum(dim=0)
        xc = x - mu
        cov = _sym((xc * w[:, None]).t() @ xc)
    else:
        mu = x.mean(dim=0)
        xc = x - mu
        cov = _sym(xc.t() @ xc / max(1, n_samples))
    tr = torch.diagonal(cov).mean().clamp_min(1e-12)
    sigma = cov + shrink * tr * eye

    for _ in range(iters):
        eigvals, eigvecs = eigh_safe(sigma)
        eigvals = eigvals.clamp_min(max(1e-10, float(eigvals.max()) * 1e-8))
        whitened = ((x - mu) @ eigvecs) * eigvals.rsqrt()
        mahal_sq = whitened.pow(2).sum(dim=1)
        wt = (nu + dim) / (nu + mahal_sq.clamp_max(1e10))
        if w0 is not None:
            wt = wt * w0.to(device=x.device, dtype=x.dtype).clamp_min(0.0)
        wt = torch.nan_to_num(wt, nan=0.0, posinf=0.0).clamp_min(0.0)
        sw = wt.sum()
        if not torch.isfinite(sw) or float(sw) <= 1e-9:
            break
        w = wt / sw
        mu = (w[:, None] * x).sum(dim=0)
        xc = x - mu
        cov = _sym((xc * w[:, None]).t() @ xc)
        tr = torch.diagonal(cov).mean().clamp_min(1e-12)
        sigma = cov + shrink * tr * eye
        if not torch.isfinite(sigma).all():
            break
    return mu, _sym(sigma)


def bures_wasserstein_map(sigma_s: torch.Tensor, sigma_t: torch.Tensor) -> torch.Tensor:
    """Symmetric Bures-Wasserstein Monge linear map transporting Sigma_t -> Sigma_s."""
    s_half = psd_power(sigma_s, 0.5)
    mid = _sym(s_half @ sigma_t @ s_half)
    return _sym(s_half @ psd_power(mid, -0.5) @ s_half)


def bures_wasserstein_distance(
    mu_a: torch.Tensor,
    sigma_a: torch.Tensor,
    mu_b: torch.Tensor,
    sigma_b: torch.Tensor,
) -> float:
    """Exact Bures-Wasserstein distance between two Gaussians N(mu_a, Sigma_a) and N(mu_b, Sigma_b)."""
    b_half = psd_power(sigma_b, 0.5)
    cross = _sym(b_half @ sigma_a @ b_half)
    eigvals = eigh_safe(cross)[0].clamp_min(0.0)
    tr_cross = eigvals.sqrt().sum()
    sq_dist = (
        (mu_a - mu_b).pow(2).sum()
        + torch.diagonal(sigma_a).sum()
        + torch.diagonal(sigma_b).sum()
        - 2.0 * tr_cross
    )
    return float(sq_dist.clamp_min(0.0).sqrt())


def spectral_clip(mat: torch.Tensor, gmin: float, gmax: float) -> torch.Tensor:
    """Clamp eigenvalues of a symmetric PSD operator to [gmin, gmax] for bi-Lipschitz stability."""
    eigvals, eigvecs = eigh_safe(mat)
    return _sym((eigvecs * eigvals.clamp(gmin, gmax).unsqueeze(0)) @ eigvecs.t())


def cosine_kmeans(
    x_unit: torch.Tensor,
    num_clusters: int,
    iters: int = 10,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic unit-sphere cosine k-means clustering."""
    n_pts = x_unit.shape[0]
    k_eff = min(max(1, num_clusters), n_pts)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    init_idx = torch.randperm(n_pts, generator=gen)[:k_eff].to(x_unit.device)
    centroids = x_unit[init_idx].clone()
    for _ in range(iters):
        assign = (x_unit @ centroids.t()).argmax(dim=1)
        for ci in range(k_eff):
            mask = assign == ci
            if int(mask.sum()) > 16:
                centroids[ci] = l2_normalize(x_unit[mask].mean(dim=0, keepdim=True))[0]
    return centroids


def img_relative_excess(lo_maj_2d: torch.Tensor) -> torch.Tensor:
    """Compute shift-invariant 50%-breakdown image-level LOIO relative excess."""
    k_frames, n_patches = lo_maj_2d.shape
    k_top = max(1, int(n_patches * 0.01))
    scores = torch.topk(lo_maj_2d, k_top, dim=1).values.mean(dim=1)
    n_base = max(1, (k_frames * 3) // 8)
    baseline = torch.sort(scores).values[:n_base].mean().clamp_min(1e-4)
    return ((scores - baseline) / baseline).clamp_min(0.0)


def _gaussian_kernel_2d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(2.5 * sigma)))
    axis = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g1d = torch.exp(-0.5 * (axis / sigma) ** 2)
    g1d = g1d / g1d.sum()
    return (g1d[:, None] * g1d[None, :]).contiguous()


def robust_spatial_smooth(
    delta: torch.Tensor,
    dcos: torch.Tensor,
    height: int,
    width: int,
    sigma: float,
    extra_w: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalized Huber + spike-trimmed 2D Gaussian low-pass filter with reflect padding."""
    n_patches, dim = delta.shape
    z = mad_zscore(dcos)
    weights = 1.0 / (1.0 + (z - 1.5).clamp_min(0.0).pow(2))
    if extra_w is not None:
        weights = weights * extra_w
    weights = weights.clamp_min(1e-3)

    kernel = _gaussian_kernel_2d(sigma, delta.device)
    rad = kernel.shape[0] // 2
    k1 = kernel.view(1, 1, kernel.shape[0], kernel.shape[1])
    w2d = weights.view(1, 1, height, width)
    denom = F.conv2d(F.pad(w2d, (rad, rad, rad, rad), mode="reflect"), k1).clamp_min(1e-6)
    x2d = (delta * weights.unsqueeze(1)).t().contiguous().view(dim, 1, height, width)
    num = F.conv2d(F.pad(x2d, (rad, rad, rad, rad), mode="reflect"), k1)
    return (num / denom).view(dim, n_patches).t().contiguous()


def tiled_cosine_nn(
    query: torch.Tensor,
    bank_t: torch.Tensor,
    query_chunk: int = 2048,
    bank_chunk: int = 32768,
    excl_lo: int = -1,
    excl_hi: int = -1,
) -> torch.Tensor:
    """Two-sided tiled exact cosine 1-NN distance against a transposed source bank."""
    qn = l2_normalize(query).to(bank_t.dtype)
    n_q = qn.shape[0]
    n_bank = bank_t.shape[1]
    if excl_lo >= 0 and (excl_hi - excl_lo) >= n_bank:
        raise ValueError("Excluded LOO slice covers the entire source bank.")
    out = torch.empty((n_q,), dtype=torch.float32, device=qn.device)
    for qs in range(0, n_q, query_chunk):
        qe = min(qs + query_chunk, n_q)
        best = torch.full((qe - qs,), -2.0, dtype=torch.float32, device=qn.device)
        for bs in range(0, n_bank, bank_chunk):
            be = min(bs + bank_chunk, n_bank)
            sim = (qn[qs:qe] @ bank_t[:, bs:be]).float()
            if excl_lo >= 0:
                ov_s, ov_e = max(bs, excl_lo), min(be, excl_hi)
                if ov_s < ov_e:
                    sim[:, ov_s - bs : ov_e - bs] = -2.0
            best = torch.maximum(best, sim.max(dim=1).values)
        out[qs:qe] = (1.0 - best).clamp_min(0.0)
    return out


def source_anchored_residual(
    q_unit: torch.Tensor,
    bank_t: torch.Tensor,
    query_chunk: int = 2048,
    bank_chunk: int = 32768,
    excl_lo: int = -1,
    excl_hi: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unit-sphere source-anchored residual delta = q - s* and 1-NN cosine distance in one pass."""
    n_q = q_unit.shape[0]
    n_bank = bank_t.shape[1]
    best_sim = torch.full((n_q,), -2.0, dtype=torch.float32, device=q_unit.device)
    best_idx = torch.zeros((n_q,), dtype=torch.long, device=q_unit.device)
    for qs in range(0, n_q, query_chunk):
        qe = min(qs + query_chunk, n_q)
        qb = q_unit[qs:qe].to(bank_t.dtype)
        bs_v, bi_v = best_sim[qs:qe], best_idx[qs:qe]
        for bs in range(0, n_bank, bank_chunk):
            be = min(bs + bank_chunk, n_bank)
            sim = (qb @ bank_t[:, bs:be]).float()
            if excl_lo >= 0 and bs < excl_hi and be > excl_lo:
                sim[:, max(0, excl_lo - bs) : min(be - bs, excl_hi - bs)] = -2.0
            ms, mi = sim.max(dim=1)
            upd = ms > bs_v
            bs_v = torch.where(upd, ms, bs_v)
            bi_v = torch.where(upd, mi + bs, bi_v)
        best_sim[qs:qe], best_idx[qs:qe] = bs_v, bi_v
    nn_feat = bank_t[:, best_idx].t().float()
    return q_unit - nn_feat, (1.0 - best_sim).clamp_min(0.0)


def proto_anchored_residual(
    q_unit: torch.Tensor,
    proto_unit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fast prototype-anchored unit-sphere residual against J frozen source prototypes."""
    sim = q_unit @ proto_unit.t()
    ms, mi = sim.max(dim=1)
    return q_unit - proto_unit[mi], (1.0 - ms).clamp_min(0.0)
