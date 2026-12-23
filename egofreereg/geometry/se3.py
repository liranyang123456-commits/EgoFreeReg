"""SE(3)/SO(3) utilities (exponential and logarithm maps), information matrices, and weighted Kabsch alignment."""
from __future__ import annotations
import numpy as np
import torch


def skew(v: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix."""
    O = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([O, -vz, vy], dim=-1)
    row1 = torch.stack([vz, O, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, O], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map: (..., 3) -> (..., 3, 3)."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True).unsqueeze(-1)  # (..., 1, 1)
    K = skew(omega)
    I = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(K.shape)
    small = theta < 1e-7
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    A = torch.where(small, 1.0 - (theta ** 2) / 6.0, torch.sin(theta_safe) / theta_safe)
    B = torch.where(small, 0.5 - (theta ** 2) / 24.0, (1.0 - torch.cos(theta_safe)) / (theta_safe ** 2))
    return I + A * K + B * (K @ K)


def so3_left_jacobian(omega: torch.Tensor) -> torch.Tensor:
    """Left Jacobian J_l of SO(3): (..., 3) -> (..., 3, 3)."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True).unsqueeze(-1)
    K = skew(omega)
    I = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(K.shape)
    small = theta < 1e-7
    ts = torch.where(small, torch.ones_like(theta), theta)
    C1 = torch.where(small, 0.5 - (theta ** 2) / 24.0, (1.0 - torch.cos(ts)) / (ts ** 2))
    C2 = torch.where(small, 1.0 / 6.0 - (theta ** 2) / 120.0, (ts - torch.sin(ts)) / (ts ** 3))
    return I + C1 * K + C2 * (K @ K)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """SE(3) exponential map: xi = [v(3), omega(3)] (..., 6) -> (..., 4, 4)."""
    v = xi[..., :3]
    omega = xi[..., 3:]
    R = so3_exp(omega)
    Jl = so3_left_jacobian(omega)
    t = (Jl @ v.unsqueeze(-1)).squeeze(-1)
    T = torch.zeros((*xi.shape[:-1], 4, 4), dtype=xi.dtype, device=xi.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map SO(3) -> so(3) vector (..., 3)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = torch.acos(cos_theta)  # (...)
    vee = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    small = theta < 1e-6
    ts = torch.where(small, torch.ones_like(theta), theta)
    scale = torch.where(small, torch.full_like(theta, 0.5), 0.5 * ts / torch.sin(ts))
    return scale.unsqueeze(-1) * vee


def se3_log(T: torch.Tensor) -> torch.Tensor:
    """SE(3) logarithm map: (..., 4, 4) -> (..., 6) [v(3), omega(3)]."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    omega = so3_log(R)
    Jl = so3_left_jacobian(omega)
    v = torch.linalg.solve(Jl, t.unsqueeze(-1)).squeeze(-1)
    return torch.cat([v, omega], dim=-1)


def se3_inv(T: torch.Tensor) -> torch.Tensor:
    """Exact analytical inverse of SE(3) matrix (..., 4, 4)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    T_inv = torch.zeros_like(T)
    T_inv[..., :3, :3] = Rt
    T_inv[..., :3, 3] = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    T_inv[..., 3, 3] = 1.0
    return T_inv


def transform_points(T: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply (4, 4) or (B, 4, 4) SE(3) matrix to (N, 3) or (B, N, 3) points."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    if pts.ndim == 2 and T.ndim == 2:
        return pts @ R.T + t.unsqueeze(0)
    return pts @ R.transpose(-1, -2) + t.unsqueeze(-2)


def project_so3(M: torch.Tensor) -> torch.Tensor:
    """Double-precision SVD polar projection onto SO(3)."""
    orig_dtype = M.dtype
    Md = M.to(torch.float64)
    U, _, Vh = torch.linalg.svd(Md)
    R = U @ Vh
    det = torch.linalg.det(R)
    fix = torch.eye(3, dtype=torch.float64, device=M.device).expand(R.shape).clone()
    fix[..., 2, 2] = torch.where(det < 0, -1.0, 1.0)
    R = U @ fix @ Vh
    return R.to(orig_dtype)


def weighted_kabsch(
    src: torch.Tensor,
    dst: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted Kabsch solver in float64 returning T (4, 4) mapping src -> dst."""
    orig_dtype = src.dtype
    X = src.to(torch.float64)
    Y = dst.to(torch.float64)
    N = X.shape[0]
    if N < 3:
        return torch.eye(4, dtype=orig_dtype, device=src.device)
    if weights is None:
        w = torch.ones((N, 1), dtype=torch.float64, device=src.device) / float(N)
    else:
        w = weights.to(torch.float64).reshape(N, 1)
        w_sum = torch.clamp(w.sum(), min=1e-12)
        w = w / w_sum

    mu_x = (w * X).sum(dim=0, keepdim=True)
    mu_y = (w * Y).sum(dim=0, keepdim=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    H = (w * Xc).T @ Yc
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.T
    d = torch.linalg.det(V @ U.T)
    D = torch.diag(torch.tensor([1.0, 1.0, -1.0 if d < 0 else 1.0], dtype=torch.float64, device=src.device))
    R = V @ D @ U.T
    t = mu_y.squeeze(0) - R @ mu_x.squeeze(0)
    T = torch.eye(4, dtype=torch.float64, device=src.device)
    T[:3, :3] = R
    T[:3, 3] = t
    return T.to(orig_dtype)


def pose_errors(T_est: torch.Tensor | np.ndarray, T_gt: torch.Tensor | np.ndarray) -> tuple[float, float]:
    """Return (trans_err_meters, rot_err_deg) between two 4x4 poses."""
    if isinstance(T_est, np.ndarray):
        T_est = torch.from_numpy(T_est)
    if isinstance(T_gt, np.ndarray):
        T_gt = torch.from_numpy(T_gt)
    Te = T_est.to(torch.float64)
    Tg = T_gt.to(torch.float64)
    t_err = float(torch.linalg.norm(Te[:3, 3] - Tg[:3, 3]).item())
    R_diff = Te[:3, :3].T @ Tg[:3, :3]
    cos_a = float(torch.clamp((torch.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0).item())
    r_err_deg = float(np.degrees(np.arccos(cos_a)))
    return t_err, r_err_deg


def polyrigid_blend_se3(
    node_xis: torch.Tensor,
    weights: torch.Tensor,
    pts: torch.Tensor,
) -> torch.Tensor:
    """Log-Euclidean Polyrigid SE(3) transformation (PolyPose-style Lie algebra blending).
    node_xis: (K, 6) se(3) twists
    weights: (N, K) normalized spatial skinning weights (sum_k w_{ik} = 1)
    pts: (N, 3) canonical points
    Returns: (N, 3) deformed points via exact per-point blended SE(3) exponential.
    """
    blended_xi = weights @ node_xis  # (N, 6)
    T_per_pt = se3_exp(blended_xi)   # (N, 4, 4)
    R = T_per_pt[:, :3, :3]
    t = T_per_pt[:, :3, 3]
    return (R @ pts.unsqueeze(-1)).squeeze(-1) + t
