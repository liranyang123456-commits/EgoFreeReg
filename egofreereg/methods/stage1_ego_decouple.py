"""Stage 1: camera ego-motion from the static background.

Dense inverse-search flow with a forward-backward check supplies 3D-3D correspondences on pixels outside the
foreground masks; ORB matches are added when few flow samples survive; a persistent point-normal keyframe
map supplies frame-to-map correspondences. A Cauchy-IRLS point-to-plane solver refines the pose, damps only
weakly observable twist directions (detected with a centred, dimensionless 6x6 Fisher matrix), and returns
the pose together with a 6x6 Lie-algebra covariance. Also contains the affine calibration of monocular depth
used by the monocular extension.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from egofreereg.geometry.se3 import se3_exp, se3_log, weighted_kabsch


@dataclass
class EgoDecoupleFrameResult:
    T_cam_est: np.ndarray          # (4, 4) float64 camera-to-world
    Sigma_ego: np.ndarray          # (6, 6) float64 Lie-algebra pose covariance (calibrated/cumulative if enabled)
    fisher_min_eig: float          # smallest eigenvalue of normalized geometric Fisher matrix
    static_inlier_ratio: float     # fraction of valid pixels acting as static anchors
    degeneracy_gated: bool         # True if Fisher gate activated directional stabilization
    fisher_eigs: np.ndarray | None = None   # (6,) ascending eigenvalues of the dimensionless Fisher matrix
    flow_fwd: np.ndarray | None = None      # optional cached (H, W, 2) float32 prev -> curr DIS flow
    flow_bwd: np.ndarray | None = None      # optional cached (H, W, 2) float32 curr -> prev DIS flow
    tex_conf: float = 1.0                   # static background texture confidence in [0, 1]
    recovery_source: str = "flow"           # 'flow', 'feat_prev', 'feat_kf', or 'prior'
    sigma_step: np.ndarray | None = None    # optional single-frame conditional 6x6 covariance


def estimate_normals_from_depth(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Fast analytical camera-space normal map (H, W, 3) from metric depth map."""
    z = depth.astype(np.float64)
    H, W = z.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    X = (uu - K[0, 2]) * z / K[0, 0]
    Y = (vv - K[1, 2]) * z / K[1, 1]
    pts = np.stack([X, Y, z], axis=-1)

    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]

    n = np.cross(dx, dy)
    flip = n[..., 2] > 0
    n[flip] = -n[flip]
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = (z > 1e-4) & (norm[..., 0] > 1e-9)
    out = np.zeros_like(pts, dtype=np.float64)
    out[valid] = n[valid] / norm[valid]
    return out


def estimate_normals_plane_fit(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
    k: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Box-filtered local plane-fit normals for noise-robust geometric degeneracy detection.

    Fits Z(u, v) locally inside a kxk window via separable box sums so zero-mean depth noise
    does not inflate the centred Fisher minimum eigenvalue on planar/corridor backgrounds.
    Returns (normals [H, W, 3], mean_z [H, W], ok_mask [H, W]).
    """
    H, W = depth.shape
    v = ((depth > 0.012) & (depth < 12.0) & valid_mask).astype(np.float64)
    zf = depth.astype(np.float64) * v
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    cnt = cv2.boxFilter(v, -1, (k, k), normalize=False)
    cnt_s = np.maximum(cnt, 1.0)
    mz = cv2.boxFilter(zf, -1, (k, k), normalize=False) / cnt_s
    mu = cv2.boxFilter(uu * v, -1, (k, k), normalize=False) / cnt_s
    mv = cv2.boxFilter(vv * v, -1, (k, k), normalize=False) / cnt_s
    suu = cv2.boxFilter(uu * uu * v, -1, (k, k), normalize=False) / cnt_s - mu * mu
    svv = cv2.boxFilter(vv * vv * v, -1, (k, k), normalize=False) / cnt_s - mv * mv
    suv = cv2.boxFilter(uu * vv * v, -1, (k, k), normalize=False) / cnt_s - mu * mv
    suz = cv2.boxFilter(uu * zf, -1, (k, k), normalize=False) / cnt_s - mu * mz
    svz = cv2.boxFilter(vv * zf, -1, (k, k), normalize=False) / cnt_s - mv * mz
    det = suu * svv - suv * suv
    ok = (v > 0.5) & (cnt >= 0.55 * k * k) & (det > 1e-3)
    det_s = np.where(ok, det, 1.0)
    du = (svv * suz - suv * svz) / det_s
    dv = (suu * svz - suv * suz) / det_s
    tu = np.stack([mz / K[0, 0] + (uu - K[0, 2]) * du / K[0, 0], (vv - K[1, 2]) * du / K[1, 1], du], axis=-1)
    tv = np.stack([(uu - K[0, 2]) * dv / K[0, 0], mz / K[1, 1] + (vv - K[1, 2]) * dv / K[1, 1], dv], axis=-1)
    n = np.cross(tu, tv)
    flip = n[..., 2] > 0
    n[flip] = -n[flip]
    nrm = np.linalg.norm(n, axis=-1, keepdims=True)
    mzz = cv2.boxFilter(zf * zf, -1, (k, k), normalize=False) / cnt_s - mz * mz
    ok &= (nrm[..., 0] > 1e-9) & (np.sqrt(np.maximum(mzz, 0.0)) < 0.06 * np.maximum(mz, 0.05))
    out = np.zeros_like(n, dtype=np.float64)
    out[ok] = n[ok] / nrm[ok]
    return out, mz, ok


def _fisher_min_eig_from_cloud(pts_c: np.ndarray, nrm_c: np.ndarray) -> tuple[float, np.ndarray]:
    """Centred, dimensionless 6x6 Fisher eigenvalues from a camera-frame point-normal cloud."""
    if len(pts_c) < 20:
        return 0.0, np.zeros(6, dtype=np.float64)
    cl = max(float(np.median(pts_c[:, 2])), 0.025)
    lev = (pts_c - pts_c.mean(axis=0, keepdims=True)) / cl
    J = np.concatenate([nrm_c, np.cross(lev, nrm_c)], axis=-1)
    ev = np.linalg.eigvalsh((J.T @ J) / float(len(J)))
    ev = np.maximum(ev, 0.0)
    return float(ev[0]), ev


def compute_dis_flow(gray_prev: np.ndarray, gray_curr: np.ndarray) -> np.ndarray:
    """Dense multi-scale DIS optical flow prev -> curr: (H, W, 2) float32."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(8)
    dis.setPatchStride(3)
    return dis.calc(gray_prev, gray_curr, None)


def _skew_np(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _se3_adjoint_np(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[:3, 3:] = _skew_np(t) @ R
    return Ad


def _compute_static_texture_conf(gray: np.ndarray, static_valid: np.ndarray) -> float:
    """Fraction of valid static pixels with informative Sobel gradient magnitude (>= 6.0 gray levels)."""
    if static_valid.sum() < 50:
        return 0.0
    gf = gray.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(gx, gy)[static_valid]
    return float(np.mean(gm >= 6.0))


def _spatial_coverage(uv: np.ndarray, H: int, W: int) -> tuple[int, float]:
    """Return (occupied 2x2 quadrant count, normalized bbox diagonal fraction)."""
    if len(uv) == 0:
        return 0, 0.0
    qx = (uv[:, 0] >= (W * 0.5)).astype(int)
    qy = (uv[:, 1] >= (H * 0.5)).astype(int)
    quads = len(set(zip(qx.tolist(), qy.tolist())))
    span_x = float(uv[:, 0].max() - uv[:, 0].min()) / max(float(W), 1.0)
    span_y = float(uv[:, 1].max() - uv[:, 1].min()) / max(float(H), 1.0)
    diag = float(np.hypot(span_x, span_y) / np.sqrt(2.0))
    return quads, diag


def _symmetric_reproj_ok(
    T_c2w: np.ndarray,
    p_curr_c: np.ndarray,
    p_prev_w: np.ndarray,
    uv_curr: np.ndarray,
    K: np.ndarray,
    px_thr: float = 4.0,
) -> np.ndarray:
    """Check 2D reprojection error of previous-frame 3D landmarks projected into current frame."""
    if len(p_prev_w) == 0:
        return np.zeros((0,), dtype=bool)
    R_c2w, t_c2w = T_c2w[:3, :3], T_c2w[:3, 3]
    pc = (p_prev_w - t_c2w[None, :]) @ R_c2w
    z = pc[:, 2]
    ok_z = z > 0.012
    zs = np.where(ok_z, z, 1.0)
    u_hat = K[0, 0] * pc[:, 0] / zs + K[0, 2]
    v_hat = K[1, 1] * pc[:, 1] / zs + K[1, 2]
    err_px = np.hypot(u_hat - uv_curr[:, 0], v_hat - uv_curr[:, 1])
    return ok_z & (err_px < px_thr)


def match_wide_baseline_orb_3d(
    gray_prev: np.ndarray,
    gray_curr: np.ndarray,
    depth_prev: np.ndarray,
    depth_curr: np.ndarray,
    static_prev: np.ndarray,
    static_curr: np.ndarray,
    K: np.ndarray,
    T_prev: np.ndarray,
    use_sift: bool = False,
    n_orb: int = 800,
    strict_matching: bool = False,
    return_uv: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Static-background wide-baseline 3D-3D matches (ORB, optionally augmented with SIFT ratio test)."""
    H, W = depth_prev.shape
    m_prev = (static_prev & (depth_prev > 0.012) & (depth_prev < 12.0)).astype(np.uint8) * 255
    m_curr = (static_curr & (depth_curr > 0.012) & (depth_curr < 12.0)).astype(np.uint8) * 255
    p_curr_c, p_prev_w, uv_curr = [], [], []

    orb = cv2.ORB_create(nfeatures=n_orb, scaleFactor=1.2, nlevels=8)
    kp0, des0 = orb.detectAndCompute(gray_prev, m_prev)
    kp1, des1 = orb.detectAndCompute(gray_curr, m_curr)
    if des0 is not None and des1 is not None and len(kp0) >= 8 and len(kp1) >= 8:
        if strict_matching:
            bf_orb = cv2.BFMatcher(cv2.NORM_HAMMING)
            raw_o = bf_orb.knnMatch(des0, des1, k=2)
            matches = [
                pair[0]
                for pair in raw_o
                if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance and pair[0].distance <= 55
            ]
            matches = sorted(matches, key=lambda m: m.distance)[:280]
        else:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            max_m = 350 if use_sift else 250
            matches = sorted(bf.match(des0, des1), key=lambda m: m.distance)[:max_m]
        for m in matches:
            u0, v0 = kp0[m.queryIdx].pt
            u1, v1 = kp1[m.trainIdx].pt
            i0, j0 = int(round(u0)), int(round(v0))
            i1, j1 = int(round(u1)), int(round(v1))
            if 0 <= i0 < W and 0 <= j0 < H and 0 <= i1 < W and 0 <= j1 < H:
                z0 = float(depth_prev[j0, i0])
                z1 = float(depth_curr[j1, i1])
                if 0.012 < z0 < 12.0 and 0.012 < z1 < 12.0 and static_prev[j0, i0] and static_curr[j1, i1]:
                    pc0 = np.array([(u0 - K[0, 2]) * z0 / K[0, 0], (v0 - K[1, 2]) * z0 / K[1, 1], z0], dtype=np.float64)
                    pc1 = np.array([(u1 - K[0, 2]) * z1 / K[0, 0], (v1 - K[1, 2]) * z1 / K[1, 1], z1], dtype=np.float64)
                    p_curr_c.append(pc1)
                    p_prev_w.append(T_prev[:3, :3] @ pc0 + T_prev[:3, 3])
                    uv_curr.append((u1, v1))

    if use_sift:
        if strict_matching:
            sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.025)
            ratio_thr = 0.72
        else:
            sift = cv2.SIFT_create(nfeatures=1200)
            ratio_thr = 0.78
        ks0, ds0 = sift.detectAndCompute(gray_prev, m_prev)
        ks1, ds1 = sift.detectAndCompute(gray_curr, m_curr)
        if ds0 is not None and ds1 is not None and len(ks0) >= 6 and len(ks1) >= 6:
            raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ds0, ds1, k=2)
            for pair in raw:
                if len(pair) == 2 and pair[0].distance < ratio_thr * pair[1].distance:
                    m = pair[0]
                    u0, v0 = ks0[m.queryIdx].pt
                    u1, v1 = ks1[m.trainIdx].pt
                    i0, j0 = int(round(u0)), int(round(v0))
                    i1, j1 = int(round(u1)), int(round(v1))
                    if 0 <= i0 < W and 0 <= j0 < H and 0 <= i1 < W and 0 <= j1 < H:
                        z0 = float(depth_prev[j0, i0])
                        z1 = float(depth_curr[j1, i1])
                        if 0.012 < z0 < 12.0 and 0.012 < z1 < 12.0 and static_prev[j0, i0] and static_curr[j1, i1]:
                            pc0 = np.array([(u0 - K[0, 2]) * z0 / K[0, 0], (v0 - K[1, 2]) * z0 / K[1, 1], z0], dtype=np.float64)
                            pc1 = np.array([(u1 - K[0, 2]) * z1 / K[0, 0], (v1 - K[1, 2]) * z1 / K[1, 1], z1], dtype=np.float64)
                            p_curr_c.append(pc1)
                            p_prev_w.append(T_prev[:3, :3] @ pc0 + T_prev[:3, 3])
                            uv_curr.append((u1, v1))

    if len(p_curr_c) < 6:
        empty3 = np.zeros((0, 3))
        return (empty3, empty3, np.zeros((0, 2))) if return_uv else (empty3, empty3)
    pc_arr = np.stack(p_curr_c, axis=0)
    pw_arr = np.stack(p_prev_w, axis=0)
    if return_uv:
        return pc_arr, pw_arr, np.asarray(uv_curr, dtype=np.float64)
    return pc_arr, pw_arr


def _estimate_pose_consensus_score(
    T_cand: np.ndarray,
    p_curr_c: np.ndarray,
    n_curr_c: np.ndarray,
    map_tree: cKDTree | None,
    map_nrm_w: np.ndarray,
    prev_tree: cKDTree | None = None,
    prev_nrm_w: np.ndarray | None = None,
    tight: bool = False,
) -> float:
    """Count geometrically consistent static background points (position + normal) against prior/map."""
    if len(p_curr_c) < 10:
        return 0.0
    pw = p_curr_c @ T_cand[:3, :3].T + T_cand[:3, 3][None, :]
    nw = n_curr_c @ T_cand[:3, :3].T
    med_z = float(np.median(p_curr_c[:, 2]))
    gate = max((0.032 if tight else 0.045) * med_z, 0.0020 if tight else 0.0025)
    cos_thr = 0.65 if tight else 0.55
    score = 0.0
    if map_tree is not None:
        dists, nn = map_tree.query(pw, k=1)
        cos_sim = np.sum(nw * map_nrm_w[nn], axis=-1)
        score = max(score, float(((dists < gate) & (cos_sim > cos_thr)).sum()))
    if prev_tree is not None and prev_nrm_w is not None:
        dists_p, nn_p = prev_tree.query(pw, k=1)
        cos_p = np.sum(nw * prev_nrm_w[nn_p], axis=-1)
        score = max(score, 0.85 * float(((dists_p < gate) & (cos_p > cos_thr)).sum()))
    return score


def solve_point_to_plane_fisher_irls(
    pts_src_c: np.ndarray,
    pts_dst_w: np.ndarray,
    normals_dst_w: np.ndarray,
    prior_weights: np.ndarray,
    T_init: np.ndarray,
    T_prior: np.ndarray | None = None,
    use_fisher_gate: bool = True,
    norm_fisher_thresh: float = 0.0012,
    cauchy_scale: float = 0.025,
    max_iters: int = 7,
    use_true_fisher_damping: bool = False,
    use_calibrated_cov: bool = False,
    tex_conf: float = 1.0,
    inlier_ratio: float = 1.0,
    cov_neff_cap: float = 28.0,
    geom_min_eig_override: float | None = None,
    geom_eig_spectrum_override: np.ndarray | None = None,
    use_step_guard: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, bool, np.ndarray]:
    """Cauchy-IRLS point-to-plane / point-to-point pose solver with the observability gate.

    Returns the pose, its covariance, the smallest eigenvalue of the dimensionless Fisher matrix, whether the
    gate was active in any iteration, and the full (ascending) spectrum of that matrix.
    """
    T = T_init.astype(np.float64).copy()
    N = len(pts_src_c)
    if N < 6:
        Sigma_fallback = np.eye(6, dtype=np.float64) * (1.2e-2 if use_calibrated_cov else 5e-3)
        return (T_prior.copy() if T_prior is not None else T), Sigma_fallback, 0.0, True, np.zeros(6)

    char_len = max(float(np.median(pts_src_c[:, 2])), 0.025)
    adapt_cauchy = max(cauchy_scale * char_len, 0.0015)
    # S = diag(1, 1, 1, 1/l, 1/l, 1/l): expresses a rotation as an arc length at the scene depth l, so that all
    # six eigenvalues of S F S carry the unit of the translational block (1/m^2) and can share one floor.
    scale_vec = np.array([1.0, 1.0, 1.0, 1.0 / char_len, 1.0 / char_len, 1.0 / char_len], dtype=np.float64)

    Fisher_metric = np.eye(6, dtype=np.float64) * 1e-4
    H_plane_last = np.eye(6, dtype=np.float64) * 1e-4
    min_eig_norm = 0.0
    eig_spectrum = np.zeros(6, dtype=np.float64)
    gated = False
    emp_sig2_last = max((0.0008 + 0.008 * char_len) ** 2, 1e-7)
    w_sum_last = 1.0
    tex_weak = use_true_fisher_damping and (tex_conf < 0.25)
    p2p_coeff = (0.015 if tex_weak else 0.22)

    for _ in range(max_iters):
        R = T[:3, :3]
        t = T[:3, 3]
        pw = pts_src_c @ R.T + t[None, :]
        diff = pw - pts_dst_w

        r_plane = np.sum(diff * normals_dst_w, axis=-1)
        r_p2p2 = np.sum(diff ** 2, axis=-1)

        w_rob = prior_weights / (1.0 + (r_plane / adapt_cauchy) ** 2 + (r_p2p2 / (6.0 * adapt_cauchy ** 2)))
        sigma_z2 = np.maximum((0.0008 + 0.008 * pts_src_c[:, 2]) ** 2, 1e-7)
        w = w_rob / sigma_z2

        pxn = np.cross(pw, normals_dst_w)
        J_plane = np.concatenate([normals_dst_w, pxn], axis=-1)

        H_plane = J_plane.T @ (w[:, None] * J_plane)
        g_plane = J_plane.T @ (w * r_plane)
        H_vis = H_plane.copy()
        g_vis = g_plane.copy()

        # Centred, weight-normalised, dimensionless Fisher matrix (does not depend on the world origin, the
        # number of points, or the metric unit as long as the clamps on char_len and w_sum are inactive)
        w_sum = max(float(np.sum(w_rob)), 1.0)
        p_centroid = np.sum(w_rob[:, None] * pw, axis=0) / w_sum
        lever_c = (pw - p_centroid[None, :]) / max(char_len, 1e-3)
        J_centered_dimless = np.concatenate([normals_dst_w, np.cross(lever_c, normals_dst_w)], axis=-1)
        F_dimless = (J_centered_dimless.T @ (w_rob[:, None] * J_centered_dimless)) / w_sum
        eigvals_d, eigvecs_d = np.linalg.eigh(F_dimless)
        min_eig_norm = float(max(eigvals_d[0], 0.0))
        eig_spectrum = np.maximum(eigvals_d, 0.0)
        if use_true_fisher_damping and geom_min_eig_override is not None:
            min_eig_norm = float(min(min_eig_norm, geom_min_eig_override))
            if geom_eig_spectrum_override is not None:
                eig_spectrum = geom_eig_spectrum_override

        # Empirical robust residual variance on IRLS inliers (plane + tangential flow component)
        inl_w = w_rob > (0.25 * max(float(np.median(w_rob)), 1e-6))
        if inl_w.sum() >= 6:
            mad_pl = float(np.median(np.abs(r_plane[inl_w]))) * 1.4826
            fl_sel = inl_w & (np.abs(prior_weights - 1.0) < 1e-6)
            if fl_sel.sum() >= 8:
                mad_fl = float(np.median(np.linalg.norm(diff[fl_sel], axis=-1))) * 1.4826
            else:
                mad_fl = mad_pl
            # Include a small tangential sliding contribution so smooth curved surfaces stay calibrated.
            emp_sig2_last = max(mad_pl ** 2 + 0.18 * (mad_fl ** 2), (0.0004 * char_len) ** 2)
        else:
            emp_sig2_last = max((0.001 * char_len) ** 2, float(np.median(sigma_z2)) * 0.1)
        w_sum_last = w_sum

        # 3D flow correspondence anchor term (suppressed when background lacks informative image texture)
        w_p2p = (p2p_coeff * w_rob) / sigma_z2
        sw = float(np.sum(w_p2p))
        if sw > 1e-12:
            wx, wy, wz = pw[:, 0], pw[:, 1], pw[:, 2]
            H_p2p = np.zeros((6, 6), dtype=np.float64)
            H_p2p[0, 0] = H_p2p[1, 1] = H_p2p[2, 2] = sw
            sx, sy, sz = float(np.sum(w_p2p * wx)), float(np.sum(w_p2p * wy)), float(np.sum(w_p2p * wz))
            Sc = np.array([[0.0, sz, -sy], [-sz, 0.0, sx], [sy, -sx, 0.0]], dtype=np.float64)
            H_p2p[:3, 3:] = Sc
            H_p2p[3:, :3] = Sc.T
            xx, yy, zz = float(np.sum(w_p2p * wx * wx)), float(np.sum(w_p2p * wy * wy)), float(np.sum(w_p2p * wz * wz))
            xy, xz, yz = float(np.sum(w_p2p * wx * wy)), float(np.sum(w_p2p * wx * wz)), float(np.sum(w_p2p * wy * wz))
            H_p2p[3:, 3:] = np.array([[yy + zz, -xy, -xz], [-xy, xx + zz, -yz], [-xz, -yz, xx + yy]], dtype=np.float64)
            g_p2p = np.zeros(6, dtype=np.float64)
            g_p2p[:3] = np.sum(w_p2p[:, None] * diff, axis=0)
            g_p2p[3:] = np.sum(w_p2p[:, None] * np.cross(pw, diff), axis=0)
            H_vis = H_vis + H_p2p
            g_vis = g_vis + g_p2p

        Fisher_metric = H_vis.copy()
        H_plane_last = H_plane.copy()
        H_tot = Fisher_metric + np.eye(6, dtype=np.float64) * 1e-4
        g_tot = g_vis.copy()
        H_gate_cur = np.zeros((6, 6), dtype=np.float64)

        if use_fisher_gate and (min_eig_norm < norm_fisher_thresh or w_sum < 18.0):
            gated = True
            if use_true_fisher_damping:
                # Evaluate degeneracy on the pure plane-only centred Fisher matrix BEFORE isotropic p2p
                # masks it. Damp weakly observable directions towards T_prior in the centroid frame.
                med_sig2 = max(float(np.median(sigma_z2)), 1e-7)
                floor_d = max(norm_fisher_thresh * 4.0, float(eigvals_d[-1]) * 0.015)
                deficit_d = np.maximum(floor_d - np.maximum(eigvals_d, 0.0), 0.0)
                if np.any(deficit_d > 0.0):
                    # Convert dimensionless deficit into metric stiffness comparable to H_plane;
                    # strengthen prior pull when surface texture cannot disambiguate tangential flow.
                    gain = (3.5 if tex_weak else 0.35) * (w_sum / med_sig2)
                    H_dim_gate = (eigvecs_d * (deficit_d * gain)[None, :]) @ eigvecs_d.T
                    D_c = np.diag(scale_vec)
                    H_gate_c = D_c @ H_dim_gate @ D_c
                    # Left-trivialized twist map from origin frame to centroid frame: [v_c, w] = A [v, w]
                    A_c = np.eye(6, dtype=np.float64)
                    A_c[:3, 3:] = -_skew_np(p_centroid)
                    H_gate_cur = A_c.T @ H_gate_c @ A_c
                    H_tot = H_tot + H_gate_cur
                    if T_prior is not None:
                        T_sh = np.eye(4, dtype=np.float64)
                        T_sh[:3, 3] = -p_centroid
                        T_c = T_sh @ T
                        T_p_c = T_sh @ T_prior
                        xi_err_c = se3_log(torch.from_numpy(T_c @ np.linalg.inv(T_p_c)).to(torch.float64)).numpy()
                        g_tot = g_tot + A_c.T @ (H_gate_c @ xi_err_c)
            else:
                # Legacy v2 damping on combined Fisher_metric
                F_scaled = (scale_vec[:, None] * Fisher_metric) * scale_vec[None, :]
                ev_m, evec_m = np.linalg.eigh(F_scaled)
                floor_m = max(float(ev_m[-1]) * 0.0025, 0.15 / max(float(np.median(sigma_z2)), 1e-6))
                deficit_m = np.maximum(floor_m - ev_m, 0.0)
                if np.any(deficit_m > 0.0):
                    V_metric = evec_m / scale_vec[:, None]
                    H_gate_cur = (V_metric * deficit_m[None, :]) @ V_metric.T
                    H_tot = H_tot + H_gate_cur
                    if T_prior is not None:
                        xi_err = se3_log(torch.from_numpy(T @ np.linalg.inv(T_prior)).to(torch.float64)).numpy()
                        g_tot = g_tot + H_gate_cur @ xi_err

        delta = -np.linalg.solve(H_tot, g_tot)
        if use_step_guard:
            rn = float(np.linalg.norm(delta[3:]))
            if rn > 0.18:
                delta[3:] *= 0.18 / rn
            tn = float(np.linalg.norm(delta[:3]))
            if tn > 0.18 * char_len:
                delta[:3] *= (0.18 * char_len) / tn
        if np.linalg.norm(delta) < 1e-7:
            break
        T = se3_exp(torch.from_numpy(delta)).numpy() @ T

    med_sig2 = max(float(np.median((0.0008 + 0.008 * pts_src_c[:, 2]) ** 2)), 1e-7)
    if use_calibrated_cov:
        # Empirical quasi-likelihood precision: deflate the observed information matrix by the
        # dispersion/correlation factor alpha_cov, then add the UNSCALED physical motion prior
        # precision P_prior before inverting. This matches the sandwich covariance on observed
        # directions while bounding degenerate directions at the physical prior variance.
        emp_ratio = float(np.clip(emp_sig2_last / med_sig2, 0.015, 36.0))
        dof_ratio = max(w_sum_last / max(cov_neff_cap, 1.0), 1.0)
        inl_infl = 1.0 / max(min(inlier_ratio, 1.0), 0.15)
        alpha_cov = emp_ratio * dof_ratio * (1.0 + 0.25 * (inl_infl - 1.0))
        H_obs = H_plane_last if tex_weak else Fisher_metric
        sig_t0 = (0.10 if (gated and tex_weak) else 0.12) * char_len
        sig_r0 = 0.09 if (gated and tex_weak) else 0.12
        P_prior = np.diag([1.0 / (sig_t0 ** 2)] * 3 + [1.0 / (sig_r0 ** 2)] * 3)
        H_eff = H_obs / max(alpha_cov, 1e-6) + P_prior
        Sigma_ego = np.linalg.inv(H_eff)
        Sigma_ego = 0.5 * (Sigma_ego + Sigma_ego.T)
    else:
        Sigma_ego = np.linalg.inv(Fisher_metric + np.diag(1.0 / (scale_vec ** 2)) * (0.2 / med_sig2))
    return T, Sigma_ego, min_eig_norm, gated, eig_spectrum


class StaticAnchorEgoDecoupler:
    """Stage 1 of EgoFreeReg:
    Recovers metric camera ego-motion T_cam(t) and pose covariance Sigma_ego(t).
    When `use_fisher_gate=True`, monitors static-submanifold Fisher observability and triggers
    wide-baseline ORB 3D-3D recovery + directional eigenvector stabilization under rapid head-turns or sparse zoom.
    """

    def __init__(
        self,
        use_static_masking: bool = True,
        use_fisher_gate: bool = True,
        use_keyframe_map: bool = True,
        use_epipolar_pnp: bool = False,
        max_anchor_points: int = 3500,
        ransac_iters: int = 75,
        ransac_thresh: float = 0.032,
        use_fb_check: bool | None = None,
        use_orb_recovery: bool | None = None,
        use_sift_recovery: bool = False,
        use_pose_consensus: bool = False,
        use_true_fisher_damping: bool = False,
        use_calibrated_cov: bool = False,
        use_strict_recovery: bool = False,
        use_rec_guard: bool = False,
        cache_flow: bool = False,
    ):
        # Each Stage-1 component has its own switch so that ablations remove exactly one of them.
        # `use_fisher_gate` controls only the observability-gated directional damping inside the IRLS solver.
        # When `use_fb_check` / `use_orb_recovery` are left as None they follow `use_fisher_gate`
        # (the bundled behaviour used by the plain frame-to-frame odometry reference).
        self.use_static_masking = use_static_masking
        self.use_fisher_gate = use_fisher_gate
        self.use_keyframe_map = use_keyframe_map
        self.use_epipolar_pnp = use_epipolar_pnp
        self.use_fb_check = use_fisher_gate if use_fb_check is None else use_fb_check
        self.use_orb_recovery = use_fisher_gate if use_orb_recovery is None else use_orb_recovery
        self.use_sift_recovery = use_sift_recovery
        self.use_pose_consensus = use_pose_consensus
        self.use_true_fisher_damping = use_true_fisher_damping
        self.use_calibrated_cov = use_calibrated_cov
        self.use_strict_recovery = use_strict_recovery
        self.use_rec_guard = use_rec_guard
        self.cache_flow = cache_flow
        self.max_anchor_points = max_anchor_points
        self.ransac_iters = ransac_iters
        self.ransac_thresh = ransac_thresh

    def track_sequence(
        self,
        rgbs: np.ndarray,
        depths: np.ndarray,
        K: np.ndarray,
        T0_init: np.ndarray | None = None,
        fg_candidate_masks: np.ndarray | None = None,
        external_pose_priors: np.ndarray | None = None,
    ) -> list[EgoDecoupleFrameResult]:
        T_len, H, W = depths.shape
        T_init0 = np.eye(4, dtype=np.float64) if T0_init is None else T0_init.astype(np.float64).copy()
        results: list[EgoDecoupleFrameResult] = [
            EgoDecoupleFrameResult(
                T_cam_est=T_init0.copy(),
                Sigma_ego=np.eye(6, dtype=np.float64) * 1e-6,
                fisher_min_eig=1e3,
                static_inlier_ratio=1.0,
                degeneracy_gated=False,
            )
        ]

        rng = np.random.default_rng(2026)

        def _extract_frame_cloud(t_idx: int, mask_allow: np.ndarray):
            z = depths[t_idx].astype(np.float64)
            n_cam = estimate_normals_from_depth(z, K)
            valid = (z > 0.012) & (z < 12.0) & mask_allow & (np.linalg.norm(n_cam, axis=-1) > 0.5)
            ys, xs = np.nonzero(valid)
            if len(xs) == 0:
                return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64)
            if len(xs) > self.max_anchor_points:
                sel = rng.choice(len(xs), size=self.max_anchor_points, replace=False)
                xs, ys = xs[sel], ys[sel]
            zv = z[ys, xs]
            xc = (xs - K[0, 2]) * zv / K[0, 0]
            yc = (ys - K[1, 2]) * zv / K[1, 1]
            pts_c = np.stack([xc, yc, zv], axis=-1)
            nc = n_cam[ys, xs]
            return pts_c, nc, np.stack([xs, ys], axis=-1)

        fg0 = np.zeros((H, W), dtype=bool) if (fg_candidate_masks is None or not self.use_static_masking) else fg_candidate_masks[0]
        p0_c, n0_c, _ = _extract_frame_cloud(0, ~fg0)
        map_pts_w = p0_c @ T_init0[:3, :3].T + T_init0[:3, 3][None, :]
        map_nrm_w = n0_c @ T_init0[:3, :3].T
        map_tree = cKDTree(map_pts_w) if len(map_pts_w) >= 20 else None

        grays = [cv2.cvtColor(rgbs[t], cv2.COLOR_RGB2GRAY) for t in range(T_len)]
        kf_history: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
            (0, grays[0], depths[0], ~fg0, T_init0.copy())
        ]
        need_tex = self.use_true_fisher_damping or self.use_calibrated_cov or self.use_strict_recovery

        for t in range(1, T_len):
            T_prev = results[t - 1].T_cam_est
            if t >= 2:
                dT_vel = np.linalg.inv(results[t - 2].T_cam_est) @ T_prev
                v_damp = 0.45 if (self.use_rec_guard and results[t - 1].recovery_source == "prior") else 0.78
                xi_v = se3_log(torch.from_numpy(dT_vel).to(torch.float64)).numpy() * v_damp
                T_vel_prior = T_prev @ se3_exp(torch.from_numpy(xi_v)).numpy()
            else:
                T_vel_prior = T_prev.copy()

            T_prior = external_pose_priors[t].copy() if external_pose_priors is not None else T_vel_prior

            fg_prev = np.zeros((H, W), dtype=bool) if (fg_candidate_masks is None or not self.use_static_masking) else fg_candidate_masks[t - 1]
            fg_curr = np.zeros((H, W), dtype=bool) if (fg_candidate_masks is None or not self.use_static_masking) else fg_candidate_masks[t]

            # DIS optical flow in both directions for the forward-backward consistency test
            flow_fwd = compute_dis_flow(grays[t - 1], grays[t])
            flow_bwd = compute_dis_flow(grays[t], grays[t - 1])
            p_prev_c, n_prev_c, xy_prev = _extract_frame_cloud(t - 1, ~fg_prev)
            tex_conf = (
                _compute_static_texture_conf(grays[t], (~fg_curr) & (depths[t] > 0.012) & (depths[t] < 12.0))
                if need_tex
                else 1.0
            )
            tex_weak = self.use_true_fisher_damping and (tex_conf < 0.25)
            geom_min_eig_ovr = None
            geom_eig_spec_ovr = None
            if self.use_true_fisher_damping:
                n_pf, mz_pf, ok_pf = estimate_normals_plane_fit(depths[t], ~fg_curr, K, k=15)
                ys_pf, xs_pf = np.nonzero(ok_pf)
                if len(xs_pf) >= 40:
                    if len(xs_pf) > 2500:
                        rng_pf = np.random.default_rng(7000 + t)
                        sel_pf = rng_pf.choice(len(xs_pf), size=2500, replace=False)
                        xs_pf, ys_pf = xs_pf[sel_pf], ys_pf[sel_pf]
                    z_pf = mz_pf[ys_pf, xs_pf]
                    pts_pf = np.stack([
                        (xs_pf - K[0, 2]) * z_pf / K[0, 0],
                        (ys_pf - K[1, 2]) * z_pf / K[1, 1],
                        z_pf,
                    ], axis=-1)
                    geom_min_eig_ovr, geom_eig_spec_ovr = _fisher_min_eig_from_cloud(pts_pf, n_pf[ys_pf, xs_pf])
            recovery_source = "flow"
            cov_ref_idx = t - 1

            T_seed = T_prior.copy()
            inlier_ratio = 0.0
            flow_src_c = np.zeros((0, 3), dtype=np.float64)
            flow_dst_w = np.zeros((0, 3), dtype=np.float64)
            flow_nrm_w = np.zeros((0, 3), dtype=np.float64)
            flow_w = np.zeros((0,), dtype=np.float64)

            if len(xy_prev) >= 12:
                f_dx = flow_fwd[xy_prev[:, 1], xy_prev[:, 0], 0]
                f_dy = flow_fwd[xy_prev[:, 1], xy_prev[:, 0], 1]
                u_f = xy_prev[:, 0] + f_dx
                v_f = xy_prev[:, 1] + f_dy
                ix = np.round(u_f).astype(int)
                iy = np.round(v_f).astype(int)
                in_img = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                if in_img.sum() >= 12:
                    ix_v, iy_v = ix[in_img], iy[in_img]
                    # forward-backward test with an absolute and a relative threshold (the relative one keeps large consistent flow)
                    fb_dx = u_f[in_img] + flow_bwd[iy_v, ix_v, 0] - xy_prev[in_img, 0]
                    fb_dy = v_f[in_img] + flow_bwd[iy_v, ix_v, 1] - xy_prev[in_img, 1]
                    fl_mag = np.hypot(f_dx[in_img], f_dy[in_img])
                    fb_lim = np.maximum(3.0, 0.22 * fl_mag)
                    fb_ok = (np.hypot(fb_dx, fb_dy) < fb_lim) if self.use_fb_check else np.ones(len(ix_v), dtype=bool)

                    z_curr = depths[t][iy_v, ix_v].astype(np.float64)
                    not_fg_curr = ~fg_curr[iy_v, ix_v]
                    ok_z = (z_curr > 0.012) & (z_curr < 12.0) & not_fg_curr & fb_ok
                    if ok_z.sum() >= 10:
                        idx_sub = np.nonzero(in_img)[0][ok_z]
                        zc = z_curr[ok_z]
                        ux = u_f[idx_sub]
                        uy = v_f[idx_sub]
                        pts_t_c = np.stack([(ux - K[0, 2]) * zc / K[0, 0], (uy - K[1, 2]) * zc / K[1, 1], zc], axis=-1)
                        pts_prev_w = p_prev_c[idx_sub] @ T_prev[:3, :3].T + T_prev[:3, 3][None, :]
                        nrm_prev_w = n_prev_c[idx_sub] @ T_prev[:3, :3].T

                        # Monocular 3D-2D PnP RANSAC branch: rotation & translation depend on exact 2D pixel rays
                        # rather than noisy frame-t monocular depth.
                        pnp_succeeded = False
                        if self.use_epipolar_pnp and len(pts_prev_w) >= 16:
                            cv2.setRNGSeed(2026 + t)
                            uv_2d = np.stack([ux, uy], axis=-1).astype(np.float64)
                            ok_pnp, rvec, tvec, inl_pnp = cv2.solvePnPRansac(
                                pts_prev_w.astype(np.float64),
                                uv_2d,
                                K.astype(np.float64),
                                None,
                                iterationsCount=90,
                                reprojectionError=3.5,
                                confidence=0.99,
                                flags=cv2.SOLVEPNP_EPNP,
                            )
                            if ok_pnp and inl_pnp is not None and len(inl_pnp) >= 10:
                                R_w2c, _ = cv2.Rodrigues(rvec)
                                T_c2w_pnp = np.eye(4, dtype=np.float64)
                                T_c2w_pnp[:3, :3] = R_w2c.T
                                T_c2w_pnp[:3, 3] = -(R_w2c.T @ tvec.reshape(3))
                                T_seed = T_c2w_pnp
                                inl_idx = inl_pnp.ravel()
                                inlier_ratio = float(len(inl_idx) / max(len(xy_prev), 1))
                                flow_src_c = pts_t_c[inl_idx]
                                flow_dst_w = pts_prev_w[inl_idx]
                                flow_nrm_w = nrm_prev_w[inl_idx]
                                flow_w = np.ones(len(inl_idx), dtype=np.float64)
                                pnp_succeeded = True

                        # Augment with wide-baseline static-background feature matches when flow drops.
                        # When pose consensus is enabled, defer SIFT to the consensus-gated hybrid block
                        # below so weak/outlier SIFT matches cannot hijack 3-pt RANSAC before verification.
                        aug_sift = self.use_sift_recovery and (not self.use_pose_consensus)
                        if not pnp_succeeded and self.use_orb_recovery and (ok_z.sum() < 0.45 * len(xy_prev)):
                            orb_c, orb_w = match_wide_baseline_orb_3d(
                                grays[t - 1], grays[t], depths[t - 1], depths[t], ~fg_prev, ~fg_curr, K, T_prev,
                                use_sift=aug_sift,
                                n_orb=2000 if aug_sift else 800,
                            )
                            if len(orb_c) >= 6:
                                pts_t_c = np.concatenate([pts_t_c, orb_c], axis=0)
                                pts_prev_w = np.concatenate([pts_prev_w, orb_w], axis=0)
                                dir_n = T_prev[:3, 3][None, :] - orb_w
                                dir_n /= np.maximum(np.linalg.norm(dir_n, axis=-1, keepdims=True), 1e-9)
                                nrm_prev_w = np.concatenate([nrm_prev_w, dir_n], axis=0)

                        if not pnp_succeeded:
                            M_corr = len(pts_t_c)
                            best_inliers = None
                            best_cnt = -1
                            med_depth = float(np.median(pts_t_c[:, 2]))
                            adapt_thresh = max(self.ransac_thresh * med_depth, 0.0018)
                            pts_tc_th = torch.from_numpy(pts_t_c)
                            pts_pw_th = torch.from_numpy(pts_prev_w)

                            for _ in range(self.ransac_iters):
                                tri = rng.choice(M_corr, size=3, replace=False)
                                T_cand = weighted_kabsch(pts_tc_th[tri], pts_pw_th[tri]).numpy()
                                pred_w = pts_t_c @ T_cand[:3, :3].T + T_cand[:3, 3][None, :]
                                inl = np.linalg.norm(pred_w - pts_prev_w, axis=-1) < adapt_thresh
                                cnt = int(inl.sum())
                                if cnt > best_cnt:
                                    best_cnt = cnt
                                    best_inliers = inl

                            if best_inliers is not None and best_cnt >= 6:
                                T_seed = weighted_kabsch(pts_tc_th[best_inliers], pts_pw_th[best_inliers]).numpy()
                                inlier_ratio = float(best_cnt / max(len(xy_prev), 1))
                                flow_src_c = pts_t_c[best_inliers]
                                flow_dst_w = pts_prev_w[best_inliers]
                                flow_nrm_w = nrm_prev_w[best_inliers]
                                flow_w = np.ones(best_cnt, dtype=np.float64)

            p_curr_c, n_curr_c, _ = _extract_frame_cloud(t, ~fg_curr)

            # Pure static-background hybrid ORB+SIFT recovery & multi-hypothesis consensus when flow weakens
            need_hybrid = self.use_orb_recovery and (
                len(flow_src_c) < 15
                or ((self.use_pose_consensus or self.use_strict_recovery) and inlier_ratio < 0.25)
            )
            if need_hybrid:
                if self.use_strict_recovery:
                    prev_pw = p_prev_c @ T_prev[:3, :3].T + T_prev[:3, 3][None, :]
                    prev_nw = n_prev_c @ T_prev[:3, :3].T
                    prev_tree = cKDTree(prev_pw) if len(prev_pw) >= 20 else None
                    sc_vel = _estimate_pose_consensus_score(
                        T_prior, p_curr_c, n_curr_c, map_tree, map_nrm_w, prev_tree, prev_nw, tight=True
                    )
                    sc_flow = (
                        _estimate_pose_consensus_score(
                            T_seed, p_curr_c, n_curr_c, map_tree, map_nrm_w, prev_tree, prev_nw, tight=True
                        )
                        if len(flow_src_c) >= 15
                        else 0.0
                    )
                    # Build candidate reference frames: immediate prev frame + up to 2 distinct recent keyframes
                    cand_refs: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
                        ("feat_prev", t - 1, grays[t - 1], depths[t - 1], ~fg_prev, T_prev)
                    ]
                    for kf_t, kf_g, kf_d, kf_m, kf_T in reversed(kf_history):
                        if kf_t != t - 1 and len(cand_refs) < 3:
                            cand_refs.append(("feat_kf", kf_t, kf_g, kf_d, kf_m, kf_T))

                    best_cand = None  # (score, src_tag, ref_t, ref_T, T_feat, orb_c, orb_w, best_inl, best_c)
                    for src_tag, ref_t, ref_g, ref_d, ref_m, ref_T in cand_refs:
                        orb_c, orb_w, orb_uv = match_wide_baseline_orb_3d(
                            ref_g, grays[t], ref_d, depths[t], ref_m, ~fg_curr, K, ref_T,
                            use_sift=self.use_sift_recovery,
                            n_orb=2000 if self.use_sift_recovery else 800,
                            strict_matching=True,
                            return_uv=True,
                        )
                        if len(orb_c) < 6:
                            continue
                        pts_tc_th = torch.from_numpy(orb_c)
                        pts_pw_th = torch.from_numpy(orb_w)
                        best_inl, best_c = None, -1
                        ath = max(0.035 * float(np.median(orb_c[:, 2])), 0.002)
                        n_r = max(self.ransac_iters, 240) if self.use_sift_recovery else self.ransac_iters
                        for _ in range(n_r):
                            tri = rng.choice(len(orb_c), size=3, replace=False)
                            Tc = weighted_kabsch(pts_tc_th[tri], pts_pw_th[tri]).numpy()
                            inl = np.linalg.norm((orb_c @ Tc[:3, :3].T + Tc[:3, 3][None, :]) - orb_w, axis=-1) < ath
                            if int(inl.sum()) > best_c:
                                best_c = int(inl.sum())
                                best_inl = inl
                        min_inl = 6 if len(flow_src_c) >= 15 else 5
                        if best_inl is None or best_c < min_inl:
                            continue
                        T_feat = weighted_kabsch(pts_tc_th[best_inl], pts_pw_th[best_inl]).numpy()
                        # Spatial spread and symmetric 2D reprojection gates suppress clustered false matches
                        quads, diag_cov = _spatial_coverage(orb_uv[best_inl], H, W)
                        if self.use_rec_guard:
                            # v5 guard: strictly block single-quadrant far-depth hijackers (e.g. stride-6 jumps)
                            if quads < 2 or diag_cov < 0.28:
                                continue
                            reproj_ok4 = _symmetric_reproj_ok(
                                T_feat, orb_c[best_inl], orb_w[best_inl], orb_uv[best_inl], K, px_thr=4.0
                            )
                            reproj_ok25 = _symmetric_reproj_ok(
                                T_feat, orb_c[best_inl], orb_w[best_inl], orb_uv[best_inl], K, px_thr=2.5
                            )
                            if float(reproj_ok4.mean()) < 0.80 or float(reproj_ok25.mean()) < 0.65:
                                continue
                            t_jump = float(np.linalg.norm(T_feat[:3, 3] - ref_T[:3, 3]))
                            z_med_f = float(np.median(orb_c[best_inl, 2]))
                            if t_jump > 0.85 * z_med_f and (best_c < 16 or quads < 3):
                                continue
                        else:
                            if quads < 2 and not (best_c >= 10 and diag_cov >= 0.25):
                                continue
                            reproj_ok = _symmetric_reproj_ok(
                                T_feat, orb_c[best_inl], orb_w[best_inl], orb_uv[best_inl], K, px_thr=4.0
                            )
                            if float(reproj_ok.mean()) < 0.75:
                                continue
                        sc_feat = _estimate_pose_consensus_score(
                            T_feat, p_curr_c, n_curr_c, map_tree, map_nrm_w, prev_tree, prev_nw, tight=True
                        )
                        if best_cand is None or sc_feat > best_cand[0]:
                            best_cand = (sc_feat, src_tag, ref_t, ref_T, T_feat, orb_c, orb_w, best_inl, best_c)

                    use_feat = False
                    if best_cand is not None:
                        sc_feat, src_tag, ref_t, best_ref_T, T_feat, orb_c, orb_w, best_inl, best_c = best_cand
                        if len(flow_src_c) < 15:
                            if (map_tree is not None or prev_tree is not None) and len(p_curr_c) >= 10:
                                use_feat = (best_c >= 6) and (sc_feat > sc_vel * 1.08)
                            else:
                                use_feat = best_c >= 10
                        else:
                            # Higher margin over valid flow prevents repetitive textures from hijacking pose
                            if sc_feat > sc_flow * 1.18 and sc_feat >= sc_vel * 1.05:
                                use_feat = True
                    if use_feat:
                        T_seed = T_feat
                        flow_src_c = orb_c[best_inl]
                        flow_dst_w = orb_w[best_inl]
                        dn = best_ref_T[:3, 3][None, :] - flow_dst_w
                        dn /= np.maximum(np.linalg.norm(dn, axis=-1, keepdims=True), 1e-9)
                        flow_nrm_w = dn
                        flow_w = np.ones(best_c, dtype=np.float64)
                        recovery_source = src_tag
                        cov_ref_idx = ref_t
                    elif self.use_rec_guard and (inlier_ratio < 0.12 or (len(flow_src_c) >= 15 and sc_vel > sc_flow * 1.15)):
                        T_seed = T_prior.copy()
                        flow_src_c = np.zeros((0, 3), dtype=np.float64)
                        flow_dst_w = np.zeros((0, 3), dtype=np.float64)
                        flow_nrm_w = np.zeros((0, 3), dtype=np.float64)
                        flow_w = np.zeros((0,), dtype=np.float64)
                        recovery_source = "prior"
                    elif len(flow_src_c) >= 15 and sc_vel > sc_flow * 1.15:
                        T_seed = T_prior.copy()
                        flow_src_c = np.zeros((0, 3), dtype=np.float64)
                        flow_dst_w = np.zeros((0, 3), dtype=np.float64)
                        flow_nrm_w = np.zeros((0, 3), dtype=np.float64)
                        flow_w = np.zeros((0,), dtype=np.float64)
                        recovery_source = "prior"
                else:
                    orb_c, orb_w = match_wide_baseline_orb_3d(
                        grays[t - 1], grays[t], depths[t - 1], depths[t], ~fg_prev, ~fg_curr, K, T_prev,
                        use_sift=self.use_sift_recovery,
                        n_orb=2000 if self.use_sift_recovery else 800,
                    )
                    if len(orb_c) >= 6:
                        pts_tc_th = torch.from_numpy(orb_c)
                        pts_pw_th = torch.from_numpy(orb_w)
                        best_inl, best_c = None, -1
                        ath = max(0.035 * float(np.median(orb_c[:, 2])), 0.002)
                        n_r = max(self.ransac_iters, 220) if self.use_sift_recovery else self.ransac_iters
                        for _ in range(n_r):
                            tri = rng.choice(len(orb_c), size=3, replace=False)
                            Tc = weighted_kabsch(pts_tc_th[tri], pts_pw_th[tri]).numpy()
                            inl = np.linalg.norm((orb_c @ Tc[:3, :3].T + Tc[:3, 3][None, :]) - orb_w, axis=-1) < ath
                            if int(inl.sum()) > best_c:
                                best_c = int(inl.sum())
                                best_inl = inl
                        if best_inl is not None and best_c >= 5:
                            T_feat = weighted_kabsch(pts_tc_th[best_inl], pts_pw_th[best_inl]).numpy()
                            if self.use_pose_consensus:
                                prev_pw = p_prev_c @ T_prev[:3, :3].T + T_prev[:3, 3][None, :]
                                prev_nw = n_prev_c @ T_prev[:3, :3].T
                                prev_tree = cKDTree(prev_pw) if len(prev_pw) >= 20 else None
                                sc_feat = _estimate_pose_consensus_score(T_feat, p_curr_c, n_curr_c, map_tree, map_nrm_w, prev_tree, prev_nw)
                                sc_vel = _estimate_pose_consensus_score(T_prior, p_curr_c, n_curr_c, map_tree, map_nrm_w, prev_tree, prev_nw)
                                if len(flow_src_c) < 15:
                                    if (map_tree is not None or prev_tree is not None) and len(p_curr_c) >= 10:
                                        use_feat = (best_c >= 8) and (sc_feat > sc_vel * 1.08)
                                    else:
                                        use_feat = best_c >= 12
                                else:
                                    use_feat = False
                                    sc_flow = _estimate_pose_consensus_score(T_seed, p_curr_c, n_curr_c, map_tree, map_nrm_w, prev_tree, prev_nw)
                                    if sc_feat > sc_flow * 1.08 and sc_feat >= sc_vel:
                                        use_feat = True
                                    elif sc_vel > sc_flow * 1.15 and sc_vel > sc_feat:
                                        T_seed = T_prior.copy()
                                        flow_src_c = np.zeros((0, 3), dtype=np.float64)
                                        flow_dst_w = np.zeros((0, 3), dtype=np.float64)
                                        flow_nrm_w = np.zeros((0, 3), dtype=np.float64)
                                        flow_w = np.zeros((0,), dtype=np.float64)
                            else:
                                use_feat = len(flow_src_c) < 15
                            if use_feat:
                                T_seed = T_feat
                                flow_src_c = orb_c[best_inl]
                                flow_dst_w = orb_w[best_inl]
                                dn = T_prev[:3, 3][None, :] - flow_dst_w
                                dn /= np.maximum(np.linalg.norm(dn, axis=-1, keepdims=True), 1e-9)
                                flow_nrm_w = dn
                                flow_w = np.ones(best_c, dtype=np.float64)
                                recovery_source = "feat_prev"

            # Under textureless backgrounds without verified feature matches, do not let drifting flow bias seed
            if tex_weak and recovery_source == "flow" and len(flow_src_c) > 0:
                T_seed = T_prior.copy()
                recovery_source = "prior"

            src_list, dst_list, nrm_list, w_list = [], [], [], []
            if len(flow_src_c) > 0:
                src_list.append(flow_src_c)
                dst_list.append(flow_dst_w)
                nrm_list.append(flow_nrm_w)
                w_list.append(flow_w)

            n_map_inliers = 0
            if self.use_keyframe_map and map_tree is not None and len(p_curr_c) >= 10:
                p_curr_seed_w = p_curr_c @ T_seed[:3, :3].T + T_seed[:3, 3][None, :]
                n_curr_seed_w = n_curr_c @ T_seed[:3, :3].T
                dists, nn_idx = map_tree.query(p_curr_seed_w, k=1)
                med_z = float(np.median(p_curr_c[:, 2]))
                map_gate = max(0.045 * med_z, 0.0025)
                cos_sim = np.sum(n_curr_seed_w * map_nrm_w[nn_idx], axis=-1)
                ok_map = (dists < map_gate) & (cos_sim > 0.55)
                n_map_inliers = int(ok_map.sum())
                # Under rec_guard, avoid letting unverified prior-frame map matches pull pose meters away
                min_map_req = 40 if (self.use_rec_guard and recovery_source == "prior") else 15
                if n_map_inliers >= min_map_req:
                    src_list.append(p_curr_c[ok_map])
                    dst_list.append(map_pts_w[nn_idx[ok_map]])
                    nrm_list.append(map_nrm_w[nn_idx[ok_map]])
                    w_list.append(np.full(n_map_inliers, 1.4, dtype=np.float64))

            if src_list:
                all_src = np.concatenate(src_list, axis=0)
                all_dst = np.concatenate(dst_list, axis=0)
                all_nrm = np.concatenate(nrm_list, axis=0)
                all_w = np.concatenate(w_list, axis=0)
            else:
                all_src = np.zeros((0, 3), dtype=np.float64)
                all_dst = np.zeros((0, 3), dtype=np.float64)
                all_nrm = np.zeros((0, 3), dtype=np.float64)
                all_w = np.zeros((0,), dtype=np.float64)

            sigma_step_out = None
            if self.use_epipolar_pnp:
                T_est = T_seed.copy()
                Sigma_ego = np.eye(6, dtype=np.float64) * 8e-4
                min_eig = 0.05
                gated = False
                eig_spectrum = None
            else:
                T_est, sigma_step, min_eig, gated, eig_spectrum = solve_point_to_plane_fisher_irls(
                    pts_src_c=all_src,
                    pts_dst_w=all_dst,
                    normals_dst_w=all_nrm,
                    prior_weights=all_w,
                    T_init=T_seed,
                    T_prior=T_prior,
                    use_fisher_gate=self.use_fisher_gate,
                    use_true_fisher_damping=self.use_true_fisher_damping,
                    use_calibrated_cov=self.use_calibrated_cov,
                    tex_conf=tex_conf,
                    inlier_ratio=inlier_ratio,
                    geom_min_eig_override=geom_min_eig_ovr,
                    geom_eig_spectrum_override=geom_eig_spec_ovr,
                    use_step_guard=(self.use_rec_guard and (recovery_source == "prior" or (recovery_source == "flow" and inlier_ratio < 0.18))),
                )
                sigma_step_out = sigma_step.copy()
                if self.use_calibrated_cov:
                    ref_res = results[cov_ref_idx]
                    dT_ref = T_est @ np.linalg.inv(ref_res.T_cam_est)
                    Ad = _se3_adjoint_np(dT_ref)
                    # Map-anchored frames damp accumulated drift; unanchored/gated frames carry forward more uncertainty.
                    rho_acc = 0.72 if (n_map_inliers >= 30 and not gated and not tex_weak) else 0.94
                    Sigma_ego = rho_acc * (Ad @ ref_res.Sigma_ego @ Ad.T) + sigma_step
                    Sigma_ego = 0.5 * (Sigma_ego + Sigma_ego.T)
                else:
                    Sigma_ego = sigma_step

            if self.use_keyframe_map and (t % 3 == 0) and len(p_curr_c) >= 20 and min_eig > 0.008:
                pw_new = p_curr_c @ T_est[:3, :3].T + T_est[:3, 3][None, :]
                nw_new = n_curr_c @ T_est[:3, :3].T
                if map_tree is not None:
                    d_exist, _ = map_tree.query(pw_new, k=1)
                    med_z = float(np.median(p_curr_c[:, 2]))
                    novel = d_exist > max(0.015 * med_z, 0.001)
                    if novel.sum() > 0 and len(map_pts_w) < 28000:
                        map_pts_w = np.concatenate([map_pts_w, pw_new[novel][:1200]], axis=0)
                        map_nrm_w = np.concatenate([map_nrm_w, nw_new[novel][:1200]], axis=0)
                        map_tree = cKDTree(map_pts_w)

            if min_eig > 0.002 and inlier_ratio >= 0.35 and not gated:
                kf_history.append((t, grays[t], depths[t], ~fg_curr, T_est.copy()))
                if len(kf_history) > 6:
                    kf_history.pop(0)

            results.append(
                EgoDecoupleFrameResult(
                    T_cam_est=T_est,
                    Sigma_ego=Sigma_ego,
                    fisher_min_eig=min_eig,
                    static_inlier_ratio=inlier_ratio,
                    degeneracy_gated=gated,
                    fisher_eigs=eig_spectrum,
                    flow_fwd=flow_fwd if self.cache_flow else None,
                    flow_bwd=flow_bwd if self.cache_flow else None,
                    tex_conf=tex_conf,
                    recovery_source=recovery_source,
                    sigma_step=sigma_step_out,
                )
            )
        return results


def align_monocular_depth_clean_submanifold(
    mono_pred: np.ndarray,
    ref_metric_depth: np.ndarray,
    static_mask: np.ndarray,
) -> tuple[str, float, float, float, float]:
    """Calibrates the monocular depth prediction on the static pixels of frame 0.
    Tests both Inverse-Depth Disparity (1/D ≈ a*p + b) and Direct Affine Depth (D ≈ a*p + b),
    returning (best_mode, a, b, d_min, d_max) with robust Cauchy IRLS.
    """
    valid = static_mask & (ref_metric_depth > 0.012) & (ref_metric_depth < 10.0) & np.isfinite(mono_pred) & (mono_pred > 1e-6)
    if valid.sum() < 40:
        valid = (ref_metric_depth > 0.012) & (ref_metric_depth < 10.0) & np.isfinite(mono_pred) & (mono_pred > 1e-6)
    if valid.sum() < 12:
        return "inv", 1.0, 0.0, 0.02, 8.0

    x = mono_pred[valid].astype(np.float64)
    z_ref = ref_metric_depth[valid].astype(np.float64)
    if float(np.std(z_ref)) < 1e-4:
        # Scalar working-distance standoff prior (e.g., monocular surgical endoscope ~80mm): preserve full 3D disparity relief.
        z_med = float(np.median(z_ref))
        x_med = max(float(np.median(x)), 1e-4)
        a_s = (0.82 / z_med) / x_med
        b_s = 0.18 / z_med
        return "inv", a_s, b_s, max(0.35 * z_med, 0.012), min(2.6 * z_med, 10.0)

    d_min = max(float(np.quantile(z_ref, 0.01)) * 0.55, 0.012)
    d_max = min(float(np.quantile(z_ref, 0.99)) * 1.65, 10.0)
    A = np.stack([x, np.ones_like(x)], axis=-1)

    def _fit_irls(target_y: np.ndarray):
        w = np.ones_like(x)
        a_f, b_f = 1.0, 0.0
        for _ in range(7):
            Aw = A * w[:, None]
            th, _, _, _ = np.linalg.lstsq(Aw, target_y * w, rcond=None)
            a_f, b_f = float(th[0]), float(th[1])
            res = np.abs(A @ th - target_y)
            mad = max(float(np.median(res)) * 1.4826, 1e-5)
            w = 1.0 / (1.0 + (res / (2.0 * mad)) ** 2)
        return a_f, b_f

    # Hypothesis 1: Disparity / Inverse Depth (1/D ≈ a * x + b)
    a_inv, b_inv = _fit_irls(1.0 / z_ref)
    z_hat_inv = np.clip(1.0 / np.maximum(a_inv * x + b_inv, 1e-4), d_min, d_max)
    err_inv = float(np.median(np.abs(z_hat_inv - z_ref) / z_ref)) if a_inv > 0 else 999.0

    # Hypothesis 2: Direct Relative Depth (D ≈ a * x + b) or Negative Disparity
    a_dir, b_dir = _fit_irls(z_ref)
    z_hat_dir = np.clip(a_dir * x + b_dir, d_min, d_max)
    err_dir = float(np.median(np.abs(z_hat_dir - z_ref) / z_ref))

    if err_inv <= err_dir:
        return "inv", a_inv, b_inv, d_min, d_max
    return "dir", a_dir, b_dir, d_min, d_max
