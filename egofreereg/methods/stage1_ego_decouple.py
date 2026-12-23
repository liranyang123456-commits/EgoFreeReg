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
    Sigma_ego: np.ndarray          # (6, 6) float64 Lie-algebra pose covariance
    fisher_min_eig: float          # smallest eigenvalue of normalized geometric Fisher matrix
    static_inlier_ratio: float     # fraction of valid pixels acting as static anchors
    degeneracy_gated: bool         # True if Fisher gate activated directional stabilization
    fisher_eigs: np.ndarray | None = None   # (6,) ascending eigenvalues of the dimensionless Fisher matrix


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


def compute_dis_flow(gray_prev: np.ndarray, gray_curr: np.ndarray) -> np.ndarray:
    """Dense multi-scale DIS optical flow prev -> curr: (H, W, 2) float32."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(8)
    dis.setPatchStride(3)
    return dis.calc(gray_prev, gray_curr, None)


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
) -> tuple[np.ndarray, np.ndarray]:
    """Static-background wide-baseline 3D-3D matches (ORB, optionally augmented with SIFT ratio test)."""
    H, W = depth_prev.shape
    m_prev = (static_prev & (depth_prev > 0.012) & (depth_prev < 12.0)).astype(np.uint8) * 255
    m_curr = (static_curr & (depth_curr > 0.012) & (depth_curr < 12.0)).astype(np.uint8) * 255
    p_curr_c, p_prev_w = [], []

    orb = cv2.ORB_create(nfeatures=n_orb, scaleFactor=1.2, nlevels=8)
    kp0, des0 = orb.detectAndCompute(gray_prev, m_prev)
    kp1, des1 = orb.detectAndCompute(gray_curr, m_curr)
    if des0 is not None and des1 is not None and len(kp0) >= 8 and len(kp1) >= 8:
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

    if use_sift:
        sift = cv2.SIFT_create(nfeatures=1200)
        ks0, ds0 = sift.detectAndCompute(gray_prev, m_prev)
        ks1, ds1 = sift.detectAndCompute(gray_curr, m_curr)
        if ds0 is not None and ds1 is not None and len(ks0) >= 6 and len(ks1) >= 6:
            raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ds0, ds1, k=2)
            for pair in raw:
                if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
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

    if len(p_curr_c) < 6:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.stack(p_curr_c, axis=0), np.stack(p_prev_w, axis=0)


def _estimate_pose_consensus_score(
    T_cand: np.ndarray,
    p_curr_c: np.ndarray,
    n_curr_c: np.ndarray,
    map_tree: cKDTree | None,
    map_nrm_w: np.ndarray,
    prev_tree: cKDTree | None = None,
    prev_nrm_w: np.ndarray | None = None,
) -> float:
    """Count geometrically consistent static background points (position + normal) against prior/map."""
    if len(p_curr_c) < 10:
        return 0.0
    pw = p_curr_c @ T_cand[:3, :3].T + T_cand[:3, 3][None, :]
    nw = n_curr_c @ T_cand[:3, :3].T
    med_z = float(np.median(p_curr_c[:, 2]))
    gate = max(0.045 * med_z, 0.0025)
    score = 0.0
    if map_tree is not None:
        dists, nn = map_tree.query(pw, k=1)
        cos_sim = np.sum(nw * map_nrm_w[nn], axis=-1)
        score = max(score, float(((dists < gate) & (cos_sim > 0.55)).sum()))
    if prev_tree is not None and prev_nrm_w is not None:
        dists_p, nn_p = prev_tree.query(pw, k=1)
        cos_p = np.sum(nw * prev_nrm_w[nn_p], axis=-1)
        score = max(score, 0.85 * float(((dists_p < gate) & (cos_p > 0.55)).sum()))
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
) -> tuple[np.ndarray, np.ndarray, float, bool, np.ndarray]:
    """Cauchy-IRLS point-to-plane / point-to-point pose solver with the observability gate.

    Returns the pose, its covariance, the smallest eigenvalue of the dimensionless Fisher matrix, whether the
    gate was active in any iteration, and the full (ascending) spectrum of that matrix.
    """
    T = T_init.astype(np.float64).copy()
    N = len(pts_src_c)
    if N < 6:
        Sigma_fallback = np.eye(6, dtype=np.float64) * 5e-3
        return (T_prior.copy() if T_prior is not None else T), Sigma_fallback, 0.0, True, np.zeros(6)

    char_len = max(float(np.median(pts_src_c[:, 2])), 0.025)
    adapt_cauchy = max(cauchy_scale * char_len, 0.0015)
    # S = diag(1, 1, 1, 1/l, 1/l, 1/l): expresses a rotation as an arc length at the scene depth l, so that all
    # six eigenvalues of S F S carry the unit of the translational block (1/m^2) and can share one floor.
    scale_vec = np.array([1.0, 1.0, 1.0, 1.0 / char_len, 1.0 / char_len, 1.0 / char_len], dtype=np.float64)

    Fisher_metric = np.eye(6, dtype=np.float64) * 1e-4
    min_eig_norm = 0.0
    eig_spectrum = np.zeros(6, dtype=np.float64)
    gated = False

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

        H_vis = J_plane.T @ (w[:, None] * J_plane)
        g_vis = J_plane.T @ (w * r_plane)

        # Centred, weight-normalised, dimensionless Fisher matrix (does not depend on the world origin, the
        # number of points, or the metric unit as long as the clamps on char_len and w_sum are inactive)
        w_sum = max(float(np.sum(w_rob)), 1.0)
        p_centroid = np.sum(w_rob[:, None] * pw, axis=0) / w_sum
        lever_c = (pw - p_centroid[None, :]) / max(char_len, 1e-3)
        J_centered_dimless = np.concatenate([normals_dst_w, np.cross(lever_c, normals_dst_w)], axis=-1)
        F_dimless = (J_centered_dimless.T @ (w_rob[:, None] * J_centered_dimless)) / w_sum
        eigvals_d, _ = np.linalg.eigh(F_dimless)
        min_eig_norm = float(max(eigvals_d[0], 0.0))
        eig_spectrum = np.maximum(eigvals_d, 0.0)

        # 3D flow correspondence anchor term
        w_p2p = (0.22 * w_rob) / sigma_z2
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
        H_tot = Fisher_metric + np.eye(6, dtype=np.float64) * 1e-4
        g_tot = g_vis.copy()

        if use_fisher_gate and (min_eig_norm < norm_fisher_thresh or w_sum < 18.0):
            gated = True
            # Damp only the eigen-directions of S F S that fall below the floor (0.25% of the largest eigenvalue)
            F_scaled = (scale_vec[:, None] * Fisher_metric) * scale_vec[None, :]
            ev_m, evec_m = np.linalg.eigh(F_scaled)
            floor_m = max(float(ev_m[-1]) * 0.0025, 0.15 / max(float(np.median(sigma_z2)), 1e-6))
            deficit_m = np.maximum(floor_m - ev_m, 0.0)
            if np.any(deficit_m > 0.0):
                V_metric = evec_m / scale_vec[:, None]
                H_gate = (V_metric * deficit_m[None, :]) @ V_metric.T
                H_tot = H_tot + H_gate
                if T_prior is not None:
                    xi_err = se3_log(torch.from_numpy(T @ np.linalg.inv(T_prior)).to(torch.float64)).numpy()
                    g_tot = g_tot + H_gate @ xi_err

        delta = -np.linalg.solve(H_tot, g_tot)
        if np.linalg.norm(delta) < 1e-7:
            break
        T = se3_exp(torch.from_numpy(delta)).numpy() @ T

    med_sig2 = max(float(np.median((0.0008 + 0.008 * pts_src_c[:, 2]) ** 2)), 1e-7)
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

        for t in range(1, T_len):
            T_prev = results[t - 1].T_cam_est
            if t >= 2:
                dT_vel = np.linalg.inv(results[t - 2].T_cam_est) @ T_prev
                xi_v = se3_log(torch.from_numpy(dT_vel).to(torch.float64)).numpy() * 0.78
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
                or (self.use_pose_consensus and inlier_ratio < 0.25)
            )
            if need_hybrid:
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
            src_list, dst_list, nrm_list, w_list = [], [], [], []
            if len(flow_src_c) > 0:
                src_list.append(flow_src_c)
                dst_list.append(flow_dst_w)
                nrm_list.append(flow_nrm_w)
                w_list.append(flow_w)

            if self.use_keyframe_map and map_tree is not None and len(p_curr_c) >= 10:
                p_curr_seed_w = p_curr_c @ T_seed[:3, :3].T + T_seed[:3, 3][None, :]
                n_curr_seed_w = n_curr_c @ T_seed[:3, :3].T
                dists, nn_idx = map_tree.query(p_curr_seed_w, k=1)
                med_z = float(np.median(p_curr_c[:, 2]))
                map_gate = max(0.045 * med_z, 0.0025)
                cos_sim = np.sum(n_curr_seed_w * map_nrm_w[nn_idx], axis=-1)
                ok_map = (dists < map_gate) & (cos_sim > 0.55)
                if ok_map.sum() >= 15:
                    src_list.append(p_curr_c[ok_map])
                    dst_list.append(map_pts_w[nn_idx[ok_map]])
                    nrm_list.append(map_nrm_w[nn_idx[ok_map]])
                    w_list.append(np.full(int(ok_map.sum()), 1.4, dtype=np.float64))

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

            if self.use_epipolar_pnp:
                T_est = T_seed.copy()
                Sigma_ego = np.eye(6, dtype=np.float64) * 8e-4
                min_eig = 0.05
                gated = False
                eig_spectrum = None
            else:
                T_est, Sigma_ego, min_eig, gated, eig_spectrum = solve_point_to_plane_fisher_irls(
                    pts_src_c=all_src,
                    pts_dst_w=all_dst,
                    normals_dst_w=all_nrm,
                    prior_weights=all_w,
                    T_init=T_seed,
                    T_prior=T_prior,
                    use_fisher_gate=self.use_fisher_gate,
                )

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

            results.append(
                EgoDecoupleFrameResult(
                    T_cam_est=T_est,
                    Sigma_ego=Sigma_ego,
                    fisher_min_eig=min_eig,
                    static_inlier_ratio=inlier_ratio,
                    degeneracy_gated=gated,
                    fisher_eigs=eig_spectrum,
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
