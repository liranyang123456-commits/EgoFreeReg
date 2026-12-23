"""Stage 2: rigidity router.

For each foreground target the router measures (i) the change of pairwise distances between flow-linked
3D points from frame t-1 to t and (ii) the residual of the observed points against the canonical shape
after rigid alignment. Both are invariant to any rigid transform of a whole frame. A noise floor that grows
with the Stage-1 translational uncertainty is subtracted, the result is smoothed with an exponential moving
average, and a single threshold decides between the rigid branch and the polyrigid branch.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from egofreereg.geometry.se3 import se3_exp, weighted_kabsch


@dataclass
class StrainRouteDecision:
    T_obj_rel_world: np.ndarray   # (4, 4) estimated world-frame rigid transport t-1 -> t
    raw_strain_mm: float          # RMS isometric edge strain + canonical shape mismatch (mm)
    rigid_res_mm: float           # RMS 3D residual after best global SE(3) fit (mm)
    ego_noise_floor_mm: float     # Expected apparent jitter floor from Sigma_ego
    net_deform_score_mm: float    # Normalized dimensionless strain % of object span
    ema_deform_score_mm: float    # Temporally smoothed strain %
    is_rigid: bool                # True -> Branch A (rigid solver), False -> Branch B


def estimate_blind_depth_noise_rel(depth: np.ndarray, static_mask: np.ndarray) -> float:
    """Blind Immerkær 3x3 Laplacian MAD estimator of relative depth noise sigma_z / z on static background."""
    from scipy.ndimage import binary_erosion, convolve

    z = depth.astype(np.float64)
    v = static_mask & (z > 0.012) & (z < 12.0)
    if v.sum() < 200:
        return 0.0
    ve = binary_erosion(v, iterations=2)
    if ve.sum() < 100:
        return 0.0
    k = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    resp = convolve(z, k, mode="nearest")
    rel = np.abs(resp[ve]) / (6.0 * np.maximum(z[ve], 0.05))
    return float(np.clip(np.median(rel) / 0.6745, 0.0, 0.05))


def smooth_depth_bilateral(depth: np.ndarray, sigma_z_rel: float, radius: int = 2, sigma_space: float = 1.6) -> np.ndarray:
    """Edge-preserving normalized joint bilateral filter scaled per pixel to blind depth noise sigma_z / z.

    Unlike calling cv2.bilateralFilter separately on numerator and denominator (which applies mismatched
    range kernels to z*w vs. w and biases depth edges), this applies identical spatial/range/validity
    weights to both sums.
    """
    if sigma_z_rel <= 0.0012:
        return depth
    valid = (depth > 0.012) & (depth < 12.0)
    if valid.sum() < 50:
        return depth
    z_f = depth.astype(np.float32)
    v_f = valid.astype(np.float32)
    H, W = z_f.shape
    sig_r = np.maximum(3.0 * float(sigma_z_rel) * z_f, 0.002).astype(np.float32)
    inv_2sig_r2 = 0.5 / (sig_r * sig_r)
    z_pad = np.pad(z_f, radius, mode="edge")
    v_pad = np.pad(v_f, radius, mode="constant", constant_values=0.0)
    num = np.zeros_like(z_f, dtype=np.float32)
    den = np.zeros_like(z_f, dtype=np.float32)
    inv_2sig_s2 = 0.5 / (sigma_space * sigma_space)
    for dy in range(-radius, radius + 1):
        y0 = radius + dy
        for dx in range(-radius, radius + 1):
            x0 = radius + dx
            ws = float(np.exp(-(dy * dy + dx * dx) * inv_2sig_s2))
            zn = z_pad[y0:y0 + H, x0:x0 + W]
            vn = v_pad[y0:y0 + H, x0:x0 + W]
            diff = zn - z_f
            w = (ws * vn) * np.exp(-(diff * diff) * inv_2sig_r2)
            num += w * zn
            den += w
    return np.where(valid & (den > 1e-6), num / np.maximum(den, 1e-6), z_f).astype(np.float32)


class RigiditySpectrumRouter:
    """Discriminates Rigid vs. Non-Rigid/Articulated targets in the ego-decoupled World frame."""

    def __init__(
        self,
        strain_pct_thresh: float = 0.28,  # routing threshold tau_s, in % of the target span above ego floor
        ema_alpha: float = 0.65,
        use_blind_noise_floor: bool = False,
        depth_noise_gain: float = 1.0,
    ):
        self.strain_pct_thresh = strain_pct_thresh
        self.ema_alpha = ema_alpha
        self.use_blind_noise_floor = use_blind_noise_floor
        self.depth_noise_gain = depth_noise_gain
        self._ema_state: dict[int, float] = {}
        self._T_cum_state: dict[int, np.ndarray] = {}

    def reset(self):
        self._ema_state.clear()
        self._T_cum_state.clear()

    def set_initial_pose(self, target_id: int, T_obj0_world: np.ndarray):
        self._T_cum_state[target_id] = T_obj0_world.astype(np.float64).copy()

    def evaluate_target(
        self,
        target_id: int,
        V_canon: np.ndarray,
        gray_prev: np.ndarray,
        gray_curr: np.ndarray,
        depth_prev: np.ndarray,
        depth_curr: np.ndarray,
        mask_prev: np.ndarray,
        mask_curr: np.ndarray,
        T_cam_prev: np.ndarray,
        T_cam_curr: np.ndarray,
        Sigma_ego_curr: np.ndarray,
        K: np.ndarray,
        flow_precomputed: np.ndarray | None = None,
        flow_bwd_precomputed: np.ndarray | None = None,
        F_canon: np.ndarray | None = None,
        sigma_z_rel: float = 0.0,
    ) -> StrainRouteDecision:
        H, W = depth_prev.shape
        obj_span_m = max(float(np.linalg.norm(V_canon.max(axis=0) - V_canon.min(axis=0))), 0.012)
        obj_span_mm = obj_span_m * 1000.0

        ego_std_mm = float(np.sqrt(max(np.trace(Sigma_ego_curr[:3, :3]), 0.0))) * 1000.0
        ego_floor_pct = min((ego_std_mm / obj_span_mm) * 100.0, 2.2) + 0.15
        depth_floor_pct = 0.0
        if self.use_blind_noise_floor and sigma_z_rel > 0.0012:
            depth_prev = smooth_depth_bilateral(depth_prev, sigma_z_rel)
            depth_curr = smooth_depth_bilateral(depth_curr, sigma_z_rel)
            fg_z = depth_curr[mask_curr & (depth_curr > 0.012) & (depth_curr < 12.0)]
            if fg_z.size >= 10:
                z_obj_m = float(np.median(fg_z))
                # Bilateral filter attenuates i.i.d. depth noise to ~0.35x; subtract in quadrature.
                depth_floor_pct = min((self.depth_noise_gain * 0.35 * sigma_z_rel * z_obj_m / obj_span_m) * 100.0, 4.0)

        if flow_precomputed is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow = dis.calc(gray_prev, gray_curr, None)
        else:
            flow = flow_precomputed
        if flow_bwd_precomputed is None:
            dis_bwd = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow_bwd = dis_bwd.calc(gray_curr, gray_prev, None)
        else:
            flow_bwd = flow_bwd_precomputed

        ys, xs = np.nonzero(mask_prev & (depth_prev > 0.012) & (depth_prev < 12.0))
        T_rel = np.eye(4, dtype=np.float64)
        inc_strain_mm = 0.0
        inc_res_mm = 0.0

        rng = np.random.default_rng(target_id * 97 + 13)
        if len(xs) >= 14:
            if len(xs) > 550:
                sel = rng.choice(len(xs), size=550, replace=False)
                xs, ys = xs[sel], ys[sel]
            fx = xs + flow[ys, xs, 0]
            fy = ys + flow[ys, xs, 1]
            ix, iy = np.round(fx).astype(int), np.round(fy).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            if ok.sum() >= 12:
                xs_o, ys_o, fx_o, fy_o, ix_o, iy_o = xs[ok], ys[ok], fx[ok], fy[ok], ix[ok], iy[ok]
                # Forward-backward flow consistency gate (prevents close-range textureless flow blow-up)
                fb_u = flow[ys_o, xs_o, 0] + flow_bwd[iy_o, ix_o, 0]
                fb_v = flow[ys_o, xs_o, 1] + flow_bwd[iy_o, ix_o, 1]
                fb_err = np.hypot(fb_u, fb_v)
                f_mag = np.hypot(flow[ys_o, xs_o, 0], flow[ys_o, xs_o, 1])
                fb_ok = fb_err < np.maximum(2.0, 0.12 * f_mag)
                if fb_ok.sum() >= 12:
                    xs_o, ys_o, fx_o, fy_o, ix_o, iy_o = (
                        xs_o[fb_ok], ys_o[fb_ok], fx_o[fb_ok], fy_o[fb_ok], ix_o[fb_ok], iy_o[fb_ok]
                    )
                z0 = depth_prev[ys_o, xs_o].astype(np.float64)
                z1 = depth_curr[iy_o, ix_o].astype(np.float64)
                ok2 = mask_curr[iy_o, ix_o] & (z1 > 0.012) & (z1 < 12.0) & (np.abs(z1 - z0) < 0.8 * obj_span_m + 0.08)
                if ok2.sum() >= 10:
                    xs_o, ys_o, fx_o, fy_o, z0, z1 = xs_o[ok2], ys_o[ok2], fx_o[ok2], fy_o[ok2], z0[ok2], z1[ok2]
                    p0_c = np.stack([(xs_o - K[0, 2]) * z0 / K[0, 0], (ys_o - K[1, 2]) * z0 / K[1, 1], z0], axis=-1)
                    p1_c = np.stack([(fx_o - K[0, 2]) * z1 / K[0, 0], (fy_o - K[1, 2]) * z1 / K[1, 1], z1], axis=-1)
                    p0_w = p0_c @ T_cam_prev[:3, :3].T + T_cam_prev[:3, 3][None, :]
                    p1_w = p1_c @ T_cam_curr[:3, :3].T + T_cam_curr[:3, 3][None, :]

                    # 3-point RANSAC Kabsch to reject foreground flow outliers before IRLS refinement
                    M_pts = len(p0_w)
                    p0_th, p1_th = torch.from_numpy(p0_w), torch.from_numpy(p1_w)
                    best_inl = None
                    best_cnt = -1
                    inl_thr = max(0.06 * obj_span_m, 0.004)
                    if M_pts >= 6:
                        for _ in range(36):
                            tri = rng.choice(M_pts, size=3, replace=False)
                            Tc = weighted_kabsch(p0_th[tri], p1_th[tri]).numpy()
                            rc = np.linalg.norm((p0_w @ Tc[:3, :3].T + Tc[:3, 3][None, :]) - p1_w, axis=-1)
                            inl = rc < inl_thr
                            cnt = int(inl.sum())
                            if cnt > best_cnt:
                                best_cnt = cnt
                                best_inl = inl
                    if best_inl is not None and best_cnt >= 6:
                        T_rel = weighted_kabsch(p0_th[best_inl], p1_th[best_inl]).numpy()
                    else:
                        T_rel = weighted_kabsch(p0_th, p1_th).numpy()
                    res0 = np.linalg.norm((p0_w @ T_rel[:3, :3].T + T_rel[:3, 3][None, :]) - p1_w, axis=-1)
                    mad = max(float(np.median(res0)) * 1.4826, 0.0005)
                    w_irls = 1.0 / (1.0 + (res0 / (2.5 * mad)) ** 2)
                    T_rel = weighted_kabsch(p0_th, p1_th, torch.from_numpy(w_irls)).numpy()

                    # Motion-consistency guard: reject physically impossible single-frame flow flips (> 30 deg)
                    cos_rot = float(np.clip((np.trace(T_rel[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
                    rot_deg = float(np.degrees(np.arccos(cos_rot)))
                    if rot_deg > 30.0:
                        T_rel = np.eye(4, dtype=np.float64)
                        T_rel[:3, 3] = np.median(p1_w - p0_w, axis=0)

                    res_r = np.linalg.norm((p0_w @ T_rel[:3, :3].T + T_rel[:3, 3][None, :]) - p1_w, axis=-1)
                    inc_res_mm = float(np.quantile(res_r, 0.65) * 1000.0)

                    M = len(p0_w)
                    npairs = min(350, M * (M - 1) // 2)
                    ia = rng.integers(0, M, size=npairs)
                    ib = (ia + rng.integers(1, max(M, 2), size=npairs)) % M
                    dl = np.abs(np.linalg.norm(p1_w[ia] - p1_w[ib], axis=-1) - np.linalg.norm(p0_w[ia] - p0_w[ib], axis=-1))
                    inc_strain_mm = float(np.quantile(dl, 0.68) * 1000.0)

        # Cumulative Canonical-to-Current 3D Rigid Shape Deviation Test (with front-facing alignment)
        T_cum = T_rel @ self._T_cum_state.get(target_id, np.eye(4, dtype=np.float64))
        yc, xc = np.nonzero(mask_curr & (depth_curr > 0.012) & (depth_curr < 12.0))
        canon_mismatch_mm = 0.0
        if len(xc) >= 20:
            if len(xc) > 700:
                sel = rng.choice(len(xc), size=700, replace=False)
                xc, yc = xc[sel], yc[sel]
            zc = depth_curr[yc, xc].astype(np.float64)
            pc = np.stack([(xc - K[0, 2]) * zc / K[0, 0], (yc - K[1, 2]) * zc / K[1, 1], zc], axis=-1)
            pw = pc @ T_cam_curr[:3, :3].T + T_cam_curr[:3, 3][None, :]

            if F_canon is not None and len(F_canon) > 0:
                v0, v1, v2 = V_canon[F_canon[:, 0]], V_canon[F_canon[:, 1]], V_canon[F_canon[:, 2]]
                fn = np.cross(v1 - v0, v2 - v0)
                v_nrm = np.zeros_like(V_canon)
                np.add.at(v_nrm, F_canon[:, 0], fn)
                np.add.at(v_nrm, F_canon[:, 1], fn)
                np.add.at(v_nrm, F_canon[:, 2], fn)
                v_rad_nrm = v_nrm / np.maximum(np.linalg.norm(v_nrm, axis=-1, keepdims=True), 1e-12)
            else:
                v_cent = V_canon.mean(axis=0, keepdims=True)
                v_rad_nrm = V_canon - v_cent
                v_rad_nrm /= np.maximum(np.linalg.norm(v_rad_nrm, axis=-1, keepdims=True), 1e-9)
            cam_w = T_cam_curr[:3, 3]
            cauchy_s = 0.06 * obj_span_m
            rot_scale2 = max((0.5 * obj_span_m) ** 2, 1e-5)
            D_scale = np.diag([1.0, 1.0, 1.0, rot_scale2, rot_scale2, rot_scale2])

            def _fit_canonical_p2pl(T_init: np.ndarray) -> tuple[np.ndarray, float]:
                T_cur = T_init.copy()
                for _ in range(7):
                    R_c, t_c = T_cur[:3, :3], T_cur[:3, 3]
                    Vm = V_canon @ R_c.T + t_c[None, :]
                    Nm = v_rad_nrm @ R_c.T
                    vdir = cam_w[None, :] - Vm
                    vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-9)
                    front = np.sum(Nm * vdir, axis=-1) > -0.20
                    Vf = Vm[front] if front.sum() >= 25 else Vm
                    Nf = Nm[front] if front.sum() >= 25 else Nm
                    dists, nn = cKDTree(Vf).query(pw, k=1)
                    gate = dists < (0.38 * obj_span_m)
                    if gate.sum() < 10:
                        break
                    p_o, v_m, n_m = pw[gate], Vf[nn[gate]], Nf[nn[gate]]
                    v_rel = v_m - t_c[None, :]
                    diff = v_m - p_o
                    r_pl = np.sum(diff * n_m, axis=-1)
                    w_r = 1.0 / (1.0 + (r_pl / cauchy_s) ** 2 + np.sum(diff ** 2, axis=-1) / (4.0 * cauchy_s ** 2))
                    J = np.concatenate([n_m, np.cross(v_rel, n_m)], axis=-1)
                    H_gn = J.T @ (w_r[:, None] * J)
                    g_gn = J.T @ (w_r * r_pl)
                    # Add weak isotropic point-to-point term to stabilize smooth shafts/cylinders
                    w_p = 0.25 * w_r
                    sw = float(np.sum(w_p))
                    H_p = np.zeros((6, 6), dtype=np.float64)
                    H_p[0, 0] = H_p[1, 1] = H_p[2, 2] = sw
                    wx, wy, wz = v_rel[:, 0], v_rel[:, 1], v_rel[:, 2]
                    sx, sy, sz = float(np.sum(w_p * wx)), float(np.sum(w_p * wy)), float(np.sum(w_p * wz))
                    Sc = np.array([[0.0, sz, -sy], [-sz, 0.0, sx], [sy, -sx, 0.0]], dtype=np.float64)
                    H_p[:3, 3:], H_p[3:, :3] = Sc, Sc.T
                    xx, yy, zz = float(np.sum(w_p * wx * wx)), float(np.sum(w_p * wy * wy)), float(np.sum(w_p * wz * wz))
                    xy, xz, yz = float(np.sum(w_p * wx * wy)), float(np.sum(w_p * wx * wz)), float(np.sum(w_p * wy * wz))
                    H_p[3:, 3:] = np.array([[yy + zz, -xy, -xz], [-xy, xx + zz, -yz], [-xz, -yz, xx + yy]], dtype=np.float64)
                    g_p = np.zeros(6, dtype=np.float64)
                    g_p[:3] = np.sum(w_p[:, None] * diff, axis=0)
                    g_p[3:] = np.sum(w_p[:, None] * np.cross(v_rel, diff), axis=0)
                    delta = -np.linalg.solve(H_gn + H_p + D_scale * 2e-3, g_gn + g_p)
                    if np.linalg.norm(delta) < 1e-6:
                        break
                    d_se3 = se3_exp(torch.from_numpy(delta)).numpy()
                    T_next = np.eye(4, dtype=np.float64)
                    T_next[:3, :3] = d_se3[:3, :3] @ R_c
                    T_next[:3, 3] = t_c + d_se3[:3, 3]
                    T_cur = T_next
                Vm_f = V_canon @ T_cur[:3, :3].T + T_cur[:3, 3][None, :]
                Nm_f = v_rad_nrm @ T_cur[:3, :3].T
                d_f, nn_f = cKDTree(Vm_f).query(pw, k=1)
                pl_f = np.abs(np.sum((pw - Vm_f[nn_f]) * Nm_f[nn_f], axis=-1))
                res_mm = float(np.quantile(np.minimum(d_f, pl_f), 0.68) * 1000.0)
                return T_cur, res_mm

            # Evaluate both flow-propagated and previous-pose seeds to reject optical-flow shaft-sliding jumps
            T_prev_seed = self._T_cum_state.get(target_id, np.eye(4, dtype=np.float64))
            T_flow_seed = T_rel @ T_prev_seed
            T_fit_flow, res_flow_mm = _fit_canonical_p2pl(T_flow_seed)
            T_fit_prev, res_prev_mm = _fit_canonical_p2pl(T_prev_seed)
            if res_prev_mm < res_flow_mm:
                T_cum, canon_mismatch_mm = T_fit_prev, res_prev_mm
            else:
                T_cum, canon_mismatch_mm = T_fit_flow, res_flow_mm
            self._T_cum_state[target_id] = T_cum

        inc_strain_pct = (inc_strain_mm / obj_span_mm) * 100.0
        canon_pct = (canon_mismatch_mm / obj_span_mm) * 100.0
        # Canonical-first dual guard: if the observed 3D surface conforms tightly to the rigid canonical
        # template (canon_pct < 0.48%), tangential optical-flow sliding cannot trigger a false non-rigid route.
        if canon_pct < 0.48:
            raw_pct = canon_pct
        else:
            raw_pct = max(canon_pct, 0.75 * canon_pct + 0.35 * inc_strain_pct)
        raw_deform_mm = (raw_pct / 100.0) * obj_span_mm
        if depth_floor_pct > 0.0:
            raw_denoised_pct = float(np.sqrt(max(0.0, raw_pct ** 2 - depth_floor_pct ** 2)))
            net_pct = max(0.0, raw_denoised_pct - ego_floor_pct)
        else:
            net_pct = max(0.0, raw_pct - ego_floor_pct)

        prev_ema = self._ema_state.get(target_id, net_pct)
        ema_pct = (1.0 - self.ema_alpha) * prev_ema + self.ema_alpha * net_pct
        self._ema_state[target_id] = ema_pct

        return StrainRouteDecision(
            T_obj_rel_world=T_rel,
            raw_strain_mm=raw_deform_mm,
            rigid_res_mm=inc_res_mm,
            ego_noise_floor_mm=ego_std_mm,
            net_deform_score_mm=net_pct,
            ema_deform_score_mm=ema_pct,
            is_rigid=(ema_pct <= self.strain_pct_thresh),
        )
