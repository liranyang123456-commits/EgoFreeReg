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
from scipy.ndimage import binary_erosion, convolve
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
    deform_prob: float = 0.0      # Continuous deformation posterior p_def in [0, 1]
    z_score: float = 0.0          # Dimensionless noise-normalized canonical residual (q68)
    noise_sigma_m: float = 0.0    # Median propagated surface-normal depth noise std (m)
    canon_res_pct: float = 0.0    # Raw point-to-triangle canonical residual (% of span)
    excess_def_pct: float = 0.0   # Noise-adjusted excess deformation (% of span)
    sigma_z_rel_est: float = 0.0  # Relative depth noise sigma_z / z used by router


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


def smooth_depth_bilateral_with_std(
    depth: np.ndarray,
    sigma_z_rel: float,
    radius: int = 2,
    sigma_space: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint bilateral filter that also returns exact per-pixel propagated depth std.

    Because the same weights apply to numerator and denominator, the variance attenuation factor
    for i.i.d. pixel noise is exactly sqrt(sum_j w_ij^2) / sum_j w_ij (no empirical constant).
    """
    if sigma_z_rel <= 0.0012:
        return depth.astype(np.float32), np.zeros_like(depth, dtype=np.float32)
    valid = (depth > 0.012) & (depth < 12.0)
    if valid.sum() < 50:
        return depth.astype(np.float32), np.zeros_like(depth, dtype=np.float32)
    z_f = depth.astype(np.float32)
    v_f = valid.astype(np.float32)
    H, W = z_f.shape
    sig_r = np.maximum(3.0 * float(sigma_z_rel) * z_f, 0.002).astype(np.float32)
    inv_2sig_r2 = 0.5 / (sig_r * sig_r)
    z_pad = np.pad(z_f, radius, mode="edge")
    v_pad = np.pad(v_f, radius, mode="constant", constant_values=0.0)
    num = np.zeros_like(z_f, dtype=np.float32)
    den = np.zeros_like(z_f, dtype=np.float32)
    w2_sum = np.zeros_like(z_f, dtype=np.float32)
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
            w2_sum += w * w
    den_s = np.maximum(den, 1e-6)
    z_out = np.where(valid & (den > 1e-6), num / den_s, z_f).astype(np.float32)
    atten = np.where(valid & (den > 1e-6), np.sqrt(w2_sum) / den_s, 1.0).astype(np.float32)
    sig_out = (atten * float(sigma_z_rel) * z_out).astype(np.float32)
    return z_out, sig_out


def _build_surface_cache(V_canon: np.ndarray, F_canon: np.ndarray) -> dict:
    """Precompute canonical-space surface samples and triangle geometry once per target."""
    v0 = V_canon[F_canon[:, 0]]
    v1 = V_canon[F_canon[:, 1]]
    v2 = V_canon[F_canon[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn_raw, axis=-1, keepdims=True)
    areas = 0.5 * fn_len[:, 0]
    f_nrm = fn_raw / np.maximum(fn_len, 1e-12)
    n_samp = min(max(3000, len(F_canon) * 2), 6000)
    probs = areas / max(float(areas.sum()), 1e-18)
    rng = np.random.default_rng(123)
    f_sel = rng.choice(len(F_canon), size=n_samp, p=probs)
    r1 = np.sqrt(rng.random(n_samp))
    r2 = rng.random(n_samp)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    S = v0[f_sel] * b0[:, None] + v1[f_sel] * b1[:, None] + v2[f_sel] * b2[:, None]
    c_all = (v0 + v1 + v2) / 3.0
    S_all = np.concatenate([S, c_all], axis=0)
    F_all = np.concatenate([f_sel, np.arange(len(F_canon), dtype=np.int64)], axis=0)
    N_all = f_nrm[F_all]
    if len(V_canon) >= 3:
        c_loc = V_canon.mean(axis=0)
        ev_c, evecs = np.linalg.eigh(np.cov((V_canon - c_loc).T))
        pe_c = np.sqrt(np.maximum(ev_c, 1e-12))
        el_mid = float(pe_c[2] / pe_c[1])
        ax_c = evecs[:, 2]
        proj_c = V_canon @ ax_c
        ax_min = float(proj_c.min())
        ax_max = float(proj_c.max())
    else:
        c_loc = np.zeros(3, dtype=np.float64)
        el_mid = 1.0
        ax_c = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ax_min = 0.0
        ax_max = 0.0
    return {
        "v0": v0,
        "v1": v1,
        "v2": v2,
        "f_nrm": f_nrm,
        "S_all": S_all,
        "F_all": F_all,
        "N_all": N_all,
        "tree": cKDTree(S_all),
        "c_loc": c_loc,
        "el_mid": el_mid,
        "ax_c": ax_c,
        "ax_min": ax_min,
        "ax_max": ax_max,
        "ax_len": max(ax_max - ax_min, 1e-6),
    }


def _rot_axis_angle(axis: np.ndarray, ang_rad: float) -> np.ndarray:
    a = axis / max(float(np.linalg.norm(axis)), 1e-12)
    K_mat = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(ang_rad) * K_mat + (1.0 - np.cos(ang_rad)) * (K_mat @ K_mat)


def _point_to_triangle_canon(P: np.ndarray, cache: dict, k_tri: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact distance from canonical query points P (M, 3) to nearest candidate mesh triangles."""
    _, nn = cache["tree"].query(P, k=min(k_tri, len(cache["S_all"])))
    if nn.ndim == 1:
        nn = nn[:, None]
    cf = cache["F_all"][nn]
    a, b, c = cache["v0"][cf], cache["v1"][cf], cache["v2"][cf]
    p = P[:, None, :]
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)
    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)
    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    den = np.where(np.abs(va + vb + vc) > 1e-18, va + vb + vc, 1e-18)
    closest = a + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]
    m = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    closest = np.where(m[..., None], a + ac * np.clip(d2 / np.maximum(d2 - d6, 1e-18), 0.0, 1.0)[..., None], closest)
    m = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    closest = np.where(m[..., None], a + ab * np.clip(d1 / np.maximum(d1 - d3, 1e-18), 0.0, 1.0)[..., None], closest)
    m = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    closest = np.where(
        m[..., None],
        b + (c - b) * np.clip((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18), 0.0, 1.0)[..., None],
        closest,
    )
    closest = np.where(((d6 >= 0.0) & (d5 <= d6))[..., None], c, closest)
    closest = np.where(((d3 >= 0.0) & (d4 <= d3))[..., None], b, closest)
    closest = np.where(((d1 <= 0.0) & (d2 <= 0.0))[..., None], a, closest)
    dists = np.linalg.norm(p - closest, axis=-1)
    bi = np.argmin(dists, axis=-1)
    idx = np.arange(len(P))
    best_f = cf[idx, bi]
    return dists[idx, bi], closest[idx, bi], cache["f_nrm"][best_f]


class RigiditySpectrumRouter:
    """Discriminates Rigid vs. Non-Rigid/Articulated targets in the ego-decoupled World frame."""

    def __init__(
        self,
        strain_pct_thresh: float = 0.28,  # routing threshold tau_s, in % of the target span above ego floor
        ema_alpha: float = 0.65,
        use_blind_noise_floor: bool = False,
        depth_noise_gain: float = 1.0,
        use_p2tri_soft: bool = False,
        z_hi: float = 1.18,
        z_lo: float = 0.92,
        z_mid: float = 1.08,
        z_temp: float = 0.25,
        disc_floor_frac: float | None = None,
        coh_z_scale: float = 2.2,
        use_v5_guard: bool = False,
        use_nullspace_align: bool = False,
        ns_cond_thresh: float = 400.0,
        ns_z_trig: float = 0.85,
        use_slender_guard: bool = False,
        use_slender_reacq: bool = False,
        slender_el_thresh: float = 4.0,
        slender_min_ax_frac: float = 0.12,
        slender_min_px: int = 180,
        slender_max_tilt_deg: float = 32.0,
        slender_max_ax_jump_frac: float = 0.28,
    ):
        self.strain_pct_thresh = strain_pct_thresh
        self.ema_alpha = ema_alpha
        self.use_blind_noise_floor = use_blind_noise_floor
        self.depth_noise_gain = depth_noise_gain
        self.use_p2tri_soft = use_p2tri_soft
        self.use_v5_guard = use_v5_guard
        self.use_nullspace_align = use_nullspace_align
        self.ns_cond_thresh = ns_cond_thresh
        self.ns_z_trig = ns_z_trig
        self.use_slender_guard = use_slender_guard
        self.use_slender_reacq = bool(use_slender_reacq)
        self.slender_el_thresh = slender_el_thresh
        self.slender_min_ax_frac = slender_min_ax_frac
        self.slender_min_px = slender_min_px
        self.slender_min_zdot = float(np.cos(np.radians(slender_max_tilt_deg)))
        self.slender_max_ax_jump_frac = slender_max_ax_jump_frac
        self.z_hi = z_hi
        self.z_lo = z_lo
        self.z_mid = z_mid
        self.z_temp = z_temp
        if disc_floor_frac is None:
            self.disc_floor_frac = 0.0022 if (use_v5_guard and not use_nullspace_align) else 0.0010
        else:
            self.disc_floor_frac = float(disc_floor_frac)
        self.coh_z_scale = coh_z_scale
        self._ema_state: dict[int, float] = {}
        self._z_ema_state: dict[int, float] = {}
        self._is_rigid_state: dict[int, bool] = {}
        self._T_cum_state: dict[int, np.ndarray] = {}
        self._T_prev_cum_state: dict[int, np.ndarray] = {}
        self._canon_cache: dict[int, tuple[tuple[int, int, float], dict]] = {}
        self._slender_clip_streak: dict[int, int] = {}

    def reset(self):
        self._ema_state.clear()
        self._z_ema_state.clear()
        self._is_rigid_state.clear()
        self._T_cum_state.clear()
        self._T_prev_cum_state.clear()
        self._canon_cache.clear()
        self._slender_clip_streak.clear()

    def set_initial_pose(self, target_id: int, T_obj0_world: np.ndarray):
        self._T_cum_state[target_id] = T_obj0_world.astype(np.float64).copy()
        self._T_prev_cum_state[target_id] = T_obj0_world.astype(np.float64).copy()

    def _get_surface_cache(self, target_id: int, V_canon: np.ndarray, F_canon: np.ndarray) -> dict:
        sig = (len(V_canon), len(F_canon), float(V_canon[0, 0]) if len(V_canon) else 0.0)
        cached = self._canon_cache.get(target_id)
        if cached is None or cached[0] != sig:
            cache = _build_surface_cache(V_canon, F_canon)
            self._canon_cache[target_id] = (sig, cache)
            return cache
        return cached[1]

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
        depth_prev_filt: np.ndarray | None = None,
        depth_curr_filt: np.ndarray | None = None,
        depth_std_curr: np.ndarray | None = None,
    ) -> StrainRouteDecision:
        H, W = depth_prev.shape
        obj_span_m = max(float(np.linalg.norm(V_canon.max(axis=0) - V_canon.min(axis=0))), 0.012)
        obj_span_mm = obj_span_m * 1000.0

        depth_curr_raw = depth_curr
        ego_std_mm = float(np.sqrt(max(np.trace(Sigma_ego_curr[:3, :3]), 0.0))) * 1000.0
        ego_floor_pct = min((ego_std_mm / obj_span_mm) * 100.0, 2.2) + 0.15
        depth_floor_pct = 0.0
        sig_map_curr = None
        if self.use_p2tri_soft:
            if depth_prev_filt is not None:
                depth_prev = depth_prev_filt
            elif sigma_z_rel > 0.0012:
                depth_prev, _ = smooth_depth_bilateral_with_std(depth_prev, sigma_z_rel)
            if depth_curr_filt is not None and depth_std_curr is not None:
                depth_curr = depth_curr_filt
                sig_map_curr = depth_std_curr
            elif sigma_z_rel > 0.0012:
                depth_curr, sig_map_curr = smooth_depth_bilateral_with_std(depth_curr, sigma_z_rel)
            else:
                sig_map_curr = np.zeros_like(depth_curr, dtype=np.float32)
        elif self.use_blind_noise_floor and sigma_z_rel > 0.0012:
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

                    # Motion-consistency guard: reject physically impossible single-frame flow flips
                    cos_rot = float(np.clip((np.trace(T_rel[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
                    rot_deg = float(np.degrees(np.arccos(cos_rot)))
                    t_rel_norm = float(np.linalg.norm(T_rel[:3, 3]))
                    if self.use_v5_guard:
                        if rot_deg > 30.0 or t_rel_norm > (0.35 * obj_span_m):
                            T_rel = np.eye(4, dtype=np.float64)
                            med_dt = np.median(p1_w - p0_w, axis=0)
                            if float(np.linalg.norm(med_dt)) <= (0.35 * obj_span_m):
                                T_rel[:3, 3] = med_dt
                    elif rot_deg > 30.0:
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

        # Cumulative Canonical-to-Current 3D Rigid Shape Deviation Test
        T_cum = T_rel @ self._T_cum_state.get(target_id, np.eye(4, dtype=np.float64))
        canon_mismatch_mm = 0.0
        z_score_cur = 0.0
        noise_sigma_m = self.disc_floor_frac * obj_span_m
        excess_def_pct = 0.0

        if self.use_p2tri_soft and F_canon is not None and len(F_canon) > 0:
            # Gauge-invariant two-phase exact point-to-triangle canonical residual with:
            # (1) bilateral-filtered amplitude z_amp normalized by propagated depth std + full 6x6
            #     lever-arm ego covariance, and (2) raw-depth orthogonalized lag-2/3 spatial
            #     autocorrelation z_coh to reject white pixel noise and residual rigid pose bias.
            m_er = binary_erosion(mask_curr, iterations=1)
            valid_filt = (depth_curr > 0.012) & (depth_curr < 12.0)
            m_use = m_er if (m_er & valid_filt).sum() >= 30 else mask_curr
            yc, xc = np.nonzero(m_use & valid_filt)
            if len(xc) >= 25:
                z_all = depth_curr[yc, xc].astype(np.float64)
                z_med = float(np.median(z_all))
                keep_z = np.abs(z_all - z_med) < (0.85 * obj_span_m + 4.0 * max(sigma_z_rel * z_med, 0.003))
                if keep_z.sum() >= 25:
                    xc, yc, z_all = xc[keep_z], yc[keep_z], z_all[keep_z]
                sig_z_all = sig_map_curr[yc, xc].astype(np.float64) if sig_map_curr is not None else np.zeros_like(z_all)
                pc_all = np.stack([(xc - K[0, 2]) * z_all / K[0, 0], (yc - K[1, 2]) * z_all / K[1, 1], z_all], axis=-1)
                ray_c_all = pc_all / np.maximum(np.linalg.norm(pc_all, axis=-1, keepdims=True), 1e-9)
                pw_all = pc_all @ T_cam_curr[:3, :3].T + T_cam_curr[:3, 3][None, :]
                ray_w_all = ray_c_all @ T_cam_curr[:3, :3].T
                cam_w = T_cam_curr[:3, 3]

                if len(pw_all) > 650:
                    sel = rng.choice(len(pw_all), size=650, replace=False)
                    pw_fit = pw_all[sel]
                else:
                    pw_fit = pw_all

                cache = self._get_surface_cache(target_id, V_canon, F_canon)
                cauchy_s = 0.06 * obj_span_m
                rot_scale2 = max((0.5 * obj_span_m) ** 2, 1e-5)
                D_scale = np.diag([1.0, 1.0, 1.0, rot_scale2, rot_scale2, rot_scale2])

                def _fit_canonical_p2tri(
                    T_init: np.ndarray,
                    n_it: int = 15,
                    damp_override: float | None = None,
                    clip_r_override: float | None = None,
                    clip_t_override: float | None = None,
                ) -> np.ndarray:
                    Tc = T_init.copy()
                    for it in range(n_it):
                        R_c, t_c = Tc[:3, :3], Tc[:3, 3]
                        p_loc = (pw_fit - t_c[None, :]) @ R_c
                        if it >= (n_it - 6):
                            dists, cl, fn = _point_to_triangle_canon(p_loc, cache, k_tri=8)
                            v_m, n_m = cl, fn.copy()
                            p2p_w = 0.03
                        else:
                            dists, nn = cache["tree"].query(p_loc, k=1)
                            v_m, n_m = cache["S_all"][nn], cache["N_all"][nn].copy()
                            p2p_w = 0.22
                        gate = dists < (0.38 * obj_span_m)
                        if gate.sum() < 10:
                            break
                        p_o, v_m, n_m = p_loc[gate], v_m[gate], n_m[gate]
                        cam_loc = (cam_w - t_c) @ R_c
                        flip = np.sum(n_m * (cam_loc[None, :] - v_m), axis=-1) < 0.0
                        n_m[flip] = -n_m[flip]
                        diff = v_m - p_o
                        r_pl = np.sum(diff * n_m, axis=-1)
                        w_r = 1.0 / (1.0 + (r_pl / cauchy_s) ** 2 + np.sum(diff ** 2, axis=-1) / (4.0 * cauchy_s ** 2))
                        J = np.concatenate([n_m, np.cross(v_m, n_m)], axis=-1)
                        H_gn = J.T @ (w_r[:, None] * J)
                        g_gn = J.T @ (w_r * r_pl)
                        w_p = p2p_w * w_r
                        sw = float(np.sum(w_p))
                        H_p = np.zeros((6, 6), dtype=np.float64)
                        H_p[0, 0] = H_p[1, 1] = H_p[2, 2] = sw
                        wx, wy, wz = v_m[:, 0], v_m[:, 1], v_m[:, 2]
                        sx, sy, sz = float(np.sum(w_p * wx)), float(np.sum(w_p * wy)), float(np.sum(w_p * wz))
                        Sc = np.array([[0.0, sz, -sy], [-sz, 0.0, sx], [sy, -sx, 0.0]], dtype=np.float64)
                        H_p[:3, 3:], H_p[3:, :3] = Sc, Sc.T
                        xx, yy, zz = float(np.sum(w_p * wx * wx)), float(np.sum(w_p * wy * wy)), float(np.sum(w_p * wz * wz))
                        xy, xz, yz = float(np.sum(w_p * wx * wy)), float(np.sum(w_p * wx * wz)), float(np.sum(w_p * wy * wz))
                        H_p[3:, 3:] = np.array([[yy + zz, -xy, -xz], [-xy, xx + zz, -yz], [-xz, -yz, xx + yy]], dtype=np.float64)
                        g_p = np.zeros(6, dtype=np.float64)
                        g_p[:3] = np.sum(w_p[:, None] * diff, axis=0)
                        g_p[3:] = np.sum(w_p[:, None] * np.cross(v_m, diff), axis=0)
                        if damp_override is not None:
                            damp_it = damp_override
                        else:
                            damp_it = 2e-3 if self.use_v5_guard else 5e-4
                        delta = -np.linalg.solve(H_gn + H_p + D_scale * damp_it, g_gn + g_p)
                        if self.use_v5_guard or clip_r_override is not None:
                            clip_r = clip_r_override if clip_r_override is not None else 0.14
                            clip_t = clip_t_override if clip_t_override is not None else 0.08
                            rn = float(np.linalg.norm(delta[3:]))
                            if rn > clip_r:
                                delta[3:] *= clip_r / rn
                            tn = float(np.linalg.norm(delta[:3]))
                            if tn > (clip_t * obj_span_m):
                                delta[:3] *= (clip_t * obj_span_m) / tn
                        if np.linalg.norm(delta) < 1e-6:
                            break
                        d_se3 = se3_exp(torch.from_numpy(delta)).numpy()
                        T_next = np.eye(4, dtype=np.float64)
                        T_next[:3, :3] = R_c @ d_se3[:3, :3]
                        T_next[:3, 3] = t_c + R_c @ d_se3[:3, 3]
                        Tc = T_next
                    return Tc

                T_prev_seed = self._T_cum_state.get(target_id, np.eye(4, dtype=np.float64))
                ax_c = cache["ax_c"]
                is_slender = bool(self.use_slender_guard and cache["el_mid"] >= self.slender_el_thresh)
                ax_prev_w = T_prev_seed[:3, :3] @ ax_c
                ax_len = cache["ax_len"]

                def _slender_ok(T_cand: np.ndarray) -> bool:
                    if not is_slender:
                        return True
                    zdot = float(np.dot(ax_prev_w, T_cand[:3, :3] @ ax_c))
                    if zdot < self.slender_min_zdot:
                        return False
                    dt_ax = abs(float(np.dot(T_cand[:3, 3] - T_prev_seed[:3, 3], ax_prev_w)))
                    return dt_ax <= (self.slender_max_ax_jump_frac * ax_len)

                # Low-observability hold for severely clipped slender shafts (e.g. exiting FoV)
                slender_clipped = False
                if is_slender:
                    proj_prev = ((pw_all - T_prev_seed[:3, 3][None, :]) @ T_prev_seed[:3, :3]) @ ax_c
                    obs_ax_len = float(np.quantile(proj_prev, 0.98) - np.quantile(proj_prev, 0.02))
                    obs_ax_frac = obs_ax_len / ax_len
                    if obs_ax_frac < self.slender_min_ax_frac or len(pw_all) < self.slender_min_px:
                        slender_clipped = True

                if slender_clipped:
                    if self.use_slender_reacq:
                        self._slender_clip_streak[target_id] = self._slender_clip_streak.get(target_id, 0) + 1
                    T_cum = T_prev_seed.copy()
                    self._T_prev_cum_state[target_id] = T_prev_seed.copy()
                    self._T_cum_state[target_id] = T_cum
                    canon_mismatch_mm = 0.0
                    noise_sigma_m = float(self.disc_floor_frac * obj_span_m)
                    excess_def_pct = 0.0
                    z_score_cur = 0.0
                else:
                    T_flow_seed = T_rel @ T_prev_seed
                    T_fit_flow = _fit_canonical_p2tri(T_flow_seed, n_it=15)
                    T_fit_prev = _fit_canonical_p2tri(T_prev_seed, n_it=15)
                    clip_k = 0
                    if is_slender:
                        if self.use_slender_reacq:
                            clip_k = self._slender_clip_streak.get(target_id, 0)
                            self._slender_clip_streak[target_id] = 0
                        seed_cands = [T_fit_prev, T_fit_flow]
                        if self.use_v5_guard and target_id in self._T_prev_cum_state and clip_k == 0:
                            dT_vel = T_prev_seed @ np.linalg.inv(self._T_prev_cum_state[target_id])
                            seed_cands.append(_fit_canonical_p2tri(dT_vel @ T_prev_seed, n_it=15))
                        if self.use_slender_reacq and clip_k > 0 and len(pw_all) >= 25:
                            # Re-acquisition after low-observability hold: align canonical principal axis
                            # to observed PCA axis (sign matched to ax_prev_w) and propose lateral/axial seeds.
                            c_loc = cache["c_loc"]
                            pw_med = np.median(pw_all, axis=0)
                            pw_c = pw_all - pw_all.mean(axis=0, keepdims=True)
                            ev_p, evec_p = np.linalg.eigh((pw_c.T @ pw_c) / max(len(pw_c), 1))
                            ax_obs = evec_p[:, 2]
                            if float(np.dot(ax_obs, ax_prev_w)) < 0.0:
                                ax_obs = -ax_obs
                            v_crs = np.cross(ax_prev_w, ax_obs)
                            s_crs = float(np.linalg.norm(v_crs))
                            c_dot = float(np.clip(np.dot(ax_prev_w, ax_obs), -1.0, 1.0))
                            if s_crs > 1e-6 and (ev_p[2] / max(ev_p[1], 1e-9)) > 3.0 and c_dot > 0.5:
                                R_al = _rot_axis_angle(v_crs / s_crs, float(np.arctan2(s_crs, c_dot)))
                            else:
                                R_al = np.eye(3, dtype=np.float64)
                            R_re = R_al @ T_prev_seed[:3, :3]
                            ax_re = R_re @ ax_c
                            c_p_w = T_prev_seed[:3, 3] + T_prev_seed[:3, :3] @ c_loc
                            d_p0 = pw_med - c_p_w
                            T_lat = T_prev_seed.copy()
                            T_lat[:3, 3] = T_prev_seed[:3, 3] + (d_p0 - float(np.dot(d_p0, ax_prev_w)) * ax_prev_w)
                            seed_cands.append(_fit_canonical_p2tri(T_lat, n_it=18, damp_override=1e-3, clip_r_override=0.25, clip_t_override=0.20))
                            c_re_w = T_prev_seed[:3, 3] + R_re @ c_loc
                            t_re_base = pw_med - R_re @ c_loc
                            T_pca_c = np.eye(4, dtype=np.float64)
                            T_pca_c[:3, :3] = R_re
                            T_pca_c[:3, 3] = t_re_base
                            seed_cands.append(_fit_canonical_p2tri(T_pca_c, n_it=18, damp_override=1e-3, clip_r_override=0.25, clip_t_override=0.20))
                            d_r0 = pw_med - c_re_w
                            T_pca_lat = np.eye(4, dtype=np.float64)
                            T_pca_lat[:3, :3] = R_re
                            T_pca_lat[:3, 3] = T_prev_seed[:3, 3] + (T_prev_seed[:3, :3] @ c_loc - R_re @ c_loc) + (d_r0 - float(np.dot(d_r0, ax_re)) * ax_re)
                            seed_cands.append(_fit_canonical_p2tri(T_pca_lat, n_it=18, damp_override=1e-3, clip_r_override=0.25, clip_t_override=0.20))
                            proj_re = ((pw_all - t_re_base[None, :]) @ R_re) @ ax_c
                            for sh_v in (
                                float(np.quantile(proj_re, 0.99) - cache["ax_max"]),
                                float(np.quantile(proj_re, 0.01) - cache["ax_min"]),
                            ):
                                T_ep = np.eye(4, dtype=np.float64)
                                T_ep[:3, :3] = R_re
                                T_ep[:3, 3] = t_re_base + R_re @ (sh_v * ax_c)
                                seed_cands.append(_fit_canonical_p2tri(T_ep, n_it=16, damp_override=1e-3, clip_r_override=0.25, clip_t_override=0.20))
                            ax_jump_lim = self.slender_max_ax_jump_frac * ax_len * min(clip_k + 1, 4)
                            valid_cands = [
                                Tc_i for Tc_i in seed_cands
                                if (float(np.dot(ax_prev_w, Tc_i[:3, :3] @ ax_c)) >= 0.5
                                    and abs(float(np.dot(Tc_i[:3, 3] - T_prev_seed[:3, 3], ax_prev_w))) <= ax_jump_lim)
                            ]
                        else:
                            ax_jump_lim = self.slender_max_ax_jump_frac * ax_len
                            valid_cands = [Tc_i for Tc_i in seed_cands if _slender_ok(Tc_i)]
                        if not valid_cands:
                            best_T = T_prev_seed.copy()
                        else:
                            # v7 (`use_slender_reacq=True`): plain q68 on full pw_all (no q90 tail penalty).
                            # v6 (`use_slender_reacq=False`): q68 + 0.5*q90 tail penalty preserved for compatibility.
                            best_T, best_q = valid_cands[0], float("inf")
                            for Tc_i in valid_cands:
                                di_c, _, _ = _point_to_triangle_canon(
                                    (pw_all - Tc_i[:3, 3][None, :]) @ Tc_i[:3, :3], cache, k_tri=10
                                )
                                qi_c = float(np.quantile(di_c, 0.68))
                                if not self.use_slender_reacq:
                                    qi_c += 0.5 * float(np.quantile(di_c, 0.90))
                                if qi_c < best_q:
                                    best_q = qi_c
                                    best_T = Tc_i
                        T_cum = best_T
                    else:
                        d_flow, _, _ = _point_to_triangle_canon((pw_fit - T_fit_flow[:3, 3]) @ T_fit_flow[:3, :3], cache, k_tri=8)
                        d_prev, _, _ = _point_to_triangle_canon((pw_fit - T_fit_prev[:3, 3]) @ T_fit_prev[:3, :3], cache, k_tri=8)
                        best_T, best_q = (T_fit_prev, float(np.quantile(d_prev, 0.68))) if float(np.quantile(d_prev, 0.68)) < float(np.quantile(d_flow, 0.68)) else (T_fit_flow, float(np.quantile(d_flow, 0.68)))
                        if self.use_v5_guard and target_id in self._T_prev_cum_state:
                            dT_vel = T_prev_seed @ np.linalg.inv(self._T_prev_cum_state[target_id])
                            T_fit_vel = _fit_canonical_p2tri(dT_vel @ T_prev_seed, n_it=15)
                            d_vel, _, _ = _point_to_triangle_canon((pw_fit - T_fit_vel[:3, 3]) @ T_fit_vel[:3, :3], cache, k_tri=8)
                            q_vel = float(np.quantile(d_vel, 0.68))
                            if q_vel < best_q:
                                best_T = T_fit_vel
                        T_cum = best_T

                    # 1) Bilateral-filtered amplitude statistic z_amp with full 6-DoF lever-arm ego covariance
                    pl_all = (pw_all - T_cum[:3, 3][None, :]) @ T_cum[:3, :3]
                    dtri, cl_all, fn_all = _point_to_triangle_canon(pl_all, cache, k_tri=10)
                    cam_l = (cam_w - T_cum[:3, 3]) @ T_cum[:3, :3]
                    fn_o = fn_all.copy()
                    fn_o[np.sum(fn_o * (cam_l[None, :] - cl_all), axis=-1) < 0.0] *= -1
                    fn_w = fn_o @ T_cum[:3, :3].T
                    cos_i = np.maximum(np.abs(np.sum(fn_w * ray_w_all, axis=-1)), 0.15)

                    # Per-frame unconstrained SE(3) canonical alignment absorbs any rigid camera-pose
                    # error (Theorem 3 gauge invariance), so Sigma_ego is NOT added to sig_can_i here;
                    # only intrinsic sensor depth std and mesh discretization floor enter the test.
                    sig_can_i = np.hypot(cos_i * sig_z_all, self.disc_floor_frac * obj_span_m)
                    z_amp = float(np.quantile(dtri / sig_can_i, 0.68))

                    # Observability-triggered nullspace multi-start refinement: resolves axial-slide / roll
                    # local minima on slender/symmetric rigid targets without raising the global noise floor.
                    if self.use_nullspace_align and z_amp > self.ns_z_trig:
                        J_obs = np.concatenate([fn_all, np.cross(cl_all, fn_all)], axis=-1)
                        J_obs[:, 3:] /= (0.5 * obj_span_m)
                        ev_obs = np.linalg.eigvalsh((J_obs.T @ J_obs) / max(len(J_obs), 1))
                        cond_obs = float(ev_obs[-1] / max(ev_obs[0], 1e-12))
                        if cond_obs > self.ns_cond_thresh:
                            c_loc = cache["c_loc"]
                            qsc_best = float(np.quantile(dtri, 0.68)) + 0.5 * float(np.quantile(dtri, 0.90))
                            n_sub = min(140, len(pw_all))
                            pw_ns = pw_all[rng.choice(len(pw_all), size=n_sub, replace=False)] if len(pw_all) > n_sub else pw_all
                            best_by_sh: dict[float, tuple[float, np.ndarray]] = {}
                            for ang_d in range(0, 360, 30):
                                Rr = _rot_axis_angle(ax_c, np.radians(ang_d))
                                R_new = T_cum[:3, :3] @ Rr
                                c_off = c_loc - Rr @ c_loc
                                for sh_rel in (-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30):
                                    t_new = T_cum[:3, 3] + T_cum[:3, :3] @ (sh_rel * obj_span_m * ax_c + c_off)
                                    ds_c, _, _ = _point_to_triangle_canon((pw_ns - t_new) @ R_new, cache, k_tri=6)
                                    sc_c = float(np.quantile(ds_c, 0.68)) + 0.5 * float(np.quantile(ds_c, 0.90))
                                    if sh_rel not in best_by_sh or sc_c < best_by_sh[sh_rel][0]:
                                        Tn = np.eye(4, dtype=np.float64)
                                        Tn[:3, :3] = R_new
                                        Tn[:3, 3] = t_new
                                        best_by_sh[sh_rel] = (sc_c, Tn)
                            ns_seeds = [v[1] for _, v in sorted(best_by_sh.items(), key=lambda kv: kv[1][0])[:2]]
                            proj_obs = pl_all @ ax_c
                            for sh_v in (
                                float(np.quantile(proj_obs, 0.99) - cache["ax_max"]),
                                float(np.quantile(proj_obs, 0.01) - cache["ax_min"]),
                            ):
                                if is_slender and abs(sh_v) > (ax_jump_lim if clip_k > 0 else self.slender_max_ax_jump_frac * ax_len):
                                    continue
                                Ts_tip = T_cum.copy()
                                Ts_tip[:3, 3] = T_cum[:3, 3] + T_cum[:3, :3] @ (sh_v * ax_c)
                                ns_seeds.append(Ts_tip)
                            T_ns = T_cum
                            for Ts in ns_seeds:
                                Tr = _fit_canonical_p2tri(
                                    Ts, n_it=14, damp_override=1e-3, clip_r_override=0.25, clip_t_override=0.16
                                )
                                if is_slender and clip_k > 0:
                                    if (float(np.dot(ax_prev_w, Tr[:3, :3] @ ax_c)) < 0.5
                                        or abs(float(np.dot(Tr[:3, 3] - T_prev_seed[:3, 3], ax_prev_w))) > ax_jump_lim):
                                        continue
                                elif not _slender_ok(Tr):
                                    continue
                                dr_ns, _, _ = _point_to_triangle_canon((pw_all - Tr[:3, 3][None, :]) @ Tr[:3, :3], cache, k_tri=10)
                                qsc_r = float(np.quantile(dr_ns, 0.68)) + 0.5 * float(np.quantile(dr_ns, 0.90))
                                if qsc_r < qsc_best:
                                    qsc_best = qsc_r
                                    T_ns = Tr
                            if T_ns is not T_cum:
                                T_cum = T_ns
                                pl_all = (pw_all - T_cum[:3, 3][None, :]) @ T_cum[:3, :3]
                                dtri, cl_all, fn_all = _point_to_triangle_canon(pl_all, cache, k_tri=10)
                                cam_l = (cam_w - T_cum[:3, 3]) @ T_cum[:3, :3]
                                fn_o = fn_all.copy()
                                fn_o[np.sum(fn_o * (cam_l[None, :] - cl_all), axis=-1) < 0.0] *= -1
                                fn_w = fn_o @ T_cum[:3, :3].T
                                cos_i = np.maximum(np.abs(np.sum(fn_w * ray_w_all, axis=-1)), 0.15)
                                sig_can_i = np.hypot(cos_i * sig_z_all, self.disc_floor_frac * obj_span_m)
                                z_amp = float(np.quantile(dtri / sig_can_i, 0.68))

                    # Reset velocity reference after a hold re-acquisition so multi-frame jumps are not extrapolated.
                    self._T_prev_cum_state[target_id] = T_cum.copy() if clip_k > 0 else T_prev_seed.copy()
                    self._T_cum_state[target_id] = T_cum

                    canon_mismatch_mm = float(np.quantile(dtri, 0.68) * 1000.0)
                    noise_sigma_m = float(np.median(sig_can_i))
                    exc_i = np.sqrt(np.maximum(dtri ** 2 - (cos_i * sig_z_all) ** 2, 0.0))
                    excess_def_pct = (float(np.quantile(exc_i, 0.68)) / obj_span_m) * 100.0

                # 2) Raw-depth orthogonalized lag-2/3 spatial autocorrelation z_coh
                z_coh = 0.0
                if not slender_clipped:
                    valid_raw = (depth_curr_raw > 0.012) & (depth_curr_raw < 12.0)
                    m_raw_use = m_er if (m_er & valid_raw).sum() >= 30 else mask_curr
                    yr, xr = np.nonzero(m_raw_use & valid_raw)
                    if len(xr) >= 25:
                        zr = depth_curr_raw[yr, xr].astype(np.float64)
                        zr_med = float(np.median(zr))
                        kz_r = np.abs(zr - zr_med) < (0.85 * obj_span_m + 4.0 * max(sigma_z_rel * zr_med, 0.003))
                        if kz_r.sum() >= 25:
                            xr, yr, zr = xr[kz_r], yr[kz_r], zr[kz_r]
                        pc_r = np.stack([(xr - K[0, 2]) * zr / K[0, 0], (yr - K[1, 2]) * zr / K[1, 1], zr], axis=-1)
                        pw_r = pc_r @ T_cam_curr[:3, :3].T + T_cam_curr[:3, 3][None, :]
                        pl_r = (pw_r - T_cum[:3, 3][None, :]) @ T_cum[:3, :3]
                        dt_r, cl_r, fn_r = _point_to_triangle_canon(pl_r, cache, k_tri=10)
                        fn_ro = fn_r.copy()
                        fn_ro[np.sum(fn_ro * (cam_l[None, :] - cl_r), axis=-1) < 0.0] *= -1
                        r_s = np.sum((pl_r - cl_r) * fn_ro, axis=-1)
                        ray_r = (pc_r / np.maximum(np.linalg.norm(pc_r, axis=-1, keepdims=True), 1e-9)) @ T_cam_curr[:3, :3].T @ T_cum[:3, :3]
                        cos_r = np.maximum(np.abs(np.sum(fn_ro * ray_r, axis=-1)), 0.15)
                        sig_px = np.hypot(cos_r * sigma_z_rel * zr, 0.0008 * obj_span_m)
                        mad_r = max(float(np.median(np.abs(r_s))) * 1.4826, 0.0008 * obj_span_m)
                        gate_r = np.minimum(np.maximum(3.5 * np.maximum(mad_r, sig_px), 0.025 * obj_span_m), 0.22 * obj_span_m)
                        inr = (np.abs(r_s) < gate_r) & (dt_r < 0.25 * obj_span_m)
                        if inr.sum() >= 25:
                            xi, yi, ri_v, cli, fni = xr[inr], yr[inr], r_s[inr], cl_r[inr], fn_ro[inr]
                            Jr = np.concatenate([fni, np.cross(cli, fni)], axis=-1)
                            wp = 1.0 / (1.0 + (ri_v / max(2.5 * mad_r, 1e-4)) ** 2)
                            dxi = np.linalg.solve(Jr.T @ (wp[:, None] * Jr) + D_scale * 1e-3, Jr.T @ (wp * ri_v))
                            ri_v = ri_v - Jr @ dxi
                            if float(np.std(ri_v)) / obj_span_m * 100.0 >= 0.08:
                                y0, y1 = int(yi.min()), int(yi.max()) + 1
                                x0, x1 = int(xi.min()), int(xi.max()) + 1
                                bh, bw = y1 - y0, x1 - x0
                                r_img = np.zeros((bh, bw), dtype=np.float64)
                                v_img = np.zeros((bh, bw), dtype=np.float64)
                                r_img[yi - y0, xi - x0] = ri_v
                                v_img[yi - y0, xi - x0] = 1.0
                                num_c, den_c, np_tot = 0.0, 0.0, 0
                                for lg in (2, 3):
                                    for dy, dx in ((0, lg), (lg, 0)):
                                        if bh <= dy or bw <= dx:
                                            continue
                                        a = r_img[:bh - dy, :bw - dx]
                                        b = r_img[dy:, dx:]
                                        ok = (v_img[:bh - dy, :bw - dx] > 0.5) & (v_img[dy:, dx:] > 0.5)
                                        cnt = int(ok.sum())
                                        if cnt < 20:
                                            continue
                                        xa = a[ok] - a[ok].mean()
                                        xb = b[ok] - b[ok].mean()
                                        den = np.sqrt((xa * xa).sum() * (xb * xb).sum())
                                        if den < 1e-18:
                                            continue
                                        num_c += (float(np.sum(xa * xb) / den)) * cnt
                                        den_c += cnt
                                        np_tot += cnt
                                rho = (num_c / den_c) if den_c > 0 else 0.0
                                z_coh = rho * np.sqrt(max(np_tot * 0.5, 1.0))

                    # Joint evidence: requires BOTH amplitude above noise budget AND coherent spatial structure
                    z_score_cur = min(z_amp, max(z_coh, 0.0) / max(self.coh_z_scale, 1e-3))
            elif self.use_slender_reacq and self.use_slender_guard and F_canon is not None and len(F_canon) > 0:
                if self._get_surface_cache(target_id, V_canon, F_canon)["el_mid"] >= self.slender_el_thresh:
                    self._slender_clip_streak[target_id] = self._slender_clip_streak.get(target_id, 0) + 1

            canon_pct = (canon_mismatch_mm / obj_span_mm) * 100.0
            raw_deform_mm = (canon_pct / 100.0) * obj_span_mm
            prev_z = self._z_ema_state.get(target_id, z_score_cur)
            z_ema = (1.0 - self.ema_alpha) * prev_z + self.ema_alpha * z_score_cur
            self._z_ema_state[target_id] = z_ema

            prev_ema = self._ema_state.get(target_id, excess_def_pct)
            ema_pct = (1.0 - self.ema_alpha) * prev_ema + self.ema_alpha * excess_def_pct
            self._ema_state[target_id] = ema_pct

            was_rigid = self._is_rigid_state.get(target_id, True)
            if was_rigid:
                is_rigid = z_ema <= self.z_hi
            else:
                is_rigid = z_ema < self.z_lo
            self._is_rigid_state[target_id] = is_rigid
            logit = float(np.clip((z_ema - self.z_mid) / max(self.z_temp, 1e-4), -30.0, 30.0))
            deform_prob = float(1.0 / (1.0 + np.exp(-logit)))

            return StrainRouteDecision(
                T_obj_rel_world=T_rel,
                raw_strain_mm=raw_deform_mm,
                rigid_res_mm=inc_res_mm,
                ego_noise_floor_mm=ego_std_mm,
                net_deform_score_mm=excess_def_pct,
                ema_deform_score_mm=ema_pct,
                is_rigid=is_rigid,
                deform_prob=deform_prob,
                z_score=z_ema,
                noise_sigma_m=noise_sigma_m,
                canon_res_pct=canon_pct,
                excess_def_pct=excess_def_pct,
                sigma_z_rel_est=float(sigma_z_rel),
            )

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
