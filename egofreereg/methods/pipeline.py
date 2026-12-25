"""Unified runner for EgoFreeReg, its single-factor ablations, and four in-house reference pipelines.

Every method receives the same inputs: RGB frames, a depth stream, per-frame foreground instance masks,
the frame-0 camera pose, and the frame-0 placement of both target templates. `METHOD_CONFIGS` lists what
each method changes relative to the full system; an ablation differs from `egofreereg_full` in exactly one
field.

Reference pipelines (re-implemented here with the same building blocks; they are NOT the released code of
any published system and are named after what they actually do):
  cam_centric_rigid_track   camera frozen at its frame-0 pose + rigid ICP for both targets
  no_ego_ed_nrr             camera frozen at its frame-0 pose + unanchored polyrigid warp for both targets
  naive_vo_icp_polyrigid    unmasked frame-to-frame RGB-D odometry + unanchored polyrigid warp
  oareg_neural_nrr          unmasked frame-to-frame RGB-D odometry + per-frame MLP displacement field
                            trained with a correntropy nearest-neighbour loss
"""
from __future__ import annotations
import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from egofreereg.methods.stage1_ego_decouple import (
    StaticAnchorEgoDecoupler,
    align_monocular_depth_clean_submanifold,
)
from egofreereg.methods.stage2_strain_router import (
    RigiditySpectrumRouter,
    estimate_blind_depth_noise_rel,
    smooth_depth_bilateral_with_std,
)
from egofreereg.methods.stage3_dual_reg import (
    SoftAnchoredPolyrigidRegistrar,
    WorldRigidFactorGraphRegistrar,
)
from egofreereg.methods.external_sota import (
    run_cpd_step,
    run_ndp_step,
    run_spare_step,
)


def _extract_masked_3d_points_and_normals(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_c2w: np.ndarray,
    max_pts: int = 1200,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project masked depth points and estimate unit surface normals from local depth gradients."""
    H, W = depth.shape
    valid = mask & (depth > 0.012) & (depth < 12.0)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[sel], ys[sel]
    z = depth[ys, xs].astype(np.float64)
    xc = (xs - K[0, 2]) * z / K[0, 0]
    yc = (ys - K[1, 2]) * z / K[1, 1]
    pc = np.stack([xc, yc, z], axis=-1)
    # Estimate camera-space surface normal via finite differences on depth image
    xp = np.clip(xs + 1, 0, W - 1)
    yp = np.clip(ys + 1, 0, H - 1)
    zx = depth[ys, xp].astype(np.float64)
    zy = depth[yp, xs].astype(np.float64)
    px = np.stack([(xp - K[0, 2]) * zx / K[0, 0], (ys - K[1, 2]) * zx / K[1, 1], zx], axis=-1)
    py = np.stack([(xs - K[0, 2]) * zy / K[0, 0], (yp - K[1, 2]) * zy / K[1, 1], zy], axis=-1)
    nc = np.cross(py - pc, px - pc)
    bad = (zx <= 0.012) | (zy <= 0.012) | (np.abs(zx - z) > 0.05) | (np.abs(zy - z) > 0.05)
    nlen = np.linalg.norm(nc, axis=-1, keepdims=True)
    bad |= nlen[:, 0] < 1e-8
    nc = nc / np.maximum(nlen, 1e-8)
    # Flip normals to face camera (-Z)
    flip = np.sum(nc * pc, axis=-1) > 0
    nc[flip] = -nc[flip]
    nc[bad] = 0.0
    pw = pc @ T_c2w[:3, :3].T + T_c2w[:3, 3][None, :]
    nw = nc @ T_c2w[:3, :3].T
    return pw, nw


def _extract_masked_3d_points(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_c2w: np.ndarray,
    max_pts: int = 1600,
    seed: int = 0,
) -> np.ndarray:
    valid = mask & (depth > 0.012) & (depth < 12.0)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[sel], ys[sel]
    z = depth[ys, xs].astype(np.float64)
    xc = (xs - K[0, 2]) * z / K[0, 0]
    yc = (ys - K[1, 2]) * z / K[1, 1]
    pc = np.stack([xc, yc, z], axis=-1)
    return pc @ T_c2w[:3, :3].T + T_c2w[:3, 3][None, :]


def _extract_target_flow_3d(
    flow: np.ndarray,
    depth_prev: np.ndarray,
    depth_curr: np.ndarray,
    mask_prev: np.ndarray,
    mask_curr: np.ndarray,
    K: np.ndarray,
    T_prev: np.ndarray,
    T_curr: np.ndarray,
    max_pts: int = 450,
    flow_bwd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    H, W = depth_prev.shape
    ys, xs = np.nonzero(mask_prev & (depth_prev > 0.012) & (depth_prev < 12.0))
    if len(xs) < 10:
        return np.zeros((0, 3)), np.zeros((0, 3))
    if len(xs) > max_pts:
        rng = np.random.default_rng(31)
        sel = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[sel], ys[sel]
    fx = xs + flow[ys, xs, 0]
    fy = ys + flow[ys, xs, 1]
    ix, iy = np.round(fx).astype(int), np.round(fy).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    if ok.sum() < 8:
        return np.zeros((0, 3)), np.zeros((0, 3))
    xs, ys, fx, fy, ix, iy = xs[ok], ys[ok], fx[ok], fy[ok], ix[ok], iy[ok]
    if flow_bwd is not None:
        fb_u = flow[ys, xs, 0] + flow_bwd[iy, ix, 0]
        fb_v = flow[ys, xs, 1] + flow_bwd[iy, ix, 1]
        fb_err = np.hypot(fb_u, fb_v)
        f_mag = np.hypot(flow[ys, xs, 0], flow[ys, xs, 1])
        fb_ok = fb_err < np.maximum(1.5, 0.08 * f_mag)
        if fb_ok.sum() < 8:
            return np.zeros((0, 3)), np.zeros((0, 3))
        xs, ys, fx, fy, ix, iy = xs[fb_ok], ys[fb_ok], fx[fb_ok], fy[fb_ok], ix[fb_ok], iy[fb_ok]
    z0 = depth_prev[ys, xs].astype(np.float64)
    z1 = depth_curr[iy, ix].astype(np.float64)
    ok2 = mask_curr[iy, ix] & (z1 > 0.012) & (z1 < 12.0) & (np.abs(z1 - z0) < 0.35)
    if ok2.sum() < 8:
        return np.zeros((0, 3)), np.zeros((0, 3))
    xs, ys, fx, fy, z0, z1 = xs[ok2], ys[ok2], fx[ok2], fy[ok2], z0[ok2], z1[ok2]
    p0c = np.stack([(xs - K[0, 2]) * z0 / K[0, 0], (ys - K[1, 2]) * z0 / K[1, 1], z0], axis=-1)
    p1c = np.stack([(fx - K[0, 2]) * z1 / K[0, 0], (fy - K[1, 2]) * z1 / K[1, 1], z1], axis=-1)
    p0w = p0c @ T_prev[:3, :3].T + T_prev[:3, 3][None, :]
    p1w = p1c @ T_curr[:3, :3].T + T_curr[:3, 3][None, :]
    return p0w, p1w


class _NeuralCorrentropyMLP(nn.Module):
    """Three-layer SiLU MLP predicting a residual displacement field (zero-initialised output layer)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def _run_oareg_neural_step(
    V_prev_w: np.ndarray,
    obs_pts_w: np.ndarray,
    obj_span: float,
    device: str = "cuda",
    seed: int = 0,
) -> np.ndarray:
    """Warp the previous-frame vertices onto the observed points with a freshly trained MLP field."""
    if len(obs_pts_w) < 12:
        return V_prev_w.copy()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)  # the hidden layers are randomly initialised; fix them for reproducibility
    center = V_prev_w.mean(axis=0, keepdims=True)
    Vn = torch.from_numpy((V_prev_w - center) / obj_span).to(dev, dtype=torch.float32)
    On = torch.from_numpy((obs_pts_w - center) / obj_span).to(dev, dtype=torch.float32)

    mlp = _NeuralCorrentropyMLP(hidden=64).to(dev)
    opt = torch.optim.Adam(mlp.parameters(), lr=0.015)
    sigma_c = 0.14  # correntropy kernel bandwidth in normalized units

    for _ in range(25):
        opt.zero_grad()
        Vw = mlp(Vn)
        # Observation-to-model nearest-neighbour distances scored with a correntropy kernel
        dmat = torch.cdist(On, Vw)  # (Mo, Nv)
        min_o2v = dmat.min(dim=1).values
        # Maximize correntropy exp(-d^2 / (2 sigma^2)) -> minimize 1 - exp(...)
        loss_corr = torch.mean(1.0 - torch.exp(-(min_o2v ** 2) / (2.0 * sigma_c ** 2)))
        # Displacement-magnitude regulariser
        disp = Vw - Vn
        loss_reg = 0.08 * torch.mean(disp ** 2)
        (loss_corr + loss_reg).backward()
        opt.step()

    with torch.no_grad():
        V_out = mlp(Vn).cpu().numpy() * obj_span + center
    return V_out.astype(np.float64)


class MonocularDepthPriorWrapper:
    """Lazy-loaded local Depth-Anything-V2-Small wrapper for the monocular extension."""

    _instance = None

    @classmethod
    def infer_sequence_depths(
        cls,
        rgbs: np.ndarray,
        ref_depth0: np.ndarray,
        fg_masks: np.ndarray,
        ckpt_dir: str | None = None,
    ) -> np.ndarray:
        if ckpt_dir is None:
            ckpt_dir = os.environ.get(
                "EGOFREEREG_DA2_DIR", "/data/ego_motion_3DGaussian/models/depth-anything-v2-small"
            )
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if cls._instance is None:
            proc = AutoImageProcessor.from_pretrained(ckpt_dir, local_files_only=True)
            model = AutoModelForDepthEstimation.from_pretrained(ckpt_dir, local_files_only=True).to(dev).eval()
            cls._instance = (proc, model)
        proc, model = cls._instance

        T_len, H, W, _ = rgbs.shape
        out_depths = np.zeros((T_len, H, W), dtype=np.float32)
        rel_disps = []
        with torch.no_grad():
            for t in range(T_len):
                inputs = proc(images=rgbs[t], return_tensors="pt")
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                pred = model(**inputs).predicted_depth  # (1, h, w)
                disp = torch.nn.functional.interpolate(
                    pred.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
                ).squeeze().cpu().numpy()
                rel_disps.append(np.maximum(disp, 1e-5))

        # Frame 0 supplies metric depth; frames 1..T-1 use the network output calibrated on the static background.
        non_empty = [rgbs[t].max(axis=-1) > 6 for t in range(T_len)]
        mode, a0, b0, d_min, d_max = align_monocular_depth_clean_submanifold(
            rel_disps[0], ref_depth0, (~fg_masks[0]) & non_empty[0]
        )

        has_dense_ref0 = float(np.std(ref_depth0[non_empty[0]])) > 1e-4 if non_empty[0].any() else False
        out_depths[0] = ref_depth0.astype(np.float32) if has_dense_ref0 else 0.0

        for t in range(0 if not has_dense_ref0 else 1, T_len):
            st0 = (~fg_masks[0]) & non_empty[0]
            stt = (~fg_masks[t]) & non_empty[t]
            rt = rel_disps[t].copy()
            if st0.sum() >= 50 and stt.sum() >= 50:
                q0_lo, q0_hi = np.quantile(rel_disps[0][st0], [0.20, 0.80])
                qt_lo, qt_hi = np.quantile(rt[stt], [0.20, 0.80])
                if (qt_hi - qt_lo) > 1e-4 and (q0_hi - q0_lo) > 1e-4:
                    rt_norm = (rt - qt_lo) * ((q0_hi - q0_lo) / (qt_hi - qt_lo)) + q0_lo
                    rt = 0.65 * rt_norm + 0.35 * rt
            if mode == "inv":
                inv_t = np.maximum(a0 * rt + b0, 1.0 / d_max)
                z_t = np.clip(1.0 / inv_t, d_min, d_max)
            else:
                z_t = np.clip(a0 * rt + b0, d_min, d_max)
            z_filt = cv2.bilateralFilter(z_t.astype(np.float32), d=5, sigmaColor=float(0.08 * d_max), sigmaSpace=4.0)
            out_depths[t] = np.where(non_empty[t], z_filt, 0.0).astype(np.float32)
        return out_depths


@dataclass(frozen=True)
class MethodConfig:
    """What a method does. Defaults describe `egofreereg_full`."""

    ego: str = "stage1"               # 'stage1' (estimate camera motion) or 'frozen' (keep the frame-0 pose)
    masking: bool = True              # Stage 1 uses only pixels outside the foreground masks
    fb_check: bool = True             # forward-backward flow consistency gate
    orb_recovery: bool = True         # wide-baseline ORB 3D-3D augmentation / fallback
    fisher_gate: bool = True          # observability-gated directional damping
    keyframe_map: bool = True         # persistent static point-normal map
    mono: bool = False                # monocular extension (Depth-Anything-V2 depth after frame 0, PnP poses)
    routing: str = "router"           # 'router', 'all_rigid', or 'all_nonrigid'
    solver: str = "dual"              # 'dual', 'mlp', 'cpd', 'ndp', or 'spare'
    anchoring: str = "closed_form_optimal"   # Branch-B anchor: 'closed_form_optimal', 'none', 'hard', 'fixed'
    anchor_value: float | None = None        # anchor weight when anchoring == 'fixed'
    inertial: bool = True             # Branch-A constant-velocity blend
    propagate_cov: bool = True        # forward Sigma_ego to Stages 2 and 3
    shape_memory: bool = True         # a target deformed by Branch B retains its deformed shape when later judged rigid
    sift_recovery: bool = False       # v3: static-background SIFT+ORB2000 wide-baseline recovery
    pose_consensus: bool = False      # v3: multi-hypothesis pose consensus (flow vs. hybrid features vs. vel prior)
    blind_noise_floor: bool = False   # v3: Immerkær blind depth-noise floor in Stage 2 & noise-aware v_corr in Stage 3
    s1_true_fisher: bool = False      # v4: pure plane-only centred Fisher damping + low-texture p2p suppression
    s1_calibrated_cov: bool = False   # v4: empirical residual-scaled + cumulative 6x6 pose covariance
    s1_strict_recovery: bool = False  # v4: spatial-spread, reprojection & tight-consensus keyframe recovery
    s1_reuse_flow: bool = False       # v4: reuse Stage-1 cached bidirectional DIS flow in Stages 2-3
    s2_p2tri_soft: bool = False       # v4: exact point-to-triangle canonical fit + propagated noise z-score + hysteresis
    s3_v4_controls: bool = False      # v4: independent-noise a*, p_def reg modulation, flow-burst filter
    s3_model_select: bool = False     # v4: residual-gain fallback to shape-preserving rigid base
    s3_surf_sample: bool = False      # v4: area-weighted surface sampling in Branch A (coarse-mesh invariance)
    s1_rec_guard: bool = False        # v5: stricter wide-baseline spread/reproj/jump guard
    s2_v5_guard: bool = False         # v5: trust-region p2tri fit, FB-strict T_rel, calibrated disc floor
    s2_nullspace_align: bool = False  # v5b: observability-triggered nullspace multi-start alignment (floor=0.0010)
    s2_slender_guard: bool = False    # v6: pw_all tail scoring, axial tilt/jump guard, clipped-shaft hold
    s2_slender_reacq: bool = False    # v7: clip-streak PCA re-acq, relaxed jump/vel reset, plain q68 on pw_all
    s3_v5_guard: bool = False         # v5: Branch A flow-jump/step guard & Branch B adaptive a* floor
    s3_adaptive_twosided: bool = False  # v6: concave open-shell two-sided fallback + p2pl model selection


_PLAIN_VO = dict(masking=False, fb_check=False, orb_recovery=False, fisher_gate=False, keyframe_map=False)

FIXED_ANCHOR_SWEEP = (0.05, 0.2, 0.8, 3.2, 12.8)


def _fixed_anchor_name(value: float) -> str:
    return "egofreereg_fixed_a_" + f"{value:g}".replace(".", "p")


METHOD_CONFIGS: dict[str, MethodConfig] = {
    # --- reference pipelines ---
    "cam_centric_rigid_track": MethodConfig(ego="frozen", routing="all_rigid", inertial=False),
    "no_ego_ed_nrr": MethodConfig(ego="frozen", routing="all_nonrigid", anchoring="none"),
    "naive_vo_icp_polyrigid": MethodConfig(routing="all_nonrigid", anchoring="none", **_PLAIN_VO),
    "oareg_neural_nrr": MethodConfig(routing="all_nonrigid", solver="mlp", **_PLAIN_VO),
    # --- external published SOTA (NDP, SPARE: official code; CPD: pycpd) ---
    "cpd_tpami10": MethodConfig(routing="all_nonrigid", solver="cpd", **_PLAIN_VO),
    "ndp_neurips22": MethodConfig(routing="all_nonrigid", solver="ndp", **_PLAIN_VO),
    "spare_tpami25": MethodConfig(routing="all_nonrigid", solver="spare", **_PLAIN_VO),
    "stage1_plus_spare": MethodConfig(routing="all_nonrigid", solver="spare"),
    # --- Stage-1 ablations (one component removed each) ---
    "egofreereg_no_mask": MethodConfig(masking=False),
    "egofreereg_no_fb": MethodConfig(fb_check=False),
    "egofreereg_no_orb": MethodConfig(orb_recovery=False),
    "egofreereg_no_fisher": MethodConfig(fisher_gate=False),
    "egofreereg_no_map": MethodConfig(keyframe_map=False),
    # --- Stage-2 ablations ---
    "egofreereg_no_router_all_nrr": MethodConfig(routing="all_nonrigid"),
    "egofreereg_no_router_all_rigid": MethodConfig(routing="all_rigid"),
    # --- Stage-3 ablations ---
    "egofreereg_no_anchor": MethodConfig(anchoring="none"),
    "egofreereg_hard_anchor": MethodConfig(anchoring="hard"),
    **{_fixed_anchor_name(v): MethodConfig(anchoring="fixed", anchor_value=v) for v in FIXED_ANCHOR_SWEEP},
    # --- covariance propagation ablation ---
    "egofreereg_no_cov": MethodConfig(propagate_cov=False),
    # --- variant: resetting to canonical shape when a deformed target is later judged rigid ---
    "egofreereg_shape_memory": MethodConfig(shape_memory=False),
    # --- full system, v3 decoupled upgrade, and monocular extension ---
    "egofreereg_full": MethodConfig(),
    "egofreereg_v3": MethodConfig(sift_recovery=True, pose_consensus=True, blind_noise_floor=True),
    "egofreereg_s1v4": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
    ),
    "egofreereg_s1v4_no_fisher": MethodConfig(
        fisher_gate=False,
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
    ),
    "egofreereg_s1s2v4": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
    ),
    "egofreereg_s2v4_only": MethodConfig(
        s2_p2tri_soft=True,
    ),
    "egofreereg_s1s2s3v4": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
    ),
    "egofreereg_s1s2s3v4_no_ms": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=False,
        s3_surf_sample=True,
    ),
    "egofreereg_v5": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s3_v5_guard=True,
    ),
    "egofreereg_v5_s2only": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
    ),
    "egofreereg_v5_s1s2": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s1_rec_guard=True,
        s2_v5_guard=True,
    ),
    "egofreereg_v5_s3only": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s3_v5_guard=True,
    ),
    "egofreereg_v5_bal": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
        s3_v5_guard=True,
    ),
    "egofreereg_v5_bal_s2only": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
    ),
    "egofreereg_v6_s2only": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
        s2_slender_guard=True,
        s3_v5_guard=True,
    ),
    "egofreereg_v6_s3only": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
        s3_v5_guard=True,
        s3_adaptive_twosided=True,
    ),
    "egofreereg_v6": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
        s2_slender_guard=True,
        s3_v5_guard=True,
        s3_adaptive_twosided=True,
    ),
    "egofreereg_v7_s2only": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
        s2_slender_guard=True,
        s2_slender_reacq=True,
        s3_v5_guard=True,
    ),
    "egofreereg_v7": MethodConfig(
        sift_recovery=True,
        pose_consensus=True,
        s1_true_fisher=True,
        s1_calibrated_cov=True,
        s1_strict_recovery=True,
        s1_reuse_flow=True,
        s2_p2tri_soft=True,
        s3_v4_controls=True,
        s3_model_select=True,
        s3_surf_sample=True,
        s2_v5_guard=True,
        s2_nullspace_align=True,
        s2_slender_guard=True,
        s2_slender_reacq=True,
        s3_v5_guard=True,
        s3_adaptive_twosided=True,
    ),
    "egofreereg_mono_da2": MethodConfig(mono=True, keyframe_map=False),
}


def run_method_on_sequence(
    seq_data: dict,
    method_name: str,
    device: str | None = None,
) -> dict:
    """Run one method on one sequence and return its camera poses and world-frame vertex tracks.

    `device` selects where Branch B and the MLP reference are optimised; the default is taken from the
    environment variable EGOFREEREG_DEVICE ('cpu' or 'cuda', default 'cuda').
    """
    device = device or os.environ.get("EGOFREEREG_DEVICE", "cuda")
    if method_name not in METHOD_CONFIGS:
        raise KeyError(f"Unknown method: {method_name}")
    cfg = METHOD_CONFIGS[method_name]

    rgbs = seq_data["rgb"]
    K = seq_data["K"]
    inst = seq_data["instance_id"]
    T0_gt = seq_data["T_cam_gt"][0]
    T_len, H, W, _ = rgbs.shape

    fg_masks = inst > 0
    rig_masks = inst == 1
    def_masks = inst == 2

    if cfg.mono:
        depths = MonocularDepthPriorWrapper.infer_sequence_depths(
            rgbs=rgbs,
            ref_depth0=seq_data["depth"][0],
            fg_masks=fg_masks,
        )
    else:
        depths = seq_data["depth"]

    # --- Stage 1: camera ego-motion ---
    gate_flags = np.zeros(T_len, dtype=bool)
    fisher_min_eigs = np.full(T_len, np.nan)
    fisher_spectra = np.full((T_len, 6), np.nan)
    cached_flows: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * T_len
    if cfg.ego == "frozen":
        # Camera-frame pipelines place their estimates in the world through the frame-0 camera pose.
        T_cam_est = np.repeat(T0_gt[None, :, :], T_len, axis=0)
        Sigma_egos = np.repeat((np.eye(6, dtype=np.float64) * 1e-2)[None, :, :], T_len, axis=0)
    else:
        dec = StaticAnchorEgoDecoupler(
            use_static_masking=cfg.masking,
            use_fisher_gate=cfg.fisher_gate,
            use_keyframe_map=cfg.keyframe_map,
            use_epipolar_pnp=cfg.mono,
            ransac_thresh=0.065 if cfg.mono else 0.032,
            use_fb_check=cfg.fb_check,
            use_orb_recovery=cfg.orb_recovery,
            use_sift_recovery=cfg.sift_recovery,
            use_pose_consensus=cfg.pose_consensus,
            use_true_fisher_damping=cfg.s1_true_fisher,
            use_calibrated_cov=cfg.s1_calibrated_cov,
            use_strict_recovery=cfg.s1_strict_recovery,
            use_rec_guard=cfg.s1_rec_guard,
            cache_flow=cfg.s1_reuse_flow,
        )
        ego_res = dec.track_sequence(
            rgbs, depths, K, T0_init=T0_gt, fg_candidate_masks=fg_masks if cfg.masking else None
        )
        T_cam_est = np.stack([r.T_cam_est for r in ego_res], axis=0)
        Sigma_egos = np.stack([r.Sigma_ego for r in ego_res], axis=0)
        gate_flags = np.array([r.degeneracy_gated for r in ego_res], dtype=bool)
        fisher_min_eigs = np.array([r.fisher_min_eig for r in ego_res], dtype=np.float64)
        for t_i, r in enumerate(ego_res):
            if r.fisher_eigs is not None:
                fisher_spectra[t_i] = r.fisher_eigs
            if cfg.s1_reuse_flow:
                cached_flows[t_i] = (r.flow_fwd, r.flow_bwd)

    sigma_ego_trans_mm = np.sqrt(np.maximum(np.trace(Sigma_egos[:, :3, :3], axis1=1, axis2=2), 0.0)) * 1000.0

    # --- Initialize Canonical Virtual Models at Frame 0 ---
    V_rig_canon = seq_data["V_rig_canon"]
    F_rig = seq_data["F_rig"]
    V_def_canon = seq_data["V_def_canon"]
    F_def = seq_data["F_def"]

    T_rig0 = seq_data["T_rig_world_gt"][0].copy()
    # Initial placement of deformable virtual template at t=0
    T_def0 = np.eye(4, dtype=np.float64)
    T_def0[:3, 3] = seq_data["V_def_world_gt"][0].mean(axis=0) - V_def_canon.mean(axis=0)

    rig_rigid_head = WorldRigidFactorGraphRegistrar(
        V_rig_canon, F_rig, use_inertial_factor=cfg.inertial, use_surface_sampling=cfg.s3_surf_sample,
        use_v5_guard=cfg.s3_v5_guard,
    )
    rig_rigid_head.initialize_pose(T_rig0)
    rig_deform_head = SoftAnchoredPolyrigidRegistrar(
        V_rig_canon, F_rig, anchoring_mode=cfg.anchoring, device=device, anchor_value=cfg.anchor_value,
        use_v4_controls=cfg.s3_v4_controls, use_model_select=cfg.s3_model_select,
        use_v5_guard=cfg.s3_v5_guard, use_adaptive_twosided=cfg.s3_adaptive_twosided,
    )
    rig_deform_head.initialize_pose(T_rig0)

    def_rigid_head = WorldRigidFactorGraphRegistrar(
        V_def_canon, F_def, use_inertial_factor=cfg.inertial, use_surface_sampling=cfg.s3_surf_sample,
        use_v5_guard=cfg.s3_v5_guard,
    )
    def_rigid_head.initialize_pose(T_def0)
    def_deform_head = SoftAnchoredPolyrigidRegistrar(
        V_def_canon, F_def, anchoring_mode=cfg.anchoring, device=device, anchor_value=cfg.anchor_value,
        use_v4_controls=cfg.s3_v4_controls, use_model_select=cfg.s3_model_select,
        use_v5_guard=cfg.s3_v5_guard, use_adaptive_twosided=cfg.s3_adaptive_twosided,
    )
    def_deform_head.initialize_pose(T_def0)

    router = RigiditySpectrumRouter(
        use_blind_noise_floor=cfg.blind_noise_floor,
        use_p2tri_soft=cfg.s2_p2tri_soft,
        use_v5_guard=cfg.s2_v5_guard,
        use_nullspace_align=cfg.s2_nullspace_align,
        use_slender_guard=cfg.s2_slender_guard,
        use_slender_reacq=cfg.s2_slender_reacq,
    )
    router.set_initial_pose(1, T_rig0)
    router.set_initial_pose(2, T_def0)

    V_rig_est = np.zeros((T_len, len(V_rig_canon), 3), dtype=np.float64)
    V_def_est = np.zeros((T_len, len(V_def_canon), 3), dtype=np.float64)
    V_rig_est[0] = V_rig_canon @ T_rig0[:3, :3].T + T_rig0[:3, 3][None, :]
    V_def_est[0] = V_def_canon @ T_def0[:3, :3].T + T_def0[:3, 3][None, :]

    rig_cls_rigid = np.ones(T_len, dtype=bool)
    def_cls_deform = np.ones(T_len, dtype=bool)
    a_star_rig = np.full(T_len, np.nan)
    a_star_def = np.full(T_len, np.nan)
    score_rig = np.full(T_len, np.nan)   # smoothed non-rigidity score of Stage 2 (% of span)
    score_def = np.full(T_len, np.nan)
    pdef_rig = np.full(T_len, np.nan)
    pdef_def = np.full(T_len, np.nan)
    zscore_rig = np.full(T_len, np.nan)
    zscore_def = np.full(T_len, np.nan)
    prev_depth_filt = None
    # Variant `shape_memory`: a target that Branch B has deformed keeps its shape when it is later judged rigid.
    keep_shape = cfg.routing == "router" and cfg.shape_memory
    rig_deformed = False
    def_deformed = False

    grays = [cv2.cvtColor(rgbs[t], cv2.COLOR_RGB2GRAY) for t in range(T_len)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def_span = max(float(np.linalg.norm(V_def_canon.max(axis=0) - V_def_canon.min(axis=0))), 0.012)
    rig_span = max(float(np.linalg.norm(V_rig_canon.max(axis=0) - V_rig_canon.min(axis=0))), 0.012)

    for t in range(1, T_len):
        f_fwd_c, f_bwd_c = cached_flows[t]
        if cfg.s1_reuse_flow and f_fwd_c is not None and f_bwd_c is not None:
            flow, flow_bwd = f_fwd_c, f_bwd_c
        else:
            flow = dis.calc(grays[t - 1], grays[t], None)
            flow_bwd = dis.calc(grays[t], grays[t - 1], None)
        sig_z_rel = (
            estimate_blind_depth_noise_rel(depths[t], ~fg_masks[t])
            if (cfg.blind_noise_floor or cfg.s2_p2tri_soft)
            else 0.0
        )
        cur_depth_filt = None
        cur_depth_std = None
        if cfg.s2_p2tri_soft:
            if prev_depth_filt is None:
                sig_z0 = estimate_blind_depth_noise_rel(depths[t - 1], ~fg_masks[t - 1])
                prev_depth_filt, _ = smooth_depth_bilateral_with_std(depths[t - 1], sig_z0)
            cur_depth_filt, cur_depth_std = smooth_depth_bilateral_with_std(depths[t], sig_z_rel)
        Tc_prev = T_cam_est[t - 1]
        Tc_curr = T_cam_est[t]
        # Without covariance propagation the downstream stages see a zero pose covariance.
        Sig_curr = Sigma_egos[t] if cfg.propagate_cov else np.zeros((6, 6), dtype=np.float64)
        cam_center_w = Tc_curr[:3, 3]

        obs_rig_w = _extract_masked_3d_points(depths[t], rig_masks[t], K, Tc_curr, seed=t * 3 + 1)
        obs_def_w = _extract_masked_3d_points(depths[t], def_masks[t], K, Tc_curr, seed=t * 3 + 2)
        if cfg.solver == "spare":
            obs_rig_w, obs_rig_n = _extract_masked_3d_points_and_normals(depths[t], rig_masks[t], K, Tc_curr, seed=t * 3 + 1)
            obs_def_w, obs_def_n = _extract_masked_3d_points_and_normals(depths[t], def_masks[t], K, Tc_curr, seed=t * 3 + 2)
        else:
            obs_rig_n = None
            obs_def_n = None

        # Stage 2: rigidity evidence for both targets in the world frame
        dec_rig = router.evaluate_target(
            target_id=1,
            V_canon=V_rig_canon,
            gray_prev=grays[t - 1],
            gray_curr=grays[t],
            depth_prev=depths[t - 1],
            depth_curr=depths[t],
            mask_prev=rig_masks[t - 1],
            mask_curr=rig_masks[t],
            T_cam_prev=Tc_prev,
            T_cam_curr=Tc_curr,
            Sigma_ego_curr=Sig_curr,
            K=K,
            flow_precomputed=flow,
            flow_bwd_precomputed=flow_bwd,
            F_canon=F_rig,
            sigma_z_rel=sig_z_rel,
            depth_prev_filt=prev_depth_filt,
            depth_curr_filt=cur_depth_filt,
            depth_std_curr=cur_depth_std,
        )
        dec_def = router.evaluate_target(
            target_id=2,
            V_canon=V_def_canon,
            gray_prev=grays[t - 1],
            gray_curr=grays[t],
            depth_prev=depths[t - 1],
            depth_curr=depths[t],
            mask_prev=def_masks[t - 1],
            mask_curr=def_masks[t],
            T_cam_prev=Tc_prev,
            T_cam_curr=Tc_curr,
            Sigma_ego_curr=Sig_curr,
            K=K,
            flow_precomputed=flow,
            flow_bwd_precomputed=flow_bwd,
            F_canon=F_def,
            sigma_z_rel=sig_z_rel,
            depth_prev_filt=prev_depth_filt,
            depth_curr_filt=cur_depth_filt,
            depth_std_curr=cur_depth_std,
        )
        if cfg.s2_p2tri_soft:
            prev_depth_filt = cur_depth_filt

        score_rig[t] = dec_rig.ema_deform_score_mm
        score_def[t] = dec_def.ema_deform_score_mm
        pdef_rig[t] = dec_rig.deform_prob
        pdef_def[t] = dec_def.deform_prob
        zscore_rig[t] = dec_rig.z_score
        zscore_def[t] = dec_def.z_score

        if cfg.routing == "all_rigid":
            route_rig_as_rigid = True
            route_def_as_rigid = True
        elif cfg.routing == "all_nonrigid":
            route_rig_as_rigid = False
            route_def_as_rigid = False
        else:
            route_rig_as_rigid = dec_rig.is_rigid
            route_def_as_rigid = dec_def.is_rigid

        rig_cls_rigid[t] = route_rig_as_rigid
        def_cls_deform[t] = not route_def_as_rigid

        # --- Target 1 (physically rigid) ---
        if cfg.solver == "mlp":
            V_rig_est[t] = _run_oareg_neural_step(
                V_rig_est[t - 1], obs_rig_w, rig_span, device=device, seed=20260000 + 2 * t
            )
        elif cfg.solver == "cpd":
            V_rig_est[t] = run_cpd_step(V_rig_est[t - 1], obs_rig_w, rig_span, seed=20260000 + 2 * t)
        elif cfg.solver == "ndp":
            V_rig_est[t] = run_ndp_step(
                V_rig_est[t - 1], obs_rig_w, rig_span, device=device, seed=20260000 + 2 * t
            )
        elif cfg.solver == "spare":
            V_rig_est[t] = run_spare_step(V_rig_est[t - 1], F_rig, obs_rig_w, obs_rig_n, rig_span)
        elif route_rig_as_rigid and keep_shape and rig_deformed:
            fl_r = _extract_target_flow_3d(
                flow, depths[t - 1], depths[t], rig_masks[t - 1], rig_masks[t], K, Tc_prev, Tc_curr, flow_bwd=flow_bwd
            )
            _, V_rig_est[t] = rig_deform_head.register_frame(
                obs_pts_world=obs_rig_w,
                cam_center_world=cam_center_w,
                T_rel_flow_world=dec_rig.T_obj_rel_world,
                Sigma_ego=Sig_curr,
                flow_corr_world=fl_r,
                freeze_twists=True,
            )
            rig_rigid_head.T_hist.append(rig_deform_head.T_global.copy())
        elif route_rig_as_rigid:
            _, V_rig_est[t] = rig_rigid_head.register_frame(
                obs_pts_world=obs_rig_w,
                cam_center_world=cam_center_w,
                T_rel_flow_world=dec_rig.T_obj_rel_world,
                Sigma_ego=Sig_curr,
            )
            rig_deform_head.T_global = rig_rigid_head.T_hist[-1].copy()
            rig_deform_head.T_hist.append(rig_rigid_head.T_hist[-1].copy())
            rig_deform_head.V_prev_world = V_rig_est[t].copy()
        else:
            fl_r = _extract_target_flow_3d(
                flow, depths[t - 1], depths[t], rig_masks[t - 1], rig_masks[t], K, Tc_prev, Tc_curr, flow_bwd=flow_bwd
            )
            _, V_rig_est[t] = rig_deform_head.register_frame(
                obs_pts_world=obs_rig_w,
                cam_center_world=cam_center_w,
                T_rel_flow_world=dec_rig.T_obj_rel_world,
                Sigma_ego=Sig_curr,
                flow_corr_world=fl_r,
                sigma_z_rel=sig_z_rel,
                deform_prob=float(dec_rig.deform_prob) if cfg.s2_p2tri_soft else 1.0,
                noise_sigma_m=float(dec_rig.noise_sigma_m) if cfg.s2_p2tri_soft else 0.0,
                excess_def_pct=float(dec_rig.excess_def_pct) if cfg.s2_p2tri_soft else 0.0,
            )
            rig_rigid_head.T_hist.append(rig_deform_head.T_global.copy())
            a_star_rig[t] = rig_deform_head.last_a_star
            if not rig_deform_head.last_ms_rejected:
                rig_deformed = True

        # --- Target 2 (physically deformable) ---
        if cfg.solver == "mlp":
            V_def_est[t] = _run_oareg_neural_step(
                V_def_est[t - 1], obs_def_w, def_span, device=device, seed=20260000 + 2 * t + 1
            )
        elif cfg.solver == "cpd":
            V_def_est[t] = run_cpd_step(V_def_est[t - 1], obs_def_w, def_span, seed=20260000 + 2 * t + 1)
        elif cfg.solver == "ndp":
            V_def_est[t] = run_ndp_step(
                V_def_est[t - 1], obs_def_w, def_span, device=device, seed=20260000 + 2 * t + 1
            )
        elif cfg.solver == "spare":
            V_def_est[t] = run_spare_step(V_def_est[t - 1], F_def, obs_def_w, obs_def_n, def_span)
        elif route_def_as_rigid and keep_shape and def_deformed:
            fl_d = _extract_target_flow_3d(
                flow, depths[t - 1], depths[t], def_masks[t - 1], def_masks[t], K, Tc_prev, Tc_curr, flow_bwd=flow_bwd
            )
            _, V_def_est[t] = def_deform_head.register_frame(
                obs_pts_world=obs_def_w,
                cam_center_world=cam_center_w,
                T_rel_flow_world=dec_def.T_obj_rel_world,
                Sigma_ego=Sig_curr,
                flow_corr_world=fl_d,
                freeze_twists=True,
            )
            def_rigid_head.T_hist.append(def_deform_head.T_global.copy())
        elif route_def_as_rigid:
            _, V_def_est[t] = def_rigid_head.register_frame(
                obs_pts_world=obs_def_w,
                cam_center_world=cam_center_w,
                T_rel_flow_world=dec_def.T_obj_rel_world,
                Sigma_ego=Sig_curr,
            )
            def_deform_head.T_global = def_rigid_head.T_hist[-1].copy()
            def_deform_head.T_hist.append(def_rigid_head.T_hist[-1].copy())
            def_deform_head.V_prev_world = V_def_est[t].copy()
        else:
            fl_d = _extract_target_flow_3d(
                flow, depths[t - 1], depths[t], def_masks[t - 1], def_masks[t], K, Tc_prev, Tc_curr, flow_bwd=flow_bwd
            )
            _, V_def_est[t] = def_deform_head.register_frame(
                obs_pts_world=obs_def_w,
                cam_center_world=cam_center_w,
                T_rel_flow_world=dec_def.T_obj_rel_world,
                Sigma_ego=Sig_curr,
                flow_corr_world=fl_d,
                sigma_z_rel=sig_z_rel,
                deform_prob=float(dec_def.deform_prob) if cfg.s2_p2tri_soft else 1.0,
                noise_sigma_m=float(dec_def.noise_sigma_m) if cfg.s2_p2tri_soft else 0.0,
                excess_def_pct=float(dec_def.excess_def_pct) if cfg.s2_p2tri_soft else 0.0,
            )
            def_rigid_head.T_hist.append(def_deform_head.T_global.copy())
            a_star_def[t] = def_deform_head.last_a_star
            if not def_deform_head.last_ms_rejected:
                def_deformed = True

    return {
        "T_cam_est": T_cam_est,
        "V_rig_world_est": V_rig_est,
        "V_def_world_est": V_def_est,
        "rig_classified_rigid": rig_cls_rigid,
        "def_classified_deform": def_cls_deform,
        # Diagnostics (not used by the metrics)
        "diag": {
            "sigma_ego_trans_mm": sigma_ego_trans_mm,
            "fisher_gated": gate_flags,
            "fisher_min_eig": fisher_min_eigs,
            "fisher_spectrum": fisher_spectra,
            "router_score_rig": score_rig,
            "router_score_def": score_def,
            "router_pdef_rig": pdef_rig,
            "router_pdef_def": pdef_def,
            "router_z_rig": zscore_rig,
            "router_z_def": zscore_def,
            "polyrigid_node_index_def": def_deform_head.node_index,
            "a_star_rig": a_star_rig,
            "a_star_def": a_star_def,
        },
    }
