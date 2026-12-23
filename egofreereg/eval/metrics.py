"""Evaluation metrics for Ego-Motion Decoupled Free-View AR/MR 3D Registration."""
from __future__ import annotations
import numpy as np
import torch
from egofreereg.geometry.se3 import pose_errors


def project_world_to_pixel(pts_world: np.ndarray, T_cam_to_world: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into a witness camera -> (uv [N, 2], z [N])."""
    R_c2w = T_cam_to_world[:3, :3]
    t_c2w = T_cam_to_world[:3, 3]
    pts_c = (pts_world - t_c2w[None, :]) @ R_c2w
    z = pts_c[:, 2]
    z_safe = np.where(np.abs(z) < 1e-8, 1e-8, z)
    u = K[0, 0] * pts_c[:, 0] / z_safe + K[0, 2]
    v = K[1, 1] * pts_c[:, 1] / z_safe + K[1, 2]
    return np.stack([u, v], axis=-1), z


def compute_intrinsic_spurious_deformation(V_canonical: np.ndarray, V_registered_world: np.ndarray) -> float:
    """Mean vertex distance (mm) between a registered mesh and its best rigid fit of the canonical shape.

    For a physically rigid or stationary target the ideal value is 0 mm. Any method that outputs a rigid
    transform of the canonical shape scores exactly 0 regardless of its pose accuracy.
    """
    Vc = torch.from_numpy(V_canonical.astype(np.float64))
    Vr = torch.from_numpy(V_registered_world.astype(np.float64))
    from egofreereg.geometry.se3 import weighted_kabsch, transform_points
    T_best_rigid = weighted_kabsch(Vc, Vr)
    Vr_rigid_fit = transform_points(T_best_rigid, Vc)
    spurious_m = torch.linalg.norm(Vr - Vr_rigid_fit, dim=-1).mean().item()
    return float(spurious_m * 1000.0)


def evaluate_sequence_predictions(
    gt_seq: dict,
    pred_seq: dict,
) -> dict[str, float]:
    """Evaluate one method on one sequence: camera pose, rigid and deformable targets, ego and witness views.

    gt_seq keys:
      - T_cam_gt: (T, 4, 4) float64
      - T_witness: (M, 4, 4) float64 (8 unseen 360-deg free-view cameras)
      - K: (3, 3) float64
      - V_rig_canon: (Nr, 3), V_rig_world_gt: (T, Nr, 3), rig_vis_mask: (T, Nr) bool
      - V_def_canon: (Nd, 3), V_def_world_gt: (T, Nd, 3), def_vis_mask: (T, Nd) bool
      - twin_mode: str ('ego_only', 'rigid_only', 'deform_only', 'coupled_full')

    pred_seq keys:
      - T_cam_est: (T, 4, 4) float64
      - V_rig_world_est: (T, Nr, 3) float64
      - V_def_world_est: (T, Nd, 3) float64
      - rig_classified_rigid: (T,) bool (optional, router accuracy)
      - def_classified_deform: (T,) bool (optional, router accuracy)
    """
    T_len = len(gt_seq["T_cam_gt"])
    K = gt_seq["K"]
    T_witness = gt_seq["T_witness"]  # (M, 4, 4)

    # 1. Ego-motion ATE & Frame-to-Frame RPE
    ate_t_mm, ate_r_deg = [], []
    rpe_t_mm, rpe_r_deg = [], []
    for t in range(T_len):
        te, re = pose_errors(pred_seq["T_cam_est"][t], gt_seq["T_cam_gt"][t])
        ate_t_mm.append(te * 1000.0)
        ate_r_deg.append(re)
        if t > 0:
            dT_gt = np.linalg.inv(gt_seq["T_cam_gt"][t - 1]) @ gt_seq["T_cam_gt"][t]
            dT_est = np.linalg.inv(pred_seq["T_cam_est"][t - 1]) @ pred_seq["T_cam_est"][t]
            rte, rre = pose_errors(dT_est, dT_gt)
            rpe_t_mm.append(rte * 1000.0)
            rpe_r_deg.append(rre)

    # 2. Rigid Target World-ADD (mm), Ego-View 2D Error (px), and 8-Camera Free-View Overlay Error (px)
    rig_add_mm = []
    rig_ego_px = []
    rig_free_px = []
    rig_spurious_mm = []

    # 3. Deformable Target 3D Material-Point EPE (All / Visible / Occluded Free-View Backside), Ego-px, Free-View-px
    def_epe_all_mm = []
    def_epe_vis_mm = []
    def_epe_occ_mm = []
    def_ego_px = []
    def_free_px = []
    def_spurious_on_static_mm = []

    for t in range(T_len):
        T_ego_gt = gt_seq["T_cam_gt"][t]
        T_ego_est = pred_seq["T_cam_est"][t]

        # --- Rigid Target ---
        Vr_gt = gt_seq["V_rig_world_gt"][t]
        Vr_est = pred_seq["V_rig_world_est"][t]
        err_r_3d = np.linalg.norm(Vr_est - Vr_gt, axis=-1) * 1000.0
        rig_add_mm.append(float(err_r_3d.mean()))
        rig_spurious_mm.append(compute_intrinsic_spurious_deformation(gt_seq["V_rig_canon"], Vr_est))

        # Ego-view overlay error: the estimated mesh is projected with the method's own camera estimate.
        uv_r_gt, z_r_gt = project_world_to_pixel(Vr_gt, T_ego_gt, K)
        uv_r_est, z_r_est = project_world_to_pixel(Vr_est, T_ego_est, K)
        valid_z = z_r_gt > 0.012
        if valid_z.any():
            px_err = np.minimum(np.linalg.norm(uv_r_est[valid_z] - uv_r_gt[valid_z], axis=-1), 320.0)
            px_err = np.where(z_r_est[valid_z] <= 0.008, 320.0, px_err)
            rig_ego_px.append(float(px_err.mean()))

        fv_r_t = []
        for Tm in T_witness:
            uv_m_gt, zm = project_world_to_pixel(Vr_gt, Tm, K)
            uv_m_est, zm_est = project_world_to_pixel(Vr_est, Tm, K)
            vm = zm > 0.012
            if vm.any():
                px_m = np.minimum(np.linalg.norm(uv_m_est[vm] - uv_m_gt[vm], axis=-1), 320.0)
                px_m = np.where(zm_est[vm] <= 0.008, 320.0, px_m)
                fv_r_t.append(float(px_m.mean()))
        if fv_r_t:
            rig_free_px.append(float(np.mean(fv_r_t)))

        # --- Deformable Target ---
        Vd_gt = gt_seq["V_def_world_gt"][t]
        Vd_est = pred_seq["V_def_world_est"][t]
        err_d_3d = np.linalg.norm(Vd_est - Vd_gt, axis=-1) * 1000.0
        def_epe_all_mm.append(float(err_d_3d.mean()))

        vis_m = gt_seq["def_vis_mask"][t]
        occ_m = ~vis_m
        if vis_m.any():
            def_epe_vis_mm.append(float(err_d_3d[vis_m].mean()))
        if occ_m.any():
            def_epe_occ_mm.append(float(err_d_3d[occ_m].mean()))

        if gt_seq.get("twin_mode", "") in ("ego_only", "rigid_only"):
            def_spurious_on_static_mm.append(compute_intrinsic_spurious_deformation(gt_seq["V_def_canon"], Vd_est))

        uv_d_gt, z_d_gt = project_world_to_pixel(Vd_gt, T_ego_gt, K)
        uv_d_est, z_d_est = project_world_to_pixel(Vd_est, T_ego_est, K)
        vdz = z_d_gt > 0.012
        if vdz.any():
            px_d = np.minimum(np.linalg.norm(uv_d_est[vdz] - uv_d_gt[vdz], axis=-1), 320.0)
            px_d = np.where(z_d_est[vdz] <= 0.008, 320.0, px_d)
            def_ego_px.append(float(px_d.mean()))

        fv_d_t = []
        for Tm in T_witness:
            uv_m_gt, zm = project_world_to_pixel(Vd_gt, Tm, K)
            uv_m_est, zm_est = project_world_to_pixel(Vd_est, Tm, K)
            vm = zm > 0.012
            if vm.any():
                px_dm = np.minimum(np.linalg.norm(uv_m_est[vm] - uv_m_gt[vm], axis=-1), 320.0)
                px_dm = np.where(zm_est[vm] <= 0.008, 320.0, px_dm)
                fv_d_t.append(float(px_dm.mean()))
        if fv_d_t:
            def_free_px.append(float(np.mean(fv_d_t)))

    # 4. Temporal jitter (mm / frame^2): second difference of the world-space error vectors.
    err_traj_rig = (pred_seq["V_rig_world_est"] - gt_seq["V_rig_world_gt"]) * 1000.0  # (T, Nr, 3)
    err_traj_def = (pred_seq["V_def_world_est"] - gt_seq["V_def_world_gt"]) * 1000.0  # (T, Nd, 3)
    if T_len >= 3:
        acc_rig = err_traj_rig[2:] - 2.0 * err_traj_rig[1:-1] + err_traj_rig[:-2]
        acc_def = err_traj_def[2:] - 2.0 * err_traj_def[1:-1] + err_traj_def[:-2]
        jitter_rig_mm = float(np.linalg.norm(acc_rig, axis=-1).mean())
        jitter_def_mm = float(np.linalg.norm(acc_def, axis=-1).mean())
    else:
        jitter_rig_mm = 0.0
        jitter_def_mm = 0.0

    # 5. Routing accuracy over frames 1..T-1 (frame 0 carries no routing decision). The rigid asset is always
    #    physically rigid; the deformable asset deforms only in the 'deform_only' and 'coupled_full' modes.
    router_acc = float("nan")
    if "rig_classified_rigid" in pred_seq and "def_classified_deform" in pred_seq and T_len >= 2:
        r_ok = np.asarray(pred_seq["rig_classified_rigid"], dtype=bool)[1:]
        if gt_seq.get("twin_mode", "coupled_full") in ("deform_only", "coupled_full"):
            d_ok = np.asarray(pred_seq["def_classified_deform"], dtype=bool)[1:]
        else:
            d_ok = ~np.asarray(pred_seq["def_classified_deform"], dtype=bool)[1:]
        router_acc = float(0.5 * (r_ok.mean() + d_ok.mean()) * 100.0)

    return {
        "cam_ate_mm": float(np.mean(ate_t_mm)),
        "cam_ate_rmse_mm": float(np.sqrt(np.mean(np.square(ate_t_mm)))),
        "cam_are_deg": float(np.mean(ate_r_deg)),
        "cam_rpe_mm": float(np.mean(rpe_t_mm)) if rpe_t_mm else 0.0,
        "cam_rpe_deg": float(np.mean(rpe_r_deg)) if rpe_r_deg else 0.0,
        "rig_world_add_mm": float(np.mean(rig_add_mm)),
        "rig_ego_overlay_px": float(np.mean(rig_ego_px)) if rig_ego_px else 0.0,
        "rig_freeview_overlay_px": float(np.mean(rig_free_px)) if rig_free_px else 0.0,
        "rig_spurious_deform_mm": float(np.mean(rig_spurious_mm)),
        "def_epe_all_mm": float(np.mean(def_epe_all_mm)),
        "def_epe_vis_mm": float(np.mean(def_epe_vis_mm)) if def_epe_vis_mm else float(np.mean(def_epe_all_mm)),
        "def_epe_occ_mm": float(np.mean(def_epe_occ_mm)) if def_epe_occ_mm else float(np.mean(def_epe_all_mm)),
        "def_ego_overlay_px": float(np.mean(def_ego_px)) if def_ego_px else 0.0,
        "def_freeview_overlay_px": float(np.mean(def_free_px)) if def_free_px else 0.0,
        # Defined only when the deformable asset is stationary ('ego_only', 'rigid_only'); None otherwise.
        "def_spurious_static_mm": float(np.mean(def_spurious_on_static_mm)) if def_spurious_on_static_mm else None,
        "ar_swimming_jitter_rig_mm": jitter_rig_mm,
        "ar_swimming_jitter_def_mm": jitter_def_mm,
        "freeview_collapse_ratio_rig": float(np.mean(rig_free_px) / max(np.mean(rig_ego_px), 0.1)) if rig_free_px and rig_ego_px else 1.0,
        "freeview_collapse_ratio_def": float(np.mean(def_free_px) / max(np.mean(def_ego_px), 0.1)) if def_free_px and def_ego_px else 1.0,
        "router_acc_pct": router_acc,
    }
