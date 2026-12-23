"""EgoFreeAR-Bench sequence generator: ego-camera paths, target motions, counterfactual settings, witness cameras,
and rendering with a back-projection check of every rendered depth value (assertion at 1e-3 mm).
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
import torch

from egofreereg.geometry.se3 import polyrigid_blend_se3, se3_exp
from egofreereg.geometry.rasterizer_3d import (
    FrameRender3D,
    backproject_depth,
    query_material_points_world,
    render_meshes_exact,
)
from egofreereg.sim.asset_loader import MeshAsset3D


def look_at_opencv(eye: np.ndarray, target: np.ndarray, up_world: np.ndarray) -> np.ndarray:
    """Construct exact SE(3) camera-to-world matrix in OpenCV (+X right, +Y down, +Z forward) convention."""
    fwd = target.astype(np.float64) - eye.astype(np.float64)
    fnorm = np.linalg.norm(fwd)
    if fnorm < 1e-9:
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd = fwd / fnorm

    up = up_world.astype(np.float64)
    up = up / max(np.linalg.norm(up), 1e-9)
    if abs(np.dot(fwd, up)) > 0.98:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(fwd[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    down = down / np.linalg.norm(down)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = eye.astype(np.float64)
    assert abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-10, "Invalid SO(3) determinant"
    return T


def farthest_point_sampling(pts: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Deterministic FPS on (N, 3) points -> (k,) indices."""
    rng = np.random.default_rng(seed)
    N = len(pts)
    k = min(k, N)
    chosen = np.zeros(k, dtype=np.int64)
    chosen[0] = int(rng.integers(0, N))
    dists = np.linalg.norm(pts - pts[chosen[0]][None, :], axis=-1)
    for i in range(1, k):
        chosen[i] = int(np.argmax(dists))
        d_new = np.linalg.norm(pts - pts[chosen[i]][None, :], axis=-1)
        dists = np.minimum(dists, d_new)
    return chosen


def generate_ego_trajectory(
    T0: np.ndarray,
    workspace_center: np.ndarray,
    num_frames: int,
    level: str,
    domain: str = "general_ar",
    seed: int = 42,
) -> np.ndarray:
    """Generate 6DoF camera ego-motion trajectory T_cam(t) across L0..L3 stress levels."""
    rng = np.random.default_rng(seed)
    eye0 = T0[:3, 3].copy()
    up_world = -T0[:3, 1].copy()  # OpenCV -Y is camera up
    rel0 = eye0 - workspace_center
    rad0 = max(float(np.linalg.norm(rel0)), 0.12 if domain == "surgical_ar" else 0.75)
    dir0 = rel0 / max(float(np.linalg.norm(rel0)), 1e-8)

    # Orthonormal tangent basis on viewing sphere
    t1 = np.cross(up_world, dir0)
    if np.linalg.norm(t1) < 1e-6:
        t1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(dir0, t1)
    t2 = t2 / np.linalg.norm(t2)

    scale = 0.11 if domain == "surgical_ar" else 1.0
    poses = np.zeros((num_frames, 4, 4), dtype=np.float64)

    for f in range(num_frames):
        tau = f / max(num_frames - 1, 1)
        if level == "L0_static":
            poses[f] = look_at_opencv(eye0, workspace_center, up_world)
        elif level == "L1_smooth_orbit":
            az = 0.65 * np.sin(np.pi * tau)
            el = 0.22 * np.sin(2.0 * np.pi * tau)
            r = rad0 * (1.0 - 0.10 * np.sin(np.pi * tau))
            new_dir = np.cos(az) * np.cos(el) * dir0 + np.sin(az) * np.cos(el) * t1 + np.sin(el) * t2
            new_dir /= np.linalg.norm(new_dir)
            eye = workspace_center + r * new_dir
            poses[f] = look_at_opencv(eye, workspace_center, up_world)
        elif level == "L2_agile_zoom_sparse":
            # Wide orbit + close-up zoom starting smoothly from T0 at tau=0.
            az = 0.95 * tau
            el = 0.35 * np.sin(2.5 * np.pi * tau)
            zoom_factor = 1.0 - 0.42 * np.sin(np.pi * tau) ** 2
            r = rad0 * zoom_factor
            new_dir = np.cos(az) * np.cos(el) * dir0 + np.sin(az) * np.cos(el) * t1 + np.sin(el) * t2
            new_dir /= np.linalg.norm(new_dir)
            eye = workspace_center + r * new_dir
            look_shift = 0.04 * scale * np.sin(3.0 * np.pi * tau) * t1
            poses[f] = look_at_opencv(eye, workspace_center + look_shift, up_world)
        elif level == "L3_rapid_headturn_jitter":
            # fast pan with roll and positional tremor, starting smoothly from T0 at tau=0
            az = 0.92 * np.sin(1.8 * np.pi * tau) + 0.028 * np.sin(9.0 * np.pi * tau)
            el = 0.32 * (1.0 - np.cos(2.4 * np.pi * tau)) * 0.5 + 0.022 * np.sin(11.0 * np.pi * tau)
            r = rad0 * (1.0 - 0.14 * np.sin(3.5 * np.pi * tau) * np.sin(np.pi * tau))
            new_dir = np.cos(az) * np.cos(el) * dir0 + np.sin(az) * np.cos(el) * t1 + np.sin(el) * t2
            new_dir /= np.linalg.norm(new_dir)
            tremor = ((0.012 * scale) * rng.standard_normal(3)) if f > 0 else np.zeros(3)
            eye = workspace_center + r * new_dir + tremor
            gaze_pan = (0.14 * rad0) * np.sin(3.2 * np.pi * tau) * t1 + (0.07 * rad0) * (1.0 - np.cos(2.8 * np.pi * tau)) * 0.5 * t2
            T_base = look_at_opencv(eye, workspace_center + gaze_pan, up_world)
            roll = 0.12 * np.sin(4.0 * np.pi * tau)
            R_roll = np.array(
                [[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            T_base[:3, :3] = T_base[:3, :3] @ R_roll
            poses[f] = T_base
        else:
            raise ValueError(f"Unknown ego level: {level}")
    return poses


def generate_witness_cameras(
    T0: np.ndarray,
    workspace_center: np.ndarray,
    num_witness: int = 8,
    domain: str = "general_ar",
) -> np.ndarray:
    """Create 8 unseen 360-degree Free-Viewpoint Witness Cameras orbiting the workspace."""
    eye0 = T0[:3, 3]
    up_world = -T0[:3, 1]
    rel0 = eye0 - workspace_center
    rad = max(float(np.linalg.norm(rel0)) * 0.95, 0.11 if domain == "surgical_ar" else 0.72)
    dir0 = rel0 / max(float(np.linalg.norm(rel0)), 1e-8)

    t1 = np.cross(up_world, dir0)
    if np.linalg.norm(t1) < 1e-6:
        t1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(dir0, t1)
    t2 /= np.linalg.norm(t2)

    witness = np.zeros((num_witness, 4, 4), dtype=np.float64)
    for m in range(num_witness):
        az = (2.0 * np.pi * m) / num_witness + 0.28  # offset from ego start
        el = 0.20 + 0.25 * ((m % 2) * 2 - 1) * 0.5
        if domain == "surgical_ar":
            # Cone of 8 surgical free viewpoints inside/around lumen cavity (+/- 75 deg + side views)
            az = -1.25 + (2.50 * m) / max(num_witness - 1, 1)
            el = 0.35 * np.sin(m * 1.7)
        d = np.cos(az) * np.cos(el) * dir0 + np.sin(az) * np.cos(el) * t1 + np.sin(el) * t2
        d /= np.linalg.norm(d)
        eye_m = workspace_center + rad * d
        witness[m] = look_at_opencv(eye_m, workspace_center, up_world)
    return witness


def synthesize_target_motions(
    V_rig_canon: np.ndarray,
    V_def_canon: np.ndarray,
    rig_anchor_pos: np.ndarray,
    def_anchor_pos: np.ndarray,
    num_frames: int,
    twin_mode: str,
    domain: str = "general_ar",
    real_4dct_disps: np.ndarray | None = None,
    seed: int = 100,
    deform_gain: float = 1.0,
    retract_gain: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact ground-truth world-frame 3D vertex trajectories for Rigid and Deformable targets.
    Returns:
      T_rig_world: (T, 4, 4)
      V_rig_world: (T, Nr, 3)
      V_def_world: (T, Nd, 3)
    """
    scale = 0.14 if domain == "surgical_ar" else 1.0
    Nr = len(V_rig_canon)
    Nd = len(V_def_canon)

    T_rig_world = np.zeros((num_frames, 4, 4), dtype=np.float64)
    V_rig_world = np.zeros((num_frames, Nr, 3), dtype=np.float64)
    V_def_world = np.zeros((num_frames, Nd, 3), dtype=np.float64)

    # Precompute 10 Polyrigid deformation control nodes on V_def_canon
    k_nodes = min(10, Nd)
    node_idx = farthest_point_sampling(V_def_canon, k_nodes, seed=seed)
    nodes = V_def_canon[node_idx]  # (K, 3)
    ext_def = max(float(np.max(V_def_canon.max(axis=0) - V_def_canon.min(axis=0))), 1e-4)
    sigma_w = 0.38 * ext_def
    d2 = np.sum((V_def_canon[:, None, :] - nodes[None, :, :]) ** 2, axis=-1)
    skin_w = np.exp(-d2 / (2.0 * sigma_w ** 2))
    skin_w = skin_w / np.maximum(skin_w.sum(axis=-1, keepdims=True), 1e-12)
    skin_w_t = torch.from_numpy(skin_w)
    V_def_t = torch.from_numpy(V_def_canon)

    rig_active = twin_mode in ("rigid_only", "coupled_full")
    def_active = twin_mode in ("deform_only", "coupled_full")

    for f in range(num_frames):
        tau = f / max(num_frames - 1, 1) if rig_active else 0.0
        # 1. Rigid target true 6DoF motion in World W
        xi_rig = torch.tensor(
            [
                0.13 * scale * np.sin(1.5 * np.pi * tau),
                0.08 * scale * (1.0 - np.cos(1.2 * np.pi * tau)),
                0.06 * scale * np.sin(2.0 * np.pi * tau),
                0.35 * np.sin(1.4 * np.pi * tau),
                0.58 * tau,
                0.28 * np.sin(2.0 * np.pi * tau),
            ],
            dtype=torch.float64,
        )
        T_rel_rig = se3_exp(xi_rig).numpy()
        T_r0 = np.eye(4, dtype=np.float64)
        T_r0[:3, 3] = rig_anchor_pos
        Tr = T_r0 @ T_rel_rig
        T_rig_world[f] = Tr
        V_rig_world[f] = V_rig_canon @ Tr[:3, :3].T + Tr[:3, 3][None, :]

        # 2. Deformable target true motion: Global SE(3) transport + Intrinsic Non-Rigid Deformation
        tau_d = f / max(num_frames - 1, 1) if def_active else 0.0
        if not def_active:
            V_local_def = V_def_canon.copy()
            T_rel_def = np.eye(4, dtype=np.float64)
        else:
            if real_4dct_disps is not None and len(real_4dct_disps) >= 2:
                # Cyclic respiratory motion over the P phases of the 4D-CT / LungCT (phase P-1 -> phase 0),
                # 1.6 breathing cycles per sequence, linear interpolation between neighbouring phases.
                P = len(real_4dct_disps)
                ph_cont = (tau_d * 1.6 * P) % P
                p0 = int(np.floor(ph_cont)) % P
                p1 = (p0 + 1) % P
                alpha = ph_cont - np.floor(ph_cont)
                disp_ct = (1.0 - alpha) * real_4dct_disps[p0] + alpha * real_4dct_disps[p1]
                V_local_def = V_def_canon + deform_gain * disp_ct
                if retract_gain > 0.0:
                    # Compose authentic respiratory displacement with smooth surgical retraction / palpation bending
                    n_norm = (nodes - V_def_canon.min(axis=0)) / max(ext_def, 1e-5)
                    node_xis = np.zeros((k_nodes, 6), dtype=np.float64)
                    h_factor = n_norm[:, 1] - 0.35
                    node_xis[:, 3] = 0.48 * np.sin(1.3 * np.pi * tau_d) * h_factor
                    node_xis[:, 4] = 0.55 * np.sin(1.7 * np.pi * tau_d) * (n_norm[:, 2] - 0.5)
                    node_xis[:, 5] = 0.32 * np.sin(1.4 * np.pi * tau_d) * (n_norm[:, 0] - 0.5)
                    node_xis *= retract_gain
                    V_local_def = polyrigid_blend_se3(
                        torch.from_numpy(node_xis), skin_w_t, torch.from_numpy(V_local_def)
                    ).numpy()
            else:
                # Physically realistic Polyrigid Lie-algebra bending + torsion + articulated wave
                n_norm = (nodes - V_def_canon.min(axis=0)) / max(ext_def, 1e-5)
                node_xis = np.zeros((k_nodes, 6), dtype=np.float64)
                # Bending & twisting vary smoothly along canonical Y/Z axes (leaves base semi-anchored, top strongly deformed)
                h_factor = n_norm[:, 1] - 0.30
                bend_ang = 0.52 * np.sin(1.6 * np.pi * tau_d) * h_factor
                twist_ang = 0.60 * np.sin(2.0 * np.pi * tau_d) * (n_norm[:, 2] - 0.5)
                breath = 0.14 * ext_def * np.sin(2.2 * np.pi * tau_d) * (n_norm - 0.5)
                node_xis[:, :3] = breath
                node_xis[:, 3] = bend_ang
                node_xis[:, 4] = twist_ang
                node_xis[:, 5] = 0.35 * np.sin(1.5 * np.pi * tau_d) * (n_norm[:, 0] - 0.5)
                node_xis *= deform_gain          # 1.0 in the benchmark; varied only by the amplitude sweep
                V_local_def = polyrigid_blend_se3(
                    torch.from_numpy(node_xis), skin_w_t, V_def_t
                ).numpy()

            # Coupled global 6DoF motion of the deforming target itself
            xi_def_glob = torch.tensor(
                [
                    -0.09 * scale * np.sin(1.2 * np.pi * tau_d),
                    0.05 * scale * np.sin(1.8 * np.pi * tau_d),
                    0.05 * scale * (1.0 - np.cos(np.pi * tau_d)),
                    0.20 * np.sin(np.pi * tau_d),
                    -0.38 * tau_d,
                    0.18 * np.sin(1.5 * np.pi * tau_d),
                ],
                dtype=torch.float64,
            )
            T_rel_def = se3_exp(xi_def_glob).numpy()

        T_d0 = np.eye(4, dtype=np.float64)
        T_d0[:3, 3] = def_anchor_pos
        Td = T_d0 @ T_rel_def
        V_def_world[f] = V_local_def @ Td[:3, :3].T + Td[:3, 3][None, :]

    # frozen quantities of the counterfactual settings must be exactly constant
    if twin_mode == "ego_only":
        assert np.max(np.abs(V_rig_world - V_rig_world[0:1])) == 0.0, "ego_only violated rigid freeze!"
        assert np.max(np.abs(V_def_world - V_def_world[0:1])) == 0.0, "ego_only violated deform freeze!"
    return T_rig_world, V_rig_world, V_def_world


def render_and_verify_sequence(
    bg_mesh: MeshAsset3D,
    rig_mesh: MeshAsset3D,
    def_mesh: MeshAsset3D,
    T_cam_gt: np.ndarray,
    T_witness: np.ndarray,
    T_rig_world: np.ndarray,
    V_rig_world: np.ndarray,
    V_def_world: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
    twin_mode: str,
    device: torch.device,
) -> dict:
    """Render the RGB-D sequence and check that back-projected depth agrees with the rendered surface points."""
    N_bg = len(bg_mesh.verts)
    N_rig = len(rig_mesh.verts)
    N_def = len(def_mesh.verts)

    F_bg = torch.from_numpy(bg_mesh.faces).to(device=device, dtype=torch.int64)
    F_rig = torch.from_numpy(rig_mesh.faces + N_bg).to(device=device, dtype=torch.int64)
    F_def = torch.from_numpy(def_mesh.faces + N_bg + N_rig).to(device=device, dtype=torch.int64)
    F_all = torch.cat([F_bg, F_rig, F_def], dim=0)

    inst_all = torch.cat(
        [
            torch.zeros(len(F_bg), dtype=torch.int32, device=device),
            torch.ones(len(F_rig), dtype=torch.int32, device=device),
            torch.full((len(F_def),), 2, dtype=torch.int32, device=device),
        ],
        dim=0,
    )
    C_all = torch.from_numpy(
        np.concatenate([bg_mesh.colors, rig_mesh.colors, def_mesh.colors], axis=0)
    ).to(device=device, dtype=torch.float32)

    V_bg_t = torch.from_numpy(bg_mesh.verts).to(device=device, dtype=torch.float64)
    K_t = torch.from_numpy(K).to(device=device, dtype=torch.float64)

    T_len = len(T_cam_gt)
    rgbs = np.zeros((T_len, H, W, 3), dtype=np.uint8)
    depths = np.zeros((T_len, H, W), dtype=np.float32)
    inst_masks = np.zeros((T_len, H, W), dtype=np.int8)
    normals = np.zeros((T_len, H, W, 3), dtype=np.float32)
    rig_vis_mask = np.zeros((T_len, N_rig), dtype=bool)
    def_vis_mask = np.zeros((T_len, N_def), dtype=bool)

    max_raycast_err_mm = 0.0
    f_bg_end = len(F_bg)
    f_rig_end = len(F_bg) + len(F_rig)

    for t in range(T_len):
        Vw_t = torch.cat(
            [
                V_bg_t,
                torch.from_numpy(V_rig_world[t]).to(device=device, dtype=torch.float64),
                torch.from_numpy(V_def_world[t]).to(device=device, dtype=torch.float64),
            ],
            dim=0,
        )
        Tc_t = torch.from_numpy(T_cam_gt[t]).to(device=device, dtype=torch.float64)
        fr: FrameRender3D = render_meshes_exact(
            verts_world=Vw_t,
            faces=F_all,
            vert_colors=C_all,
            face_instance_id=inst_all,
            T_cam_to_world=Tc_t,
            K=K_t,
            H=H,
            W=W,
        )

        # Consistency check: back-projected depth vs. barycentric surface points of the hit triangles
        if fr.valid_mask.any():
            pts_bp, _ = backproject_depth(fr.depth, K_t, Tc_t, mask=fr.valid_mask)
            pts_mat = query_material_points_world(Vw_t, F_all, fr.face_id, fr.bary_3d, fr.valid_mask)
            err_mm = float(torch.linalg.norm(pts_bp - pts_mat, dim=-1).max().item() * 1000.0)
            max_raycast_err_mm = max(max_raycast_err_mm, err_mm)
            assert err_mm < 1e-3, f"Raycast precision check failed: {err_mm:.6f} mm >= 0.001 mm!"

            # Record visible vertices in egocentric view (so we can separately score occluded backside vertices)
            vis_f = fr.face_id[fr.valid_mask]
            rig_f = vis_f[(vis_f >= f_bg_end) & (vis_f < f_rig_end)] - f_bg_end
            if rig_f.numel() > 0:
                rv = rig_mesh.faces[rig_f.cpu().numpy()].ravel()
                rig_vis_mask[t, rv] = True
            def_f = vis_f[vis_f >= f_rig_end] - f_rig_end
            if def_f.numel() > 0:
                dv = def_mesh.faces[def_f.cpu().numpy()].ravel()
                def_vis_mask[t, dv] = True

        rgbs[t] = np.clip(np.round(fr.rgb.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        depths[t] = fr.depth.to(torch.float32).cpu().numpy()
        inst_masks[t] = fr.instance_id.to(torch.int8).cpu().numpy()
        normals[t] = fr.normal_world.cpu().numpy()

    rgb_hash = hashlib.sha256(rgbs.tobytes()).hexdigest()[:16]
    return {
        "rgb": rgbs,                       # (T, H, W, 3) uint8
        "depth": depths,                   # (T, H, W) float32 metric depth (m)
        "instance_id": inst_masks,         # (T, H, W) int8 (0=bg, 1=rigid, 2=deform)
        "normal_world": normals,           # (T, H, W, 3) float32
        "K": K.astype(np.float64),
        "T_cam_gt": T_cam_gt,
        "T_witness": T_witness,
        "T_rig_world_gt": T_rig_world,
        "V_rig_canon": rig_mesh.verts.copy(),
        "F_rig": rig_mesh.faces.copy(),
        "V_rig_world_gt": V_rig_world,
        "rig_vis_mask": rig_vis_mask,
        "V_def_canon": def_mesh.verts.copy(),
        "F_def": def_mesh.faces.copy(),
        "V_def_world_gt": V_def_world,
        "def_vis_mask": def_vis_mask,
        "twin_mode": twin_mode,
        "max_raycast_err_mm": max_raycast_err_mm,
        "rgb_sha256_16": rgb_hash,
    }


def apply_sensor_noise(seq: dict, depth_rel_sigma: float = 0.005, dropout: float = 0.02, mask_jitter_px: int = 1,
                       seed: int = 0) -> dict:
    """Return a copy of a rendered sequence with imperfect sensing.

    Depth is multiplied by (1 + N(0, depth_rel_sigma^2)) per pixel and a `dropout` fraction of pixels is
    invalidated (set to zero). Each foreground instance mask is randomly eroded or dilated by
    `mask_jitter_px` pixels per frame. Frame 0 is perturbed like every other frame. Ground-truth fields are
    left untouched.
    """
    import cv2

    rng = np.random.default_rng(seed)
    out = dict(seq)
    depth = seq["depth"].astype(np.float64).copy()
    valid = depth > 0
    depth = np.where(valid, depth * (1.0 + depth_rel_sigma * rng.standard_normal(depth.shape)), 0.0)
    depth[rng.random(depth.shape) < dropout] = 0.0
    out["depth"] = np.maximum(depth, 0.0).astype(np.float32)

    inst = seq["instance_id"].copy()
    if mask_jitter_px > 0:
        k = 2 * mask_jitter_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for t in range(inst.shape[0]):
            frame = np.zeros_like(inst[t])
            for obj_id in (1, 2):
                m = (inst[t] == obj_id).astype(np.uint8)
                m = cv2.dilate(m, kernel) if rng.random() < 0.5 else cv2.erode(m, kernel)
                frame[(m > 0) & (frame == 0)] = obj_id
            inst[t] = frame
    out["instance_id"] = inst
    return out
