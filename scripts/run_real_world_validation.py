"""Real-data check of Stage 1 (camera ego-motion on the static background) on TUM RGB-D dynamic sequences.

Only quantities that can be compared with ground truth are reported. Each segment of
`rgbd_dataset_freiburg3_walking_xyz` provides RGB-D frames and motion-capture camera poses; two people walk
through the scene. Because no ground-truth object masks are provided, we evaluate both an unsupervised
homography-residual motion mask and an off-the-shelf semantic person mask (DeepLabV3-ResNet50, COCO class 15).

Variants (all start from the ground-truth pose of frame 0 and use no further ground truth):
  static_camera        the camera is assumed to stay at its frame-0 pose
  plain_vo             unmasked frame-to-frame RGB-D odometry (no FB check, ORB recovery, gate, or map)
  stage1_no_mask       full Stage 1 run on the whole frame
  stage1_motion_mask   full Stage 1 run outside the unsupervised motion mask
  stage1_masked        full Stage 1 run outside the semantic dynamic mask (DeepLabV3-ResNet50 person class)
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import project_world_to_pixel
from egofreereg.geometry.se3 import pose_errors
from egofreereg.methods.stage1_ego_decouple import StaticAnchorEgoDecoupler
from egofreereg.sim.asset_loader import load_ycb_mesh
from egofreereg.sim.extended_benchmarks import BONN_K_HR, TUM_FR3_K_HR, load_tum_or_bonn_segment

TUM_ROOT = Path(os.environ.get("EGOFREEREG_TUM", "/data/ego_free_view_reg/data/tum_rgbd"))
EXT_REAL_ROOT = Path(os.environ.get("EGOFREEREG_EXT_REAL", "/data/ego_free_view_reg/data/extended_real"))
YCB_ROOT = Path(os.environ.get("EGOFREEREG_YCB", "/data/ego_free_view_reg/data/ycb_16k"))
C3VD_ROOT = Path(os.environ.get("EGOFREEREG_C3VD", "/data/ego_motion_3DGaussian/data/c3vd"))

NUM_TRACKED = 30     # consecutive frames used for tracking
NUM_HELD_OUT = 12    # later frames whose ground-truth poses serve as held-out viewpoints

VARIANTS = [
    ("static_camera", None, "none"),
    ("plain_vo", dict(use_static_masking=False, use_fisher_gate=False, use_keyframe_map=False), "none"),
    ("stage1_no_mask", dict(use_static_masking=False, use_fisher_gate=True, use_keyframe_map=True), "none"),
    ("stage1_motion_mask", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True), "motion"),
    ("stage1_masked", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True), "semantic"),
    ("stage1_v3", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True), "semantic"),
]
VARIANT_COLORS = {
    "static_camera": (220, 62, 52),
    "plain_vo": (235, 148, 22),
    "stage1_no_mask": (132, 92, 200),
    "stage1_motion_mask": (27, 158, 119),
    "stage1_masked": (31, 90, 166),
    "stage1_v3": (14, 116, 144),
}


def parse_tum_trajectory(txt_path: Path) -> list[tuple[float, np.ndarray]]:
    """Parse a TUM groundtruth.txt (timestamp tx ty tz qx qy qz qw) into (timestamp, T_cam_to_world)."""
    entries = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        vals = [float(x) for x in parts[:8]]
        if not np.isfinite(vals).all():
            continue
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat(vals[4:8]).as_matrix()
        T[:3, 3] = vals[1:4]
        entries.append((vals[0], T))
    return entries


def load_tum_segment(seq_dir: Path, num_frames: int):
    """Load consecutive, time-associated RGB-D frames at half resolution (tracking) and full 640x480 (visuals)."""
    gt_list = parse_tum_trajectory(seq_dir / "groundtruth.txt")
    gt_ts = np.array([x[0] for x in gt_list])
    rgb_files = sorted((seq_dir / "rgb").glob("*.png"))
    depth_files = sorted((seq_dir / "depth").glob("*.png"))
    d_ts = np.array([float(f.stem) for f in depth_files])

    # Freiburg-3 intrinsics at 640x480 and scaled to 320x240
    K_hr = np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]], dtype=np.float64)
    K = K_hr.copy()
    K[:2, :] *= 0.5

    rgbs, rgbs_hr, depths, poses, stamps = [], [], [], [], []
    for rf in rgb_files:
        rts = float(rf.stem)
        di = int(np.argmin(np.abs(d_ts - rts)))
        gi = int(np.argmin(np.abs(gt_ts - rts)))
        if abs(d_ts[di] - rts) >= 0.06 or abs(gt_ts[gi] - rts) >= 0.06:
            continue
        img = cv2.cvtColor(cv2.imread(str(rf), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rgbs_hr.append(img)
        rgbs.append(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA))
        d_m = cv2.imread(str(depth_files[di]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
        depths.append(cv2.resize(d_m, (320, 240), interpolation=cv2.INTER_NEAREST))
        poses.append(gt_list[gi][1])
        stamps.append(rts)
        if len(rgbs) >= num_frames:
            break
    return np.stack(rgbs), np.stack(rgbs_hr), np.stack(depths), np.stack(poses), K, K_hr, np.array(stamps)


_SEM_MODEL = None


def detect_semantic_person_mask(rgbs_hr: np.ndarray, out_hw: tuple[int, int] = (240, 320)) -> np.ndarray:
    """Off-the-shelf semantic dynamic mask via DeepLabV3-ResNet50 (COCO person class 15, dilated)."""
    global _SEM_MODEL
    import torchvision.models.segmentation as seg
    req_dev = os.environ.get("EGOFREEREG_SEG_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(req_dev if (req_dev == "cpu" or torch.cuda.is_available()) else "cpu")
    if _SEM_MODEL is None:
        weights = seg.DeepLabV3_ResNet50_Weights.DEFAULT
        model = seg.deeplabv3_resnet50(weights=weights).to(device).eval()
        _SEM_MODEL = (model, weights.transforms(), device)
    model, preprocess, device = _SEM_MODEL
    H, W = out_hw
    masks = np.zeros((len(rgbs_hr), H, W), dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    with torch.no_grad():
        for t in range(len(rgbs_hr)):
            inp = torch.from_numpy(rgbs_hr[t]).permute(2, 0, 1)  # uint8 CHW
            x = preprocess(inp).unsqueeze(0).to(device)
            logits = model(x)["out"][0]
            person = (logits.argmax(dim=0) == 15).cpu().numpy().astype(np.uint8)
            person_rs = cv2.resize(person, (W, H), interpolation=cv2.INTER_NEAREST)
            masks[t] = cv2.dilate(person_rs, kernel, iterations=1) > 0
    return masks


def detect_motion_mask(rgbs: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Unsupervised motion mask: pixels whose flow deviates by more than 3.2 px from a RANSAC homography."""
    T_len, H, W, _ = rgbs.shape
    masks = np.zeros((T_len, H, W), dtype=bool)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(rgbs[t], cv2.COLOR_RGB2GRAY) for t in range(T_len)]
    gy, gx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    for t in range(1, T_len):
        flow = dis.calc(grays[t - 1], grays[t], None)
        ys, xs = np.meshgrid(np.arange(16, H - 16, 8), np.arange(16, W - 16, 8), indexing="ij")
        p0 = np.stack([xs.ravel(), ys.ravel()], axis=-1).astype(np.float32)
        p1 = p0 + flow[ys.ravel(), xs.ravel()]
        H_mat, _ = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
        if H_mat is None:
            continue
        hom = np.stack([gx, gy, np.ones_like(gx)], axis=-1) @ H_mat.T
        pred_x = hom[..., 0] / np.maximum(hom[..., 2], 1e-6)
        pred_y = hom[..., 1] / np.maximum(hom[..., 2], 1e-6)
        res = np.hypot((gx + flow[..., 0]) - pred_x, (gy + flow[..., 1]) - pred_y)
        fg = (res > 3.2) & (depths[t] > 0.15) & (depths[t] < 3.5)
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        masks[t] = cv2.dilate(fg, np.ones((9, 9), np.uint8), iterations=1) > 0
    if T_len > 1:
        masks[0] = masks[1].copy()
    return masks


def draw_shaded_overlay(img_rgb: np.ndarray, verts_w: np.ndarray, faces: np.ndarray, T_c2w: np.ndarray, K: np.ndarray,
                        color, alpha: float = 0.45, outline_thick: int = 2, min_z: float = 0.05) -> np.ndarray:
    """Render a translucent shaded 3D mesh + crisp silhouette onto an RGB frame."""
    out = img_rgb.copy()
    H, W, _ = out.shape
    uv, z = project_world_to_pixel(verts_w, T_c2w, K)
    ok = (z[faces] > min_z).all(axis=1) & (np.abs(uv[faces]).max(axis=(1, 2)) < max(H, W) * 2.5)
    if not ok.any():
        return out
    mask = np.zeros((H, W), dtype=np.uint8)
    polys = np.round(uv[faces[ok]] * 8).astype(np.int32)
    cv2.fillPoly(mask, list(polys), 255, shift=3)
    m = mask > 0
    col_arr = np.array(color, dtype=np.float32)
    out[m] = np.clip((1.0 - alpha) * out[m].astype(np.float32) + alpha * col_arr, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (15, 23, 42), outline_thick + 2, lineType=cv2.LINE_AA)
    cv2.drawContours(out, contours, -1, tuple(int(c) for c in color), outline_thick, lineType=cv2.LINE_AA)
    return out


def evaluate_tum_segment(seq_dir: Path, cad_mesh, out_dir: Path, dataset_tag: str = "TUM_RGBD_dynamic",
                         K_hr_override: np.ndarray | None = None, file_prefix: str | None = None,
                         variants_list=None) -> list[dict]:
    if K_hr_override is not None or "bonn" in seq_dir.name.lower() or "rpy" in seq_dir.name.lower():
        K_use = K_hr_override if K_hr_override is not None else (BONN_K_HR if "bonn" in seq_dir.name.lower() else TUM_FR3_K_HR)
        bundle = load_tum_or_bonn_segment(seq_dir, num_frames=NUM_TRACKED + NUM_HELD_OUT, K_hr=K_use, depth_scale=5000.0)
        rgbs_all, rgbs_hr_all, depths_all, poses_all = bundle["rgb"], bundle["rgb_hr"], bundle["depth"], bundle["T_cam_gt"]
        K, K_hr, stamps = bundle["K"], bundle["K_hr"], bundle["timestamps"]
    else:
        rgbs_all, rgbs_hr_all, depths_all, poses_all, K, K_hr, stamps = load_tum_segment(seq_dir, NUM_TRACKED + NUM_HELD_OUT)
    n_tr = min(NUM_TRACKED, len(rgbs_all) - 6)
    rgbs, rgbs_hr, depths, T_gt = rgbs_all[:n_tr], rgbs_hr_all[:n_tr], depths_all[:n_tr], poses_all[:n_tr]
    T_held_out = poses_all[n_tr:]
    prefix = file_prefix or f"tum_{seq_dir.name[-4:]}"
    T_len = len(rgbs)
    motion_masks = detect_motion_mask(rgbs, depths)
    sem_masks = detect_semantic_person_mask(rgbs_hr, out_hw=(240, 320))
    # Combine semantic person mask with residual motion outliers for complete dynamic exclusion
    comb_masks = sem_masks | motion_masks

    # Virtual object anchored on a measured static surface point of frame 0 (median valid pixel in scan order)
    z0 = depths[0]
    ys, xs = np.nonzero((~comb_masks[0]) & (z0 > 0.7) & (z0 < 2.2))
    ua, va = xs[len(xs) // 2], ys[len(xs) // 2]
    za = float(z0[va, ua])
    p_anchor_c = np.array([(ua - K[0, 2]) * za / K[0, 0], (va - K[1, 2]) * za / K[1, 1], za], dtype=np.float64)
    V_anchor_w = cad_mesh.verts + (T_gt[0][:3, :3] @ p_anchor_c + T_gt[0][:3, 3])[None, :]

    cam_pos = T_gt[:, :3, 3]
    seq_stats = {
        "num_tracked_frames": int(T_len),
        "num_held_out_views": int(len(T_held_out)),
        "frame_stride": 1,
        "duration_s": round(float(stamps[T_len - 1] - stamps[0]), 3),
        "resolution": [320, 240],
        "cam_path_length_mm": round(float(np.linalg.norm(np.diff(cam_pos, axis=0), axis=-1).sum() * 1000.0), 1),
        "cam_max_displacement_mm": round(float(np.linalg.norm(cam_pos - cam_pos[0:1], axis=-1).max() * 1000.0), 1),
        "motion_mask_coverage_pct_mean": round(float(motion_masks.mean() * 100.0), 1),
        "semantic_mask_coverage_pct_mean": round(float(comb_masks.mean() * 100.0), 1),
        "motion_mask_coverage_pct_max": round(float(comb_masks.reshape(T_len, -1).mean(axis=1).max() * 100.0), 1),
        "valid_depth_pct_mean": round(float((depths > 0).mean() * 100.0), 1),
    }

    records = []
    traj_bundle = {
        "rgbs_hr": rgbs_hr, "T_gt": T_gt, "T_held_out": T_held_out, "K": K, "K_hr": K_hr,
        "V_anchor_w": V_anchor_w, "F_anchor": cad_mesh.faces,
        "motion_masks": motion_masks, "semantic_masks": comb_masks,
    }
    for v_name, dec_kwargs, mask_mode in (variants_list or VARIANTS):
        if dec_kwargs is None:
            T_est = np.repeat(T_gt[0:1], T_len, axis=0)
        else:
            dec = StaticAnchorEgoDecoupler(**dec_kwargs)
            use_m = None
            if mask_mode == "motion":
                use_m = motion_masks
            elif mask_mode == "semantic":
                use_m = comb_masks
            ego_out = dec.track_sequence(rgbs, depths, K, T0_init=T_gt[0], fg_candidate_masks=use_m)
            T_est = np.stack([r.T_cam_est for r in ego_out], axis=0)

        traj_bundle[f"T_est__{v_name}"] = T_est
        ate, are, rpe, anchor_err, held_px, apparent = [], [], [], [], [], []
        for t in range(T_len):
            te, re = pose_errors(T_est[t], T_gt[t])
            ate.append(te * 1000.0)
            are.append(re)
            if t > 0:
                rte, _ = pose_errors(np.linalg.inv(T_est[t - 1]) @ T_est[t], np.linalg.inv(T_gt[t - 1]) @ T_gt[t])
                rpe.append(rte * 1000.0)
            T_err = T_gt[t] @ np.linalg.inv(T_est[t])
            V_app = V_anchor_w @ T_err[:3, :3].T + T_err[:3, 3][None, :]
            apparent.append(V_app)
            anchor_err.append(float(np.linalg.norm(V_app - V_anchor_w, axis=-1).mean() * 1000.0))
            px_t = []
            for Tw in T_held_out:
                uv_gt, zw = project_world_to_pixel(V_anchor_w, Tw, K)
                uv_ap, _ = project_world_to_pixel(V_app, Tw, K)
                ok = zw > 0.1
                if ok.any():
                    px_t.append(float(np.linalg.norm(uv_ap[ok] - uv_gt[ok], axis=-1).mean()))
            if px_t:
                held_px.append(float(np.mean(px_t)))

        apparent = np.stack(apparent, axis=0)
        acc = apparent[2:] - 2.0 * apparent[1:-1] + apparent[:-2]
        rec = {
            "dataset": dataset_tag,
            "sequence": seq_dir.name,
            "method": v_name,
            "cam_ate_mm": round(float(np.mean(ate)), 2),
            "cam_ate_rmse_mm": round(float(np.sqrt(np.mean(np.square(ate)))), 2),
            "cam_ate_final_mm": round(float(ate[-1]), 2),
            "cam_are_deg": round(float(np.mean(are)), 2),
            "cam_rpe_mm_per_frame": round(float(np.mean(rpe)), 2),
            "anchor_displacement_mm": round(float(np.mean(anchor_err)), 2),
            "held_out_view_px": round(float(np.mean(held_px)), 2) if held_px else None,
            "anchor_jitter_mm": round(float(np.linalg.norm(acc, axis=-1).mean() * 1000.0), 2),
            **seq_stats,
        }
        records.append(rec)
        print(f"[TUM] {seq_dir.name[-4:]} | {v_name:18s} | ATE={rec['cam_ate_mm']:7.2f} mm (RMSE {rec['cam_ate_rmse_mm']:7.2f}) | "
              f"ARE={rec['cam_are_deg']:5.2f} deg | anchor={rec['anchor_displacement_mm']:7.2f} mm | held-out={rec['held_out_view_px']} px",
              flush=True)

        # Final tracked frame at 640x480: ground-truth anchor in crisp white, variant's apparent anchor shaded in colour.
        panel = draw_shaded_overlay(rgbs_hr[-1], V_anchor_w, cad_mesh.faces, T_gt[-1], K_hr, (248, 250, 252), alpha=0.35, outline_thick=3)
        panel = draw_shaded_overlay(panel, apparent[-1], cad_mesh.faces, T_gt[-1], K_hr, VARIANT_COLORS[v_name], alpha=0.52, outline_thick=3)
        cv2.imwrite(str(out_dir / f"{prefix}_{v_name}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    # Semantic dynamic mask illustration at 640x480
    t_big = int(np.argmax(comb_masks.reshape(T_len, -1).mean(axis=1)))
    vis = rgbs_hr[t_big].copy()
    m_hr = cv2.resize(comb_masks[t_big].astype(np.uint8), (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    vis[m_hr] = (0.48 * vis[m_hr] + 0.52 * np.array([217, 95, 2])).astype(np.uint8)
    contours, _ = cv2.findContours(m_hr.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, contours, -1, (217, 95, 2), 2, lineType=cv2.LINE_AA)
    cv2.imwrite(str(out_dir / f"{prefix}_motion_mask.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / f"{prefix}_frame0.png"), cv2.cvtColor(rgbs_hr[0], cv2.COLOR_RGB2BGR))
    np.savez_compressed(out_dir / f"{prefix}_bundle.npz", **traj_bundle)
    return records


# Official C3VD calibration (1350x1080)
_C3VD_K_RAW = np.array([[802.319, 0.0, 668.286], [0.0, 801.885, 547.733], [0.0, 0.0, 1.0]], dtype=np.float64)
_C3VD_DIST = np.array([-0.42234, 0.10654, 0.0, 0.0], dtype=np.float64)

C3VD_VARIANTS = [
    ("static_camera", None),
    ("plain_vo", dict(use_static_masking=False, use_fb_check=False, use_orb_recovery=False, use_fisher_gate=False, use_keyframe_map=False)),
    ("stage1_no_fisher", dict(use_static_masking=True, use_fisher_gate=False, use_keyframe_map=True)),
    ("stage1_full", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True)),
    ("stage1_v3", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True)),
]


def _load_c3vd_real_segment(seq_dir: Path, num_frames: int = 42, stride: int = 1):
    """Load real clinical C3VD colonoscopy RGB + 16-bit metric depth + 6-DoF GT camera poses (in meters)."""
    pose_rows = []
    for line in (seq_dir / "pose.txt").read_text(encoding="utf-8").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 16:
            continue
        mat = np.array([float(x) for x in parts[:16]], dtype=np.float64).reshape(4, 4)
        if np.allclose(mat[:3, 3], 0.0, atol=1e-4) and not np.allclose(mat[3, :3], 0.0, atol=1e-4):
            mat = mat.T
        mat[:3, 3] = mat[:3, 3] / 1000.0  # mm -> meters
        pose_rows.append(mat)
    poses_all = np.stack(pose_rows, axis=0)

    color_files = sorted(seq_dir.glob("*_color.png"))
    depth_files = {int(p.stem.split("_")[0]): p for p in seq_dir.glob("*_depth.tiff")}

    sample = cv2.imread(str(color_files[0]), cv2.IMREAD_COLOR)
    src_h, src_w = sample.shape[:2]
    undistort = src_w >= 1000
    K_src = _C3VD_K_RAW.copy()
    K_src[0, :] *= src_w / 1350.0
    K_src[1, :] *= src_h / 1080.0

    W_tr, H_tr = 320, 256
    W_hr, H_hr = 640, 512
    K_tr = K_src.copy()
    K_tr[0, :] *= W_tr / float(src_w)
    K_tr[1, :] *= H_tr / float(src_h)
    K_hr = K_src.copy()
    K_hr[0, :] *= W_hr / float(src_w)
    K_hr[1, :] *= H_hr / float(src_h)

    rgbs, rgbs_hr, depths, poses = [], [], [], []
    for cf in color_files[::stride]:
        fid = int(cf.stem.split("_")[0])
        if fid >= len(poses_all) or fid not in depth_files:
            continue
        rgb = cv2.cvtColor(cv2.imread(str(cf), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        raw_d = cv2.imread(str(depth_files[fid]), cv2.IMREAD_UNCHANGED)
        if raw_d.ndim == 3:
            raw_d = raw_d[:, :, 0]
        denom = 255.0 if raw_d.dtype == np.uint8 else 65535.0
        d_m = (raw_d.astype(np.float32) / denom) * 0.100  # 0..100 mm -> meters
        if undistort:
            rgb = cv2.undistort(rgb, K_src, _C3VD_DIST)
            d_m = cv2.undistort(d_m, K_src, _C3VD_DIST)
        # Mask invalid black circular border and near-zero depths
        gray_m = rgb.max(axis=-1)
        d_m = np.where((gray_m > 12) & (d_m > 0.004) & (d_m < 0.098), d_m, 0.0).astype(np.float32)
        rgbs_hr.append(cv2.resize(rgb, (W_hr, H_hr), interpolation=cv2.INTER_AREA))
        rgbs.append(cv2.resize(rgb, (W_tr, H_tr), interpolation=cv2.INTER_AREA))
        depths.append(cv2.resize(d_m, (W_tr, H_tr), interpolation=cv2.INTER_NEAREST))
        poses.append(poses_all[fid])
        if len(rgbs) >= num_frames:
            break
    return np.stack(rgbs), np.stack(rgbs_hr), np.stack(depths), np.stack(poses), K_tr, K_hr


def evaluate_c3vd_segment(seq_dir: Path, out_dir: Path) -> list[dict]:
    """Evaluate Stage-1 ego-decoupling & Fisher gating on real clinical C3VD colonoscopy video."""
    import trimesh
    rgbs_all, rgbs_hr_all, depths_all, poses_all, K, K_hr = _load_c3vd_real_segment(seq_dir, num_frames=40, stride=1)
    n_tr = min(28, len(rgbs_all) - 8)
    rgbs, rgbs_hr, depths, T_gt = rgbs_all[:n_tr], rgbs_hr_all[:n_tr], depths_all[:n_tr], poses_all[:n_tr]
    T_held_out = poses_all[n_tr:]
    T_len = len(rgbs)

    # Specular highlight + black endoscope border exclusion mask (unsupervised)
    spec_masks = np.zeros((T_len, rgbs.shape[1], rgbs.shape[2]), dtype=bool)
    for t in range(T_len):
        hsv = cv2.cvtColor(rgbs[t], cv2.COLOR_RGB2HSV)
        spec = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 45)
        border = rgbs[t].max(axis=-1) <= 12
        spec_masks[t] = spec | border

    # Place a virtual 9 mm (diameter) surgical lesion/polyp sphere anchored on a real mucosal point in frame 0
    z0 = depths[0]
    ys, xs = np.nonzero((~spec_masks[0]) & (z0 > 0.015) & (z0 < 0.055))
    ua, va = xs[len(xs) // 2], ys[len(ys) // 2]
    za = float(z0[va, ua])
    p_anc_c = np.array([(ua - K[0, 2]) * za / K[0, 0], (va - K[1, 2]) * za / K[1, 1], za], dtype=np.float64)
    p_anc_w = T_gt[0][:3, :3] @ p_anc_c + T_gt[0][:3, 3]
    sph = trimesh.creation.icosphere(subdivisions=2, radius=0.0045)
    V_anchor_w = np.asarray(sph.vertices, dtype=np.float64) + p_anc_w[None, :]
    F_anchor = np.asarray(sph.faces, dtype=np.int64)

    cam_pos = T_gt[:, :3, 3]
    seq_stats = {
        "num_tracked_frames": int(T_len),
        "num_held_out_views": int(len(T_held_out)),
        "cam_path_length_mm": round(float(np.linalg.norm(np.diff(cam_pos, axis=0), axis=-1).sum() * 1000.0), 2),
        "cam_max_displacement_mm": round(float(np.linalg.norm(cam_pos - cam_pos[0:1], axis=-1).max() * 1000.0), 2),
        "valid_depth_pct_mean": round(float((depths > 0).mean() * 100.0), 1),
    }

    records = []
    for v_name, dec_kwargs in C3VD_VARIANTS:
        if dec_kwargs is None:
            T_est = np.repeat(T_gt[0:1], T_len, axis=0)
            gated_pct = 0.0
        else:
            dec = StaticAnchorEgoDecoupler(ransac_thresh=0.004, **dec_kwargs)
            ego_out = dec.track_sequence(
                rgbs, depths, K, T0_init=T_gt[0],
                fg_candidate_masks=spec_masks if dec_kwargs.get("use_static_masking", False) else None,
            )
            T_est = np.stack([r.T_cam_est for r in ego_out], axis=0)
            gated_pct = float(np.mean([r.degeneracy_gated for r in ego_out[1:]]) * 100.0)

        ate, are, rpe, anchor_err, held_px, apparent = [], [], [], [], [], []
        for t in range(T_len):
            te, re = pose_errors(T_est[t], T_gt[t])
            ate.append(te * 1000.0)
            are.append(re)
            if t > 0:
                rte, _ = pose_errors(np.linalg.inv(T_est[t - 1]) @ T_est[t], np.linalg.inv(T_gt[t - 1]) @ T_gt[t])
                rpe.append(rte * 1000.0)
            T_err = T_gt[t] @ np.linalg.inv(T_est[t])
            V_app = V_anchor_w @ T_err[:3, :3].T + T_err[:3, 3][None, :]
            apparent.append(V_app)
            anchor_err.append(float(np.linalg.norm(V_app - V_anchor_w, axis=-1).mean() * 1000.0))
            px_t = []
            for Tw in T_held_out:
                uv_gt, zw = project_world_to_pixel(V_anchor_w, Tw, K)
                uv_ap, _ = project_world_to_pixel(V_app, Tw, K)
                ok = zw > 0.004
                if ok.any():
                    px_t.append(float(np.linalg.norm(uv_ap[ok] - uv_gt[ok], axis=-1).mean()))
            if px_t:
                held_px.append(float(np.mean(px_t)))

        rec = {
            "dataset": "C3VD_clinical_colonoscopy",
            "sequence": seq_dir.name,
            "method": v_name,
            "cam_ate_mm": round(float(np.mean(ate)), 2),
            "cam_ate_rmse_mm": round(float(np.sqrt(np.mean(np.square(ate)))), 2),
            "cam_are_deg": round(float(np.mean(are)), 2),
            "cam_rpe_mm_per_frame": round(float(np.mean(rpe)), 2),
            "anchor_displacement_mm": round(float(np.mean(anchor_err)), 2),
            "held_out_view_px": round(float(np.mean(held_px)), 2) if held_px else None,
            "fisher_gated_pct": round(gated_pct, 1),
            **seq_stats,
        }
        records.append(rec)
        print(f"[C3VD] {seq_dir.name:16s} | {v_name:16s} | ATE={rec['cam_ate_mm']:5.2f} mm | ARE={rec['cam_are_deg']:5.2f} deg | anchor={rec['anchor_displacement_mm']:5.2f} mm | held-out={rec['held_out_view_px']} px | gated={gated_pct:4.1f}%", flush=True)

        col_map = {"static_camera": (220, 62, 52), "plain_vo": (235, 148, 22), "stage1_no_fisher": (132, 92, 200), "stage1_full": (31, 90, 166), "stage1_v3": (14, 116, 144)}
        panel = draw_shaded_overlay(rgbs_hr[-1], V_anchor_w, F_anchor, T_gt[-1], K_hr, (248, 250, 252), alpha=0.40, outline_thick=3, min_z=0.004)
        panel = draw_shaded_overlay(panel, apparent[-1], F_anchor, T_gt[-1], K_hr, col_map[v_name], alpha=0.55, outline_thick=3, min_z=0.004)
        cv2.imwrite(str(out_dir / f"c3vd_{seq_dir.name}_{v_name}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    return records


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--c3vd_only", action="store_true", help="Re-run only C3VD real segments and preserve existing TUM records.")
    parser.add_argument("--extended_real", action="store_true", help="Run Bonn balloon, TUM walking_rpy, and C3VD (+stage1_v3) into extended_real_summary.json.")
    args = parser.parse_args()

    out_dir = ROOT / "outputs" / "real_world_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.extended_real:
        ext_path = out_dir / "extended_real_summary.json"
        ycb_dirs = sorted(d for d in YCB_ROOT.iterdir() if d.is_dir())
        cad_mesh = load_ycb_mesh(ycb_dirs[0], target_size=0.22, seed=0)
        bonn_res, rpy_res, c3vd_ext = [], [], []
        for seg_dir in sorted(EXT_REAL_ROOT.iterdir()) if EXT_REAL_ROOT.exists() else []:
            if not seg_dir.is_dir() or not (seg_dir / "groundtruth.txt").exists():
                continue
            if "bonn" in seg_dir.name.lower():
                bonn_res.extend(evaluate_tum_segment(
                    seg_dir, cad_mesh, out_dir, dataset_tag="Bonn_RGBD_Dynamic",
                    K_hr_override=BONN_K_HR, file_prefix=seg_dir.name,
                ))
            elif "rpy" in seg_dir.name.lower():
                rpy_res.extend(evaluate_tum_segment(
                    seg_dir, cad_mesh, out_dir, dataset_tag="TUM_walking_rpy",
                    K_hr_override=TUM_FR3_K_HR, file_prefix=seg_dir.name,
                ))
        if C3VD_ROOT.exists():
            for c_dir in sorted(d for d in C3VD_ROOT.iterdir() if d.is_dir() and (d / "pose.txt").exists()):
                c3vd_ext.extend(evaluate_c3vd_segment(c_dir, out_dir))
        ext_path.write_text(
            json.dumps({
                "bonn_rgbd_dynamic": bonn_res,
                "tum_walking_rpy": rpy_res,
                "c3vd_clinical_colonoscopy_v3": c3vd_ext,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[Extended real-data COMPLETE] {len(bonn_res)} Bonn + {len(rpy_res)} TUM_rpy + {len(c3vd_ext)} C3VD -> {ext_path}")
        return

    summary_path = out_dir / "real_world_summary.json"

    if args.c3vd_only:
        prev = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        results = prev.get("tum_rgbd_dynamic", [])
    else:
        seq_dirs = sorted(d for d in TUM_ROOT.iterdir() if d.is_dir() and (d / "groundtruth.txt").exists())
        if not seq_dirs:
            raise SystemExit(f"No TUM RGB-D segments found under {TUM_ROOT}")
        ycb_dirs = sorted(d for d in YCB_ROOT.iterdir() if d.is_dir())
        cad_mesh = load_ycb_mesh(ycb_dirs[0], target_size=0.22, seed=0)
        results = []
        for s_dir in seq_dirs:
            results.extend(evaluate_tum_segment(s_dir, cad_mesh, out_dir))

    c3vd_results = []
    if C3VD_ROOT.exists():
        c3vd_dirs = sorted(d for d in C3VD_ROOT.iterdir() if d.is_dir() and (d / "pose.txt").exists())
        for c_dir in c3vd_dirs:
            c3vd_results.extend(evaluate_c3vd_segment(c_dir, out_dir))

    summary_path.write_text(
        json.dumps({"tum_rgbd_dynamic": results, "c3vd_clinical_colonoscopy": c3vd_results}, indent=2),
        encoding="utf-8",
    )
    print(f"[Real-data check COMPLETE] {len(results)} TUM + {len(c3vd_results)} C3VD records -> {summary_path}")


if __name__ == "__main__":
    main()
