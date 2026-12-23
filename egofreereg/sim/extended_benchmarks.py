"""Standardized dataset loaders and schema checks for extended real-world benchmarks.

Supported layouts:
  - Bonn RGB-D Dynamic (e.g., `rgbd_bonn_balloon`): TUM-compatible `rgb.txt`, `depth.txt`,
    `groundtruth.txt`, depth scale 5000.0 (Asus Xtion 640x480).
  - TUM RGB-D dynamic sequences (e.g., `fr3/walking_xyz`, `fr3/walking_rpy`): depth scale 5000.0.
  - ADT / HOT3D (egocentric 6-DoF camera + rigid object poses): Aria/VRS exported directory
    with `camera_poses.npy` / `object_poses.json` / `rgb/` / `depth/`.
  - PokeFlex (multi-view real deformable objects): `cameras.json`, `meshes/`, `frames/`.
  - StereoMIS / EndoNeRF / Hamlyn (surgical stereo/endoscopic sequences): rectified RGB frames,
    stereo disparity or depth maps, camera poses (`poses.npy` or `poses_bounds.npy`).

No synthetic placeholders or fabricated records are generated when external datasets are absent;
unavailable datasets report their missing directory and expected layout explicitly.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


# Asus Xtion Pro Live 640x480 intrinsics commonly reported for Bonn RGB-D Dynamic
# (e.g., https://github.com/yuhaozhang7/NGD-SLAM/issues/11); depth factor 5000.0.
BONN_K_HR = np.array(
    [[542.822841, 0.0, 315.593520], [0.0, 542.576870, 237.756098], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
TUM_FR3_K_HR = np.array(
    [[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


@dataclass
class DatasetSpec:
    name: str
    category: str
    modalities: str
    expected_env: str
    access_note: str


EXTENDED_DATASET_SPECS: dict[str, DatasetSpec] = {
    "bonn_dynamic": DatasetSpec(
        name="Bonn RGB-D Dynamic (rgbd_bonn_balloon)",
        category="real_dynamic_rgbd",
        modalities="RGB-D (640x480, 1/5000 m), mocap camera poses; non-person moving balloon",
        expected_env="EGOFREEREG_BONN",
        access_note="Public download (PRBonn); pre-sliced seg1/seg2 staged under data/extended_real/",
    ),
    "tum_walking_rpy": DatasetSpec(
        name="TUM RGB-D (fr3/walking_rpy)",
        category="real_dynamic_rgbd",
        modalities="RGB-D (640x480, 1/5000 m), mocap camera poses; aggressive rotation + walking pedestrians",
        expected_env="EGOFREEREG_TUM_RPY",
        access_note="Public download (TUM CVG); pre-sliced seg1/seg2 staged under data/extended_real/",
    ),
    "adt": DatasetSpec(
        name="Aria Digital Twin (ADT)",
        category="egocentric_rigid_6dof",
        modalities="Egocentric RGB + depth + 6-DoF camera & rigid object poses (no dense deformable GT)",
        expected_env="EGOFREEREG_ADT",
        access_note="Requires Meta Project Aria license/download (external)",
    ),
    "hot3d": DatasetSpec(
        name="HOT3D",
        category="egocentric_rigid_6dof",
        modalities="Egocentric multi-camera RGB + hand/rigid object 6-DoF poses (no dense deformable GT)",
        expected_env="EGOFREEREG_HOT3D",
        access_note="Requires Meta HOT3D download & Aria SDK unpacking (external)",
    ),
    "pokeflex": DatasetSpec(
        name="PokeFlex",
        category="real_deformable_multiview",
        modalities="Multi-view RGB-D + dense deformable meshes (static cameras, no moving ego GT)",
        expected_env="EGOFREEREG_POKEFLEX",
        access_note="Requires ETH PokeFlex dataset download (external)",
    ),
    "stereomis": DatasetSpec(
        name="StereoMIS",
        category="surgical_stereo_deformable",
        modalities="Stereo laparoscopic video + camera poses (no dense GT full-surface meshes)",
        expected_env="EGOFREEREG_STEREOMIS",
        access_note="Requires Zenodo StereoMIS download & stereo rectification (external)",
    ),
    "endonerf": DatasetSpec(
        name="EndoNeRF",
        category="surgical_stereo_deformable",
        modalities="Stereo endoscopic cutting/pulling clips + tool masks + disparity (static scope)",
        expected_env="EGOFREEREG_ENDONERF",
        access_note="Public subset via med-air/EndoNeRF repo (static camera; no moving ego GT)",
    ),
    "hamlyn": DatasetSpec(
        name="Hamlyn Centre Laparoscopic",
        category="surgical_stereo_deformable",
        modalities="Rectified stereo endoscopic video (no GT camera poses or full-surface meshes)",
        expected_env="EGOFREEREG_HAMLYN",
        access_note="Requires Hamlyn dataset portal registration (external)",
    ),
}


def parse_tum_style_poses(txt_path: Path) -> list[tuple[float, np.ndarray]]:
    """Parse TUM/Bonn `groundtruth.txt` (timestamp tx ty tz qx qy qz qw) -> (ts, T_c2w)."""
    out: list[tuple[float, np.ndarray]] = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 8:
            continue
        vals = [float(x) for x in parts[:8]]
        if not np.isfinite(vals).all():
            continue
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat(vals[4:8]).as_matrix()
        T[:3, 3] = vals[1:4]
        out.append((vals[0], T))
    return out


def _parse_file_list(txt_path: Path) -> list[tuple[float, str]]:
    rows: list[tuple[float, str]] = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), parts[1]))
    return rows


def load_tum_or_bonn_segment(
    seq_dir: Path,
    num_frames: int = 42,
    K_hr: np.ndarray | None = None,
    depth_scale: float = 5000.0,
    out_hw: tuple[int, int] = (240, 320),
    max_dt: float = 0.06,
) -> dict:
    """Load a TUM- or Bonn-formatted RGB-D segment (either raw folder or pre-sliced segment)."""
    seq_dir = Path(seq_dir)
    if K_hr is None:
        K_hr = BONN_K_HR if "bonn" in seq_dir.name.lower() else TUM_FR3_K_HR
    gt_list = parse_tum_style_poses(seq_dir / "groundtruth.txt")
    gt_ts = np.array([x[0] for x in gt_list], dtype=np.float64)

    # Pre-sliced segments contain directly paired rgb/*.png & depth/*.png named by timestamp.
    if (seq_dir / "rgb.txt").exists() and (seq_dir / "depth.txt").exists():
        rgb_entries = [(ts, seq_dir / rel) for ts, rel in _parse_file_list(seq_dir / "rgb.txt")]
        d_entries = [(ts, seq_dir / rel) for ts, rel in _parse_file_list(seq_dir / "depth.txt")]
    else:
        rgb_entries = [(float(p.stem), p) for p in sorted((seq_dir / "rgb").glob("*.png"))]
        d_entries = [(float(p.stem), p) for p in sorted((seq_dir / "depth").glob("*.png"))]
    d_ts = np.array([x[0] for x in d_entries], dtype=np.float64)

    H_tr, W_tr = out_hw
    sample_rgb = cv2.imread(str(rgb_entries[0][1]), cv2.IMREAD_COLOR)
    src_h, src_w = sample_rgb.shape[:2]
    K = K_hr.copy()
    K[0, :] *= W_tr / float(src_w)
    K[1, :] *= H_tr / float(src_h)

    rgbs, rgbs_hr, depths, poses, stamps = [], [], [], [], []
    for rts, rpath in rgb_entries:
        di = int(np.argmin(np.abs(d_ts - rts)))
        gi = int(np.argmin(np.abs(gt_ts - rts)))
        if abs(d_ts[di] - rts) >= max_dt or abs(gt_ts[gi] - rts) >= max_dt:
            continue
        rgb = cv2.cvtColor(cv2.imread(str(rpath), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        d_raw = cv2.imread(str(d_entries[di][1]), cv2.IMREAD_UNCHANGED)
        if rgb is None or d_raw is None:
            continue
        rgbs_hr.append(rgb)
        rgbs.append(cv2.resize(rgb, (W_tr, H_tr), interpolation=cv2.INTER_AREA))
        d_m = d_raw.astype(np.float32) / float(depth_scale)
        depths.append(cv2.resize(d_m, (W_tr, H_tr), interpolation=cv2.INTER_NEAREST))
        poses.append(gt_list[gi][1])
        stamps.append(rts)
        if len(rgbs) >= num_frames:
            break
    if not rgbs:
        raise RuntimeError(f"No synchronized RGB-D frames found in {seq_dir}")
    return {
        "rgb": np.stack(rgbs),
        "rgb_hr": np.stack(rgbs_hr),
        "depth": np.stack(depths),
        "T_cam_gt": np.stack(poses),
        "K": K,
        "K_hr": K_hr.copy(),
        "timestamps": np.array(stamps, dtype=np.float64),
    }


def probe_external_dataset(key: str, root: Path | None) -> dict:
    """Report exact availability and file counts without fabricating results."""
    spec = EXTENDED_DATASET_SPECS[key]
    if root is None or not Path(root).exists():
        return {
            "dataset": key,
            "name": spec.name,
            "status": "missing",
            "path": str(root) if root else None,
            "expected_env": spec.expected_env,
            "access_note": spec.access_note,
        }
    root = Path(root)
    n_files = sum(1 for _ in root.rglob("*") if _.is_file())
    return {
        "dataset": key,
        "name": spec.name,
        "status": "present",
        "path": str(root),
        "file_count": int(n_files),
        "access_note": spec.access_note,
    }


def load_endonerf_clip(clip_dir: Path, max_frames: int = 32, out_hw: tuple[int, int] = (256, 320)) -> dict:
    """Load an EndoNeRF pulling/cutting clip (images/, depth/, masks/, poses_bounds.npy)."""
    clip_dir = Path(clip_dir)
    img_dir = clip_dir / "images"
    dep_dir = clip_dir / "depth"
    msk_dir = clip_dir / "masks"
    imgs = sorted(img_dir.glob("*.png"))[:max_frames]
    deps = sorted(dep_dir.glob("*.png"))[:max_frames]
    msks = sorted(msk_dir.glob("*.png"))[:max_frames]
    if not imgs or not deps:
        raise FileNotFoundError(f"Incomplete EndoNeRF clip under {clip_dir}")
    H_tr, W_tr = out_hw
    rgbs, depths, masks = [], [], []
    for i, ip in enumerate(imgs):
        rgb = cv2.cvtColor(cv2.imread(str(ip), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rgbs.append(cv2.resize(rgb, (W_tr, H_tr), interpolation=cv2.INTER_AREA))
        d_raw = cv2.imread(str(deps[i]), cv2.IMREAD_UNCHANGED).astype(np.float32)
        depths.append(cv2.resize(d_raw / 1000.0, (W_tr, H_tr), interpolation=cv2.INTER_NEAREST))
        if msks:
            m = cv2.imread(str(msks[i]), cv2.IMREAD_GRAYSCALE) > 127
            masks.append(cv2.resize(m.astype(np.uint8), (W_tr, H_tr), interpolation=cv2.INTER_NEAREST) > 0)
        else:
            masks.append(np.zeros((H_tr, W_tr), dtype=bool))
    pb = np.load(clip_dir / "poses_bounds.npy") if (clip_dir / "poses_bounds.npy").exists() else None
    return {
        "rgb": np.stack(rgbs),
        "depth": np.stack(depths),
        "tool_mask": np.stack(masks),
        "poses_bounds": pb,
    }


def load_adt_hot3d_clip(clip_dir: Path, max_frames: int = 32) -> dict:
    """Load exported ADT / HOT3D exported clip (RGB-D + camera poses + rigid object poses)."""
    clip_dir = Path(clip_dir)
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    rgbs, depths = [], []
    for fn in meta["frame_names"][:max_frames]:
        rgb = cv2.cvtColor(cv2.imread(str(clip_dir / "rgb" / fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        d_raw = cv2.imread(str(clip_dir / "depth" / fn), cv2.IMREAD_UNCHANGED).astype(np.float32)
        depths.append(cv2.resize(d_raw / float(meta.get("depth_scale", 1000.0)), (320, 240), interpolation=cv2.INTER_NEAREST))
        rgbs.append(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA))
    return {
        "rgb": np.stack(rgbs),
        "depth": np.stack(depths),
        "K": np.asarray(meta["K"], dtype=np.float64),
        "T_cam_gt": np.asarray(meta["T_cam_gt"], dtype=np.float64),
        "object_poses": meta.get("object_poses", {}),
    }


def load_pokeflex_clip(clip_dir: Path, max_frames: int = 20, out_hw: tuple[int, int] = (240, 320)) -> dict:
    """Load a PokeFlex static-camera real deformable clip with meshes and static/dynamic masks."""
    clip_dir = Path(clip_dir)
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    rgbs, depths, masks = [], [], []
    for fn in meta["frame_names"][:max_frames]:
        rgb = cv2.cvtColor(cv2.imread(str(clip_dir / "rgb" / fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rgbs.append(cv2.resize(rgb, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA))
        d_raw = cv2.imread(str(clip_dir / "depth" / fn), cv2.IMREAD_UNCHANGED).astype(np.float32)
        depths.append(cv2.resize(d_raw / float(meta.get("depth_scale", 1000.0)), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST))
        if (clip_dir / "masks" / fn).exists():
            m = cv2.imread(str(clip_dir / "masks" / fn), cv2.IMREAD_GRAYSCALE) > 127
            masks.append(cv2.resize(m.astype(np.uint8), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST) > 0)
        else:
            masks.append(np.zeros((out_hw[0], out_hw[1]), dtype=bool))
    return {
        "rgb": np.stack(rgbs),
        "depth": np.stack(depths),
        "masks": np.stack(masks),
        "K": np.asarray(meta["K"], dtype=np.float64),
        "T_cam_gt": np.asarray(meta["T_cam_gt"], dtype=np.float64),
        "V_def_gt": np.asarray(meta["V_def_gt"], dtype=np.float64),
        "F_def": np.asarray(meta["F_def"], dtype=np.int64),
    }
