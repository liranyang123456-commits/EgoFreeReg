"""Build the local CPU-rendered stress_v3 benchmark (14 sequences, zero entity overlap with v2).

Regimes:
  1. Stress_Degenerate_Plane (3 seqs): flat low-texture wall (L1, L2) and corridor (L1) for Fisher gate & ORB recovery.
  2. Stress_Rapid_Recovery (2 seqs): textured indoor corner with L3 2x frame skip and directional motion blur.
  3. Stress_Coarse_Mesh (3 seqs): identical curved lumen render with rigid tool templates at 50 / 182 / 710 vertices.
  4. Stress_Intermittent_Deform (2 seqs): 24-frame deform -> hold deformed -> deform schedule (L0, L2) for shape memory.
  5. Stress_Mild_vs_Large_Deform (2 seqs): ~0.4 mm mild vs. ~6 mm large deformation inside a procedural lumen (L2).
  6. Stress_Counterfactual_Unseen (2 seqs): unseen room + 035_power_drill + procedural organic lobe (ego_only, rigid_only).

Output: outputs/sequences/stress_v3.npz
"""
from __future__ import annotations
import os
from pathlib import Path
import sys
import tarfile
import time
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import compute_intrinsic_spurious_deformation
from egofreereg.geometry.se3 import polyrigid_blend_se3, se3_exp
from egofreereg.sim.asset_loader import MeshAsset3D, build_surgical_tool_mesh, load_ycb_mesh
from egofreereg.sim.benchmark_gen import (
    farthest_point_sampling,
    generate_ego_trajectory,
    generate_witness_cameras,
    look_at_opencv,
    render_and_verify_sequence,
    synthesize_target_motions,
)
from egofreereg.sim.sequence_io import save_sequences

YCB_CACHE = ROOT / "data" / "_asset_cache" / "ycb"
YCB_EXTRACT = ROOT / "data" / "_extracted" / "ycb_unseen"
OUT_NPZ = ROOT / "outputs" / "sequences" / "stress_v3.npz"


def _safe_extract_ycb(name: str) -> Path:
    target_root = YCB_EXTRACT / name
    obj_dir = target_root / name
    marker = obj_dir / "google_16k" / "textured.obj"
    if marker.exists():
        return obj_dir
    tgz = YCB_CACHE / f"{name}.tgz"
    if not tgz.exists():
        raise FileNotFoundError(f"Missing cached YCB tarball: {tgz}")
    target_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        members = []
        base = target_root.resolve()
        for m in tf.getmembers():
            if m.issym() or m.islnk() or m.isdev():
                continue
            dest = (target_root / m.name).resolve()
            if base == dest or base in dest.parents:
                members.append(m)
        tf.extractall(path=target_root, members=members)
    if not marker.exists():
        raise FileNotFoundError(f"Expected mesh missing after extracting {tgz}: {marker}")
    return obj_dir


def _grid_faces(H: int, W: int, flip: bool = False) -> np.ndarray:
    idx = np.arange(H * W, dtype=np.int64).reshape(H, W)
    if flip:
        f1 = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel()], axis=-1)
        f2 = np.stack([idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], axis=-1)
    else:
        f1 = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel()], axis=-1)
        f2 = np.stack([idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()], axis=-1)
    return np.concatenate([f1, f2], axis=0)


def _textured_albedo(pts: np.ndarray, seed: int, contrast: float = 0.42, freq: float = 11.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    span = np.maximum(pts.max(0) - pts.min(0), 1e-6)
    p = (pts - pts.min(0)) / span
    # Rich multi-scale sinusoidal + sharp checker bands so ORB/SIFT corners are plentiful across all quadrants
    g = (
        np.sin(2 * np.pi * freq * p[:, 0]) * np.cos(2 * np.pi * freq * p[:, 1])
        + 0.6 * np.sign(np.sin(2 * np.pi * 0.5 * freq * p[:, 0] + 0.4))
        * np.sign(np.sin(2 * np.pi * 0.5 * freq * p[:, 2] + 0.8))
        + 0.5 * np.sin(2 * np.pi * 1.9 * freq * (p[:, 0] + p[:, 1] + p[:, 2]) + rng.uniform(0, 6.28))
    )
    base = rng.uniform(0.38, 0.62, size=(3,))
    tint = np.stack([
        base[0] + contrast * (0.45 * g + 0.20 * np.cos(17.0 * p[:, 0])),
        base[1] + contrast * (0.35 * g + 0.25 * np.sin(19.0 * p[:, 1] + 0.7)),
        base[2] + contrast * (0.30 * g - 0.25 * np.cos(15.0 * p[:, 2] + 1.3)),
    ], axis=-1)
    return np.clip(tint, 0.08, 0.94).astype(np.float32)


def make_planar_wall_bg(name: str = "planar_wall_lowtex") -> tuple[MeshAsset3D, np.ndarray]:
    xs, ys = np.meshgrid(np.linspace(-1.6, 1.6, 36), np.linspace(-1.2, 1.2, 28))
    V = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.26)], axis=-1)
    F = _grid_faces(*xs.shape)
    # Extremely weak smooth gradient (textureless plane drives Fisher min_eig & flow texture down)
    C = np.clip(0.76 + 0.025 * (xs.ravel()[:, None] / 1.6) * np.array([1.0, 0.9, 0.8]), 0.65, 0.86).astype(np.float32)
    T0 = look_at_opencv(np.array([0.0, 0.0, -0.95]), np.zeros(3), np.array([0.0, -1.0, 0.0]))
    return MeshAsset3D(name, V, F, C), T0


def make_corridor_bg(name: str = "planar_corridor_sparse") -> tuple[MeshAsset3D, np.ndarray]:
    """Long low-texture corridor (left wall, right wall, floor) weakly constraining axial translation."""
    vs, fs, cs = [], [], []
    off = 0
    z_vals = np.linspace(-1.4, 2.2, 26)
    y_vals = np.linspace(-0.7, 0.7, 16)
    x_vals = np.linspace(-0.55, 0.55, 14)
    # Left wall (x = -0.55), right wall (x = +0.55), floor (y = +0.70)
    for side_x, flip in [(-0.55, False), (0.55, True)]:
        zz, yy = np.meshgrid(z_vals, y_vals)
        v = np.stack([np.full(zz.size, side_x), yy.ravel(), zz.ravel()], axis=-1)
        f = _grid_faces(*zz.shape, flip=flip) + off
        c = np.clip(0.72 + 0.02 * np.sin(3.0 * zz.ravel())[:, None] * np.ones((1, 3)), 0.60, 0.84).astype(np.float32)
        vs.append(v); fs.append(f); cs.append(c); off += len(v)
    xx, zz = np.meshgrid(x_vals, z_vals)
    vf = np.stack([xx.ravel(), np.full(xx.size, 0.70), zz.ravel()], axis=-1)
    ff = _grid_faces(*xx.shape) + off
    cf = np.clip(0.66 + 0.02 * np.cos(2.5 * xx.ravel())[:, None] * np.ones((1, 3)), 0.55, 0.78).astype(np.float32)
    vs.append(vf); fs.append(ff); cs.append(cf)
    T0 = look_at_opencv(np.array([0.0, 0.0, -0.95]), np.array([0.0, 0.0, 0.4]), np.array([0.0, -1.0, 0.0]))
    return MeshAsset3D(name, np.concatenate(vs), np.concatenate(fs), np.concatenate(cs)), T0


def make_textured_room_bg(name: str, seed: int = 11) -> tuple[MeshAsset3D, np.ndarray]:
    """Textured 3-wall + floor indoor corner with real depth variation and rich multi-scale corners."""
    vs, fs, cs = [], [], []
    off = 0
    # Back wall, left wall, right wall, floor
    panels = [
        ("back", np.linspace(-1.4, 1.4, 28), np.linspace(-1.0, 0.9, 20), 0.45),
        ("left", np.linspace(-1.1, 0.45, 18), np.linspace(-1.0, 0.9, 20), -1.4),
        ("right", np.linspace(-1.1, 0.45, 18), np.linspace(-1.0, 0.9, 20), 1.4),
        ("floor", np.linspace(-1.4, 1.4, 28), np.linspace(-1.1, 0.45, 18), 0.9),
    ]
    for idx, (kind, a, b, val) in enumerate(panels):
        ga, gb = np.meshgrid(a, b)
        if kind == "back":
            z = val + 0.06 * np.sin(3.5 * ga) * np.cos(2.8 * gb)
            v = np.stack([ga.ravel(), gb.ravel(), z.ravel()], axis=-1)
        elif kind == "left":
            x = val + 0.05 * np.cos(3.0 * ga)
            v = np.stack([x.ravel(), gb.ravel(), ga.ravel()], axis=-1)
        elif kind == "right":
            x = val - 0.05 * np.cos(3.0 * ga)
            v = np.stack([x.ravel(), gb.ravel(), ga.ravel()], axis=-1)
        else:
            y = val - 0.03 * np.sin(4.0 * ga)
            v = np.stack([ga.ravel(), y.ravel(), gb.ravel()], axis=-1)
        f = _grid_faces(*ga.shape, flip=(kind in ("right",))) + off
        c = _textured_albedo(v, seed=seed + idx * 17, contrast=0.36, freq=7.5 + 2.0 * idx)
        vs.append(v); fs.append(f); cs.append(c); off += len(v)
    T0 = look_at_opencv(np.array([0.08 * np.sin(seed), -0.05, -0.95]), np.zeros(3), np.array([0.0, -1.0, 0.0]))
    return MeshAsset3D(name, np.concatenate(vs), np.concatenate(fs), np.concatenate(cs)), T0


def make_procedural_lumen_bg(name: str = "proc_lumen", seed: int = 31) -> tuple[MeshAsset3D, np.ndarray]:
    """Curved haustral endoscopic lumen (~0.10 m working distance) with mucosal vascular texture."""
    theta = np.linspace(0.0, 2.0 * np.pi, 38, endpoint=False)
    z_lin = np.linspace(-0.08, 0.14, 28)
    th, zz = np.meshgrid(theta, z_lin)
    r = 0.055 + 0.008 * np.sin(45.0 * zz) + 0.004 * np.cos(3.0 * th + 12.0 * zz)
    xx = r * np.cos(th) + 0.012 * np.sin(10.0 * zz)
    yy = r * np.sin(th)
    V = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    # Stitch cylindrical grid faces
    nt, nz = len(theta), len(z_lin)
    faces = []
    for iz in range(nz - 1):
        for it in range(nt):
            inext = (it + 1) % nt
            a = iz * nt + it
            b = iz * nt + inext
            c = (iz + 1) * nt + it
            d = (iz + 1) * nt + inext
            faces.append([a, b, c])
            faces.append([b, d, c])
    F = np.asarray(faces, dtype=np.int64)
    rng = np.random.default_rng(seed)
    vasc = 0.5 + 0.35 * np.sin(11.0 * th + 55.0 * zz) + 0.25 * np.cos(17.0 * th - 38.0 * zz)
    noise = rng.uniform(-0.04, 0.04, size=vasc.shape)
    C = np.stack([
        np.clip(0.68 + 0.22 * vasc + noise, 0.25, 0.94),
        np.clip(0.32 + 0.18 * vasc + noise, 0.12, 0.66),
        np.clip(0.28 + 0.16 * vasc + noise, 0.10, 0.62),
    ], axis=-1).reshape(-1, 3).astype(np.float32)
    T0 = look_at_opencv(np.array([0.0, 0.0, -0.095]), np.array([0.0, 0.0, 0.01]), np.array([0.0, -1.0, 0.0]))
    return MeshAsset3D(name, V, F, C), T0


def make_organic_lobe_mesh(name: str = "organic_lobe", target_size: float = 0.22, seed: int = 7) -> MeshAsset3D:
    """Unseen multi-lobe procedural deformable mesh (zero overlap with v2 deformable assets/patients)."""
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    # Sculpt two organic lobes + smooth ridge for distinct normals & asymmetry
    r = np.linalg.norm(V, axis=-1, keepdims=True)
    d = V / np.maximum(r, 1e-9)
    mod = 1.0 + 0.32 * np.sin(2.5 * d[:, 0] + 0.6) * np.cos(1.8 * d[:, 1]) + 0.24 * d[:, 2] ** 2 - 0.18 * d[:, 0] * d[:, 2]
    V = d * mod[:, None]
    V[:, 0] *= 1.35
    V[:, 1] *= 0.85
    V -= V.mean(0, keepdims=True)
    ext = float(np.max(V.max(0) - V.min(0)))
    V *= (target_size / ext)
    C = _textured_albedo(V, seed=seed, contrast=0.28, freq=4.5)
    return MeshAsset3D(name, V, F, C)


def _apply_directional_blur(rgb: np.ndarray, ksize: int = 9) -> np.ndarray:
    out = np.empty_like(rgb)
    for t in range(rgb.shape[0]):
        if t == 0:
            out[t] = rgb[t]
            continue
        ang = (t % 3 - 1) * 28.0
        kern = np.zeros((ksize, ksize), dtype=np.float32)
        kern[ksize // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), ang, 1.0)
        kern = cv2.warpAffine(kern, M, (ksize, ksize))
        kern /= max(kern.sum(), 1e-6)
        out[t] = cv2.filter2D(rgb[t], -1, kern)
    return out


def _synthesize_intermittent_motions(
    V_rig_canon: np.ndarray, V_def_canon: np.ndarray, rig_pos: np.ndarray, def_pos: np.ndarray,
    num_frames: int = 24, seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames 0-7 deform, 8-15 hold deformed shape rigidly (tests shape_memory), 16-23 deform again."""
    # Build a piecewise phase tau_d(f) in [0, 1] with a flat plateau at frames 8..15
    tau_d_arr = np.zeros(num_frames, dtype=np.float64)
    for f in range(num_frames):
        if f <= 7:
            tau_d_arr[f] = (f / 7.0) * 0.45
        elif f <= 15:
            tau_d_arr[f] = 0.45  # held deformed!
        else:
            tau_d_arr[f] = 0.45 + ((f - 15) / 8.0) * 0.55
    k_nodes = min(10, len(V_def_canon))
    node_idx = farthest_point_sampling(V_def_canon, k_nodes, seed=seed)
    nodes = V_def_canon[node_idx]
    ext_def = max(float(np.max(V_def_canon.max(0) - V_def_canon.min(0))), 1e-4)
    d2 = np.sum((V_def_canon[:, None, :] - nodes[None, :, :]) ** 2, axis=-1)
    skin_w = np.exp(-d2 / (2.0 * (0.38 * ext_def) ** 2))
    skin_w /= np.maximum(skin_w.sum(-1, keepdims=True), 1e-12)
    skin_w_t = torch.from_numpy(skin_w)
    V_def_t = torch.from_numpy(V_def_canon)

    Tr_w = np.zeros((num_frames, 4, 4), dtype=np.float64)
    Vr_w = np.zeros((num_frames, len(V_rig_canon), 3), dtype=np.float64)
    Vd_w = np.zeros((num_frames, len(V_def_canon), 3), dtype=np.float64)
    for f in range(num_frames):
        tau = f / max(num_frames - 1, 1)
        xi_r = torch.tensor([
            0.10 * np.sin(1.4 * np.pi * tau), 0.06 * (1 - np.cos(np.pi * tau)), 0.04 * np.sin(2 * np.pi * tau),
            0.28 * np.sin(1.2 * np.pi * tau), 0.45 * tau, 0.22 * np.sin(1.8 * np.pi * tau),
        ], dtype=torch.float64)
        Tr = np.eye(4); Tr[:3, 3] = rig_pos; Tr = Tr @ se3_exp(xi_r).numpy()
        Tr_w[f] = Tr; Vr_w[f] = V_rig_canon @ Tr[:3, :3].T + Tr[:3, 3][None, :]

        td = tau_d_arr[f]
        n_norm = (nodes - V_def_canon.min(0)) / max(ext_def, 1e-5)
        node_xis = np.zeros((k_nodes, 6), dtype=np.float64)
        node_xis[:, 3] = 0.55 * np.sin(1.3 * np.pi * td) * (n_norm[:, 1] - 0.30)
        node_xis[:, 4] = 0.62 * np.sin(1.7 * np.pi * td) * (n_norm[:, 2] - 0.50)
        node_xis[:, 5] = 0.30 * np.sin(1.5 * np.pi * td) * (n_norm[:, 0] - 0.50)
        V_loc = polyrigid_blend_se3(torch.from_numpy(node_xis), skin_w_t, V_def_t).numpy()
        xi_dg = torch.tensor([
            -0.06 * np.sin(1.2 * np.pi * tau), 0.04 * np.sin(1.6 * np.pi * tau), 0.03 * (1 - np.cos(np.pi * tau)),
            0.16 * np.sin(np.pi * tau), -0.30 * tau, 0.14 * np.sin(1.5 * np.pi * tau),
        ], dtype=torch.float64)
        Td = np.eye(4); Td[:3, 3] = def_pos; Td = Td @ se3_exp(xi_dg).numpy()
        Vd_w[f] = V_loc @ Td[:3, :3].T + Td[:3, 3][None, :]
    return Tr_w, Vr_w, Vd_w


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    H, W = 240, 320
    K = np.array([[285.0, 0.0, W * 0.5], [0.0, 285.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ws = np.zeros(3, dtype=np.float64)

    print("[stress_v3] Safely extracting unseen YCB assets...")
    banana = load_ycb_mesh(_safe_extract_ycb("011_banana"), target_size=0.22, seed=51)
    bleach = load_ycb_mesh(_safe_extract_ycb("021_bleach_cleanser"), target_size=0.22, seed=52)
    drill = load_ycb_mesh(_safe_extract_ycb("035_power_drill"), target_size=0.22, seed=53)
    lobe_lg = make_organic_lobe_mesh("organic_lobe_lg", target_size=0.23, seed=61)
    lobe_sm = make_organic_lobe_mesh("organic_lobe_sm", target_size=0.042, seed=62)
    tool_s2 = build_surgical_tool_mesh(length=0.048, radius=0.0035, subdivisions=2)
    tool_s1 = build_surgical_tool_mesh(length=0.048, radius=0.0035, subdivisions=1)
    tool_s0 = build_surgical_tool_mesh(length=0.048, radius=0.0035, subdivisions=0)

    scenarios: list[dict] = []

    def _add(track: str, scene_id: str, ego_level: str, twin_mode: str, seq: dict):
        nr = max(compute_intrinsic_spurious_deformation(seq["V_def_world_gt"][0], seq["V_def_world_gt"][t]) for t in range(len(seq["T_cam_gt"])))
        scenarios.append({"track": track, "scene_id": scene_id, "ego_level": ego_level, "twin_mode": twin_mode, "split": "stress", "seq": seq})
        print(f"  + {track:28s} | {scene_id:42s} | {ego_level:14s} | T={len(seq['T_cam_gt']):2d} nr={nr:5.2f}mm err={seq['max_raycast_err_mm']:.1e}", flush=True)

    # 1. Stress_Degenerate_Plane (3 seqs)
    wall, T0_w = make_planar_wall_bg()
    Tw_w = generate_witness_cameras(T0_w, ws, 8, "general_ar")
    for lvl in ("L1_smooth_orbit", "L2_agile_zoom_sparse"):
        Te = generate_ego_trajectory(T0_w, ws, 18, lvl, "general_ar", seed=701)
        Tr, Vr, Vd = synthesize_target_motions(banana.verts, lobe_lg.verts, np.array([-0.14, 0, 0]), np.array([0.14, 0, 0]), 18, "coupled_full", "general_ar", seed=702)
        _add("Stress_Degenerate_Plane", "planar_wall_lowtex__011_banana", lvl, "coupled_full",
             render_and_verify_sequence(wall, banana, lobe_lg, Te, Tw_w, Tr, Vr, Vd, K, H, W, "coupled_full", device))
    corr, T0_c = make_corridor_bg()
    Tw_c = generate_witness_cameras(T0_c, ws, 8, "general_ar")
    Te_c = generate_ego_trajectory(T0_c, ws, 18, "L1_smooth_orbit", "general_ar", seed=703)
    Tr, Vr, Vd = synthesize_target_motions(bleach.verts, lobe_lg.verts, np.array([-0.13, 0, 0]), np.array([0.13, 0, 0]), 18, "coupled_full", "general_ar", seed=704)
    _add("Stress_Degenerate_Plane", "corridor_lowtex__021_bleach", "L1_smooth_orbit", "coupled_full",
         render_and_verify_sequence(corr, bleach, lobe_lg, Te_c, Tw_c, Tr, Vr, Vd, K, H, W, "coupled_full", device))

    # 2. Stress_Rapid_Recovery (2 seqs: 2x frame skip from 36f L3 + motion blur)
    room1, T0_r1 = make_textured_room_bg("proc_room_corner_A", seed=11)
    Tw_r1 = generate_witness_cameras(T0_r1, ws, 8, "general_ar")
    Te_36 = generate_ego_trajectory(T0_r1, ws, 36, "L3_rapid_headturn_jitter", "general_ar", seed=711)[::2]
    Tr_36, Vr_36, Vd_36 = synthesize_target_motions(drill.verts, lobe_lg.verts, np.array([-0.14, 0, 0]), np.array([0.14, 0, 0]), 36, "coupled_full", "general_ar", seed=712)
    seq_skip = render_and_verify_sequence(room1, drill, lobe_lg, Te_36, Tw_r1, Tr_36[::2], Vr_36[::2], Vd_36[::2], K, H, W, "coupled_full", device)
    _add("Stress_Rapid_Recovery", "proc_room_A__035_power_drill__skip2", "L3_skip2", "coupled_full", seq_skip)
    seq_blur = dict(seq_skip)
    seq_blur["rgb"] = _apply_directional_blur(seq_skip["rgb"], ksize=9)
    _add("Stress_Rapid_Recovery", "proc_room_A__035_power_drill__blur_skip2", "L3_blur_skip2", "coupled_full", seq_blur)

    # 3. Stress_Coarse_Mesh (3 seqs: identical rendered surface, canonical tool at 50 / 182 / 710 verts)
    lumen, T0_l = make_procedural_lumen_bg("proc_lumen_A", seed=31)
    Tw_l = generate_witness_cameras(T0_l, ws, 8, "surgical_ar")
    Te_l = generate_ego_trajectory(T0_l, ws, 18, "L1_smooth_orbit", "surgical_ar", seed=721)
    Tr_l, Vr_l, Vd_l = synthesize_target_motions(tool_s2.verts, lobe_sm.verts, np.array([-0.018, 0, 0]), np.array([0.016, 0, 0]), 18, "coupled_full", "surgical_ar", seed=722, deform_gain=0.10)
    seq_fine = render_and_verify_sequence(lumen, tool_s2, lobe_sm, Te_l, Tw_l, Tr_l, Vr_l, Vd_l, K, H, W, "coupled_full", device)
    for lvl_name, tool_m in [("sub0_v50", tool_s0), ("sub1_v182", tool_s1), ("sub2_v710", tool_s2)]:
        nv = len(tool_m.verts)
        seq_m = dict(seq_fine)
        seq_m["V_rig_canon"] = tool_m.verts.copy()
        seq_m["F_rig"] = tool_m.faces.copy()
        # Midpoint subdivision preserves original vertex indices 0..nv-1 exactly.
        seq_m["V_rig_world_gt"] = seq_fine["V_rig_world_gt"][:, :nv].copy()
        seq_m["rig_vis_mask"] = seq_fine["rig_vis_mask"][:, :nv].copy()
        _add("Stress_Coarse_Mesh", f"proc_lumen_A__tool_{lvl_name}", "L1_smooth_orbit", "coupled_full", seq_m)

    # 4. Stress_Intermittent_Deform (2 seqs: 24f deform -> hold deformed -> deform)
    room2, T0_r2 = make_textured_room_bg("proc_room_corner_B", seed=29)
    Tw_r2 = generate_witness_cameras(T0_r2, ws, 8, "general_ar")
    for lvl in ("L0_static", "L2_agile_zoom_sparse"):
        Te_i = generate_ego_trajectory(T0_r2, ws, 24, lvl, "general_ar", seed=731)
        Tr_i, Vr_i, Vd_i = _synthesize_intermittent_motions(banana.verts, lobe_lg.verts, np.array([-0.14, 0, 0]), np.array([0.14, 0, 0]), 24, seed=732)
        _add("Stress_Intermittent_Deform", "proc_room_B__011_banana__intermit", lvl, "coupled_full",
             render_and_verify_sequence(room2, banana, lobe_lg, Te_i, Tw_r2, Tr_i, Vr_i, Vd_i, K, H, W, "coupled_full", device))

    # 5. Stress_Mild_vs_Large_Deform (2 seqs: ~0.43 mm mild vs. ~5.9 mm large in procedural lumen)
    lumen2, T0_l2 = make_procedural_lumen_bg("proc_lumen_B", seed=47)
    Tw_l2 = generate_witness_cameras(T0_l2, ws, 8, "surgical_ar")
    Te_l2 = generate_ego_trajectory(T0_l2, ws, 18, "L2_agile_zoom_sparse", "surgical_ar", seed=741)
    for tag, dgain in [("mild_0p4mm", 0.35), ("large_6mm", 4.8)]:
        Tr_m, Vr_m, Vd_m = synthesize_target_motions(tool_s2.verts, lobe_sm.verts, np.array([-0.018, 0, 0]), np.array([0.016, 0, 0]), 18, "coupled_full", "surgical_ar", seed=742, deform_gain=dgain)
        _add("Stress_Mild_vs_Large_Deform", f"proc_lumen_B__organ_{tag}", "L2_agile_zoom_sparse", "coupled_full",
             render_and_verify_sequence(lumen2, tool_s2, lobe_sm, Te_l2, Tw_l2, Tr_m, Vr_m, Vd_m, K, H, W, "coupled_full", device))

    # 6. Stress_Counterfactual_Unseen (2 seqs: ego_only L2 & rigid_only L0 with unseen 035_power_drill + organic_lobe)
    room3, T0_r3 = make_textured_room_bg("proc_room_corner_C", seed=43)
    Tw_r3 = generate_witness_cameras(T0_r3, ws, 8, "general_ar")
    for tmode, tlvl in [("ego_only", "L2_agile_zoom_sparse"), ("rigid_only", "L0_static")]:
        Te_u = generate_ego_trajectory(T0_r3, ws, 18, tlvl, "general_ar", seed=751)
        Tr_u, Vr_u, Vd_u = synthesize_target_motions(drill.verts, lobe_lg.verts, np.array([-0.14, 0, 0]), np.array([0.14, 0, 0]), 18, tmode, "general_ar", seed=752)
        _add("Stress_Counterfactual_Unseen", f"proc_room_C__035_power_drill__{tmode}", tlvl, tmode,
             render_and_verify_sequence(room3, drill, lobe_lg, Te_u, Tw_r3, Tr_u, Vr_u, Vd_u, K, H, W, tmode, device))

    save_sequences(OUT_NPZ, scenarios)
    print(f"[stress_v3 COMPLETE] Saved {len(scenarios)} sequences -> {OUT_NPZ} ({OUT_NPZ.stat().st_size:,} B) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
