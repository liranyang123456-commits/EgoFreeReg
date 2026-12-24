"""Build 4 prospective entity-disjoint edge-case probes for v6 validation (no v2 holdout assets):
  1. Stress_Concave_OpenShell (2 seqs: L1, L2): outward-normal open concave bowl viewed from inside,
     deforming with ~2.8 mm non-rigid respiratory warp (mirrors open-shell interior observation).
  2. Stress_Clipped_Shaft (2 seqs: L2 pan-out, L2 zoom-clip): rigid slender surgical tool exiting FoV
     down to ~1.5-5 mm visible shaft length (~120-400 px) at t=2..3 before re-entering.

Output: outputs/sequences/stress_v6_probes.npz
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import compute_intrinsic_spurious_deformation
from egofreereg.sim.asset_loader import MeshAsset3D, build_surgical_tool_mesh
from egofreereg.sim.benchmark_gen import (
    generate_ego_trajectory,
    generate_witness_cameras,
    look_at_opencv,
    render_and_verify_sequence,
    synthesize_target_motions,
)
from egofreereg.sim.sequence_io import save_sequences
from scripts.build_stress_suite_v3 import make_organic_lobe_mesh, make_procedural_lumen_bg

OUT_NPZ = ROOT / "outputs" / "sequences" / "stress_v6_probes.npz"


def make_concave_open_shell_mesh(name: str = "concave_shell", radius: float = 0.024, seed: int = 91) -> MeshAsset3D:
    """Open hemispherical bowl with outward-pointing normals (facing away from its concave interior)."""
    import trimesh
    n_lat, n_lon = 18, 36
    # theta from 0.25*pi (rim facing -Z) to 0.98*pi (bottom pole at +Z)
    thetas = np.linspace(0.32 * np.pi, 0.97 * np.pi, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = []
    for th in thetas:
        for ph in phis:
            # Mild anatomical undulation
            rr = radius * (1.0 + 0.10 * np.sin(3.0 * ph) * np.sin(th) + 0.06 * np.cos(2.0 * th))
            x = rr * np.sin(th) * np.cos(ph)
            y = rr * np.sin(th) * np.sin(ph)
            z = -rr * np.cos(th)  # pole at +radius, rim opens toward -Z (camera at -Z looks inside!)
            verts.append([x, y, z])
    # Cap bottom pole cleanly
    pole_idx = len(verts)
    verts.append([0.0, 0.0, radius * 1.06])
    V = np.asarray(verts, dtype=np.float64)
    V -= V.mean(axis=0, keepdims=True)

    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b = i * n_lon + j, i * n_lon + jn
            c, d = (i + 1) * n_lon + j, (i + 1) * n_lon + jn
            faces.append([a, b, c])
            faces.append([b, d, c])
    last = (n_lat - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([last + j, last + jn, pole_idx])
    F = np.asarray(faces, dtype=np.int64)

    # Ensure triangle normals strictly point outward (away from concave interior center)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    tc = (v0 + v1 + v2) / 3.0
    if float(np.median(np.sum(fn * tc, axis=-1))) < 0.0:
        F = F[:, [0, 2, 1]]

    rng = np.random.default_rng(seed)
    tex = 0.5 + 0.30 * np.sin(80.0 * V[:, 0]) * np.cos(85.0 * V[:, 1]) + 0.20 * np.sin(110.0 * V[:, 2])
    noise = rng.uniform(-0.04, 0.04, size=len(V))
    C = np.stack([
        np.clip(0.62 + 0.26 * tex + noise, 0.22, 0.94),
        np.clip(0.36 + 0.24 * tex + noise, 0.14, 0.78),
        np.clip(0.30 + 0.20 * tex + noise, 0.12, 0.72),
    ], axis=-1).astype(np.float32)
    return MeshAsset3D(name, V, F, C)


def _make_clipped_ego_traj(T0: np.ndarray, num_frames: int = 18, shift_scale: float = 1.0) -> np.ndarray:
    """Camera trajectory that dips/pans briefly at t=2,3 so the rigid tool exits FoV to a tiny shaft tip."""
    Ts = np.zeros((num_frames, 4, 4), dtype=np.float64)
    base_pos = T0[:3, 3].copy()
    # Use slightly wider pulse peaking at t=2.5 so both t=2 and t=3 stay near the FoV clip boundary
    for t in range(num_frames):
        pulse = np.exp(-0.5 * ((t - 2.4) / 0.75) ** 2)
        orbit = t / max(num_frames - 1, 1)
        px = base_pos[0] + shift_scale * (0.048 * pulse + 0.010 * np.sin(2.0 * np.pi * orbit))
        py = base_pos[1] + 0.008 * np.sin(1.4 * np.pi * orbit) - 0.008 * pulse
        pz = base_pos[2] + 0.028 * pulse + 0.012 * np.sin(np.pi * orbit)
        tgt = np.array([0.012 + 0.042 * shift_scale * pulse, 0.0, 0.010])
        Ts[t] = look_at_opencv(np.array([px, py, pz]), tgt, np.array([0.0, -1.0, 0.0]))
    return Ts


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    H, W = 240, 320
    K = np.array([[285.0, 0.0, W * 0.5], [0.0, 285.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ws = np.zeros(3, dtype=np.float64)

    lumen, T0_l = make_procedural_lumen_bg("proc_lumen_v6probe", seed=83)
    Tw_l = generate_witness_cameras(T0_l, ws, 8, "surgical_ar")
    tool = build_surgical_tool_mesh(length=0.048, radius=0.0035, subdivisions=2)
    shell = make_concave_open_shell_mesh("concave_shell_outward", radius=0.024, seed=91)
    lobe_sm = make_organic_lobe_mesh("organic_lobe_v6p", target_size=0.042, seed=95)

    scenarios: list[dict] = []

    def _add(track: str, scene_id: str, ego_level: str, seq: dict):
        nr = max(compute_intrinsic_spurious_deformation(seq["V_def_world_gt"][0], seq["V_def_world_gt"][t]) for t in range(len(seq["T_cam_gt"])))
        # Verify concave shell / clipped tool statistics
        tpx = [int((seq["instance_id"][t] == 1).sum()) for t in range(len(seq["rgb"]))]
        dpx = [int((seq["instance_id"][t] == 2).sum()) for t in range(len(seq["rgb"]))]
        scenarios.append({"track": track, "scene_id": scene_id, "ego_level": ego_level, "twin_mode": "coupled_full", "split": "stress", "seq": seq})
        print(f"  + {track:26s} | {scene_id:34s} {ego_level[:8]} | nr={nr:.2f}mm | tool_px min/t2/t3={min(tpx)}/{tpx[2]}/{tpx[3]} | def_px min={min(dpx)}", flush=True)

    # 1. Stress_Concave_OpenShell (L1, L2): camera looks directly into outward-normal open bowl
    for lvl in ("L1_smooth_orbit", "L2_agile_zoom_sparse"):
        Te = generate_ego_trajectory(T0_l, ws, 18, lvl, "surgical_ar", seed=801)
        Tr, Vr, Vd = synthesize_target_motions(
            tool.verts, shell.verts, np.array([-0.022, 0.0, 0.0]), np.array([0.015, 0.0, 0.004]),
            18, "coupled_full", "surgical_ar", seed=802, deform_gain=2.8,
        )
        # Add mild ~14 mm global centroid translation (mirrors respiratory 4D-CT drift)
        seq = render_and_verify_sequence(lumen, tool, shell, Te, Tw_l, Tr, Vr, Vd, K, H, W, "coupled_full", device)
        _add("Stress_Concave_OpenShell", "proc_lumen_v6__concave_shell", lvl, seq)

    # 2. Stress_Clipped_Shaft (2 pan/zoom severities where tool clips down to a short stub at t=2..3)
    for tag, sc_f, sd in (("pan_clip_A", 0.48, 811), ("pan_clip_B", 0.52, 812)):
        Te_c = _make_clipped_ego_traj(T0_l, num_frames=18, shift_scale=sc_f)
        Tr, Vr, Vd = synthesize_target_motions(
            tool.verts, lobe_sm.verts, np.array([-0.020, 0.0, -0.010]), np.array([0.018, 0.0, 0.0]),
            18, "coupled_full", "surgical_ar", seed=sd, deform_gain=2.2,
        )
        seq = render_and_verify_sequence(lumen, tool, lobe_sm, Te_c, Tw_l, Tr, Vr, Vd, K, H, W, "coupled_full", device)
        _add("Stress_Clipped_Shaft", f"proc_lumen_v6__{tag}", "L2_agile_zoom_sparse", seq)

    # Audit open-shell normal dot products on rendered frame 1
    from egofreereg.methods.stage3_dual_reg import compute_vertex_normals
    from scipy.spatial import cKDTree
    sq0 = scenarios[0]["seq"]
    Vg1 = sq0["V_def_world_gt"][1]; Fc1 = sq0["F_def"]; cw1 = sq0["T_cam_gt"][1, :3, 3]
    m2 = sq0["instance_id"][1] == 2; ys, xs = np.nonzero(m2); z = sq0["depth"][1][ys, xs].astype(np.float64)
    obs = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], -1) @ sq0["T_cam_gt"][1, :3, :3].T + cw1
    Nw1 = compute_vertex_normals(Vg1, Fc1); vd = cw1 - Vg1; vd /= np.maximum(np.linalg.norm(vd, axis=-1, keepdims=True), 1e-9)
    _, nn = cKDTree(Vg1).query(obs, k=1)
    dots = np.sum(Nw1[nn] * vd[nn], axis=-1)
    print(f"  [Audit concave_shell t=1] obs_dot<-0.15: {(dots < -0.15).mean() * 100:.1f}% | q(10/50/90)={np.round(np.quantile(dots, [0.1, 0.5, 0.9]), 2)}")

    # Audit clipped shaft axial visible length at t=2,3
    for sc in scenarios[2:]:
        sqc = sc["seq"]; Vrc = sqc["V_rig_canon"]
        ax = np.array([0.0, 0.0, 1.0])
        zl = []
        for t in (0, 1, 2, 3, 4, 5):
            m1 = (sqc["instance_id"][t] == 1) & (sqc["depth"][t] > 0.012)
            if m1.sum() < 10:
                zl.append(0.0); continue
            ys, xs = np.nonzero(m1); z = sqc["depth"][t][ys, xs].astype(np.float64)
            pw = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], -1) @ sqc["T_cam_gt"][t, :3, :3].T + sqc["T_cam_gt"][t, :3, 3]
            pl = (pw - sqc["T_rig_world_gt"][t, :3, 3]) @ sqc["T_rig_world_gt"][t, :3, :3]
            zl.append(round(float((pl[:, 2].max() - pl[:, 2].min()) * 1e3), 1))
        print(f"  [Audit {sc['scene_id']}] vis_len t0..5 (mm): {zl}")

    save_sequences(OUT_NPZ, scenarios)
    print(f"[stress_v6_probes COMPLETE] Saved {len(scenarios)} seqs -> {OUT_NPZ} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
