"""Self-check of the benchmark generator (writes outputs/audit).

1. Loads one asset of every kind (ScanNet room shell, YCB object, deformable mesh, C3VD colon model,
   instrument, 4D-CT organ surface).
2. Renders the four counterfactual settings of one Track-A scene and one Track-B sequence and records the
   largest back-projection error of the renderer.
3. Asserts that frozen quantities are exactly constant (`ego_only`: no vertex moves; `rigid_only` and
   `deform_only`: only one target moves) and that `ego_only` and `coupled_full` differ in their images.
4. Stores a preview strip (first and last frame of the coupled Track-A and of the Track-B sequence).
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.sim.asset_loader import (
    build_surgical_tool_mesh,
    extract_4dct_respiratory_mesh_sequence,
    load_c3vd_anatomical_mesh,
    load_deformable_mesh,
    load_scannet_room_mesh,
    load_ycb_mesh,
)
from egofreereg.sim.benchmark_gen import (
    generate_ego_trajectory,
    generate_witness_cameras,
    render_and_verify_sequence,
    synthesize_target_motions,
)
from egofreereg.geometry.rasterizer_3d import render_meshes_exact
from scripts.run_benchmark_suite import C3VD_ROOT, CT4D_ROOT, DEFORM_ROOT, SCANNET_ROOT, YCB_ROOT


def run_self_audit(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[audit] device: {device}")

    # 1. Track-A assets
    ct_patients = sorted([d for d in CT4D_ROOT.iterdir() if d.is_dir()])
    scene_dirs = sorted([d for d in SCANNET_ROOT.iterdir() if d.is_dir()])
    room_mesh, T0_room = load_scannet_room_mesh(scene_dirs[0])
    print(f"[Track-A BG] ScanNet {room_mesh.name}: {len(room_mesh.verts)} verts, {len(room_mesh.faces)} faces")

    ycb_dirs = sorted([d for d in YCB_ROOT.iterdir() if d.is_dir()])
    rig_mesh_a = load_ycb_mesh(ycb_dirs[0], target_size=0.22, seed=0)
    print(f"[Track-A Rigid] YCB {rig_mesh_a.name}: {len(rig_mesh_a.verts)} verts, {len(rig_mesh_a.faces)} faces")

    def_files = sorted(list(DEFORM_ROOT.glob("*.obj")))
    if def_files:
        def_mesh_a = load_deformable_mesh(def_files[0], target_size=0.25, seed=1)
    else:
        # no deformable mesh available: use a 4D-CT organ surface scaled to table-top size
        def_mesh_a, _ = extract_4dct_respiratory_mesh_sequence(ct_patients[0], target_size=0.25)
    print(f"[Track-A Deform] {def_mesh_a.name}: {len(def_mesh_a.verts)} verts, {len(def_mesh_a.faces)} faces")

    # 2. Track-B assets
    c3vd_seq = sorted([d for d in C3VD_ROOT.iterdir() if d.is_dir() and (d / "coverage_mesh.obj").exists()])[0]
    colon_mesh, T0_surg = load_c3vd_anatomical_mesh(c3vd_seq)
    tool_mesh = build_surgical_tool_mesh(length=0.048, radius=0.0035)
    organ_4dct_mesh, ct_disps = extract_4dct_respiratory_mesh_sequence(ct_patients[0], target_size=0.042)
    print(
        f"[Track-B Surgical] C3VD={len(colon_mesh.faces)}f, Tool={len(tool_mesh.faces)}f, "
        f"4D-CT Organ={len(organ_4dct_mesh.faces)}f (max 4D-CT breath disp={np.linalg.norm(ct_disps, axis=-1).max()*1000:.2f} mm)"
    )

    # 3. The four counterfactual settings of one Track-A scene (240x320, 12 frames)
    H, W = 240, 320
    K = np.array([[285.0, 0.0, 160.0], [0.0, 285.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ws_center = np.zeros(3, dtype=np.float64)
    # the two targets are placed side by side along the camera's right vector
    cam_right = T0_room[:3, 0]
    rig_pos = -0.14 * cam_right
    def_pos = +0.14 * cam_right

    T_ego_L2 = generate_ego_trajectory(T0_room, ws_center, num_frames=12, level="L2_agile_zoom_sparse", domain="general_ar")
    T_ego_L0 = generate_ego_trajectory(T0_room, ws_center, num_frames=12, level="L0_static", domain="general_ar")
    T_witness = generate_witness_cameras(T0_room, ws_center, num_witness=8, domain="general_ar")

    quad_report = {}
    twins = [
        ("ego_only", T_ego_L2),
        ("rigid_only", T_ego_L0),
        ("deform_only", T_ego_L0),
        ("coupled_full", T_ego_L2),
    ]
    rendered_twins = {}
    for tmode, T_cam in twins:
        Tr, Vr, Vd = synthesize_target_motions(
            rig_mesh_a.verts, def_mesh_a.verts, rig_pos, def_pos, num_frames=12, twin_mode=tmode, domain="general_ar"
        )
        seq = render_and_verify_sequence(
            room_mesh, rig_mesh_a, def_mesh_a, T_cam, T_witness, Tr, Vr, Vd, K, H, W, tmode, device
        )
        rendered_twins[tmode] = seq
        quad_report[tmode] = {
            "max_raycast_barycentric_err_mm": seq["max_raycast_err_mm"],
            "rgb_sha256_16": seq["rgb_sha256_16"],
            "rig_motion_span_mm": float(np.linalg.norm(Vr - Vr[0:1], axis=-1).max() * 1000.0),
            "def_motion_span_mm": float(np.linalg.norm(Vd - Vd[0:1], axis=-1).max() * 1000.0),
            "cam_motion_span_mm": float(np.linalg.norm(T_cam[:, :3, 3] - T_cam[0:1, :3, 3], axis=-1).max() * 1000.0),
            "mean_visible_rig_pct": float(seq["rig_vis_mask"].mean() * 100.0),
            "mean_visible_def_pct": float(seq["def_vis_mask"].mean() * 100.0),
        }
        print(f"  [Twin {tmode}] ray_err={seq['max_raycast_err_mm']:.2e} mm | hash={seq['rgb_sha256_16']} | "
              f"cam={quad_report[tmode]['cam_motion_span_mm']:.1f}mm rig={quad_report[tmode]['rig_motion_span_mm']:.1f}mm "
              f"def={quad_report[tmode]['def_motion_span_mm']:.1f}mm")

    # ego_only and coupled_full share the camera path but must differ in their images
    assert rendered_twins["ego_only"]["rgb_sha256_16"] != rendered_twins["coupled_full"]["rgb_sha256_16"], (
        "ego_only and coupled_full have identical images"
    )
    assert quad_report["ego_only"]["rig_motion_span_mm"] == 0.0
    assert quad_report["ego_only"]["def_motion_span_mm"] == 0.0
    assert quad_report["rigid_only"]["def_motion_span_mm"] == 0.0
    assert quad_report["deform_only"]["rig_motion_span_mm"] == 0.0

    # 4. One Track-B sequence with 4D-CT organ motion
    cam_right_s = T0_surg[:3, 0]
    T_ego_surg = generate_ego_trajectory(T0_surg, ws_center, num_frames=12, level="L2_agile_zoom_sparse", domain="surgical_ar")
    T_wit_surg = generate_witness_cameras(T0_surg, ws_center, num_witness=8, domain="surgical_ar")
    Tr_s, Vr_s, Vd_s = synthesize_target_motions(
        tool_mesh.verts, organ_4dct_mesh.verts, -0.018 * cam_right_s, +0.016 * cam_right_s,
        num_frames=12, twin_mode="coupled_full", domain="surgical_ar", real_4dct_disps=ct_disps
    )
    seq_surg = render_and_verify_sequence(
        colon_mesh, tool_mesh, organ_4dct_mesh, T_ego_surg, T_wit_surg, Tr_s, Vr_s, Vd_s, K, H, W, "coupled_full", device
    )
    quad_report["surgical_track_b_coupled"] = {
        "max_raycast_barycentric_err_mm": seq_surg["max_raycast_err_mm"],
        "rgb_sha256_16": seq_surg["rgb_sha256_16"],
        "rig_tool_motion_mm": float(np.linalg.norm(Vr_s - Vr_s[0:1], axis=-1).max() * 1000.0),
        "def_4dct_organ_motion_mm": float(np.linalg.norm(Vd_s - Vd_s[0:1], axis=-1).max() * 1000.0),
        "cam_motion_span_mm": float(np.linalg.norm(T_ego_surg[:, :3, 3] - T_ego_surg[0:1, :3, 3], axis=-1).max() * 1000.0),
    }
    print(f"  [Surgical Track-B] ray_err={seq_surg['max_raycast_err_mm']:.2e} mm | hash={seq_surg['rgb_sha256_16']}")

    # report and preview strip
    report_path = out_dir / "simulator_self_audit.json"
    report_path.write_text(json.dumps(quad_report, indent=2), encoding="utf-8")

    cf_rgb0 = rendered_twins["coupled_full"]["rgb"][0]
    cf_rgb_end = rendered_twins["coupled_full"]["rgb"][-1]
    sg_rgb0 = seq_surg["rgb"][0]
    sg_rgb_end = seq_surg["rgb"][-1]
    strip = np.concatenate([cf_rgb0, cf_rgb_end, sg_rgb0, sg_rgb_end], axis=1)
    cv2.imwrite(str(out_dir / "audit_preview_strip.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    print(f"[audit] all checks passed; report: {report_path}")


if __name__ == "__main__":
    run_self_audit(ROOT / "outputs" / "audit")
