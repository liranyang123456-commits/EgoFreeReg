"""Render the 15 Track-C (Clinical Large-Deformation Medical Non-Rigid AR) sequences
and merge them with the existing 27 sequences in `outputs/sequences/benchmark.npz`
into `outputs/sequences/benchmark_v2.npz` (42 sequences total).
"""
from __future__ import annotations
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import compute_intrinsic_spurious_deformation
from egofreereg.sim.asset_loader import (
    build_surgical_tool_mesh,
    extract_4dct_respiratory_mesh_sequence,
    extract_lungct_inhale_exhale_mesh_sequence,
    load_c3vd_anatomical_mesh,
    load_deformable_mesh,
)
from egofreereg.sim.benchmark_gen import (
    generate_ego_trajectory,
    generate_witness_cameras,
    render_and_verify_sequence,
    synthesize_target_motions,
)
from egofreereg.sim.sequence_io import load_sequences, save_sequences

DEFORM_ROOT = Path(os.environ.get("EGOFREEREG_DEFORM", "/data/ego_free_view_reg/data/deform_meshes"))
CT4D_ROOT = Path(os.environ.get("EGOFREEREG_4DCT", "/data/m2_breath_reg/data/multibreath_4dct/unpacked"))
LUNGCT_ROOT = Path(os.environ.get("EGOFREEREG_LUNGCT", "/data/m2_breath_reg/data/lungct"))
C3VD_ROOT = Path(os.environ.get("EGOFREEREG_C3VD", "/data/ego_motion_3DGaussian/data/c3vd"))


def main():
    t0 = time.time()
    base_path = ROOT / "outputs" / "sequences" / "benchmark.npz"
    out_path = ROOT / "outputs" / "sequences" / "benchmark_v2.npz"
    scenarios = load_sequences(base_path)
    print(f"[TrackC] Loaded {len(scenarios)} base sequences in {time.time() - t0:.1f}s", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TrackC] Using device={device}", flush=True)
    H, W, num_frames = 240, 320, 18
    K = np.array([[285.0, 0.0, W * 0.5], [0.0, 285.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ws_center = np.zeros(3, dtype=np.float64)

    c3vd_seqs = sorted([d for d in C3VD_ROOT.iterdir() if d.is_dir() and (d / "coverage_mesh.obj").exists()])[:3]
    ct_patients = sorted([d for d in CT4D_ROOT.iterdir() if d.is_dir()])[:3]
    tool_mesh = build_surgical_tool_mesh(length=0.048, radius=0.0035)

    track_c_specs = []
    for k_idx, cid in enumerate(["001", "002", "003"]):
        c_dir = c3vd_seqs[k_idx % len(c3vd_seqs)]
        colon_m, T0_c = load_c3vd_anatomical_mesh(c_dir)
        lung_m, lung_disps = extract_lungct_inhale_exhale_mesh_sequence(
            LUNGCT_ROOT, case_id=cid, target_size=0.042
        )
        # Keep authentic 1:1 physiological respiratory displacement and compose with surgical retraction bending
        raw_nr = max(
            compute_intrinsic_spurious_deformation(lung_m.verts, lung_m.verts + lung_disps[p])
            for p in range(len(lung_disps))
        )
        print(f"  LungCT single-lobe case_{cid}: V={len(lung_m.verts)}, F={len(lung_m.faces)}, raw_phys_nr={raw_nr:.2f}mm", flush=True)
        track_c_specs.append((colon_m, T0_c, lung_m, lung_disps, 1.0, 2.4 + 0.25 * k_idx, 400 + k_idx))

    muscle_path = DEFORM_ROOT / "simple_muscle.obj"
    colon_m, T0_c = load_c3vd_anatomical_mesh(c3vd_seqs[0])
    muscle_m = load_deformable_mesh(muscle_path, target_size=0.045, seed=21)
    # Large surgical retraction / palpation bending (~6.0 mm mean non-rigid amplitude on muscle)
    track_c_specs.append((colon_m, T0_c, muscle_m, None, 4.5, 0.0, 410))

    colon_m, T0_c = load_c3vd_anatomical_mesh(c3vd_seqs[1 % len(c3vd_seqs)])
    deep_organ_m, deep_ct_disps = extract_4dct_respiratory_mesh_sequence(
        ct_patients[2 % len(ct_patients)], target_size=0.042, keep_largest_component=True
    )
    deep_organ_m = type(deep_organ_m)(
        name=f"{deep_organ_m.name}_deep",
        verts=deep_organ_m.verts,
        faces=deep_organ_m.faces,
        colors=deep_organ_m.colors,
    )
    raw_nr_deep = max(
        compute_intrinsic_spurious_deformation(deep_organ_m.verts, deep_organ_m.verts + deep_ct_disps[p])
        for p in range(len(deep_ct_disps))
    )
    print(f"  4DCT single-lobe deep: V={len(deep_organ_m.verts)}, F={len(deep_organ_m.faces)}, raw_phys_nr={raw_nr_deep:.2f}mm", flush=True)
    track_c_specs.append((colon_m, T0_c, deep_organ_m, deep_ct_disps, 1.0, 2.6, 420))

    for colon_m, T0_c, def_m, real_disps, d_gain, r_gain, base_seed in track_c_specs:
        cam_right_c = T0_c[:3, 0]
        rig_pos_c = -0.020 * cam_right_c
        def_pos_c = +0.019 * cam_right_c
        T_wit_c = generate_witness_cameras(T0_c, ws_center, num_witness=8, domain="surgical_ar")

        for lvl in ["L1_smooth_orbit", "L2_agile_zoom_sparse", "L3_rapid_headturn_jitter"]:
            T_ego_c = generate_ego_trajectory(
                T0_c, ws_center, num_frames=num_frames, level=lvl, domain="surgical_ar", seed=base_seed
            )
            Tr_c, Vr_c, Vd_c = synthesize_target_motions(
                tool_mesh.verts, def_m.verts, rig_pos_c, def_pos_c,
                num_frames=num_frames, twin_mode="coupled_full", domain="surgical_ar",
                real_4dct_disps=real_disps, seed=base_seed + 50, deform_gain=d_gain, retract_gain=r_gain,
            )
            seq_c = render_and_verify_sequence(
                colon_m, tool_mesh, def_m, T_ego_c, T_wit_c, Tr_c, Vr_c, Vd_c, K, H, W, "coupled_full", device
            )
            nr_amp = max(compute_intrinsic_spurious_deformation(Vd_c[0], Vd_c[t]) for t in range(num_frames))
            span_mm = float(np.linalg.norm(def_m.verts.max(0) - def_m.verts.min(0)) * 1000.0)
            print(
                f"  Rendered TrackC | {colon_m.name}__{def_m.name} | {lvl[:2]} | "
                f"span={span_mm:.1f}mm | nonrigid_amp={nr_amp:.2f}mm ({nr_amp/span_mm*100:.1f}%) | "
                f"raycast_err={seq_c['max_raycast_err_mm']:.2e}mm",
                flush=True,
            )
            scenarios.append({
                "track": "TrackC_Medical_LargeDeform",
                "scene_id": f"{colon_m.name}__{def_m.name}",
                "ego_level": lvl,
                "twin_mode": "coupled_full",
                "seq": seq_c,
            })

    save_sequences(out_path, scenarios)
    print(f"[TrackC COMPLETE] Saved {len(scenarios)} sequences -> {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
