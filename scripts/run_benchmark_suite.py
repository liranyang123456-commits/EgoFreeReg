"""EgoFreeAR-Bench v2 runner.

Builds the 42 benchmark sequences across four tracks:
  - Track-A general AR: 3 ScanNet scenes x 4 ego-motion levels (L0-L3), all motion sources active,
  - Track-A counterfactual twins: 2 scenes x {ego_only, rigid_only, deform_only},
  - Track-B surgical AR: 3 colonoscopy anatomies x 3 ego-motion levels (L1-L3) with mild 4D-CT respiratory motion,
  - Track-C clinical large-deformation medical: 5 anatomy-organ pairs x 3 ego-motion levels (L1-L3) (LungCT, deep-inspiration 4D-CT, muscle retraction),
runs every requested method on every sequence, and writes
  all_runs.jsonl              one record per (sequence, method): metrics, runtime, diagnostics
  scenarios.json              measured properties of every sequence (motion spans, visibility, render check)
  summary_by_track.json       per-track means
  summary_by_ego_level.json   Track-A means per ego-motion level
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import evaluate_sequence_predictions
from egofreereg.eval.splits import (
    assign_v2_split,
    config_hash,
    load_split_manifest,
    save_lockfile,
)
from egofreereg.methods.pipeline import FIXED_ANCHOR_SWEEP, METHOD_CONFIGS, run_method_on_sequence
from egofreereg.sim.asset_loader import (
    build_surgical_tool_mesh,
    extract_4dct_respiratory_mesh_sequence,
    extract_lungct_inhale_exhale_mesh_sequence,
    load_c3vd_anatomical_mesh,
    load_deformable_mesh,
    load_scannet_room_mesh,
    load_ycb_mesh,
)
from egofreereg.sim.sequence_io import load_sequences, save_sequences
from egofreereg.sim.benchmark_gen import (
    apply_sensor_noise,
    generate_ego_trajectory,
    generate_witness_cameras,
    render_and_verify_sequence,
    synthesize_target_motions,
)

# Dataset locations (override with environment variables)
_DEFAULT_DATA = ROOT / "data"
SCANNET_ROOT = Path(os.environ.get("EGOFREEREG_SCANNET", str(_DEFAULT_DATA / "scannet_frames_test")))
YCB_ROOT = Path(os.environ.get("EGOFREEREG_YCB", str(_DEFAULT_DATA / "ycb_16k")))
DEFORM_ROOT = Path(os.environ.get("EGOFREEREG_DEFORM", str(_DEFAULT_DATA / "deform_meshes")))
CT4D_ROOT = Path(os.environ.get("EGOFREEREG_4DCT", str(_DEFAULT_DATA / "multibreath_4dct" / "unpacked")))
LUNGCT_ROOT = Path(os.environ.get("EGOFREEREG_LUNGCT", str(_DEFAULT_DATA / "lungct")))
C3VD_ROOT = Path(os.environ.get("EGOFREEREG_C3VD", str(_DEFAULT_DATA / "c3vd")))

CORE_METHODS = [
    "cam_centric_rigid_track",
    "no_ego_ed_nrr",
    "naive_vo_icp_polyrigid",
    "oareg_neural_nrr",
    "cpd_tpami10",
    "ndp_neurips22",
    "spare_tpami25",
    "stage1_plus_spare",
    "egofreereg_no_mask",
    "egofreereg_no_fb",
    "egofreereg_no_orb",
    "egofreereg_no_fisher",
    "egofreereg_no_map",
    "egofreereg_no_router_all_nrr",
    "egofreereg_no_router_all_rigid",
    "egofreereg_no_anchor",
    "egofreereg_hard_anchor",
    "egofreereg_no_cov",
    "egofreereg_shape_memory",
    "egofreereg_full",
    "egofreereg_mono_da2",
]
SWEEP_METHODS = [m for m in METHOD_CONFIGS if m.startswith("egofreereg_fixed_a_")]
ALL_METHODS = CORE_METHODS + SWEEP_METHODS
assert len(SWEEP_METHODS) == len(FIXED_ANCHOR_SWEEP)

EGO_LEVELS = [
    "L0_static",
    "L1_smooth_orbit",
    "L2_agile_zoom_sparse",
    "L3_rapid_headturn_jitter",
]

NOISE_PRESETS: dict[str, tuple[float, float, int]] = {
    "none": (0.0, 0.0, 0),
    "clean": (0.0, 0.0, 0),
    "low": (0.0025, 0.01, 0),
    "noisy": (0.005, 0.02, 1),
    "mid": (0.005, 0.02, 1),
    "high": (0.01, 0.05, 2),
}


def _sequence_properties(seq: dict) -> dict:
    """Measured properties of one rendered sequence (all lengths in mm)."""
    cam_pos = seq["T_cam_gt"][:, :3, 3]
    rig = seq["V_rig_world_gt"]
    dfm = seq["V_def_world_gt"]
    inst = seq["instance_id"]
    depth = seq["depth"]
    cam_dist = np.linalg.norm(cam_pos - cam_pos[0:1], axis=-1)
    rig_disp = np.linalg.norm(rig - rig[0:1], axis=-1)
    def_disp = np.linalg.norm(dfm - dfm[0:1], axis=-1)
    cam_step = np.linalg.norm(np.diff(cam_pos, axis=0), axis=-1) if len(cam_pos) > 1 else np.zeros(1)
    # Non-rigid part of the deformable motion: residual after the best per-frame rigid fit of frame 0.
    from egofreereg.eval.metrics import compute_intrinsic_spurious_deformation

    def_nonrigid = [compute_intrinsic_spurious_deformation(dfm[0], dfm[t]) for t in range(len(dfm))]
    fg_depth = depth[(inst > 0) & (depth > 0)]
    return {
        "num_frames": int(len(cam_pos)),
        "cam_path_length_mm": float(cam_step.sum() * 1000.0),
        "cam_max_displacement_mm": float(cam_dist.max() * 1000.0),
        "rig_max_vertex_displacement_mm": float(rig_disp.max() * 1000.0),
        "def_max_vertex_displacement_mm": float(def_disp.max() * 1000.0),
        "def_max_nonrigid_deformation_mm": float(np.max(def_nonrigid)),
        "rig_span_mm": float(np.linalg.norm(seq["V_rig_canon"].max(0) - seq["V_rig_canon"].min(0)) * 1000.0),
        "def_span_mm": float(np.linalg.norm(seq["V_def_canon"].max(0) - seq["V_def_canon"].min(0)) * 1000.0),
        "rig_num_vertices": int(len(seq["V_rig_canon"])),
        "def_num_vertices": int(len(seq["V_def_canon"])),
        "rig_visible_vertex_pct": float(seq["rig_vis_mask"].mean() * 100.0),
        "def_visible_vertex_pct": float(seq["def_vis_mask"].mean() * 100.0),
        "foreground_pixel_pct": float((inst > 0).mean() * 100.0),
        "median_foreground_depth_mm": float(np.median(fg_depth) * 1000.0) if fg_depth.size else float("nan"),
        "render_backprojection_max_err_mm": float(seq["max_raycast_err_mm"]),
    }


def build_benchmark_scenarios(num_frames: int = 18, H: int = 240, W: int = 320):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = np.array([[285.0, 0.0, W * 0.5], [0.0, 285.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ws_center = np.zeros(3, dtype=np.float64)

    scannet_scenes = sorted([d for d in SCANNET_ROOT.iterdir() if d.is_dir()])[:3]
    ycb_dirs = sorted([d for d in YCB_ROOT.iterdir() if d.is_dir()])
    def_files = sorted([f for f in DEFORM_ROOT.glob("*.obj") if f.stat().st_size > 1000])
    ct_patients = sorted([d for d in CT4D_ROOT.iterdir() if d.is_dir()])[:3]

    scenarios = []

    # --- Track A: general AR ---
    for s_idx, s_dir in enumerate(scannet_scenes):
        room_mesh, T0_room = load_scannet_room_mesh(s_dir)
        rig_mesh = load_ycb_mesh(ycb_dirs[s_idx % len(ycb_dirs)], target_size=0.22, seed=s_idx)
        if len(def_files) > 0:
            def_mesh = load_deformable_mesh(def_files[s_idx % len(def_files)], target_size=0.25, seed=s_idx + 10)
            def_ct_disps = None
        else:
            def_mesh, def_ct_disps = extract_4dct_respiratory_mesh_sequence(
                ct_patients[s_idx % len(ct_patients)], target_size=0.25
            )

        cam_right = T0_room[:3, 0]
        rig_pos = -0.14 * cam_right
        def_pos = +0.14 * cam_right
        T_wit = generate_witness_cameras(T0_room, ws_center, num_witness=8, domain="general_ar")

        for lvl in EGO_LEVELS:
            T_ego = generate_ego_trajectory(
                T0_room, ws_center, num_frames=num_frames, level=lvl, domain="general_ar", seed=42 + s_idx * 7
            )
            Tr, Vr, Vd = synthesize_target_motions(
                rig_mesh.verts, def_mesh.verts, rig_pos, def_pos,
                num_frames=num_frames, twin_mode="coupled_full", domain="general_ar",
                real_4dct_disps=def_ct_disps, seed=100 + s_idx
            )
            seq = render_and_verify_sequence(
                room_mesh, rig_mesh, def_mesh, T_ego, T_wit, Tr, Vr, Vd, K, H, W, "coupled_full", device
            )
            scenarios.append({
                "track": "TrackA_General_AR",
                "scene_id": f"{room_mesh.name}__{rig_mesh.name}__{def_mesh.name}",
                "ego_level": lvl,
                "twin_mode": "coupled_full",
                "seq": seq,
                "assets": (room_mesh, rig_mesh, def_mesh),
            })

        # Counterfactual twins on the first two scenes: one motion source active at a time
        if s_idx < 2:
            for tmode, tlvl in [("ego_only", "L2_agile_zoom_sparse"), ("rigid_only", "L0_static"), ("deform_only", "L0_static")]:
                T_ego = generate_ego_trajectory(
                    T0_room, ws_center, num_frames=num_frames, level=tlvl, domain="general_ar", seed=99 + s_idx
                )
                Tr, Vr, Vd = synthesize_target_motions(
                    rig_mesh.verts, def_mesh.verts, rig_pos, def_pos,
                    num_frames=num_frames, twin_mode=tmode, domain="general_ar",
                    real_4dct_disps=def_ct_disps, seed=100 + s_idx
                )
                seq = render_and_verify_sequence(
                    room_mesh, rig_mesh, def_mesh, T_ego, T_wit, Tr, Vr, Vd, K, H, W, tmode, device
                )
                scenarios.append({
                    "track": "TrackA_Counterfactual",
                    "scene_id": f"{room_mesh.name}__{tmode}",
                    "ego_level": tlvl,
                    "twin_mode": tmode,
                    "seq": seq,
                    "assets": (room_mesh, rig_mesh, def_mesh),
                })

    # --- Track B: surgical AR (C3VD anatomy + rigid tool + 4D-CT respiratory organ) ---
    c3vd_seqs = sorted([d for d in C3VD_ROOT.iterdir() if d.is_dir() and (d / "coverage_mesh.obj").exists()])[:3]
    tool_mesh = build_surgical_tool_mesh(length=0.048, radius=0.0035)

    for c_idx, c_dir in enumerate(c3vd_seqs):
        colon_mesh, T0_surg = load_c3vd_anatomical_mesh(c_dir)
        organ_mesh, ct_disps = extract_4dct_respiratory_mesh_sequence(
            ct_patients[c_idx % len(ct_patients)], target_size=0.042
        )
        cam_right_s = T0_surg[:3, 0]
        rig_pos_s = -0.018 * cam_right_s
        def_pos_s = +0.016 * cam_right_s
        T_wit_s = generate_witness_cameras(T0_surg, ws_center, num_witness=8, domain="surgical_ar")

        for lvl in ["L1_smooth_orbit", "L2_agile_zoom_sparse", "L3_rapid_headturn_jitter"]:
            T_ego_s = generate_ego_trajectory(
                T0_surg, ws_center, num_frames=num_frames, level=lvl, domain="surgical_ar", seed=200 + c_idx
            )
            Tr_s, Vr_s, Vd_s = synthesize_target_motions(
                tool_mesh.verts, organ_mesh.verts, rig_pos_s, def_pos_s,
                num_frames=num_frames, twin_mode="coupled_full", domain="surgical_ar",
                real_4dct_disps=ct_disps, seed=300 + c_idx
            )
            seq_s = render_and_verify_sequence(
                colon_mesh, tool_mesh, organ_mesh, T_ego_s, T_wit_s, Tr_s, Vr_s, Vd_s, K, H, W, "coupled_full", device
            )
            scenarios.append({
                "track": "TrackB_Surgical_AR",
                "scene_id": f"{colon_mesh.name}__{organ_mesh.name}",
                "ego_level": lvl,
                "twin_mode": "coupled_full",
                "seq": seq_s,
                "assets": (colon_mesh, tool_mesh, organ_mesh),
            })

    # --- Track C: Clinical Large-Deformation Medical Non-Rigid AR (15 sequences) ---
    # 3 real Learn2Reg LungCT single-lobe inhale-to-exhale patients + anatomical muscle retraction + deep-inspiration 4D-CT
    track_c_specs = []
    for k_idx, cid in enumerate(["001", "002", "003"]):
        c_dir = c3vd_seqs[k_idx % len(c3vd_seqs)]
        colon_m, T0_c = load_c3vd_anatomical_mesh(c_dir)
        lung_m, lung_disps = extract_lungct_inhale_exhale_mesh_sequence(
            LUNGCT_ROOT, case_id=cid, target_size=0.042
        )
        track_c_specs.append((colon_m, T0_c, lung_m, lung_disps, 1.0, 2.4 + 0.25 * k_idx, 400 + k_idx))

    muscle_path = DEFORM_ROOT / "simple_muscle.obj"
    if muscle_path.exists():
        colon_m, T0_c = load_c3vd_anatomical_mesh(c3vd_seqs[0])
        muscle_m = load_deformable_mesh(muscle_path, target_size=0.045, seed=21)
        track_c_specs.append((colon_m, T0_c, muscle_m, None, 4.5, 0.0, 410))

    # Deep-inspiration / surgical palpation single-lobe 4D-CT organ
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
    track_c_specs.append((colon_m, T0_c, deep_organ_m, deep_ct_disps, 1.0, 2.6, 420))

    for sp_idx, (colon_m, T0_c, def_m, real_disps, d_gain, r_gain, base_seed) in enumerate(track_c_specs):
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
            scenarios.append({
                "track": "TrackC_Medical_LargeDeform",
                "scene_id": f"{colon_m.name}__{def_m.name}",
                "ego_level": lvl,
                "twin_mode": "coupled_full",
                "seq": seq_c,
                "assets": (colon_m, tool_mesh, def_m),
            })

    return scenarios


def _nanmean(values) -> float | None:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return round(float(np.mean(vals)), 4) if vals else None


def _write_summaries(out_dir: Path, all_records: list[dict], methods: list[str]) -> None:
    def _aggregate(records):
        keys = [k for k, v in records[0].items() if isinstance(v, (int, float)) or v is None]
        keys = [k for k in keys if k not in ("num_frames",)]
        return {k: _nanmean([r.get(k) for r in records]) for k in keys}

    summary = {}
    for track in sorted({r["track"] for r in all_records}):
        summary[track] = {}
        for m in methods:
            sub = [r for r in all_records if r["track"] == track and r["method"] == m]
            if sub:
                summary[track][m] = _aggregate(sub)

    by_ego_level = {}
    for lvl in EGO_LEVELS:
        by_ego_level[lvl] = {}
        for m in methods:
            sub = [r for r in all_records if r["track"] == "TrackA_General_AR" and r["ego_level"] == lvl and r["method"] == m]
            if sub:
                by_ego_level[lvl][m] = _aggregate(sub)

    (out_dir / "summary_by_track.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary_by_ego_level.json").write_text(json.dumps(by_ego_level, indent=2), encoding="utf-8")


def main():
    if os.environ.get("EGOFREEREG_THREADS"):
        torch.set_num_threads(int(os.environ["EGOFREEREG_THREADS"]))
        import cv2 as _cv2

        _cv2.setNumThreads(int(os.environ["EGOFREEREG_THREADS"]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_frames", type=int, default=18)
    parser.add_argument("--out_dir", type=str, default="outputs/benchmark_suite")
    parser.add_argument("--methods", type=str, default="all",
                        help="'all', 'core' (without the fixed-anchor sweep), or a comma-separated list")
    parser.add_argument("--exclude", type=str, default="", help="comma-separated methods to leave out")
    parser.add_argument("--sensor_noise", type=str, default="none", choices=list(NOISE_PRESETS.keys()),
                        help="noise preset: none/clean, low (0.25%%), noisy/mid (0.5%%, 2%% drop, +-1px), high (1%%, 5%% drop, +-2px)")
    parser.add_argument("--split", type=str, default="all", choices=["all", "dev", "test_holdout"],
                        help="entity-disjoint v2 split filter ('all' keeps every sequence including stress suites)")
    parser.add_argument("--split_file", type=str, default="configs/benchmark_splits_v3.json",
                        help="path to split manifest JSON")
    parser.add_argument("--shard", type=str, default="0/1",
                        help="'i/n': run only sequences with index %% n == i and write all_runs.shard<i>of<n>.jsonl")
    parser.add_argument("--only", type=str, default="",
                        help="comma-separated substrings; keep sequences whose 'track|scene|level' contains one")
    parser.add_argument("--merge", action="store_true",
                        help="merge all_runs.shard*.jsonl in out_dir into all_runs.jsonl and write the summaries")
    parser.add_argument("--sequences", type=str, default="",
                        help="file with the rendered sequences: loaded if it exists, otherwise rendered and written")
    parser.add_argument("--render_only", action="store_true", help="render and store the sequences, run no method")
    args = parser.parse_args()

    if args.methods == "all":
        methods = list(ALL_METHODS)
    elif args.methods == "core":
        methods = list(CORE_METHODS)
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = [m for m in methods if m not in METHOD_CONFIGS]
        if unknown:
            raise SystemExit(f"Unknown methods: {unknown}")

    excluded = {m.strip() for m in args.exclude.split(",") if m.strip()}
    methods = [m for m in methods if m not in excluded]
    noise_sigma, noise_drop, noise_jitter = NOISE_PRESETS[args.sensor_noise]
    split_manifest = load_split_manifest(ROOT / args.split_file) if (ROOT / args.split_file).exists() else None

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    jsonl_path = out_dir / ("all_runs.jsonl" if shard_n == 1 else f"all_runs.shard{shard_i}of{shard_n}.jsonl")

    if args.merge:
        records = []
        for f in sorted(out_dir.glob("all_runs.shard*.jsonl")):
            records.extend(json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
        track_order = {"TrackA_General_AR": 0, "TrackA_Counterfactual": 1, "TrackB_Surgical_AR": 2, "TrackC_Medical_LargeDeform": 3}
        method_order = {m: i for i, m in enumerate(ALL_METHODS)}
        records.sort(key=lambda r: (track_order.get(r["track"], 99), r["track"], r["scene_id"], r["ego_level"], r["twin_mode"],
                                    method_order.get(r["method"], len(method_order))))
        with (out_dir / "all_runs.jsonl").open("w", encoding="utf-8") as f_out:
            for r in records:
                f_out.write(json.dumps(r) + "\n")
        seen_methods = [m for m in ALL_METHODS if any(r["method"] == m for r in records)]
        seen_methods += sorted({r["method"] for r in records if r["method"] not in seen_methods})
        _write_summaries(out_dir, records, seen_methods)
        print(f"[Benchmark MERGE] {len(records)} runs -> {out_dir / 'all_runs.jsonl'}", flush=True)
        return

    seq_file = (ROOT / args.sequences) if args.sequences else None
    t0 = time.time()
    if seq_file is not None and seq_file.exists():
        scenarios = load_sequences(seq_file)
        print(f"[Benchmark] Loaded {len(scenarios)} rendered sequences from {seq_file} in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[Benchmark] Building scenarios (frames={args.num_frames}, sensor_noise={args.sensor_noise})...", flush=True)
        scenarios = build_benchmark_scenarios(num_frames=args.num_frames)
        print(f"[Benchmark] Built {len(scenarios)} sequences in {time.time() - t0:.1f}s", flush=True)
        if seq_file is not None:
            save_sequences(seq_file, scenarios)
            print(f"[Benchmark] Stored the rendered sequences in {seq_file}", flush=True)
    if args.render_only:
        return

    def _resolve_split_tag(sc: dict) -> str:
        if "split" in sc:
            return str(sc["split"])
        if split_manifest is not None and not sc["track"].startswith("Stress_"):
            try:
                return assign_v2_split(sc["scene_id"], split_manifest)
            except KeyError:
                return "unassigned"
        return "stress"

    scen_meta = []
    for i, sc in enumerate(scenarios):
        sc["_split_tag"] = _resolve_split_tag(sc)
        meta = {k: sc[k] for k in ("track", "scene_id", "ego_level", "twin_mode")}
        meta["split"] = sc["_split_tag"]
        meta.update(_sequence_properties(sc["seq"]))
        scen_meta.append(meta)
        if noise_sigma > 0.0 or noise_drop > 0.0 or noise_jitter > 0:
            sc["seq"] = apply_sensor_noise(
                sc["seq"],
                depth_rel_sigma=noise_sigma,
                dropout=noise_drop,
                mask_jitter_px=noise_jitter,
                seed=7000 + i,
            )
    if shard_i == 0:
        (out_dir / "scenarios.json").write_text(json.dumps(scen_meta, indent=2), encoding="utf-8")

    keep = [s.strip() for s in args.only.split(",") if s.strip()]
    selected = []
    for i, sc in enumerate(scenarios):
        if args.split != "all" and sc["_split_tag"] != args.split:
            continue
        tag = f"{sc['track']}|{sc['scene_id']}|{sc['ego_level']}"
        if i % shard_n == shard_i and (not keep or any(k in tag for k in keep)):
            selected.append(sc)
    all_scenarios = scenarios
    scenarios = selected
    if shard_i == 0:
        save_lockfile(out_dir, {
            "split": args.split,
            "split_file": args.split_file,
            "sequences_file": args.sequences,
            "sensor_noise": args.sensor_noise,
            "noise_params": {"depth_rel_sigma": noise_sigma, "dropout": noise_drop, "mask_jitter_px": noise_jitter},
            "num_total": len(all_scenarios),
            "num_selected": len(scenarios),
            "methods": methods,
            "config_hashes": {m: config_hash(METHOD_CONFIGS[m]) for m in methods},
        })
    print(f"[Benchmark] Split={args.split} Shard {shard_i}/{shard_n}: {len(scenarios)} of {len(all_scenarios)} sequences", flush=True)

    # Warm-up: load models / CUDA kernels once so that the first timed run is not penalised.
    if scenarios:
        for m_name in ("egofreereg_full", "egofreereg_mono_da2", "oareg_neural_nrr"):
            if m_name in methods:
                run_method_on_sequence(scenarios[0]["seq"], method_name=m_name)

    all_records = []
    with jsonl_path.open("w", encoding="utf-8") as f_out:
        for idx, sc in enumerate(scenarios):
            print(f"\n--- Sequence [{idx+1}/{len(scenarios)}] {sc['track']} | {sc['scene_id']} | {sc['ego_level']} ---", flush=True)
            for m_name in methods:
                # The monocular extension is evaluated on the coupled tracks only.
                if m_name == "egofreereg_mono_da2" and sc["track"] == "TrackA_Counterfactual":
                    continue
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tm = time.perf_counter()
                pred = run_method_on_sequence(sc["seq"], method_name=m_name)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - tm          # method only; metric evaluation is not timed
                metrics = evaluate_sequence_predictions(sc["seq"], pred)
                diag = pred.get("diag", {})
                a_def = np.asarray(diag.get("a_star_def", []), dtype=np.float64)
                a_rig = np.asarray(diag.get("a_star_rig", []), dtype=np.float64)
                sig = np.asarray(diag.get("sigma_ego_trans_mm", [np.nan]), dtype=np.float64)[1:]
                gated = np.asarray(diag.get("fisher_gated", [False]), dtype=bool)[1:]
                rec = {
                    "track": sc["track"],
                    "scene_id": sc["scene_id"],
                    "ego_level": sc["ego_level"],
                    "twin_mode": sc["twin_mode"],
                    "split": sc["_split_tag"],
                    "method": m_name,
                    "config_hash": config_hash(METHOD_CONFIGS[m_name]),
                    "sensor_noise": args.sensor_noise,
                    "num_frames": int(sc["seq"]["rgb"].shape[0]),
                    "runtime_sec": round(elapsed, 4),
                    "fps": round(int(sc["seq"]["rgb"].shape[0]) / max(elapsed, 1e-6), 3),
                    **metrics,
                    "diag_sigma_ego_trans_mm_median": float(np.median(sig)) if sig.size else None,
                    "diag_sigma_ego_trans_mm_max": float(np.max(sig)) if sig.size else None,
                    "diag_fisher_gate_rate_pct": float(gated.mean() * 100.0) if gated.size else None,
                    "diag_a_star_def_mean": float(np.nanmean(a_def)) if np.isfinite(a_def).any() else None,
                    "diag_a_star_rig_mean": float(np.nanmean(a_rig)) if np.isfinite(a_rig).any() else None,
                    "diag_branch_b_frames_def": int(np.isfinite(a_def).sum()),
                    "diag_branch_b_frames_rig": int(np.isfinite(a_rig).sum()),
                }
                all_records.append(rec)
                f_out.write(json.dumps(rec) + "\n")
                f_out.flush()
                print(
                    f"  {m_name:30s} | {elapsed:5.1f}s | ATE={metrics['cam_ate_mm']:6.1f}mm | "
                    f"RigADD={metrics['rig_world_add_mm']:6.1f}mm (FV={metrics['rig_freeview_overlay_px']:5.1f}px, Spur={metrics['rig_spurious_deform_mm']:4.1f}mm) | "
                    f"DefEPE={metrics['def_epe_all_mm']:6.1f}mm (FV={metrics['def_freeview_overlay_px']:5.1f}px) | Router={metrics['router_acc_pct']:5.1f}%",
                    flush=True,
                )

    if shard_n == 1 and not keep:
        _write_summaries(out_dir, all_records, methods)
    print(f"\n[Benchmark COMPLETE] Saved {len(all_records)} runs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
