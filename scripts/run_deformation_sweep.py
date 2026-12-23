"""Deformation-amplitude sweep: when does a deformable model pay off?

The benchmark sequences contain little non-rigid motion (see scenarios.json). This script scales the intrinsic
deformation of the deforming asset by a gain g and compares, on otherwise identical sequences, the full system
with the two fixed-routing variants (everything through the rigid branch / everything through the polyrigid
branch) and the plain-odometry reference. Two settings per Track-A scene:
  deform_only @ L0   static camera, only the asset deforms (isolates Stage 3)
  coupled_full @ L1  moving camera and moving rigid target (the benchmark setting)
Output: outputs/deformation_sweep/all_runs.jsonl with the measured non-rigid amplitude of every sequence.
"""
from __future__ import annotations
import argparse
import os
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import evaluate_sequence_predictions
from egofreereg.methods.pipeline import run_method_on_sequence
from egofreereg.sim.asset_loader import load_deformable_mesh, load_scannet_room_mesh, load_ycb_mesh
from egofreereg.sim.benchmark_gen import (
    generate_ego_trajectory,
    generate_witness_cameras,
    render_and_verify_sequence,
    synthesize_target_motions,
)
from egofreereg.sim.sequence_io import load_sequences, save_sequences
from scripts.run_benchmark_suite import DEFORM_ROOT, SCANNET_ROOT, YCB_ROOT, _sequence_properties

GAINS = [0.5, 1.0, 2.0, 3.0]
SETTINGS = [("deform_only", "L0_static"), ("coupled_full", "L1_smooth_orbit")]
METHODS = ["egofreereg_no_router_all_rigid", "egofreereg_no_router_all_nrr", "egofreereg_full", "naive_vo_icp_polyrigid"]


def render_sweep_sequences(num_frames: int) -> list[dict]:
    """The 24 sweep sequences: 3 Track-A scenes x 2 settings x 4 deformation gains."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W = 240, 320
    K = np.array([[285.0, 0.0, W * 0.5], [0.0, 285.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ws_center = np.zeros(3, dtype=np.float64)

    scenes = sorted([d for d in SCANNET_ROOT.iterdir() if d.is_dir()])[:3]
    ycb_dirs = sorted([d for d in YCB_ROOT.iterdir() if d.is_dir()])
    def_files = sorted([f for f in DEFORM_ROOT.glob("*.obj") if f.stat().st_size > 1000])

    items = []
    for s_idx, s_dir in enumerate(scenes):
        # identical assets, placement and seeds as Track-A of the benchmark
        room_mesh, T0_room = load_scannet_room_mesh(s_dir)
        rig_mesh = load_ycb_mesh(ycb_dirs[s_idx % len(ycb_dirs)], target_size=0.22, seed=s_idx)
        def_mesh = load_deformable_mesh(def_files[s_idx % len(def_files)], target_size=0.25, seed=s_idx + 10)
        cam_right = T0_room[:3, 0]
        rig_pos, def_pos = -0.14 * cam_right, +0.14 * cam_right
        T_wit = generate_witness_cameras(T0_room, ws_center, num_witness=8, domain="general_ar")
        for tmode, lvl in SETTINGS:
            ego_seed = (99 + s_idx) if tmode != "coupled_full" else (42 + s_idx * 7)
            T_ego = generate_ego_trajectory(T0_room, ws_center, num_frames=num_frames, level=lvl,
                                            domain="general_ar", seed=ego_seed)
            for gain in GAINS:
                Tr, Vr, Vd = synthesize_target_motions(
                    rig_mesh.verts, def_mesh.verts, rig_pos, def_pos, num_frames=num_frames,
                    twin_mode=tmode, domain="general_ar", real_4dct_disps=None, seed=100 + s_idx, deform_gain=gain)
                seq = render_and_verify_sequence(room_mesh, rig_mesh, def_mesh, T_ego, T_wit, Tr, Vr, Vd, K, H, W, tmode, device)
                items.append({"scene_id": room_mesh.name, "def_asset": def_mesh.name, "twin_mode": tmode, "ego_level": lvl,
                              "deform_gain": gain, "seq": seq})
                print(f"[sweep] rendered {room_mesh.name} {tmode} g={gain}", flush=True)
    return items


def main():
    if os.environ.get("EGOFREEREG_THREADS"):
        torch.set_num_threads(int(os.environ["EGOFREEREG_THREADS"]))
        import cv2 as _cv2

        _cv2.setNumThreads(int(os.environ["EGOFREEREG_THREADS"]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/deformation_sweep")
    parser.add_argument("--num_frames", type=int, default=18)
    parser.add_argument("--sequences", type=str, default="",
                        help="file with the rendered sequences: loaded if it exists, otherwise rendered and written")
    parser.add_argument("--render_only", action="store_true", help="render and store the sequences, run no method")
    parser.add_argument("--shard", type=str, default="0/1", help="'i/n': run only sequences with index %% n == i")
    parser.add_argument("--merge", action="store_true", help="merge all_runs.shard*.jsonl in out_dir into all_runs.jsonl")
    args = parser.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        records = []
        for f in sorted(out_dir.glob("all_runs.shard*.jsonl")):
            records.extend(json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
        records.sort(key=lambda r: (r["scene_id"], r["twin_mode"], r["deform_gain"], METHODS.index(r["method"])))
        with (out_dir / "all_runs.jsonl").open("w", encoding="utf-8") as f_out:
            for r in records:
                f_out.write(json.dumps(r) + "\n")
        print(f"[sweep MERGE] {len(records)} runs -> {out_dir / 'all_runs.jsonl'}", flush=True)
        return

    seq_file = (ROOT / args.sequences) if args.sequences else None
    if seq_file is not None and seq_file.exists():
        items = load_sequences(seq_file)
        print(f"[sweep] loaded {len(items)} rendered sequences from {seq_file}", flush=True)
    else:
        items = render_sweep_sequences(args.num_frames)
        if seq_file is not None:
            save_sequences(seq_file, items)
            print(f"[sweep] stored the rendered sequences in {seq_file}", flush=True)
    if args.render_only:
        return

    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    out_name = "all_runs.jsonl" if shard_n == 1 else f"all_runs.shard{shard_i}of{shard_n}.jsonl"
    with (out_dir / out_name).open("w", encoding="utf-8") as f_out:
        for idx, item in enumerate(items):
            if idx % shard_n != shard_i:
                continue
            seq, gain, tmode = item["seq"], item["deform_gain"], item["twin_mode"]
            props = _sequence_properties(seq)
            for m in METHODS:
                pred = run_method_on_sequence(seq, method_name=m)
                met = evaluate_sequence_predictions(seq, pred)
                rec = {"scene_id": item["scene_id"], "def_asset": item["def_asset"], "twin_mode": tmode,
                       "ego_level": item["ego_level"], "deform_gain": gain, "method": m,
                       "def_max_nonrigid_deformation_mm": props["def_max_nonrigid_deformation_mm"],
                       "def_span_mm": props["def_span_mm"],
                       "branch_b_frames_def": int(np.isfinite(np.asarray(pred["diag"]["a_star_def"], dtype=np.float64)).sum()),
                       **{k: met[k] for k in ("cam_ate_mm", "rig_world_add_mm", "def_epe_all_mm", "def_epe_vis_mm",
                                              "def_epe_occ_mm", "def_freeview_overlay_px", "def_ego_overlay_px")}}
                f_out.write(json.dumps(rec) + "\n")
                f_out.flush()
                print(f"[sweep] {item['scene_id']} {tmode:12s} g={gain:3.1f} nonrigid={props['def_max_nonrigid_deformation_mm']:5.1f}mm "
                      f"{m:32s} EPE={met['def_epe_all_mm']:6.2f} (vis {met['def_epe_vis_mm']:6.2f} / occ {met['def_epe_occ_mm']:6.2f}) "
                      f"B-frames={rec['branch_b_frames_def']}", flush=True)
    print("[sweep] COMPLETE", flush=True)


if __name__ == "__main__":
    main()
