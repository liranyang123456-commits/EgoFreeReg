"""Export real method outputs and multi-view renders of selected benchmark sequences for the paper figures.

For each selected sequence the script renders the ground-truth scene at a higher display resolution from the
ego camera, from all witness cameras and from an elevated overview camera, and runs a few methods exactly as in
the benchmark (320x240 input). The estimated meshes are NOT rendered here: the figure script projects the
stored vertex tracks into these views, so every overlay in the paper is a method output.

The two steps can run on different machines: `--render_only` writes `<tag>.render.npz` (renders plus the
sequence), and `--from_render <dir>` loads such files, runs the methods and writes the final `<tag>.npz`.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import evaluate_sequence_predictions
from egofreereg.geometry.rasterizer_3d import render_meshes_exact
from egofreereg.methods.pipeline import run_method_on_sequence
from egofreereg.sim.benchmark_gen import look_at_opencv
from egofreereg.sim.sequence_io import SKIPPED_SEQ_KEYS

SELECTED = [
    ("TrackA_General_AR", "scene0707_00", "L1_smooth_orbit"),
    ("TrackA_General_AR", "scene0707_00", "L2_agile_zoom_sparse"),
    ("TrackA_General_AR", "scene0707_00", "L3_rapid_headturn_jitter"),
    ("TrackA_General_AR", "scene0708_00", "L1_smooth_orbit"),
    ("TrackA_General_AR", "scene0709_00", "L1_smooth_orbit"),
    ("TrackA_Counterfactual", "scene0707_00__deform_only", "L0_static"),
    ("TrackB_Surgical_AR", "c3vd_desc_t4_a_down", "L1_smooth_orbit"),
    ("TrackB_Surgical_AR", "c3vd_sigmoid_t2_a", "L1_smooth_orbit"),
    ("TrackB_Surgical_AR", "c3vd_trans_t2_a", "L2_agile_zoom_sparse"),
    ("TrackC_Medical_LargeDeform", "c3vd_desc_t4_a_down__lungct_case001", "L1_smooth_orbit"),
    ("TrackC_Medical_LargeDeform", "c3vd_sigmoid_t2_a__lungct_case002", "L1_smooth_orbit"),
    ("TrackC_Medical_LargeDeform", "c3vd_desc_t4_a_down__simple_muscle", "L1_smooth_orbit"),
    ("TrackC_Medical_LargeDeform", "c3vd_sigmoid_t2_a__4dct_P113_deep", "L1_smooth_orbit"),
]
METHODS = ["cam_centric_rigid_track", "no_ego_ed_nrr", "naive_vo_icp_polyrigid", "oareg_neural_nrr",
           "cpd_tpami10", "ndp_neurips22", "spare_tpami25", "stage1_plus_spare",
           "egofreereg_no_mask", "egofreereg_no_router_all_rigid", "egofreereg_no_router_all_nrr", "egofreereg_full"]
HR_SCALE = 2          # display renders are 640x480
SEL_FRAMES = [0, 6, 12, 17]


def _render(assets, seq, t, T_cam, K, H, W, device):
    bg, rig, dfm = assets
    n_bg, n_rig = len(bg.verts), len(rig.verts)
    faces = torch.from_numpy(np.concatenate([bg.faces, rig.faces + n_bg, dfm.faces + n_bg + n_rig], axis=0)).to(device)
    inst = torch.cat([
        torch.zeros(len(bg.faces), dtype=torch.int32), torch.ones(len(rig.faces), dtype=torch.int32),
        torch.full((len(dfm.faces),), 2, dtype=torch.int32)]).to(device)
    cols = torch.from_numpy(np.concatenate([bg.colors, rig.colors, dfm.colors], axis=0)).to(device=device, dtype=torch.float32)
    verts = torch.from_numpy(np.concatenate([bg.verts, seq["V_rig_world_gt"][t], seq["V_def_world_gt"][t]], axis=0)).to(device)
    fr = render_meshes_exact(verts, faces, cols, inst, torch.from_numpy(T_cam).to(device), torch.from_numpy(K).to(device), H, W)
    rgb = np.clip(np.round(fr.rgb.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    return rgb, fr.depth.to(torch.float32).cpu().numpy(), fr.instance_id.to(torch.int8).cpu().numpy()


def render_bundles(out_dir: Path, device, seq_file: Path | None = None) -> None:
    """Render the display views of the selected sequences and store them together with the sequences."""
    from scripts.run_benchmark_suite import build_benchmark_scenarios

    scenarios = build_benchmark_scenarios(num_frames=18)
    cached_map = None
    if seq_file is not None and seq_file.exists():
        from egofreereg.sim.sequence_io import load_sequences
        cached = load_sequences(seq_file)
        cached_map = {(c["track"], c["scene_id"], c["ego_level"]): c["seq"] for c in cached}
        print(f"[export] loaded {len(cached_map)} cached sequences from {seq_file}", flush=True)
    for track, scene_key, level in SELECTED:
        cands = [s for s in scenarios if s["track"] == track and s["ego_level"] == level
                 and (scene_key is None or s["scene_id"].startswith(scene_key))]
        sc = cands[0]
        assets = sc["assets"]
        seq = cached_map.get((track, sc["scene_id"], level), sc["seq"]) if cached_map is not None else sc["seq"]
        K = seq["K"]
        H, W = seq["rgb"].shape[1:3]
        K_hr = K.copy()
        K_hr[:2, :] *= HR_SCALE
        Hh, Wh = H * HR_SCALE, W * HR_SCALE

        # Overview camera: behind and above the first ego pose, looking at the workspace centre
        T0 = seq["T_cam_gt"][0]
        up = -T0[:3, 1]
        back = T0[:3, 3] / max(np.linalg.norm(T0[:3, 3]), 1e-9)
        dist = float(np.linalg.norm(T0[:3, 3]))
        eye = back * dist * 1.55 + up * dist * 0.75 + T0[:3, 0] * dist * 0.55
        T_over = look_at_opencv(eye, np.zeros(3), up)

        bundle = {
            "track": track, "scene_id": sc["scene_id"], "ego_level": level, "sel_frames": np.array(SEL_FRAMES),
            "K": K, "K_hr": K_hr, "T_cam_gt": seq["T_cam_gt"], "T_witness": seq["T_witness"], "T_overview": T_over,
            "ego_rgb": seq["rgb"], "ego_depth": seq["depth"], "ego_inst": seq["instance_id"],
            "F_rig": seq["F_rig"], "F_def": seq["F_def"],
            "V_rig_canon": seq["V_rig_canon"], "V_def_canon": seq["V_def_canon"],
            "C_rig": assets[1].colors, "C_def": assets[2].colors,
            "V_rig_gt": seq["V_rig_world_gt"], "V_def_gt": seq["V_def_world_gt"],
        }
        ego_hr, wit_hr, over_hr, wit_inst = [], [], [], []
        for t in SEL_FRAMES:
            ego_hr.append(_render(assets, seq, t, seq["T_cam_gt"][t], K_hr, Hh, Wh, device)[0])
            over_hr.append(_render(assets, seq, t, T_over, K_hr, Hh, Wh, device)[0])
            w_rgb, w_inst = [], []
            for Tm in seq["T_witness"]:
                rgb, _, inst = _render(assets, seq, t, Tm, K_hr, Hh, Wh, device)
                w_rgb.append(rgb)
                w_inst.append(inst)
            wit_hr.append(np.stack(w_rgb))
            wit_inst.append(np.stack(w_inst))
        bundle.update(ego_rgb_hr=np.stack(ego_hr), overview_rgb_hr=np.stack(over_hr),
                      witness_rgb_hr=np.stack(wit_hr), witness_inst_hr=np.stack(wit_inst))

        # the sequence itself, so that the methods can be run elsewhere on identical input
        scalars = {}
        for key, val in seq.items():
            if key in SKIPPED_SEQ_KEYS:
                continue
            if isinstance(val, np.ndarray):
                bundle[f"seq__{key}"] = val
            else:
                scalars[key] = val
        bundle["seq_scalars"] = np.array(json.dumps(scalars))

        if track == "TrackC_Medical_LargeDeform" and "__" in sc["scene_id"]:
            tag = f"TrackC_{sc['scene_id'].split('__', 1)[1]}_{level[:2]}"
        else:
            tag = f"{track.split('_')[0]}_{sc['scene_id'].split('__')[0]}_{level[:2]}"
        np.savez_compressed(out_dir / f"{tag}.render.npz", **bundle)
        print(f"[export] wrote {out_dir / (tag + '.render.npz')}", flush=True)


def run_methods(render_file: Path, out_dir: Path) -> None:
    """Run the methods on a stored sequence and write the final bundle used by the figure scripts."""
    with np.load(render_file, allow_pickle=False) as data:
        loaded = {k: data[k] for k in data.files}
    seq = dict(json.loads(str(loaded.pop("seq_scalars"))))
    for key in [k for k in loaded if k.startswith("seq__")]:
        seq[key[len("seq__"):]] = loaded.pop(key)
    bundle = loaded
    name, level = str(bundle["scene_id"]), str(bundle["ego_level"])
    for m in METHODS:
        pred = run_method_on_sequence(seq, method_name=m)
        met = evaluate_sequence_predictions(seq, pred)
        bundle[f"{m}__T_cam_est"] = pred["T_cam_est"]
        bundle[f"{m}__V_rig_est"] = pred["V_rig_world_est"].astype(np.float32)
        bundle[f"{m}__V_def_est"] = pred["V_def_world_est"].astype(np.float32)
        bundle[f"{m}__rig_routed_rigid"] = pred["rig_classified_rigid"]
        bundle[f"{m}__def_routed_deform"] = pred["def_classified_deform"]
        for dk, dv in pred["diag"].items():
            if dv is not None:
                bundle[f"{m}__diag_{dk}"] = np.asarray(dv)
        for mk in ("cam_ate_mm", "rig_world_add_mm", "def_epe_all_mm", "rig_ego_overlay_px", "rig_freeview_overlay_px",
                   "def_ego_overlay_px", "def_freeview_overlay_px"):
            bundle[f"{m}__{mk}"] = np.float64(met[mk])
        print(f"[export] {name[:28]} {level[:2]} {m:26s} ATE={met['cam_ate_mm']:6.1f} ADD={met['rig_world_add_mm']:6.1f} "
              f"EPE={met['def_epe_all_mm']:6.1f} ego/FV(rig)={met['rig_ego_overlay_px']:.2f}/{met['rig_freeview_overlay_px']:.2f}", flush=True)
    tag = render_file.name[: -len(".render.npz")]
    np.savez_compressed(out_dir / f"{tag}.npz", **bundle)
    print(f"[export] wrote {out_dir / (tag + '.npz')}", flush=True)


def main():
    if os.environ.get("EGOFREEREG_THREADS"):
        torch.set_num_threads(int(os.environ["EGOFREEREG_THREADS"]))
        import cv2 as _cv2

        _cv2.setNumThreads(int(os.environ["EGOFREEREG_THREADS"]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/qualitative")
    parser.add_argument("--render_only", action="store_true", help="render and store the views and sequences, run no method")
    parser.add_argument("--from_render", type=str, default="",
                        help="directory with <tag>.render.npz files; run the methods on them instead of rendering")
    parser.add_argument("--from_sequences", type=str, default="",
                        help="optional pre-rendered benchmark_v2.npz to guarantee exact input parity")
    parser.add_argument("--only", type=str, default="", help="with --from_render: process only files whose name contains this")
    args = parser.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_render:
        render_dir = ROOT / args.from_render
    else:
        render_dir = out_dir
        sf = (ROOT / args.from_sequences) if args.from_sequences else None
        render_bundles(out_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"), seq_file=sf)
    if args.render_only:
        return
    for render_file in sorted(render_dir.glob("*.render.npz")):
        if args.only and args.only not in render_file.name:
            continue
        run_methods(render_file, out_dir)
    print("[export] COMPLETE", flush=True)


if __name__ == "__main__":
    main()
