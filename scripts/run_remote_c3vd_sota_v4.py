"""Remote A100 evaluation: C3VD clinical v4, TUM/Bonn semantic masks, and official SOTA on v2 dev.

Strictly reads only v2 `dev` (16 seqs, incl. Track-C dev); `test_holdout` is never accessed.
Outputs are written to new files under `outputs/real_world_eval/` without overwriting v2 logs.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import evaluate_sequence_predictions, project_world_to_pixel
from egofreereg.eval.splits import assign_v2_split, config_hash, load_split_manifest
from egofreereg.geometry.se3 import pose_errors, se3_log
from egofreereg.methods.extended_sota import probe_all_sota, run_oareg_official_step
from egofreereg.methods.external_sota import run_cpd_step, run_ndp_step, run_spare_step
from egofreereg.methods.pipeline import (
    METHOD_CONFIGS,
    _extract_masked_3d_points_and_normals,
    run_method_on_sequence,
)
from egofreereg.methods.stage1_ego_decouple import StaticAnchorEgoDecoupler
from egofreereg.sim.benchmark_gen import apply_sensor_noise
from egofreereg.sim.extended_benchmarks import BONN_K_HR, TUM_FR3_K_HR, load_tum_or_bonn_segment
from egofreereg.sim.sequence_io import load_sequences
from scripts.run_real_world_validation import (
    C3VD_ROOT,
    EXT_REAL_ROOT,
    TUM_ROOT,
    _load_c3vd_real_segment,
    detect_motion_mask,
    detect_semantic_person_mask,
    draw_shaded_overlay,
    load_tum_segment,
)

OUT_DIR = ROOT / "outputs" / "real_world_eval"

STAGE1_VARIANTS = [
    ("static_camera", None),
    ("plain_vo", dict(use_static_masking=False, use_fb_check=False, use_orb_recovery=False, use_fisher_gate=False, use_keyframe_map=False)),
    ("stage1_no_fisher", dict(use_static_masking=True, use_fisher_gate=False, use_keyframe_map=True)),
    ("stage1_full", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True)),
    ("stage1_v3", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True)),
    ("stage1_v4", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True, use_true_fisher_damping=True, use_calibrated_cov=True, use_strict_recovery=True, cache_flow=True)),
    ("stage1_v4_no_fisher", dict(use_static_masking=True, use_fisher_gate=False, use_fb_check=True, use_orb_recovery=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True, use_true_fisher_damping=True, use_calibrated_cov=True, use_strict_recovery=True, cache_flow=True)),
]
COLORS = {
    "static_camera": (220, 62, 52),
    "plain_vo": (235, 148, 22),
    "stage1_no_fisher": (132, 92, 200),
    "stage1_full": (31, 90, 166),
    "stage1_v3": (14, 116, 144),
    "stage1_v4": (15, 118, 110),
    "stage1_v4_no_fisher": (161, 98, 7),
}


def _maha_med(T_est: np.ndarray, T_gt: np.ndarray, Sigmas: np.ndarray) -> float | None:
    vals = []
    for t in range(1, len(T_est)):
        xi = se3_log(torch.from_numpy(T_gt[t] @ np.linalg.inv(T_est[t])).double()).numpy()
        S = Sigmas[t] + np.eye(6, dtype=np.float64) * 1e-10
        try:
            m2 = float(xi.T @ np.linalg.solve(S, xi))
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(m2) and m2 >= 0.0:
            vals.append(float(np.sqrt(m2)))
    return round(float(np.median(vals)), 2) if vals else None


def _umeyama_se3(T_est: np.ndarray, T_gt: np.ndarray) -> float:
    P, Q = T_est[:, :3, 3].T, T_gt[:, :3, 3].T
    mp, mq = P.mean(1, keepdims=True), Q.mean(1, keepdims=True)
    Pc, Qc = P - mp, Q - mq
    U, _, Vt = np.linalg.svd((Pc @ Qc.T) / P.shape[1])
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return round(float(np.mean(np.linalg.norm(R @ P + (mq - R @ mp) - Q, axis=0) * 1000.0)), 2)


def _eval_pose_track(rgbs, depths, T_gt, T_ho, K, V_anc, masks, ransac_thresh, v_name, kw, min_z, save_png=None, rgbs_hr=None, K_hr=None, F_anc=None):
    t0 = time.perf_counter()
    T_len = len(rgbs)
    if kw is None:
        T_est = np.repeat(T_gt[0:1], T_len, axis=0)
        Sig = np.repeat((np.eye(6) * 1e-4)[None], T_len, axis=0)
        gated, rec_src = 0.0, {}
    else:
        use_m = masks if kw.get("use_static_masking", False) else None
        dec = StaticAnchorEgoDecoupler(ransac_thresh=ransac_thresh, **kw)
        out = dec.track_sequence(rgbs, depths, K, T0_init=T_gt[0], fg_candidate_masks=use_m)
        T_est = np.stack([r.T_cam_est for r in out])
        Sig = np.stack([r.Sigma_ego for r in out])
        gated = float(np.mean([r.degeneracy_gated for r in out[1:]]) * 100.0)
        rec_src = {}
        for r in out[1:]:
            s = getattr(r, "recovery_source", None) or "none"
            rec_src[s] = rec_src.get(s, 0) + 1
    dt = time.perf_counter() - t0
    ate, are, rpe, anc, hpx, app = [], [], [], [], [], []
    for t in range(T_len):
        te, re = pose_errors(T_est[t], T_gt[t])
        ate.append(te * 1000.0)
        are.append(re)
        if t > 0:
            rte, _ = pose_errors(np.linalg.inv(T_est[t - 1]) @ T_est[t], np.linalg.inv(T_gt[t - 1]) @ T_gt[t])
            rpe.append(rte * 1000.0)
        Te = T_gt[t] @ np.linalg.inv(T_est[t])
        Va = V_anc @ Te[:3, :3].T + Te[:3, 3][None, :]
        app.append(Va)
        anc.append(float(np.linalg.norm(Va - V_anc, axis=-1).mean() * 1000.0))
        pt = []
        for Tw in T_ho:
            ug, zg = project_world_to_pixel(V_anc, Tw, K)
            ua, _ = project_world_to_pixel(Va, Tw, K)
            ok = zg > min_z
            if ok.any():
                pt.append(float(np.linalg.norm(ua[ok] - ug[ok], axis=-1).mean()))
        if pt:
            hpx.append(float(np.mean(pt)))
    if save_png and rgbs_hr is not None and K_hr is not None and F_anc is not None:
        pan = draw_shaded_overlay(rgbs_hr[-1], V_anc, F_anc, T_gt[-1], K_hr, (248, 250, 252), alpha=0.38, outline_thick=3, min_z=min_z)
        pan = draw_shaded_overlay(pan, app[-1], F_anc, T_gt[-1], K_hr, COLORS[v_name], alpha=0.55, outline_thick=3, min_z=min_z)
        cv2.imwrite(str(save_png), cv2.cvtColor(pan, cv2.COLOR_RGB2BGR))
    sig_t = np.sqrt(np.maximum(np.trace(Sig[1:, :3, :3], axis1=1, axis2=2), 0.0)) * 1000.0
    return {
        "method": v_name,
        "cam_ate_mm": round(float(np.mean(ate)), 2),
        "cam_ate_rmse_mm": round(float(np.sqrt(np.mean(np.square(ate)))), 2),
        "cam_are_deg": round(float(np.mean(are)), 2),
        "cam_rpe_mm": round(float(np.mean(rpe)), 2),
        "se3_ate_mm": _umeyama_se3(T_est, T_gt),
        "anchor_disp_mm": round(float(np.mean(anc)), 2),
        "held_out_px": round(float(np.mean(hpx)), 2) if hpx else None,
        "maha_med": _maha_med(T_est, T_gt, Sig) if kw is not None else None,
        "sig_t_med_mm": round(float(np.median(sig_t)), 2) if kw is not None else None,
        "fisher_gated_pct": round(gated, 1),
        "recovery_sources": rec_src,
        "runtime_sec": round(dt, 3),
    }


def run_c3vd() -> None:
    rows = []
    for c_dir in sorted(d for d in C3VD_ROOT.iterdir() if d.is_dir() and (d / "pose.txt").exists()):
        for stride in (1, 2, 3):
            rgbs_a, hr_a, deps_a, poses_a, K, K_hr = _load_c3vd_real_segment(c_dir, num_frames=40, stride=stride)
            n_tr = min(28, len(rgbs_a) - 8)
            if n_tr < 12:
                continue
            rgbs, hr, deps, T_gt, T_ho = rgbs_a[:n_tr], hr_a[:n_tr], deps_a[:n_tr], poses_a[:n_tr], poses_a[n_tr:]
            T_len = len(rgbs)
            spec = np.zeros((T_len, rgbs.shape[1], rgbs.shape[2]), dtype=bool)
            for t in range(T_len):
                hsv = cv2.cvtColor(rgbs[t], cv2.COLOR_RGB2HSV)
                spec[t] = ((hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 45)) | (rgbs[t].max(axis=-1) <= 12)
            ys, xs = np.nonzero((~spec[0]) & (deps[0] > 0.015) & (deps[0] < 0.055))
            if len(xs) == 0:
                ys, xs = np.nonzero(deps[0] > 0.010)
            ua, va = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
            za = float(deps[0, va, ua])
            p_w = T_gt[0][:3, :3] @ np.array([(ua - K[0, 2]) * za / K[0, 0], (va - K[1, 2]) * za / K[1, 1], za]) + T_gt[0][:3, 3]
            sph = trimesh.creation.icosphere(subdivisions=2, radius=0.0045)
            V_anc, F_anc = np.asarray(sph.vertices, np.float64) + p_w[None, :], np.asarray(sph.faces, np.int64)
            plen = round(float(np.linalg.norm(np.diff(T_gt[:, :3, 3], axis=0), axis=-1).sum() * 1000.0), 2)
            rsum = round(float(sum(pose_errors(T_gt[i], T_gt[i + 1])[1] for i in range(T_len - 1))), 2)
            for vn, kw in STAGE1_VARIANTS:
                if stride >= 2 and vn in ("stage1_no_fisher", "stage1_v3"):
                    continue
                png = OUT_DIR / f"c3vd_v4_{c_dir.name}_s{stride}_{vn}.png" if (stride == 1 and vn in ("stage1_full", "stage1_v4")) else None
                rec = _eval_pose_track(rgbs, deps, T_gt, T_ho, K, V_anc, spec, 0.004, vn, kw, 0.004, png, hr, K_hr, F_anc)
                rec.update({"dataset": "C3VD_clinical", "sequence": c_dir.name, "stride": stride, "n_frames": T_len, "n_held_out": len(T_ho), "path_mm": plen, "rot_deg": rsum, "spec_cov_pct": round(float(spec.mean() * 100.0), 1)})
                rows.append(rec)
                print(f"[C3VD s={stride}] {c_dir.name:14s} | {vn:19s} | ATE={rec['cam_ate_mm']:5.2f} ARE={rec['cam_are_deg']:4.2f} HO={rec['held_out_px']} maha={rec['maha_med']} g={rec['fisher_gated_pct']:4.1f}% rec={rec['recovery_sources']}", flush=True)
    out_p = OUT_DIR / "c3vd_real_v4.json"
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {out_p}", flush=True)


def run_real_sem() -> None:
    rows = []
    jobs = []
    for d in sorted(EXT_REAL_ROOT.iterdir()) if EXT_REAL_ROOT.exists() else []:
        if d.is_dir() and (d / "groundtruth.txt").exists():
            K_hr = BONN_K_HR if "bonn" in d.name.lower() else TUM_FR3_K_HR
            tag = "Bonn_RGBD_Dynamic" if "bonn" in d.name.lower() else "TUM_walking_rpy"
            jobs.append((tag, d.name, d, K_hr))
    for d in sorted(TUM_ROOT.iterdir()) if TUM_ROOT.exists() else []:
        if d.is_dir() and (d / "groundtruth.txt").exists():
            jobs.append(("TUM_walking_xyz", d.name, d, TUM_FR3_K_HR))
    for tag, name, sdir, K_hr in jobs:
        if tag == "TUM_walking_xyz":
            rgbs_a, hr_a, deps_a, poses_a, K, K_hr_u, _ = load_tum_segment(sdir, num_frames=42)
            bun = {"rgb": rgbs_a, "rgb_hr": hr_a, "depth": deps_a, "T_cam_gt": poses_a, "K": K, "K_hr": K_hr_u}
        else:
            bun = load_tum_or_bonn_segment(sdir, num_frames=42, K_hr=K_hr, depth_scale=5000.0)
        n_tr = min(30, len(bun["rgb"]) - 6)
        rgbs, hr, deps, T_gt, T_ho, K = bun["rgb"][:n_tr], bun["rgb_hr"][:n_tr], bun["depth"][:n_tr], bun["T_cam_gt"][:n_tr], bun["T_cam_gt"][n_tr:], bun["K"]
        cache_p = OUT_DIR / f"semmask_{name}.npz"
        if cache_p.exists():
            c = np.load(cache_p)
            sem_m, mot_m, comb_m = c["sem_mask"], c["mot_mask"], c["comb_mask"]
        else:
            mot_m = detect_motion_mask(rgbs, deps)
            sem_m = detect_semantic_person_mask(hr, out_hw=(240, 320))
            comb_m = sem_m | mot_m
            np.savez_compressed(cache_p, sem_mask=sem_m, mot_mask=mot_m, comb_mask=comb_m, T_gt=T_gt, T_ho=T_ho, K=K)
        ys, xs = np.nonzero((~comb_m[0]) & (deps[0] > 0.7) & (deps[0] < 2.2))
        if len(xs) == 0:
            ys, xs = np.nonzero(deps[0] > 0.4)
        ua, va = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
        za = float(deps[0, va, ua])
        p_w = T_gt[0][:3, :3] @ np.array([(ua - K[0, 2]) * za / K[0, 0], (va - K[1, 2]) * za / K[1, 1], za]) + T_gt[0][:3, 3]
        sph = trimesh.creation.icosphere(subdivisions=2, radius=0.075)
        V_anc = np.asarray(sph.vertices, np.float64) + p_w[None, :]
        for mode, m_arr in (("none", None), ("motion", mot_m), ("semantic_comb", comb_m)):
            for vn, kw in STAGE1_VARIANTS:
                if mode == "none" and vn not in ("static_camera", "plain_vo", "stage1_full", "stage1_v4"):
                    continue
                if mode != "none" and vn in ("static_camera", "plain_vo", "stage1_no_fisher"):
                    continue
                rec = _eval_pose_track(rgbs, deps, T_gt, T_ho, K, V_anc, m_arr, 0.032, vn, kw, 0.1)
                rec.update({"dataset": tag, "sequence": name, "mask_mode": mode, "mask_cov_pct": round(float(m_arr.mean() * 100.0), 1) if m_arr is not None else 0.0})
                rows.append(rec)
                print(f"[REAL {mode:13s}] {name:26s} | {vn:19s} | cov={rec['mask_cov_pct']:4.1f}% ATE={rec['cam_ate_mm']:6.2f} SE3={rec['se3_ate_mm']:5.2f} ARE={rec['cam_are_deg']:4.2f} HO={rec['held_out_px']} maha={rec['maha_med']}", flush=True)
    out_p = OUT_DIR / "extended_real_sem_v4.json"
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {out_p}", flush=True)


def _run_custom_sota_on_seq(seq: dict, method_tag: str, device: str, n_steps: int = 80) -> dict:
    rgbs, depths, K, inst = seq["rgb"], seq["depth"], seq["K"], seq["instance_id"]
    T0_gt = seq["T_cam_gt"][0]
    T_len = len(rgbs)
    fg_masks = inst > 0
    rig_masks, def_masks = (inst == 1), (inst == 2)
    if method_tag.startswith("stage1v4_"):
        dec = StaticAnchorEgoDecoupler(
            use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True,
            use_sift_recovery=True, use_pose_consensus=True,
            use_true_fisher_damping=True, use_calibrated_cov=True,
            use_strict_recovery=True, cache_flow=False,
        )
        ego_res = dec.track_sequence(rgbs, depths, K, T0_init=T0_gt, fg_candidate_masks=fg_masks)
    else:
        dec = StaticAnchorEgoDecoupler(use_static_masking=False, use_fb_check=False, use_orb_recovery=False, use_fisher_gate=False, use_keyframe_map=False)
        ego_res = dec.track_sequence(rgbs, depths, K, T0_init=T0_gt, fg_candidate_masks=None)
    T_cam_est = np.stack([r.T_cam_est for r in ego_res], axis=0)
    Vr, Fr, Vd, Fd = seq["V_rig_canon"], seq["F_rig"], seq["V_def_canon"], seq["F_def"]
    Tr0 = seq["T_rig_world_gt"][0].copy()
    Td0 = np.eye(4, dtype=np.float64)
    Td0[:3, 3] = seq["V_def_world_gt"][0].mean(axis=0) - Vd.mean(axis=0)
    Vr_est = np.zeros((T_len, len(Vr), 3), dtype=np.float64)
    Vd_est = np.zeros((T_len, len(Vd), 3), dtype=np.float64)
    Vr_est[0] = Vr @ Tr0[:3, :3].T + Tr0[:3, 3][None, :]
    Vd_est[0] = Vd @ Td0[:3, :3].T + Td0[:3, 3][None, :]
    r_span = max(float(np.linalg.norm(Vr.max(0) - Vr.min(0))), 0.012)
    d_span = max(float(np.linalg.norm(Vd.max(0) - Vd.min(0))), 0.012)
    for t in range(1, T_len):
        obs_r, nrm_r = _extract_masked_3d_points_and_normals(depths[t], rig_masks[t], K, T_cam_est[t], max_pts=1800, seed=100 + 2 * t)
        obs_d, nrm_d = _extract_masked_3d_points_and_normals(depths[t], def_masks[t], K, T_cam_est[t], max_pts=1800, seed=100 + 2 * t + 1)
        if "oareg" in method_tag:
            Vr_est[t] = run_oareg_official_step(Vr_est[t - 1], obs_r, r_span, device=device, n_steps=n_steps, max_pts=1024, seed=20260000 + 2 * t)
            Vd_est[t] = run_oareg_official_step(Vd_est[t - 1], obs_d, d_span, device=device, n_steps=n_steps, max_pts=1024, seed=20260000 + 2 * t + 1)
        elif "ndp" in method_tag:
            Vr_est[t] = run_ndp_step(Vr_est[t - 1], obs_r, r_span, device=device, seed=20260000 + 2 * t)
            Vd_est[t] = run_ndp_step(Vd_est[t - 1], obs_d, d_span, device=device, seed=20260000 + 2 * t + 1)
        elif "cpd" in method_tag:
            Vr_est[t] = run_cpd_step(Vr_est[t - 1], obs_r, r_span, seed=20260000 + 2 * t)
            Vd_est[t] = run_cpd_step(Vd_est[t - 1], obs_d, d_span, seed=20260000 + 2 * t + 1)
        else:
            Vr_est[t] = run_spare_step(Vr_est[t - 1], Fr, obs_r, nrm_r, r_span, omp_threads=2)
            Vd_est[t] = run_spare_step(Vd_est[t - 1], Fd, obs_d, nrm_d, d_span, omp_threads=2)
    # Record zero/one router flags consistently; note SOTA solvers always warp both targets.
    return {"T_cam_est": T_cam_est, "V_rig_world_est": Vr_est, "V_def_world_est": Vd_est, "rig_classified_rigid": np.zeros(T_len, bool), "def_classified_deform": np.ones(T_len, bool)}


def run_sota_dev(noise: str, methods_csv: str, max_seqs: int, n_steps: int, out_name: str = "", skip_tracks: str = "") -> None:
    manifest = load_split_manifest(ROOT / "configs" / "benchmark_splits_v3.json")
    scenarios = load_sequences(ROOT / "outputs" / "sequences" / "benchmark_v2.npz")
    noise_map = {"clean": (0.0, 0.0, 0), "mid": (0.005, 0.02, 1)}
    sig, drop, jit = noise_map[noise]
    skip_set = {s.strip() for s in skip_tracks.split(",") if s.strip()}
    dev_scs = []
    for i, sc in enumerate(scenarios):
        if assign_v2_split(sc["scene_id"], manifest) != "dev":
            continue
        if sc["track"] in skip_set:
            continue
        if sig > 0 or drop > 0 or jit > 0:
            sc = {**sc, "seq": apply_sensor_noise(sc["seq"], depth_rel_sigma=sig, dropout=drop, mask_jitter_px=jit, seed=7000 + i)}
        dev_scs.append(sc)
    if max_seqs > 0:
        dev_scs = dev_scs[:max_seqs]
    methods = [m.strip() for m in methods_csv.split(",") if m.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_jsonl = OUT_DIR / (out_name if out_name else f"sota_dev_{noise}_v4.jsonl")
    done = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["track"], r["scene_id"], r["ego_level"], r["method"]))
    with out_jsonl.open("a", encoding="utf-8") as f:
        for idx, sc in enumerate(dev_scs):
            for m in methods:
                k = (sc["track"], sc["scene_id"], sc["ego_level"], m)
                if k in done:
                    continue
                t0 = time.perf_counter()
                if m in METHOD_CONFIGS:
                    pred = run_method_on_sequence(sc["seq"], m, device=dev)
                    ch = config_hash(METHOD_CONFIGS[m])
                else:
                    pred = _run_custom_sota_on_seq(sc["seq"], m, device=dev, n_steps=n_steps)
                    ch = f"custom_steps{n_steps}"
                dt = time.perf_counter() - t0
                met = evaluate_sequence_predictions(sc["seq"], pred)
                rec = {
                    "track": sc["track"], "scene_id": sc["scene_id"], "ego_level": sc["ego_level"],
                    "twin_mode": sc["twin_mode"], "split": "dev", "sensor_noise": noise,
                    "method": m, "config_hash": ch, "runtime_sec": round(dt, 3),
                    "fps": round(int(sc["seq"]["rgb"].shape[0]) / max(dt, 1e-6), 3),
                    **met,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[DEV-{noise} {idx+1}/{len(dev_scs)}] {sc['track'][:6]} | {sc['scene_id'][:24]:24s} {sc['ego_level'][:8]} | {m:28s} | ATE={rec['cam_ate_mm']:6.2f} ADD={rec['rig_world_add_mm']:6.2f} EPE={rec['def_epe_all_mm']:8.2f} Spur={rec['rig_spurious_deform_mm']:5.2f} Rtr={rec['router_acc_pct']:5.1f}% | {dt:5.1f}s", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["probe", "c3vd", "real_sem", "sota_dev"])
    ap.add_argument("--noise", default="clean", choices=["clean", "mid"])
    ap.add_argument("--methods", default="egofreereg_full,egofreereg_s1s2s3v4,stage1v4_plus_spare,oareg_official_plainvo,stage1v4_plus_oareg_official")
    ap.add_argument("--max_seqs", type=int, default=0)
    ap.add_argument("--oareg_steps", type=int, default=80)
    ap.add_argument("--out_name", default="")
    ap.add_argument("--skip_tracks", default="")
    args = ap.parse_args()
    if args.part == "probe":
        print(json.dumps(probe_all_sota(), indent=2))
    elif args.part == "c3vd":
        run_c3vd()
    elif args.part == "real_sem":
        run_real_sem()
    elif args.part == "sota_dev":
        run_sota_dev(args.noise, args.methods, args.max_seqs, args.oareg_steps, args.out_name, args.skip_tracks)


if __name__ == "__main__":
    main()
