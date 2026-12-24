"""Local real-world RGB-D validation for Stage-1 v4 on TUM (walking_xyz, walking_rpy) and Bonn (balloon).

Reuses saved server semantic person masks for TUM walking_xyz seg1/seg2 (verified pose_diff == 0.0
and RGB MAE == 0.0), and evaluates unsupervised homography-residual motion masks plus unmasked
tracking on TUM walking_rpy and Bonn balloon (no torchvision/DeepLabV3 required locally).
No 3D deformable GT exists on these sequences, so only ground-truth-verifiable camera pose,
virtual static-anchor stability, held-out view reprojection, and covariance calibration are reported.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import project_world_to_pixel
from egofreereg.geometry.se3 import pose_errors, se3_log
from egofreereg.methods.stage1_ego_decouple import StaticAnchorEgoDecoupler
from egofreereg.sim.extended_benchmarks import BONN_K_HR, TUM_FR3_K_HR, load_tum_or_bonn_segment
from scripts.run_real_world_validation import detect_motion_mask

import torch
import trimesh


VARIANTS = [
    ("static_camera", None, "none"),
    ("plain_vo", dict(use_static_masking=False, use_fb_check=False, use_orb_recovery=False, use_fisher_gate=False, use_keyframe_map=False), "none"),
    ("stage1_full", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True), "auto"),
    ("stage1_v3", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True), "auto"),
    ("stage1_v4", dict(use_static_masking=True, use_fisher_gate=True, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True, use_true_fisher_damping=True, use_calibrated_cov=True, use_strict_recovery=True, cache_flow=True), "auto"),
    ("stage1_v4_no_fisher", dict(use_static_masking=True, use_fisher_gate=False, use_keyframe_map=True, use_sift_recovery=True, use_pose_consensus=True, use_true_fisher_damping=True, use_calibrated_cov=True, use_strict_recovery=True, cache_flow=True), "auto"),
]


def _maha_errors(T_est: np.ndarray, T_gt: np.ndarray, Sigmas: np.ndarray) -> list[float]:
    vals = []
    for t in range(1, len(T_est)):
        dT = T_gt[t] @ np.linalg.inv(T_est[t])
        xi = se3_log(torch.from_numpy(dT).to(torch.float64)).numpy()
        # Position + rotation Mahalanobis norm against propagated 6x6 covariance
        S = Sigmas[t] + np.eye(6, dtype=np.float64) * 1e-10
        try:
            m2 = float(xi.T @ np.linalg.solve(S, xi))
        except np.linalg.LinAlgError:
            m2 = float("nan")
        if np.isfinite(m2) and m2 >= 0.0:
            vals.append(float(np.sqrt(m2)))
    return vals


def _make_virtual_anchor(depth0: np.ndarray, mask0: np.ndarray, K: np.ndarray, T0: np.ndarray):
    ys, xs = np.nonzero((~mask0) & (depth0 > 0.7) & (depth0 < 2.2))
    if len(xs) == 0:
        ys, xs = np.nonzero(depth0 > 0.4)
    ua, va = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
    za = float(depth0[va, ua])
    p_c = np.array([(ua - K[0, 2]) * za / K[0, 0], (va - K[1, 2]) * za / K[1, 1], za], dtype=np.float64)
    p_w = T0[:3, :3] @ p_c + T0[:3, 3]
    sph = trimesh.creation.icosphere(subdivisions=2, radius=0.075)
    return np.asarray(sph.vertices, dtype=np.float64) + p_w[None, :], np.asarray(sph.faces, dtype=np.int64)


def _eval_segment(
    dataset_tag: str,
    seq_name: str,
    rgbs: np.ndarray,
    depths: np.ndarray,
    T_gt: np.ndarray,
    T_held_out: np.ndarray,
    K: np.ndarray,
    stamps: np.ndarray,
    mask_dict: dict[str, np.ndarray],
    V_anchor_w: np.ndarray,
    variants: list[tuple[str, dict | None, str]],
) -> list[dict]:
    T_len = len(rgbs)
    cam_pos = T_gt[:, :3, 3]
    step_rot = [pose_errors(T_gt[i], T_gt[i + 1])[1] for i in range(T_len - 1)]
    base_stats = {
        "num_tracked_frames": int(T_len),
        "num_held_out_views": int(len(T_held_out)),
        "duration_s": round(float(stamps[-1] - stamps[0]), 3),
        "cam_path_length_mm": round(float(np.linalg.norm(np.diff(cam_pos, axis=0), axis=-1).sum() * 1000.0), 1),
        "cam_rot_total_deg": round(float(np.sum(step_rot)), 1),
        "valid_depth_pct_mean": round(float((depths > 0).mean() * 100.0), 1),
    }
    rows = []
    for v_name, dec_kwargs, mask_mode in variants:
        t0 = time.perf_counter()
        if dec_kwargs is None:
            T_est = np.repeat(T_gt[0:1], T_len, axis=0)
            Sigmas = np.repeat((np.eye(6, dtype=np.float64) * 1e-4)[None], T_len, axis=0)
            gated_pct = 0.0
            rec_counts: dict[str, int] = {}
        else:
            dec = StaticAnchorEgoDecoupler(**dec_kwargs)
            use_m = None if mask_mode == "none" else mask_dict.get(mask_mode)
            ego_out = dec.track_sequence(rgbs, depths, K, T0_init=T_gt[0], fg_candidate_masks=use_m)
            T_est = np.stack([r.T_cam_est for r in ego_out], axis=0)
            Sigmas = np.stack([r.Sigma_ego for r in ego_out], axis=0)
            gated_pct = float(np.mean([r.degeneracy_gated for r in ego_out[1:]]) * 100.0)
            rec_counts = {}
            for r in ego_out[1:]:
                src = getattr(r, "recovery_source", None) or "none"
                rec_counts[src] = rec_counts.get(src, 0) + 1
        elapsed = time.perf_counter() - t0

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
        maha = _maha_errors(T_est, T_gt, Sigmas) if dec_kwargs is not None else []
        sig_t_mm = np.sqrt(np.maximum(np.trace(Sigmas[1:, :3, :3], axis1=1, axis2=2), 0.0)) * 1000.0
        rec = {
            "dataset": dataset_tag,
            "sequence": seq_name,
            "mask_mode": mask_mode,
            "method": v_name,
            "cam_ate_mm": round(float(np.mean(ate)), 2),
            "cam_ate_rmse_mm": round(float(np.sqrt(np.mean(np.square(ate)))), 2),
            "cam_ate_final_mm": round(float(ate[-1]), 2),
            "cam_are_deg": round(float(np.mean(are)), 2),
            "cam_rpe_mm_per_frame": round(float(np.mean(rpe)), 2),
            "anchor_displacement_mm": round(float(np.mean(anchor_err)), 2),
            "held_out_view_px": round(float(np.mean(held_px)), 2) if held_px else None,
            "anchor_jitter_mm": round(float(np.linalg.norm(acc, axis=-1).mean() * 1000.0), 2),
            "maha_med": round(float(np.median(maha)), 2) if maha else None,
            "sig_t_med_mm": round(float(np.median(sig_t_mm)), 2),
            "fisher_gated_pct": round(gated_pct, 1),
            "recovery_sources": rec_counts,
            "runtime_sec": round(elapsed, 3),
            "fps": round(T_len / max(elapsed, 1e-6), 2),
            "mask_cov_pct": round(float(mask_dict[mask_mode].mean() * 100.0), 1) if mask_mode in mask_dict else 0.0,
            **base_stats,
        }
        rows.append(rec)
        print(
            f"[{dataset_tag:14s}] {seq_name:24s} | {mask_mode:8s} | {v_name:19s} | "
            f"ATE={rec['cam_ate_mm']:6.2f} ARE={rec['cam_are_deg']:4.2f} RPE={rec['cam_rpe_mm_per_frame']:5.2f} | "
            f"HO={str(rec['held_out_view_px']):>5s}px | maha={str(rec['maha_med']):>6s} | g={rec['fisher_gated_pct']:4.1f}% | {rec['runtime_sec']:4.2f}s",
            flush=True,
        )
    return rows


def _load_tum_xyz_bundle_aligned(bundle_path: Path, raw_dir: Path):
    b = np.load(bundle_path, allow_pickle=True)
    b_raw = load_tum_or_bonn_segment(raw_dir, num_frames=900, K_hr=TUM_FR3_K_HR, depth_scale=5000.0)
    idxs = []
    for t in range(len(b["T_gt"])):
        dp = np.linalg.norm(b_raw["T_cam_gt"][:, :3, 3] - b["T_gt"][t:t + 1, :3, 3], axis=-1)
        if t == 0:
            # Tie-break frame 0 by exact RGB match against first 5 frames
            cands = np.nonzero(dp < 1e-5)[0]
            if len(cands) > 1:
                best = min(cands, key=lambda i: float(np.mean(np.abs(b_raw["rgb_hr"][i].astype(float) - b["rgbs_hr"][0].astype(float)))))
                idxs.append(int(best))
                continue
        idxs.append(int(np.argmin(dp)))
    rgbs = b_raw["rgb"][idxs]
    depths = b_raw["depth"][idxs]
    T_gt = b["T_gt"]
    T_ho = b["T_held_out"]
    K = b["K"]
    stamps = b_raw["timestamps"][idxs]
    pose_err = float(np.max(np.abs(b_raw["T_cam_gt"][idxs] - T_gt)))
    rgb_err = float(np.mean(np.abs(b_raw["rgb_hr"][idxs].astype(float) - b["rgbs_hr"].astype(float))))
    assert pose_err < 1e-6, f"Pose mismatch {pose_err}"
    assert rgb_err < 1e-3, f"RGB mismatch {rgb_err}"
    return rgbs, depths, T_gt, T_ho, K, stamps, b["semantic_masks"], b["motion_masks"], b["V_anchor_w"]


def main() -> None:
    out_dir = ROOT / "outputs" / "real_world_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, list[dict]] = {"tum_xyz_replay": [], "tum_rpy": [], "bonn_balloon": []}

    # 1. TUM walking_xyz seg1 & seg2 (exact replay of server masks)
    tum_xyz_raw = ROOT / "data" / "_extracted" / "tum_xyz" / "rgbd_dataset_freiburg3_walking_xyz"
    for seg in ("tum_seg1", "tum_seg2"):
        rgbs, depths, T_gt, T_ho, K, stamps, sem_m, mot_m, V_anc = _load_tum_xyz_bundle_aligned(
            out_dir / f"{seg}_bundle.npz", tum_xyz_raw
        )
        md = {"semantic": sem_m, "motion": mot_m}
        for mode in ("none", "motion", "semantic"):
            vlist = []
            for vn, kw, _ in VARIANTS:
                if mode == "none" and vn in ("static_camera", "plain_vo", "stage1_full", "stage1_v4"):
                    vlist.append((vn, kw, "none"))
                elif mode in ("motion", "semantic") and vn in ("stage1_full", "stage1_v3", "stage1_v4", "stage1_v4_no_fisher"):
                    vlist.append((vn, kw, mode))
            all_results["tum_xyz_replay"].extend(
                _eval_segment("TUM_xyz", seg, rgbs, depths, T_gt, T_ho, K, stamps, md, V_anc, vlist)
            )

    # 2. TUM walking_rpy (pre-sliced seg1/seg2 + peak-rotation 30f window from raw)
    tum_rpy_raw = ROOT / "data" / "_extracted" / "tum_rpy" / "rgbd_dataset_freiburg3_walking_rpy"
    rpy_jobs = [
        ("rpy_seg1", load_tum_or_bonn_segment(ROOT / "data" / "_real_upload_stage" / "tum_walking_rpy_seg1", 42, TUM_FR3_K_HR)),
        ("rpy_seg2", load_tum_or_bonn_segment(ROOT / "data" / "_real_upload_stage" / "tum_walking_rpy_seg2", 42, TUM_FR3_K_HR)),
    ]
    raw_rpy = load_tum_or_bonn_segment(tum_rpy_raw, 300, TUM_FR3_K_HR)
    rpy_jobs.append(("rpy_peakrot_f180", {k: v[180:222] for k, v in raw_rpy.items() if k not in ("K", "K_hr")} | {"K": raw_rpy["K"], "K_hr": raw_rpy["K_hr"]}))
    for name, bun in rpy_jobs:
        rgbs, depths, T_gt, T_ho, K, stamps = bun["rgb"][:30], bun["depth"][:30], bun["T_cam_gt"][:30], bun["T_cam_gt"][30:], bun["K"], bun["timestamps"][:30]
        mot_m = detect_motion_mask(rgbs, depths)
        V_anc, _ = _make_virtual_anchor(depths[0], mot_m[0], K, T_gt[0])
        md = {"motion": mot_m}
        for mode in ("none", "motion"):
            vlist = [(vn, kw, "none") for vn, kw, _ in VARIANTS if mode == "none" and vn in ("static_camera", "plain_vo", "stage1_full", "stage1_v4")]
            if mode == "motion":
                vlist = [(vn, kw, "motion") for vn, kw, _ in VARIANTS if vn in ("stage1_full", "stage1_v3", "stage1_v4", "stage1_v4_no_fisher")]
            all_results["tum_rpy"].extend(
                _eval_segment("TUM_rpy", name, rgbs, depths, T_gt, T_ho, K, stamps, md, V_anc, vlist)
            )

    # 3. Bonn balloon (pre-sliced seg1/seg2 + peak-motion 30f window from raw)
    bonn_raw_dir = ROOT / "data" / "_extracted" / "bonn_balloon" / "rgbd_bonn_balloon"
    bonn_jobs = [
        ("bonn_seg1", load_tum_or_bonn_segment(ROOT / "data" / "_real_upload_stage" / "bonn_balloon_seg1", 42, BONN_K_HR)),
        ("bonn_seg2", load_tum_or_bonn_segment(ROOT / "data" / "_real_upload_stage" / "bonn_balloon_seg2", 42, BONN_K_HR)),
    ]
    raw_bonn = load_tum_or_bonn_segment(bonn_raw_dir, 360, BONN_K_HR)
    bonn_jobs.append(("bonn_peakrot_f270", {k: v[270:312] for k, v in raw_bonn.items() if k not in ("K", "K_hr")} | {"K": raw_bonn["K"], "K_hr": raw_bonn["K_hr"]}))
    for name, bun in bonn_jobs:
        rgbs, depths, T_gt, T_ho, K, stamps = bun["rgb"][:30], bun["depth"][:30], bun["T_cam_gt"][:30], bun["T_cam_gt"][30:], bun["K"], bun["timestamps"][:30]
        mot_m = detect_motion_mask(rgbs, depths)
        V_anc, _ = _make_virtual_anchor(depths[0], mot_m[0], K, T_gt[0])
        md = {"motion": mot_m}
        for mode in ("none", "motion"):
            vlist = [(vn, kw, "none") for vn, kw, _ in VARIANTS if mode == "none" and vn in ("static_camera", "plain_vo", "stage1_full", "stage1_v4")]
            if mode == "motion":
                vlist = [(vn, kw, "motion") for vn, kw, _ in VARIANTS if vn in ("stage1_full", "stage1_v3", "stage1_v4", "stage1_v4_no_fisher")]
            all_results["bonn_balloon"].extend(
                _eval_segment("Bonn_balloon", name, rgbs, depths, T_gt, T_ho, K, stamps, md, V_anc, vlist)
            )

    out_json = out_dir / "real_world_v4_local.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
