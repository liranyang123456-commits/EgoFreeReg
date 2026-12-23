"""Statistics shared by the table, figure and number generators of the manuscript.

Everything the paper reports is computed here from `outputs/benchmark_suite_v2/all_runs.jsonl`,
`outputs/benchmark_suite_v2/scenarios.json` and `outputs/real_world_eval/real_world_summary.json`.

A number is addressed by a key  `<subset>:<method>:<metric>:<stat>[:<decimals>]`, for example
`A:full:add:mean` (mean rigid world error of the full method on Track-A) or `A:vo:add:red`
(reduction of that mean achieved by the full method relative to the plain-odometry reference, in percent).
`resolve_key` turns a key into the formatted string that is written to `paper/generated/numbers.tex`.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RUNS_PATH = ROOT / "outputs" / "benchmark_suite_v2" / "all_runs.jsonl"
SCEN_PATH = ROOT / "outputs" / "benchmark_suite_v2" / "scenarios.json"
REAL_PATH = ROOT / "outputs" / "real_world_eval" / "real_world_summary.json"
NOISY_PATH = ROOT / "outputs" / "benchmark_suite_noisy_v2" / "all_runs.jsonl"
TIMING_PATH = ROOT / "outputs" / "benchmark_timing" / "all_runs.jsonl"
SWEEP_PATH = ROOT / "outputs" / "deformation_sweep" / "all_runs.jsonl"

# short key -> (logged method name, label used in tables and figures)
METHODS = {
    "cam": ("cam_centric_rigid_track", "CamFrame-Rigid"),
    "ed": ("no_ego_ed_nrr", "CamFrame-Poly"),
    "vo": ("naive_vo_icp_polyrigid", "PlainVO-Poly"),
    "mlp": ("oareg_neural_nrr", "PlainVO-MLP"),
    "cpd": ("cpd_tpami10", r"CPD~\cite{myronenko2010cpd}"),
    "ndp": ("ndp_neurips22", r"NDP~\cite{li2022ndp}"),
    "spare": ("spare_tpami25", r"SPARE~\cite{yao2025spare}"),
    "s1spare": ("stage1_plus_spare", r"Stage~1 + SPARE~\cite{yao2025spare}"),
    "nomask": ("egofreereg_no_mask", "w/o masking"),
    "nofb": ("egofreereg_no_fb", "w/o FB test"),
    "noorb": ("egofreereg_no_orb", "w/o ORB recovery"),
    "nofisher": ("egofreereg_no_fisher", "w/o observability gate"),
    "nomap": ("egofreereg_no_map", "w/o static map"),
    "allnrr": ("egofreereg_no_router_all_nrr", "w/o router (all Branch B)"),
    "allrigid": ("egofreereg_no_router_all_rigid", "w/o router (all Branch A)"),
    "noanchor": ("egofreereg_no_anchor", "w/o anchor ($a{=}0$)"),
    "hard": ("egofreereg_hard_anchor", "hard anchor ($a{=}1800$)"),
    "nocov": ("egofreereg_no_cov", "w/o covariance"),
    "keep": ("egofreereg_shape_memory", "w/o shape memory"),
    "full": ("egofreereg_full", "EgoFreeReg"),
    "mono": ("egofreereg_mono_da2", "EgoFreeReg-Mono"),
    "a005": ("egofreereg_fixed_a_0p05", "$a{=}0.05$"),
    "a02": ("egofreereg_fixed_a_0p2", "$a{=}0.2$"),
    "a08": ("egofreereg_fixed_a_0p8", "$a{=}0.8$"),
    "a32": ("egofreereg_fixed_a_3p2", "$a{=}3.2$"),
    "a128": ("egofreereg_fixed_a_12p8", "$a{=}12.8$"),
}
REFERENCE_KEYS = ["cam", "ed", "vo", "mlp"]
SOTA_KEYS = ["cpd", "ndp", "spare", "s1spare"]
ALL_BASELINE_KEYS = REFERENCE_KEYS + SOTA_KEYS
STAGE1_ABLATIONS = ["nomask", "nofb", "noorb", "nofisher", "nomap"]
OTHER_ABLATIONS = ["allnrr", "allrigid", "noanchor", "hard", "nocov"]
SWEEP = [("a005", 0.05), ("a02", 0.2), ("a08", 0.8), ("a32", 3.2), ("a128", 12.8)]

METRICS = {
    "ate": "cam_ate_mm", "atermse": "cam_ate_rmse_mm", "are": "cam_are_deg", "rpe": "cam_rpe_mm",
    "add": "rig_world_add_mm", "epe": "def_epe_all_mm", "epevis": "def_epe_vis_mm", "epeocc": "def_epe_occ_mm",
    "egorig": "rig_ego_overlay_px", "fvrig": "rig_freeview_overlay_px",
    "egodef": "def_ego_overlay_px", "fvdef": "def_freeview_overlay_px",
    "spur": "rig_spurious_deform_mm", "statwarp": "def_spurious_static_mm",
    "jitrig": "ar_swimming_jitter_rig_mm", "jitdef": "ar_swimming_jitter_def_mm",
    "router": "router_acc_pct", "fps": "fps", "rt": "runtime_sec",
    "sigma": "diag_sigma_ego_trans_mm_median", "sigmamax": "diag_sigma_ego_trans_mm_max",
    "gate": "diag_fisher_gate_rate_pct", "astar": "diag_a_star_def_mean",
    "bfrig": "diag_branch_b_frames_rig", "bfdef": "diag_branch_b_frames_def",   # frames (of 17) registered by Branch B
}
# floors used only for paired log-ratios (a ratio is undefined when an error is exactly zero)
RATIO_FLOOR = {"ate": 0.1, "add": 0.05, "epe": 0.05, "fvrig": 0.01, "fvdef": 0.01, "egorig": 0.01, "egodef": 0.01,
               "spur": 0.01, "statwarp": 0.01, "jitrig": 0.05, "jitdef": 0.05}

TRACK_NAMES = {
    "A": "TrackA_General_AR",
    "CF": "TrackA_Counterfactual",
    "B": "TrackB_Surgical_AR",
    "C": "TrackC_Medical_LargeDeform",
}
LEVELS = {"L0": "L0_static", "L1": "L1_smooth_orbit", "L2": "L2_agile_zoom_sparse", "L3": "L3_rapid_headturn_jitter"}


def _seq_key(r: dict) -> tuple:
    return (r["track"], r["scene_id"], r["ego_level"], r["twin_mode"])


@lru_cache(maxsize=4)
def load_runs(path: str = str(RUNS_PATH)) -> dict:
    """Return {method_name: {sequence_key: record}}."""
    table: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            table.setdefault(r["method"], {})[_seq_key(r)] = r
    return table


@lru_cache(maxsize=1)
def load_scenarios() -> list[dict]:
    return json.loads(SCEN_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_real() -> list[dict]:
    return json.loads(REAL_PATH.read_text(encoding="utf-8"))["tum_rgbd_dynamic"]


@lru_cache(maxsize=1)
def load_c3vd_real() -> list[dict]:
    return json.loads(REAL_PATH.read_text(encoding="utf-8")).get("c3vd_clinical_colonoscopy", [])


@lru_cache(maxsize=1)
def load_sweep() -> list[dict]:
    return [json.loads(line) for line in SWEEP_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def sweep_values(setting: str, method: str, gain: float, field: str = "def_epe_all_mm") -> np.ndarray:
    """Per-scene values of the deformation-amplitude sweep (setting: 'deform_only' or 'coupled_full')."""
    name = METHODS[method][0]
    recs = [r for r in load_sweep() if r["twin_mode"] == setting and r["method"] == name and abs(r["deform_gain"] - gain) < 1e-9]
    return np.array([r[field] for r in sorted(recs, key=lambda r: r["scene_id"])], dtype=np.float64)


def sweep_gains() -> list[float]:
    return sorted({r["deform_gain"] for r in load_sweep()})


QUAL_DIR = ROOT / "outputs" / "qualitative"
QUAL_TAGS = {"L1": "TrackA_scene0707_00_L1", "L2": "TrackA_scene0707_00_L2", "L3": "TrackA_scene0707_00_L3",
             "B1": "TrackB_c3vd_desc_t4_a_down_L1"}


@lru_cache(maxsize=8)
def qual_motion_stats(tag: str) -> dict:
    """Ground-truth image motion between consecutive frames of an exported sequence (px at 320x240).

    overlap_*: share of static pixels of frame t-1 that project into frame t; bgflow_*: displacement of those
    pixels (median per frame pair, then mean / max over pairs); defmotion_* / rigmotion_*: mean displacement of the
    projected target vertices (mean / max over pairs).
    """
    d = np.load(QUAL_DIR / f"{QUAL_TAGS[tag]}.npz", allow_pickle=True)
    K, T, D, inst = d["K"], d["T_cam_gt"], d["ego_depth"].astype(np.float64), d["ego_inst"]
    H, W = D.shape[1:]
    ys, xs = np.mgrid[0:H, 0:W]

    def proj(V, Tc):
        Ti = np.linalg.inv(Tc)
        C = V @ Ti[:3, :3].T + Ti[:3, 3]
        return np.stack([K[0, 0] * C[:, 0] / C[:, 2] + K[0, 2], K[1, 1] * C[:, 1] / C[:, 2] + K[1, 2]], axis=1), C[:, 2]

    overlap, bgflow, motion = [], [], {"def": [], "rig": []}
    rot = []
    for t in range(1, len(T)):
        dR = T[t - 1][:3, :3].T @ T[t][:3, :3]                      # camera rotation between consecutive frames
        rot.append(float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))))
        m = (D[t - 1] > 0) & (inst[t - 1] == 0)
        z = D[t - 1][m]
        P = np.stack([(xs[m] - K[0, 2]) * z / K[0, 0], (ys[m] - K[1, 2]) * z / K[1, 1], z], axis=1)
        uv, zc = proj(P @ T[t - 1][:3, :3].T + T[t - 1][:3, 3], T[t])
        inside = (zc > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        overlap.append(100.0 * inside.mean())
        bgflow.append(float(np.median(np.hypot(uv[inside, 0] - xs[m][inside], uv[inside, 1] - ys[m][inside]))))
        for key in ("def", "rig"):
            a, _ = proj(d[f"V_{key}_gt"][t - 1], T[t - 1])
            b, _ = proj(d[f"V_{key}_gt"][t], T[t])
            motion[key].append(float(np.linalg.norm(b - a, axis=1).mean()))
    return {"overlap_mean": float(np.mean(overlap)), "overlap_min": float(np.min(overlap)),
            "bgflow_mean": float(np.mean(bgflow)), "bgflow_max": float(np.max(bgflow)),
            "rotmean": float(np.mean(rot)), "rotmax": float(np.max(rot)),          # degrees per frame
            "defmotion_mean": float(np.mean(motion["def"])), "defmotion_max": float(np.max(motion["def"])),
            "rigmotion_mean": float(np.mean(motion["rig"])), "rigmotion_max": float(np.max(motion["rig"]))}


def subset_filter(subset: str):
    """Predicate over sequence keys for a subset code (A, A.L2, CF, CF.ego, CFS, B, B.L1, ALL)."""
    if subset == "ALL":
        return lambda k: True
    if subset == "CFS":   # counterfactual twins in which the deformable asset is stationary
        return lambda k: k[0] == TRACK_NAMES["CF"] and k[3] in ("ego_only", "rigid_only")
    head, _, tail = subset.partition(".")
    track = TRACK_NAMES[head]
    if not tail:
        return lambda k: k[0] == track
    if tail in LEVELS:
        return lambda k: k[0] == track and k[2] == LEVELS[tail]
    twin = {"ego": "ego_only", "rigid": "rigid_only", "deform": "deform_only"}[tail]
    return lambda k: k[0] == track and k[3] == twin


def sequences(subset: str, path: str = str(RUNS_PATH)) -> list[tuple]:
    runs = load_runs(path)
    keys = sorted(runs[METHODS["full"][0]].keys())
    f = subset_filter(subset)
    return [k for k in keys if f(k)]


def values(subset: str, method: str, metric: str, path: str = str(RUNS_PATH)) -> np.ndarray:
    """Per-sequence values (NaN where the metric is undefined), in a fixed sequence order."""
    runs = load_runs(path)
    name = METHODS[method][0]
    out = []
    for k in sequences(subset, path):
        r = runs.get(name, {}).get(k)
        v = None if r is None else r.get(METRICS[metric])
        out.append(np.nan if v is None else float(v))
    return np.array(out, dtype=np.float64)


def paired(subset: str, method: str, metric: str, ref: str = "full", path: str = str(RUNS_PATH)):
    a, b = values(subset, method, metric, path), values(subset, ref, metric, path)
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def wilcoxon_p(subset: str, method: str, metric: str, ref: str = "full", path: str = str(RUNS_PATH)) -> float:
    """Two-sided paired Wilcoxon signed-rank test of `method` against `ref`. NaN if all differences are zero."""
    a, b = paired(subset, method, metric, ref, path)
    if len(a) < 2 or np.allclose(a, b):
        return float("nan")
    return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def geo_ratio(subset: str, method: str, metric: str, ref: str = "full", n_boot: int = 10000, seed: int = 0,
              path: str = str(RUNS_PATH)) -> tuple[float, float, float, int, int]:
    """Geometric mean of the paired ratio method/ref with a 95% bootstrap interval over sequences.

    Returns (ratio, lo, hi, number of sequences where ref is strictly better, number of sequences).
    """
    a, b = paired(subset, method, metric, ref, path)
    fl = RATIO_FLOOR.get(metric, 1e-6)
    lr = np.log(np.maximum(a, fl) / np.maximum(b, fl))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(lr), size=(n_boot, len(lr)))
    boots = np.exp(lr[idx].mean(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.exp(lr.mean())), float(lo), float(hi), int((b < a - 1e-9).sum()), int(len(a))


def ratio_of_means(subset: str, method: str, target: str = "rig", path: str = str(RUNS_PATH)) -> float:
    fv = values(subset, method, "fv" + target, path)
    ego = values(subset, method, "ego" + target, path)
    return float(np.nanmean(fv) / np.nanmean(ego))


def median_ratio(subset: str, method: str, target: str = "rig", path: str = str(RUNS_PATH)) -> float:
    """Median over sequences of witness-view / ego-view error; the denominator is floored at 0.1 px."""
    fv = values(subset, method, "fv" + target, path)
    ego = values(subset, method, "ego" + target, path)
    return float(np.nanmedian(fv / np.maximum(ego, 0.1)))


def aggregate_fps(subset: str, method: str, path: str = str(RUNS_PATH)) -> float:
    """Frames per second as total frames over total method time (metric evaluation is not timed)."""
    rt = values(subset, method, "rt", path)
    runs = load_runs(path)
    n_frames = next(iter(runs[METHODS[method][0]].values()))["num_frames"]
    return float(n_frames * np.isfinite(rt).sum() / np.nansum(rt))


DIV_THRESH_MM = 1000.0


def non_divergent_stats(subset: str, method: str, metric: str, ref: str = "full",
                        path: str = str(RUNS_PATH), thresh: float = DIV_THRESH_MM,
                        n_boot: int = 10000, seed: int = 0) -> dict:
    """Summary statistics excluding finite numerical divergences (|err| >= thresh)."""
    a, b = paired(subset, method, metric, ref, path)
    div = np.abs(a) >= thresh
    ok = ~div
    a_ok, b_ok = a[ok], b[ok]
    if len(a_ok) == 0:
        return {"n_div": int(div.sum()), "n_ok": 0, "mean": float("nan"), "sd": float("nan"),
                "gmr": float("nan"), "lo": float("nan"), "hi": float("nan"), "wins": 0, "p": float("nan")}
    fl = RATIO_FLOOR.get(metric, 1e-6)
    lr = np.log(np.maximum(a_ok, fl) / np.maximum(b_ok, fl))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(lr), size=(n_boot, len(lr)))
    lo, hi = np.percentile(np.exp(lr[idx].mean(axis=1)), [2.5, 97.5])
    p = float("nan") if len(a_ok) < 2 or np.allclose(a_ok, b_ok) else float(
        wilcoxon(a_ok, b_ok, zero_method="wilcox", alternative="two-sided").pvalue
    )
    return {
        "n_div": int(div.sum()), "n_ok": int(ok.sum()),
        "mean": float(a_ok.mean()), "sd": float(a_ok.std(ddof=1)) if len(a_ok) > 1 else 0.0,
        "gmr": float(np.exp(lr.mean())), "lo": float(lo), "hi": float(hi),
        "wins": int((b_ok < a_ok - 1e-9).sum()), "p": p,
    }


def mean_ranks(subset: str, methods: list[str], metric: str, path: str = str(RUNS_PATH)) -> dict[str, float]:
    from scipy.stats import rankdata

    mat = np.stack([values(subset, m, metric, path) for m in methods], axis=1)
    mat = mat[np.isfinite(mat).all(axis=1)]
    ranks = np.vstack([rankdata(np.round(row, 6), method="average") for row in mat])
    return {m: float(ranks[:, i].mean()) for i, m in enumerate(methods)}


RANK_METRICS = ("ate", "add", "epe", "fvrig", "fvdef")


def overall_mean_rank(method: str, subset: str = "ALL", path: str = str(RUNS_PATH)) -> float:
    """Average over the five core metrics of the mean per-sequence rank among the nine compared pipelines."""
    pool = ALL_BASELINE_KEYS + ["full"]
    return float(np.mean([mean_ranks(subset, pool, mk, path)[method] for mk in RANK_METRICS]))


# ----------------------------------------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------------------------------------
def fmt_num(x: float, decimals: int | None = None) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    if decimals is None:
        ax = abs(x)
        decimals = 0 if ax >= 100 else (1 if ax >= 10 else 2)
    return f"{x:.{decimals}f}"


def fmt_pct(x: float, decimals: int | None = None) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    if decimals is None:
        decimals = 0 if abs(x) >= 10 else 1
    return f"{x:.{decimals}f}"


def fmt_p(p: float) -> str:
    """APA-style p-value without leading zero; never rounds a value above .05 down to .05."""
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "<.001"
    if p < 0.01 or 0.045 <= p < 0.055:
        return f"{p:.3f}"[1:]
    return f"{p:.2f}"[1:] if p < 0.995 else "1.0"


def tex_p(p: float) -> str:
    """p-value for a LaTeX text cell (a bare '<' is not a less-than sign in OT1 text mode)."""
    return fmt_p(p).replace("<", "$<$")


def fmt_p_rel(p: float) -> str:
    """p-value with its relation for use inside math mode: '= .03' or '< .001'."""
    t = fmt_p(p)
    return "< " + t[1:] if t.startswith("<") else "= " + t


def fmt_ratio(x: float) -> str:
    if not np.isfinite(x):
        return "--"
    return f"{x:.0f}" if x >= 100 else (f"{x:.1f}" if x >= 10 else f"{x:.2f}")


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))


# ----------------------------------------------------------------------------------------------------------
# key resolver
# ----------------------------------------------------------------------------------------------------------
def resolve_key(key: str) -> str:
    parts = key.split(":")
    dec = None
    if parts[0] == "RANK":           # RANK:<method>  mean rank among the nine pipelines over the five core metrics
        return f"{overall_mean_rank(parts[1]):.2f}"
    if parts[0] == "EAR":            # EAR:angle  angle (deg) at the deforming target between the tracking camera and the
        d = np.load(QUAL_DIR / f"{QUAL_TAGS['B1']}.npz", allow_pickle=True)   # witness camera of fig_endoscopic_ar
        t, m = 12, 4                                                           # (frame and witness index used there)
        c = d["V_def_gt"][t].mean(axis=0)
        a, b = d["T_cam_gt"][t][:3, 3] - c, d["T_witness"][m][:3, 3] - c
        return fmt_num(float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)))), 0)
    if parts[0] == "QEIG":           # QEIG:<L1|L2|L3|B1>  smallest eigenvalue of the dimensionless information matrix
        d = np.load(QUAL_DIR / f"{QUAL_TAGS[parts[1]]}.npz", allow_pickle=True)     # over the sequence, in units of tau_F
        eig = np.asarray(d["egofreereg_full__diag_fisher_min_eig"], dtype=np.float64)[1:]
        return fmt_num(float(np.nanmin(eig) / 1.2e-3), 0)
    if parts[0] == "MESH" and parts[2] in ("hmed", "hbelow"):
        # MESH:<level>:<hmed|hbelow>  canonical score at the true pose: median over frames (% of span) and number of
        # frames at or below eps_0 + tau_s   (scripts/check_mesh_discretization.py)
        recs = json.loads((ROOT / "outputs" / "mesh_discretization.json").read_text(encoding="utf-8"))["records"]
        rec = [r for r in recs if r["subdivisions"] == int(parts[1])][0]
        return fmt_num(float(rec["score_pct_median"]), 2) if parts[2] == "hmed" else str(int(rec["frames_le_eps0_tau_s"]))
    if parts[0] == "MESH":           # MESH:<subdivision level 0..3>:<nv|a|b|routed|aframes>   (scripts/check_mesh_density.py)
        recs = json.loads((ROOT / "outputs" / "mesh_density_check.json").read_text(encoding="utf-8"))["records"]
        rec = [r for r in recs if r["subdivisions"] == int(parts[1])][0]
        field = {"nv": "num_vertices", "a": "branch_a_add_mm", "b": "branch_b_add_mm", "routed": "routed_add_mm",
                 "aframes": "routed_branch_a_frames"}[parts[2]]
        return str(int(rec[field])) if parts[2] in ("nv", "aframes") else fmt_num(float(rec[field]))
    if parts[0] == "PROP":           # PROP:<cam|full>:<maxdiff|meddiff|maximp|n>   per-frame check of Theorem 1 (mm)
        method = METHODS[parts[1]][0]          # on the exported Track-A sequences (as in panel (c) of fig_collapse)
        pred, meas = [], []
        for f in sorted(QUAL_DIR.glob("TrackA_*.npz")):
            d = np.load(f, allow_pickle=True)
            T_gt, T_est = d["T_cam_gt"], d[f"{method}__T_cam_est"]
            V_gt, V_est = d["V_rig_gt"].astype(np.float64), d[f"{method}__V_rig_est"].astype(np.float64)
            for t in range(1, len(T_gt)):
                D_inv = T_est[t] @ np.linalg.inv(T_gt[t])
                moved = V_gt[t] @ D_inv[:3, :3].T + D_inv[:3, 3]
                pred.append(np.linalg.norm(moved - V_gt[t], axis=-1).mean() * 1000.0)
                meas.append(np.linalg.norm(V_est[t] - V_gt[t], axis=-1).mean() * 1000.0)
        pred, meas = np.array(pred), np.array(meas)
        if parts[2] == "n":
            return str(len(pred))
        return fmt_num(float({"maxdiff": np.abs(meas - pred).max(), "meddiff": np.median(np.abs(meas - pred)),
                              "maximp": pred.max()}[parts[2]]))
    if parts[0] == "AXIS":           # AXIS:<method>:<add|along|perp|cent|rot|tilt|roll>   instrument error of the exported
        from scipy.spatial.transform import Rotation   # Track-B sequence (mm; tilt and roll in degrees)
        d = np.load(QUAL_DIR / f"{QUAL_TAGS['B1']}.npz", allow_pickle=True)
        V_gt = d["V_rig_gt"].astype(np.float64)
        V_est = d[f"{METHODS[parts[1]][0]}__V_rig_est"].astype(np.float64)
        acc = {"add": [], "along": [], "perp": [], "cent": [], "rot": [], "tilt": [], "roll": []}
        for t in range(len(V_gt)):             # all frames, as in the benchmark metric
            c_gt, c_est = V_gt[t].mean(axis=0), V_est[t].mean(axis=0)
            A, B = V_gt[t] - c_gt, V_est[t] - c_est
            axis = np.linalg.svd(A, full_matrices=False)[2][0]
            err = V_est[t] - V_gt[t]
            comp = err @ axis
            acc["add"].append(np.linalg.norm(err, axis=1).mean())
            acc["along"].append(np.abs(comp).mean())                                  # along the shaft axis
            acc["perp"].append(np.linalg.norm(err - np.outer(comp, axis), axis=1).mean())
            acc["cent"].append(np.linalg.norm(c_est - c_gt))                          # translation of the centroid
            acc["rot"].append(np.linalg.norm(B - A, axis=1).mean())                   # rotation about the centroid
            U, _, Vt = np.linalg.svd(A.T @ B)                                         # best rotation, ground truth -> estimate
            R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            q = Rotation.from_matrix(R).as_quat()                                     # (x, y, z, w)
            twist = np.append((q[:3] @ axis) * axis, q[3])                            # swing-twist split about the axis
            twist /= max(np.linalg.norm(twist), 1e-12)
            acc["roll"].append(np.degrees(2.0 * np.arccos(np.clip(abs(twist[3]), 0.0, 1.0))))
            acc["tilt"].append(np.degrees((Rotation.from_quat(twist).inv() * Rotation.from_matrix(R)).magnitude()))
        v = float(np.mean(acc[parts[2]]))
        return fmt_num(v if parts[2] in ("tilt", "roll") else v * 1000.0)
    if parts[0] == "CAP":            # CAP:<max|mean>  best achievable fit of the polyrigid model to the true deformation (mm)
        cap = json.loads((ROOT / "outputs" / "polyrigid_capacity.json").read_text(encoding="utf-8"))
        field = {"mean": "fit_residual_mm_mean", "max": "fit_residual_mm_max", "rigidmean": "rigid_residual_mm_mean"}[parts[1]]
        return fmt_num(float(cap[field]))
    if parts[0] == "QUAL":           # QUAL:<L1|L2|L3|B1>:<field>
        return fmt_num(qual_motion_stats(parts[1])[parts[2]], 0 if parts[2].startswith("overlap") else None)
    if parts[0] == "SWEEP":          # SWEEP:<static|moving>:<method>:<gain>:<epe|amp|red|bframes>
        _, setting, method, gain, stat = parts
        setting = {"static": "deform_only", "moving": "coupled_full"}[setting]
        g = float(gain)
        if stat == "amp":
            return fmt_num(float(sweep_values(setting, method, g, "def_max_nonrigid_deformation_mm").mean()), 1)
        if stat == "bframes":       # mean number of frames (of 17) in which the deforming target went to Branch B
            return fmt_num(float(sweep_values(setting, method, g, "branch_b_frames_def").mean()), 1)
        v = float(sweep_values(setting, method, g).mean())
        if stat == "epe":
            return fmt_num(v, 1)
        base = float(sweep_values(setting, "allrigid", g).mean())   # 'red': reduction relative to all Branch A, in %
        return fmt_pct(100.0 * (base - v) / base)
    if len(parts) == 5:
        dec = int(parts[4])
        parts = parts[:4]
    if parts[0] == "C3VD":           # C3VD:<seq|mean>:<variant>:<field>
        _, seq_sel, variant, field = parts
        rows = [r for r in load_c3vd_real() if r["method"] == variant and (seq_sel == "mean" or r["sequence"] == seq_sel)]
        if not rows:
            raise KeyError(key)
        vals = [float(r[field]) for r in rows if r.get(field) is not None]
        return fmt_num(float(np.mean(vals)), dec)
    if parts[0] == "TUM":            # TUM:<seg>:<variant>:<field>
        _, seg, variant, field = parts
        rec = [r for r in load_real() if r["sequence"].endswith(seg) and r["method"] == variant]
        if len(rec) != 1:
            raise KeyError(key)
        if field.startswith("red@"):     # reduction of <metric> relative to another variant
            _, metric, other = field.split("@")
            base = [r for r in load_real() if r["sequence"].endswith(seg) and r["method"] == other][0][metric]
            return fmt_pct(100.0 * (base - rec[0][metric]) / base, dec)
        return fmt_num(float(rec[0][field]), dec)
    if parts[0] == "SCEN":           # SCEN:<subset>:<field>:<stat>
        _, subset, field, stat = parts
        f = subset_filter(subset)
        vals = np.array([s[field] for s in load_scenarios()
                         if f((s["track"], s["scene_id"], s["ego_level"], s["twin_mode"]))], dtype=np.float64)
        v = {"mean": np.nanmean, "min": np.nanmin, "max": np.nanmax, "med": np.nanmedian, "n": len}[stat](vals)
        if stat == "n":
            return str(int(v))
        if 0 < abs(v) < 1e-3:        # e.g. 5.5e-12 -> $5.5\times10^{-12}$
            mant, expo = f"{v:.1e}".split("e")
            return rf"${mant}\times10^{{{int(expo)}}}$"
        return fmt_num(float(v), dec)

    source = str(RUNS_PATH)
    if parts[0].startswith("NOISY@"):
        source, parts[0] = str(NOISY_PATH), parts[0][6:]
    elif parts[0].startswith("TIME@"):
        source, parts[0] = str(TIMING_PATH), parts[0][5:]
    subset, method, metric, stat = parts
    if stat == "n":
        return str(len(sequences(subset, source)))
    if method in ("refmin", "refmax", "sotamin", "sotamax", "basemin", "basemax"):   # min/max over ref, SOTA, or all baselines
        pool = (
            REFERENCE_KEYS if method.startswith("ref")
            else (SOTA_KEYS if method.startswith("sota") else ALL_BASELINE_KEYS)
        )
        def numeric(m: str) -> float:
            if stat in ("gmr", "wins"):
                g, _, _, wins, _ = geo_ratio(subset, m, metric, path=source)
                return float(g if stat == "gmr" else wins)
            return float({"mean": np.nanmean, "med": np.nanmedian}[stat](values(subset, m, metric, source)))

        pick = (min if method.endswith("min") else max)(pool, key=numeric)
        return resolve_key(":".join([key.split(":")[0], pick, metric, stat] + ([str(dec)] if dec is not None else [])))
    if metric in ("romrig", "romdef"):
        return fmt_ratio(ratio_of_means(subset, method, metric[3:], source)) if dec is None else fmt_num(ratio_of_means(subset, method, metric[3:], source), dec)
    if metric in ("medrrig", "medrdef"):
        return fmt_ratio(median_ratio(subset, method, metric[4:], source))
    if metric == "fpsagg":
        return fmt_num(aggregate_fps(subset, method, source), 1 if dec is None else dec)
    if stat in ("mean", "sd", "med", "min", "max"):
        v = values(subset, method, metric, source)
        fn = {"mean": np.nanmean, "sd": lambda a: np.nanstd(a, ddof=1), "med": np.nanmedian,
              "min": np.nanmin, "max": np.nanmax}[stat]
        return fmt_num(float(fn(v)), dec)
    if stat == "p":
        return fmt_p(wilcoxon_p(subset, method, metric, path=source))
    if stat == "peq":               # for math mode: $p \R{...:peq}$ -> "p = .03" or "p < .001"
        return fmt_p_rel(wilcoxon_p(subset, method, metric, path=source))
    if stat in ("red", "redmed"):    # how much lower the full method is than `method`
        fn = np.nanmean if stat == "red" else np.nanmedian
        base, ours = fn(values(subset, method, metric, source)), fn(values(subset, "full", metric, source))
        return fmt_pct(100.0 * (base - ours) / base, dec)
    if stat == "times":              # mean of `method` divided by mean of the full method
        base, ours = np.nanmean(values(subset, method, metric, source)), np.nanmean(values(subset, "full", metric, source))
        return fmt_ratio(base / ours)
    if stat in ("gmr", "gmrlo", "gmrhi", "wins", "npair"):
        g, lo, hi, wins, n = geo_ratio(subset, method, metric, path=source)
        return {"gmr": fmt_ratio(g), "gmrlo": fmt_ratio(lo), "gmrhi": fmt_ratio(hi), "wins": str(wins), "npair": str(n)}[stat]
    if stat in ("ndgmr", "ndlo", "ndhi", "ndwins", "ndn", "nddiv", "ndmean", "ndsd", "ndp", "ndpeq"):
        st = non_divergent_stats(subset, method, metric, path=source)
        return {
            "ndgmr": fmt_ratio(st["gmr"]), "ndlo": fmt_ratio(st["lo"]), "ndhi": fmt_ratio(st["hi"]),
            "ndwins": str(st["wins"]), "ndn": str(st["n_ok"]), "nddiv": str(st["n_div"]),
            "ndmean": fmt_num(st["mean"], dec), "ndsd": fmt_num(st["sd"], dec),
            "ndp": fmt_p(st["p"]), "ndpeq": fmt_p_rel(st["p"]),
        }[stat]
    raise KeyError(key)
