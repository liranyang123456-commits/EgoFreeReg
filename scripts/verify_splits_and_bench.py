"""Verify v2 entity-disjoint splits, export baseline split report, and summarize stress_v3 results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.splits import assign_v2_split, load_split_manifest, verify_v2_splits_disjoint

KEY_METHODS = [
    "egofreereg_full",
    "stage1_plus_spare",
    "ndp_neurips22",
    "spare_tpami25",
    "cpd_tpami10",
    "naive_vo_icp_polyrigid",
    "oareg_neural_nrr",
    "cam_centric_rigid_track",
]


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _summarize_group(rows: list[dict]) -> dict:
    def _stat(key: str, nd_only: bool = False):
        vals = [float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))]
        n_div = 0
        if nd_only:
            ok = [v for v in vals if v < 1e3]
            n_div = len(vals) - len(ok)
            vals = ok
        if not vals:
            return None
        return {"mean": round(float(np.mean(vals)), 3), "median": round(float(np.median(vals)), 3), "n": len(vals), "n_div": n_div}

    return {
        "count": len(rows),
        "cam_ate_mm": _stat("cam_ate_mm"),
        "rig_world_add_mm": _stat("rig_world_add_mm"),
        "def_epe_all_mm": _stat("def_epe_all_mm", nd_only=True),
        "rig_freeview_overlay_px": _stat("rig_freeview_overlay_px"),
        "def_freeview_overlay_px": _stat("def_freeview_overlay_px"),
        "rig_spurious_deform_mm": _stat("rig_spurious_deform_mm"),
        "def_spurious_static_mm": _stat("def_spurious_static_mm"),
        "router_acc_pct": _stat("router_acc_pct"),
        "fisher_gate_pct": _stat("diag_fisher_gate_rate_pct"),
        "branch_b_rig": _stat("diag_branch_b_frames_rig"),
        "branch_b_def": _stat("diag_branch_b_frames_def"),
    }


def _export_v2_split_report(out_dir: Path, manifest: dict) -> dict:
    scen = json.loads((ROOT / "outputs" / "benchmark_suite_v2" / "scenarios.json").read_text(encoding="utf-8"))
    disjoint = verify_v2_splits_disjoint(records=scen, manifest=manifest)
    report: dict = {"disjoint_check": disjoint, "suites": {}}

    for label, path in [
        ("v2_clean", ROOT / "outputs" / "benchmark_suite_v2" / "all_runs.jsonl"),
        ("v2_noisy", ROOT / "outputs" / "benchmark_suite_noisy_v2" / "all_runs.jsonl"),
    ]:
        if not path.exists():
            continue
        rows = _load_jsonl(path)
        suite_rep: dict = {"all": {}, "dev": {}, "test_holdout": {}}
        for m in KEY_METHODS:
            mrows = [r for r in rows if r["method"] == m]
            if not mrows:
                continue
            suite_rep["all"][m] = _summarize_group(mrows)
            for sp in ("dev", "test_holdout"):
                srows = [r for r in mrows if assign_v2_split(r["scene_id"], manifest) == sp]
                suite_rep[sp][m] = _summarize_group(srows)
        # Per-track breakdown inside dev vs test_holdout for egofreereg_full
        suite_rep["by_split_and_track_full"] = {}
        for sp in ("dev", "test_holdout"):
            sub = [r for r in rows if r["method"] == "egofreereg_full" and assign_v2_split(r["scene_id"], manifest) == sp]
            suite_rep["by_split_and_track_full"][sp] = {
                tk: _summarize_group([r for r in sub if r["track"] == tk])
                for tk in sorted({r["track"] for r in sub})
            }
        report["suites"][label] = suite_rep

    out_path = out_dir / "v2_baseline_by_split.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify] disjoint ok={disjoint['ok']} counts={disjoint.get('sequence_counts')}")
    print(f"         overlaps: bg={disjoint['bg_scene_overlap']} rig_unexp={disjoint['rig_asset_overlap_unexpected']} def={disjoint['def_entity_overlap']} pat={disjoint['def_patient_overlap']}")
    print(f"         wrote -> {out_path}")
    return report


def _summarize_stress_runs(run_dirs: list[Path], out_dir: Path) -> None:
    summary: dict = {}
    for d in run_dirs:
        jp = d / "all_runs.jsonl"
        if not jp.exists():
            continue
        rows = _load_jsonl(jp)
        name = d.name
        summary[name] = {}
        for tk in sorted({r["track"] for r in rows}):
            summary[name][tk] = {}
            for m in sorted({r["method"] for r in rows}):
                sub = [r for r in rows if r["track"] == tk and r["method"] == m]
                summary[name][tk][m] = _summarize_group(sub)
        print(f"\n=== Stress summary: {name} ({len(rows)} runs) ===")
        for tk in sorted(summary[name]):
            for m, st in summary[name][tk].items():
                ate = st["cam_ate_mm"]["mean"] if st["cam_ate_mm"] else float("nan")
                add = st["rig_world_add_mm"]["mean"] if st["rig_world_add_mm"] else float("nan")
                epe = st["def_epe_all_mm"]["mean"] if st["def_epe_all_mm"] else float("nan")
                spur = st["rig_spurious_deform_mm"]["mean"] if st["rig_spurious_deform_mm"] else float("nan")
                rtr = st["router_acc_pct"]["mean"] if st["router_acc_pct"] else float("nan")
                gate = st["fisher_gate_pct"]["mean"] if st["fisher_gate_pct"] else float("nan")
                print(f"  {tk:28s} | {m:20s} | ATE={ate:6.2f} ADD={add:5.2f} EPE={epe:5.2f} Spur={spur:4.2f} Rtr={rtr:5.1f}% Gate={gate:5.1f}%")
    if summary:
        out_p = out_dir / "stress_baseline_summary.json"
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[verify] wrote -> {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/splits_v3")
    parser.add_argument("--stress_dirs", type=str, default="")
    args = parser.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_split_manifest()
    rep = _export_v2_split_report(out_dir, manifest)
    if not rep["disjoint_check"]["ok"]:
        raise SystemExit("Split disjointness check FAILED!")
    if args.stress_dirs:
        sdirs = [ROOT / p.strip() for p in args.stress_dirs.split(",") if p.strip()]
        _summarize_stress_runs([d for d in sdirs if d.exists()], out_dir)


if __name__ == "__main__":
    main()
