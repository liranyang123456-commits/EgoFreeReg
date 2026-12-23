"""Replace one method's results in the exported qualitative bundles with a rerun, then check every bundle against the log.

`export_qualitative.py` runs all methods of a bundle in one process. On the CPU the external baselines with random
initialisation (NDP) do not reproduce the GPU runs of the benchmark, so their stored tracks can differ from
`outputs/benchmark_suite_v2/all_runs.jsonl`. A rerun of such a method on the same device as the benchmark writes
`<tag>.<method>.npz` files that contain only the keys of that method; this script copies those keys into
`outputs/qualitative/<tag>.npz` and reports, for every bundle and every method, the largest difference between the
stored sequence metrics and the benchmark log.

    python scripts/merge_qualitative_results.py --rerun_dir <dir> --method ndp_neurips22
    python scripts/merge_qualitative_results.py --check_only
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUAL_DIR = ROOT / "outputs" / "qualitative"
RUNS = ROOT / "outputs" / "benchmark_suite_v2" / "all_runs.jsonl"
FIELDS = ("cam_ate_mm", "rig_world_add_mm", "def_epe_all_mm", "rig_freeview_overlay_px", "def_freeview_overlay_px")
TOL = 0.01


def load_log() -> dict:
    rows = [json.loads(line) for line in RUNS.read_text(encoding="utf-8").splitlines()]
    return {(r["track"], r["scene_id"], r["ego_level"], r["method"]): r for r in rows}


def merge(rerun_dir: Path, method: str) -> None:
    for f in sorted(rerun_dir.glob(f"*.{method.split('_')[0]}.npz")) + sorted(rerun_dir.glob(f"*.{method}.npz")):
        tag = f.name.split(".")[0]
        target = QUAL_DIR / f"{tag}.npz"
        if not target.exists():
            print(f"[merge] no bundle for {tag}, skipped")
            continue
        with np.load(f, allow_pickle=False) as new:
            new_keys = {k: new[k] for k in new.files}
        if not new_keys or not all(k.startswith(f"{method}__") for k in new_keys):
            raise SystemExit(f"[merge] {f.name} holds keys of other methods")
        with np.load(target, allow_pickle=True) as old:
            bundle = {k: old[k] for k in old.files if not k.startswith(f"{method}__")}
        bundle.update(new_keys)
        tmp = target.with_name(target.stem + ".tmp.npz")
        np.savez_compressed(tmp, **bundle)
        tmp.replace(target)
        print(f"[merge] {tag}: replaced {len(new_keys)} keys of {method}")


def check(log: dict) -> int:
    n_bad = 0
    for f in sorted(QUAL_DIR.glob("*.npz")):
        with np.load(f, allow_pickle=True) as d:
            if "track" not in d.files:
                print(f"[check] {f.stem}: no sequence identity stored")
                n_bad += 1
                continue
            key = (str(d["track"]), str(d["scene_id"]), str(d["ego_level"]))
            methods = sorted({k.split("__")[0] for k in d.files if k.endswith("__cam_ate_mm")})
            bad = []
            for m in methods:
                r = log.get(key + (m,))
                if r is None:
                    bad.append(f"{m}(not in log)")
                    continue
                dmax = max(abs(float(d[f"{m}__{fld}"]) - float(r[fld])) for fld in FIELDS)
                if not dmax <= TOL:
                    bad.append(f"{m}({dmax:.3g})")
        n_bad += bool(bad)
        print(f"[check] {f.stem:32s} {len(methods):2d} methods  {'OK' if not bad else 'MISMATCH ' + ', '.join(bad)}")
    return n_bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun_dir", type=str, default="")
    ap.add_argument("--method", type=str, default="ndp_neurips22")
    ap.add_argument("--check_only", action="store_true")
    args = ap.parse_args()
    if not args.check_only:
        merge(Path(args.rerun_dir), args.method)
    n_bad = check(load_log())
    print(f"[check] {n_bad} bundle(s) differ from the benchmark log by more than {TOL}")
    raise SystemExit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
