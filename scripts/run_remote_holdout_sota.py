"""Remote A100 same-machine SOTA comparison on the entity-disjoint `test_holdout` split (n=26).

Reuses `_run_custom_sota_on_seq` from `scripts/run_remote_c3vd_sota_v4.py` and
`run_method_on_sequence` from `egofreereg/methods/pipeline.py` so hyperparameters,
seeds (`7000 + i` over full `benchmark_v2.npz`, `20260000 + 2*t` for solvers),
and evaluation metrics match the `dev` same-machine comparison verbatim.

Writes only to new files under `outputs/real_world_eval/` (`sota_holdout_*`).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import evaluate_sequence_predictions
from egofreereg.eval.splits import assign_v2_split, config_hash, load_split_manifest
from egofreereg.methods.pipeline import METHOD_CONFIGS, run_method_on_sequence
from egofreereg.sim.benchmark_gen import apply_sensor_noise
from egofreereg.sim.sequence_io import load_sequences
from scripts.run_remote_c3vd_sota_v4 import _run_custom_sota_on_seq

OUT_DIR = ROOT / "outputs" / "real_world_eval"
NOISE_MAP: dict[str, tuple[float, float, int]] = {
    "clean": (0.0, 0.0, 0),
    "low": (0.0025, 0.01, 0),
    "mid": (0.005, 0.02, 1),
    "high": (0.01, 0.05, 2),
}


def _key_of(r: dict) -> tuple[str, str, str, str]:
    return (r["track"], r["scene_id"], r["ego_level"], r["method"])


def run_sota_holdout(
    noise: str,
    methods_csv: str,
    out_name: str,
    n_steps: int = 80,
    max_seqs: int = 0,
    dry_run: bool = False,
) -> None:
    manifest = load_split_manifest(ROOT / "configs" / "benchmark_splits_v3.json")
    scenarios = load_sequences(ROOT / "outputs" / "sequences" / "benchmark_v2.npz")
    sig, drop, jit = NOISE_MAP[noise]

    holdout_scs = []
    for i, sc in enumerate(scenarios):
        if assign_v2_split(sc["scene_id"], manifest) != "test_holdout":
            continue
        if sig > 0.0 or drop > 0.0 or jit > 0:
            sc = {
                **sc,
                "seq": apply_sensor_noise(
                    sc["seq"],
                    depth_rel_sigma=sig,
                    dropout=drop,
                    mask_jitter_px=jit,
                    seed=7000 + i,
                ),
            }
        holdout_scs.append((i, sc))

    assert len(holdout_scs) == 26, f"Expected 26 test_holdout sequences, got {len(holdout_scs)}"
    if max_seqs > 0:
        holdout_scs = holdout_scs[:max_seqs]

    methods = [m.strip() for m in methods_csv.split(",") if m.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_jsonl = OUT_DIR / out_name

    if dry_run:
        print(f"[DRY-RUN] split=test_holdout noise={noise} n_seqs={len(holdout_scs)} dev={dev} out={out_jsonl}")
        for m in methods:
            tag = config_hash(METHOD_CONFIGS[m]) if m in METHOD_CONFIGS else f"custom_steps{n_steps}"
            print(f"  method={m} tag={tag}")
        print(f"  first={(holdout_scs[0][0], holdout_scs[0][1]['track'], holdout_scs[0][1]['scene_id'], holdout_scs[0][1]['ego_level'])}")
        print(f"  last ={(holdout_scs[-1][0], holdout_scs[-1][1]['track'], holdout_scs[-1][1]['scene_id'], holdout_scs[-1][1]['ego_level'])}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str, str, str]] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add(_key_of(r))

    # Run method-by-method so each completed method reaches 26/26 early.
    with out_jsonl.open("a", encoding="utf-8") as f:
        for m in methods:
            todo = [
                (idx, sc)
                for idx, sc in holdout_scs
                if (sc["track"], sc["scene_id"], sc["ego_level"], m) not in done
            ]
            if not todo:
                print(f"[HOLDOUT-{noise}] {m}: already complete ({len(holdout_scs)}/{len(holdout_scs)})", flush=True)
                continue
            print(f"[HOLDOUT-{noise}] START method={m} remaining={len(todo)}/{len(holdout_scs)} dev={dev}", flush=True)
            for k_i, (orig_i, sc) in enumerate(todo, start=1):
                assert assign_v2_split(sc["scene_id"], manifest) == "test_holdout"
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
                    "track": sc["track"],
                    "scene_id": sc["scene_id"],
                    "ego_level": sc["ego_level"],
                    "twin_mode": sc["twin_mode"],
                    "split": "test_holdout",
                    "orig_index": int(orig_i),
                    "sensor_noise": noise,
                    "method": m,
                    "device": dev,
                    "config_hash": ch,
                    "runtime_sec": round(dt, 3),
                    "fps": round(int(sc["seq"]["rgb"].shape[0]) / max(dt, 1e-6), 3),
                    **met,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done.add(_key_of(rec))
                print(
                    f"[HOLDOUT-{noise} {k_i:2d}/{len(todo):2d}] {sc['track'][:6]} | "
                    f"{sc['scene_id'][:26]:26s} {sc['ego_level'][:2]} | {m:28s} | "
                    f"ATE={rec['cam_ate_mm']:6.2f} ADD={rec['rig_world_add_mm']:6.2f} "
                    f"EPE={rec['def_epe_all_mm']:8.2f} Spur={rec['rig_spurious_deform_mm']:5.2f} "
                    f"Rtr={rec['router_acc_pct']:5.1f}% | {dt:5.1f}s",
                    flush=True,
                )
            print(f"[HOLDOUT-{noise}] DONE  method={m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", required=True, choices=list(NOISE_MAP.keys()))
    ap.add_argument("--methods", required=True)
    ap.add_argument("--out_name", required=True)
    ap.add_argument("--oareg_steps", type=int, default=80)
    ap.add_argument("--max_seqs", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    run_sota_holdout(
        noise=args.noise,
        methods_csv=args.methods,
        out_name=args.out_name,
        n_steps=args.oareg_steps,
        max_seqs=args.max_seqs,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
