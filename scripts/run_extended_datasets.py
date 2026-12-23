"""Unified CLI to probe and evaluate extended real-world datasets.

Reports exact availability for ADT, HOT3D, PokeFlex, StereoMIS, EndoNeRF, Hamlyn, Bonn Dynamic,
and TUM fr3/walking_rpy without fabricating missing benchmarks.

Usage:
  python scripts/run_extended_datasets.py --probe
  python scripts/run_extended_datasets.py --eval_bonn_tum_rpy --data_root data/extended_real
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.sim.extended_benchmarks import (
    EXTENDED_DATASET_SPECS,
    probe_external_dataset,
)


def probe_all() -> dict:
    rows = []
    for key, spec in EXTENDED_DATASET_SPECS.items():
        env_val = os.environ.get(spec.expected_env)
        default_map = {
            "bonn_dynamic": ROOT / "data" / "extended_real" / "bonn_balloon_seg1",
            "tum_walking_rpy": ROOT / "data" / "extended_real" / "tum_walking_rpy_seg1",
            "endonerf": ROOT / "third_party" / "EndoNeRF",
        }
        candidate = Path(env_val) if env_val else default_map.get(key)
        rows.append(probe_external_dataset(key, candidate))
    return {"datasets": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe or run extended real-world evaluations.")
    parser.add_argument("--probe", action="store_true", help="Report dataset availability and schema status.")
    parser.add_argument("--eval_bonn_tum_rpy", action="store_true", help="Delegate Bonn & TUM_rpy run to run_real_world_validation.py --extended_real.")
    parser.add_argument("--json_out", type=str, default="", help="Optional path to save probe JSON.")
    args = parser.parse_args()

    if args.probe or not args.eval_bonn_tum_rpy:
        report = probe_all()
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        for r in report["datasets"]:
            print(f"[{r['status'].upper():7s}] {r['name']:42s} | {r['access_note']}")

    if args.eval_bonn_tum_rpy:
        import subprocess
        cmd = [sys.executable, str(ROOT / "scripts" / "run_real_world_validation.py"), "--extended_real"]
        raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
