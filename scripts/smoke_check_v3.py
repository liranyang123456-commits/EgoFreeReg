"""Sanity run of every method on one Track-A (L2) and one Track-B (L2) sequence."""
from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.eval.metrics import evaluate_sequence_predictions
from egofreereg.methods.pipeline import run_method_on_sequence
from scripts.run_benchmark_suite import ALL_METHODS, build_benchmark_scenarios


def main():
    scenarios = build_benchmark_scenarios(num_frames=14)
    pick_a = [s for s in scenarios if s["track"] == "TrackA_General_AR" and s["ego_level"] == "L2_agile_zoom_sparse"][0]
    pick_b = [s for s in scenarios if s["track"] == "TrackB_Surgical_AR" and s["ego_level"] == "L2_agile_zoom_sparse"][0]

    for sc in [pick_a, pick_b]:
        print(f"\n=== {sc['track']} | {sc['scene_id']} | {sc['ego_level']} ===")
        for m in ALL_METHODS:
            pred = run_method_on_sequence(sc["seq"], m)  # device from EGOFREEREG_DEVICE
            ev = evaluate_sequence_predictions(sc["seq"], pred)
            print(
                f"  {m:28s} | ATE={ev['cam_ate_mm']:6.1f} | "
                f"RigADD={ev['rig_world_add_mm']:6.1f} (Ego={ev['rig_ego_overlay_px']:4.1f}px, FV={ev['rig_freeview_overlay_px']:5.1f}px, Ratio={ev['freeview_collapse_ratio_rig']:4.1f}x, Spur={ev['rig_spurious_deform_mm']:4.1f}) | "
                f"DefEPE={ev['def_epe_all_mm']:6.1f} (Ego={ev['def_ego_overlay_px']:4.1f}px, FV={ev['def_freeview_overlay_px']:5.1f}px, Ratio={ev['freeview_collapse_ratio_def']:4.1f}x) | "
                f"Rtr={ev['router_acc_pct']:4.0f}%"
            )


if __name__ == "__main__":
    main()
