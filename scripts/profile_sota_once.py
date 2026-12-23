"""Quick 1-frame + 1-sequence profiler for official CPD, NDP, SPARE wrappers."""
import time
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egofreereg.sim.sequence_io import load_sequences
from egofreereg.methods.pipeline import run_method_on_sequence
from egofreereg.eval.metrics import evaluate_sequence_predictions

seqs = load_sequences(ROOT / "outputs/sequences/benchmark.npz")
sc = [s for s in seqs if s["track"] == "TrackB_Surgical_AR" and s["ego_level"] == "L1_smooth_orbit"][0]
seq = sc["seq"]
print(f"Testing on {sc['scene_id']} ({sc['ego_level']}), V_rig={len(seq['V_rig_canon'])}, V_def={len(seq['V_def_canon'])}", flush=True)

for m in ["cpd_tpami10", "ndp_neurips22", "spare_tpami25", "stage1_plus_spare", "egofreereg_full"]:
    t0 = time.time()
    pred = run_method_on_sequence(seq, m, device="cuda")
    dt = time.time() - t0
    met = evaluate_sequence_predictions(seq, pred)
    print(
        f"{m:18s} | {dt:5.1f}s | ATE={met['cam_ate_mm']:5.2f}mm | "
        f"RigADD={met['rig_world_add_mm']:5.2f}mm (FV={met['rig_freeview_overlay_px']:5.2f}px) | "
        f"DefEPE={met['def_epe_all_mm']:5.2f}mm (FV={met['def_freeview_overlay_px']:5.2f}px) | "
        f"Warp={met['rig_spurious_deform_mm']:4.2f}mm",
        flush=True,
    )
