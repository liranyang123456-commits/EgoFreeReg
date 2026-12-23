"""How does the vertex density of the instrument mesh affect the rigid branch?

Branch A (and the canonical score of Stage 2) match depth points to mesh VERTICES. This check registers the
instrument of the exported Track-B sequence with Branch A for every frame, once with the primitive 50-vertex
mesh and once with each subdivision level, on identical images (midpoint subdivision does not change the
surface). Output: outputs/mesh_density_check.json.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.methods.pipeline import run_method_on_sequence
from egofreereg.sim.asset_loader import build_surgical_tool_mesh


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ma, mb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, mb - R @ ma
    return T


def main():
    if os.environ.get("EGOFREEREG_THREADS"):
        torch.set_num_threads(int(os.environ["EGOFREEREG_THREADS"]))
        import cv2 as _cv2

        _cv2.setNumThreads(int(os.environ["EGOFREEREG_THREADS"]))
    path = sorted((ROOT / "outputs" / "qualitative").glob("TrackB_*.npz"))[0]
    d = np.load(path, allow_pickle=True)
    T_rig = np.stack([kabsch(d["V_rig_canon"], d["V_rig_gt"][t]) for t in range(len(d["V_rig_gt"]))])
    records = []
    for level in (0, 1, 2, 3):
        tool = build_surgical_tool_mesh(length=0.048, radius=0.0035, subdivisions=level)
        V_gt = np.stack([tool.verts @ T[:3, :3].T + T[:3, 3] for T in T_rig])
        seq = {"rgb": d["ego_rgb"], "depth": d["ego_depth"].astype(np.float64), "instance_id": d["ego_inst"].astype(np.int64),
               "K": d["K"], "T_cam_gt": d["T_cam_gt"], "V_rig_canon": tool.verts, "F_rig": tool.faces,
               "V_def_canon": d["V_def_canon"], "F_def": d["F_def"], "T_rig_world_gt": T_rig,
               "V_rig_world_gt": V_gt, "V_def_world_gt": d["V_def_gt"]}
        rec = {"subdivisions": level, "num_vertices": int(len(tool.verts))}
        for name, key in (("egofreereg_no_router_all_rigid", "branch_a"), ("egofreereg_no_router_all_nrr", "branch_b"), ("egofreereg_full", "routed")):
            pred = run_method_on_sequence(seq, name)
            rec[f"{key}_add_mm"] = float(np.linalg.norm(pred["V_rig_world_est"] - V_gt, axis=-1).mean() * 1000.0)
            if key == "routed":
                rec["routed_branch_a_frames"] = int(pred["rig_classified_rigid"][1:].sum())
        records.append(rec)
        print(f"[mesh] {rec['num_vertices']:5d} vertices: Branch A {rec['branch_a_add_mm']:6.2f} mm, Branch B {rec['branch_b_add_mm']:6.2f} mm, "
              f"routed {rec['routed_add_mm']:6.2f} mm ({rec['routed_branch_a_frames']}/17 frames to Branch A)", flush=True)
    (ROOT / "outputs" / "mesh_density_check.json").write_text(json.dumps({"sequence": path.stem, "records": records}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
