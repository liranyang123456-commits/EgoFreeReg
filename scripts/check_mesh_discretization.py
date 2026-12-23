"""Canonical rigidity score of a rigid target at its TRUE pose, for each mesh density.

Theorem 3 (Stage 2) states that for a rigid target observed without noise and fitted at its true pose, the canonical
score s^can measures only the mesh discretization: the distance from each observed point to the tangent plane of its
nearest mesh vertex (or to that vertex, if smaller). This check evaluates that quantity on the instrument of the
exported Track-B sequence (the sequence of scripts/check_mesh_density.py), for the primitive mesh and each midpoint
subdivision level, using the rendered depth, the true camera poses and the true instrument poses. Vertex normals are
area-weighted, as in egofreereg/methods/stage2_strain_router.py. The score of every frame is compared with
eps_0 + tau_s, the largest canonical score for which the router keeps a rigid target in Branch A.
Output: outputs/mesh_discretization.json.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.sim.asset_loader import build_surgical_tool_mesh

Q_S = 0.68              # quantile q_s of the canonical score
EPS0_PLUS_TAU_S = 0.43  # noise floor eps_0 (0.15 %) + routing threshold tau_s (0.28 %), in % of the span
TAU_CAN = 0.48          # canonical-first guard tau_can, in % of the span


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ma, mb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, mb - R @ ma
    return T


def area_weighted_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for c in range(3):
        np.add.at(vn, F[:, c], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-12)


def main():
    path = sorted((ROOT / "outputs" / "qualitative").glob("TrackB_*.npz"))[0]
    d = np.load(path, allow_pickle=True)
    K = d["K"]
    T_rig = np.stack([kabsch(d["V_rig_canon"], d["V_rig_gt"][t]) for t in range(len(d["V_rig_gt"]))])
    records = []
    for level in (0, 1, 2, 3):
        tool = build_surgical_tool_mesh(length=0.048, radius=0.0035, subdivisions=level)
        V, F = np.asarray(tool.verts, dtype=np.float64), np.asarray(tool.faces, dtype=np.int64)
        span = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
        normals = area_weighted_normals(V, F)
        tree = cKDTree(V)
        scores = []
        for t in range(1, len(T_rig)):
            depth = d["ego_depth"][t].astype(np.float64)
            ys, xs = np.nonzero((d["ego_inst"][t] == 1) & (depth > 0.012) & (depth < 12.0))
            z = depth[ys, xs]
            p_cam = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=-1)
            T_cam = d["T_cam_gt"][t]
            p_world = p_cam @ T_cam[:3, :3].T + T_cam[:3, 3]
            p_canon = (p_world - T_rig[t][:3, 3]) @ T_rig[t][:3, :3]
            dist, nn = tree.query(p_canon, k=1)
            plane = np.abs(np.sum((p_canon - V[nn]) * normals[nn], axis=-1))
            scores.append(100.0 * float(np.quantile(np.minimum(dist, plane), Q_S)) / span)
        s = np.asarray(scores)
        rec = {"subdivisions": level, "num_vertices": int(len(V)), "span_mm": span * 1000.0,
               "score_pct_per_frame": [float(x) for x in s], "score_pct_median": float(np.median(s)),
               "score_pct_max": float(s.max()), "frames_le_eps0_tau_s": int((s <= EPS0_PLUS_TAU_S).sum()),
               "frames_lt_tau_can": int((s < TAU_CAN).sum()), "num_frames": int(len(s))}
        records.append(rec)
        print(f"[mesh] {rec['num_vertices']:5d} vertices: s_can at true pose median {rec['score_pct_median']:.3f} % "
              f"(max {rec['score_pct_max']:.3f} %), <= {EPS0_PLUS_TAU_S} % in {rec['frames_le_eps0_tau_s']}/{len(s)} frames", flush=True)
    out = {"sequence": path.stem, "quantile": Q_S, "eps0_plus_tau_s_pct": EPS0_PLUS_TAU_S, "tau_can_pct": TAU_CAN,
           "records": records}
    (ROOT / "outputs" / "mesh_discretization.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
