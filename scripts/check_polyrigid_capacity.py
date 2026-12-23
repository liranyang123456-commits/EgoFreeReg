"""Can the K-node polyrigid model of Branch B represent the benchmark deformations at all?

For the first exported Track-A sequence (outputs/qualitative/TrackA_*.npz) and every frame, the node twists and the
global pose are fitted to the TRUE vertex positions of the deforming target (all vertices, no camera, no
correspondence search). The remaining mean vertex distance is the best the model can do; it is compared with the
residual of the best rigid fit. Output: outputs/polyrigid_capacity.json.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egofreereg.methods.stage3_dual_reg import SoftAnchoredPolyrigidRegistrar, polyrigid_blend_se3, se3_exp, transform_points


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ma, mb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, mb - R @ ma
    return T


def main():
    records = []
    # The exported Track-A sequences of one scene share the same target motion (only the camera path differs),
    # so one bundle is enough.
    for path in sorted((ROOT / "outputs" / "qualitative").glob("TrackA_*.npz"))[:1]:
        d = np.load(path, allow_pickle=True)
        Vc, F, Vg = d["V_def_canon"], d["F_def"], d["V_def_gt"]
        reg = SoftAnchoredPolyrigidRegistrar(Vc, F, device="cpu")
        for t in range(1, len(Vg)):
            T0 = kabsch(Vc, Vg[t])
            rigid = float(np.linalg.norm(Vc @ T0[:3, :3].T + T0[:3, 3] - Vg[t], axis=1).mean() * 1000.0)
            Tg, target = torch.from_numpy(T0), torch.from_numpy(Vg[t])
            xi = torch.zeros((reg.K, 6), dtype=torch.float64, requires_grad=True)
            dl = torch.zeros(6, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([xi, dl], lr=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400, eta_min=2e-4)
            for _ in range(400):
                opt.zero_grad()
                V_loc = polyrigid_blend_se3(xi * reg.twist_scale[None, :], reg.W_skin, reg.V_canon_centered) + reg.v_center
                V_w = transform_points(Tg @ se3_exp(dl * reg.twist_scale), V_loc)
                loss = ((V_w - target) ** 2).sum(dim=-1).mean() / reg.obj_span ** 2
                loss.backward()
                opt.step()
                sched.step()
            fit = float(torch.linalg.norm(V_w - target, dim=-1).mean().item() * 1000.0)
            records.append({"sequence": path.stem, "frame": t, "rigid_fit_residual_mm": rigid, "polyrigid_fit_residual_mm": fit})
        print(f"[capacity] {path.stem}: rigid {np.mean([r['rigid_fit_residual_mm'] for r in records if r['sequence'] == path.stem]):.2f} mm, "
              f"polyrigid {np.mean([r['polyrigid_fit_residual_mm'] for r in records if r['sequence'] == path.stem]):.2f} mm", flush=True)
    fits = np.array([r["polyrigid_fit_residual_mm"] for r in records])
    rig = np.array([r["rigid_fit_residual_mm"] for r in records])
    out = {"fit_residual_mm_mean": float(fits.mean()), "fit_residual_mm_max": float(fits.max()),
           "rigid_residual_mm_mean": float(rig.mean()), "rigid_residual_mm_max": float(rig.max()),
           "num_frames": int(len(records)), "records": records}
    (ROOT / "outputs" / "polyrigid_capacity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[capacity] {len(records)} frames: polyrigid fit mean {fits.mean():.2f} mm, max {fits.max():.2f} mm; "
          f"rigid fit mean {rig.mean():.2f} mm, max {rig.max():.2f} mm")


if __name__ == "__main__":
    main()
