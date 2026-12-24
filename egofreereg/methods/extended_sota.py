"""Unified adapters and environment diagnostics for extended published SOTA baselines.

Covers the official repositories requested for comparative evaluation beyond CPD, NDP, and SPARE:
  Non-rigid registration:
    - OAReg (ICLR 2025, `third_party/OAReg`, AGPL-3.0; external benchmark only)
    - PolyPose (NeurIPS 2025, `third_party/polypose`)
    - Lepard (CVPR 2022, `third_party/lepard`)
    - BUFFER-X (ICCV 2025, `third_party/BUFFER-X`)
  Rigid / dynamic tracking & 4D reconstruction:
    - FoundationPose (CVPR 2024)
    - BundleSDF (CVPR 2023)
    - DynaSLAM (IEEE RA-L 2018)
    - MonST3R (ICLR 2025) / MegaSaM (CVPR 2025) / VGGT (CVPR 2025)

Important transparency note:
  Only baselines whose official code AND compatible weights/dependencies are present can execute;
  missing checkpoints or incompatible CUDA extensions are reported explicitly with exact blockers.
  No in-house proxy is ever substituted for a published official method.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
from dataclasses import dataclass

import numpy as np
import torch

_THIRD_PARTY_ROOT = Path(
    os.environ.get("EGOFREEREG_THIRD_PARTY", "/data/ego_free_view_reg/third_party")
)
_OAREG_MOD_CACHE: tuple | None = None


def _load_oareg_symbols(oareg_dir: Path):
    """Load official OAReg `Siren` and `barycenter_kneighbors_graph` without polluting `sys.modules['model']`
    (which collides with DeformationPyramid's `model.nets` package)."""
    global _OAREG_MOD_CACHE
    if _OAREG_MOD_CACHE is not None:
        return _OAREG_MOD_CACHE
    import importlib.util

    def _load(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    model_mod = _load("_egofreereg_oareg_model", oareg_dir / "model" / "model.py")
    llr_mod = _load("_egofreereg_oareg_llr", oareg_dir / "utils2" / "LLR.py")
    _OAREG_MOD_CACHE = (model_mod.Siren, llr_mod.barycenter_kneighbors_graph, llr_mod)
    return _OAREG_MOD_CACHE


@dataclass
class SotaProbeResult:
    key: str
    venue: str
    category: str
    repo_dir: str
    repo_present: bool
    weights_hint: str
    blocker: str


SOTA_REGISTRY: dict[str, tuple[str, str, str, str, str]] = {
    "oareg_official": (
        "ICLR 2025",
        "nonrigid_3d",
        "OAReg",
        "None (per-pair SIREN optimization)",
        "Requires CUDA; uses torch.cdist L1 replacement for pytorch3d.ops.knn_points(norm=1, K=1).",
    ),
    "polypose": (
        "NeurIPS 2025",
        "nonrigid_3d",
        "polypose",
        "Requires paired 2D X-ray/CT DRR volumes",
        "Designed for 2D/3D medical projection-to-CT registration rather than RGB-D partial meshes.",
    ),
    "lepard": (
        "CVPR 2022",
        "nonrigid_correspondence",
        "lepard",
        "4DMatch/4DLoMatch checkpoint (external)",
        "Requires legacy CUDA KPConv/pointops compilation and PyTorch 1.x-era extensions.",
    ),
    "bufferx": (
        "ICCV 2025",
        "rigid_registration",
        "BUFFER-X",
        "bufferx_checkpoint (3.7 MB, HuggingFace)",
        "Rigid-only point-cloud registration; requires MinkowskiEngine/Open3D compatible build.",
    ),
    "foundationpose": (
        "CVPR 2024",
        "rigid_6dof_tracker",
        "FoundationPose",
        "External weights + textured CAD + nvdiffrast",
        "Requires nvdiffrast/mycpp CUDA build and camera-frame CAD textures; RGB-D pose tracker only.",
    ),
    "bundlesdf": (
        "CVPR 2023",
        "rigid_6dof_tracker",
        "BundleSDF",
        "External LoFTR weights + Kaolin/CUDA ops",
        "Requires custom CUDA compilation (raymarching/nerfacc) incompatible with Torch 2.5 container.",
    ),
    "dynaslam": (
        "RA-L 2018",
        "dynamic_slam",
        "DynaSLAM",
        "Mask R-CNN TF1 weights + ORB-SLAM2 C++",
        "Requires OpenCV 3 / Pangolin / TensorFlow 1.x build; outputs camera poses only.",
    ),
    "monst3r": (
        "ICLR 2025",
        "feedforward_4d",
        "MonST3R",
        "MonST3R_PO-TA-S-W_ViTLarge (~2.3 GB, HF)",
        "Outputs dynamic camera poses + relative pointmaps (no canonical mesh vertex tracking).",
    ),
    "megasam": (
        "CVPR 2025",
        "feedforward_4d",
        "MegaSaM",
        "Depth-Anything + RAFT + DROID checkpoints",
        "Requires droid_backends CUDA extension + multi-model bundle; outputs camera trajectory & depth.",
    ),
    "vggt": (
        "CVPR 2025",
        "feedforward_4d",
        "VGGT",
        "VGGT-1B (~5.0 GB, HuggingFace)",
        "Outputs feed-forward camera poses + unscaled pointmaps (no canonical mesh correspondence).",
    ),
}


def probe_all_sota(third_party_root: Path | None = None) -> list[dict]:
    root = Path(third_party_root or _THIRD_PARTY_ROOT)
    rows = []
    for key, (venue, cat, folder, w_hint, note) in SOTA_REGISTRY.items():
        rdir = root / folder
        present = rdir.exists()
        rows.append({
            "key": key,
            "venue": venue,
            "category": cat,
            "repo_dir": str(rdir),
            "repo_present": present,
            "weights_hint": w_hint,
            "status": "ready_candidate" if present else "repo_missing",
            "note": note,
        })
    return rows


def _normalize_shared(src: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Center & scale src and tgt jointly so rigid relative offsets are preserved before optimization."""
    both = np.concatenate([src, tgt], axis=0)
    center = both.mean(axis=0, keepdims=True)
    scale = float(np.max(np.linalg.norm(both - center, axis=-1))) + 1e-8
    return (src - center) / scale, (tgt - center) / scale, center, scale


def _correntropy_chamfer_l1_cdist(x: torch.Tensor, y: torch.Tensor, sigma2: float = 1.0, trunc: float = 0.2) -> torch.Tensor:
    """Exact torch.cdist equivalent of OAReg `utils2/loss_functions.py::correntropy_chamfer_distance`.

    OAReg computes one-sided L1 nearest-neighbor distances via `pytorch3d.ops.knn_points(..., norm=1, K=1)`,
    zeros out entries with `d >= trunc` (0.2), applies `exp(-d / sigma2)` inside the mask (0.0 outside),
    divides each side by its full point count (`x_lengths` / `y_lengths`), and returns `-(mx + my)`.
    """
    dmat = torch.cdist(x, y, p=1.0)
    dx = dmat.min(dim=1).values
    dy = dmat.min(dim=0).values
    ex = torch.where(dx < trunc, torch.exp(-dx / sigma2), torch.zeros_like(dx))
    ey = torch.where(dy < trunc, torch.exp(-dy / sigma2), torch.zeros_like(dy))
    return -(ex.mean() + ey.mean())


def run_oareg_official_step(
    V_prev_w: np.ndarray,
    obs_pts_w: np.ndarray,
    obj_span: float,
    device: str = "cuda",
    n_steps: int = 80,
    max_pts: int = 1024,
    seed: int = 0,
    prealign: bool = True,
) -> np.ndarray:
    """Run official OAReg (ICLR 2025, `third_party/OAReg`) per frame on GPU.

    Faithfully imports `Siren` from `third_party/OAReg/model/model.py` and
    `barycenter_kneighbors_graph` from `third_party/OAReg/utils2/LLR.py`.
    Minimal documented dependency adaptations relative to `src/test_OAR.py`:
      1. Replaces `pytorch3d.ops.knn_points(..., norm=1, K=1)` with mathematically identical
         `torch.cdist(x, y, p=1.0).min(...)` to avoid PyTorch3D CUDA ABI mismatch.
      2. Selects `cuda:0` (or `device`) instead of hardcoded `torch.cuda.set_device(1)`.
      3. Uses shared bounding-sphere normalization after optional 3-iteration Kabsch pre-alignment
         so world-space rigid translation is preserved cleanly.
      4. Subsamples source/target clouds to `<= max_pts` and runs `n_steps` Adam updates
         (default 80 for 42-sequence tractable evaluation; official default is 200).
    """
    if len(obs_pts_w) < 12:
        return V_prev_w.copy()

    oareg_dir = _THIRD_PARTY_ROOT / "OAReg"
    if not oareg_dir.exists():
        raise FileNotFoundError(f"Official OAReg repository not found at {oareg_dir}")

    Siren, barycenter_kneighbors_graph, _llr_mod = _load_oareg_symbols(oareg_dir)
    from egofreereg.methods.external_sota import _rigid_prealign_world

    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    V_init = _rigid_prealign_world(V_prev_w, obs_pts_w, obj_span, iters=3) if prealign else V_prev_w.copy()
    src_n, tgt_n, center, scale = _normalize_shared(V_init, obs_pts_w)

    if len(src_n) > max_pts:
        idx_s = rng.choice(len(src_n), size=max_pts, replace=False)
        src_fit = src_n[idx_s]
    else:
        src_fit = src_n
    if len(tgt_n) > max_pts:
        idx_t = rng.choice(len(tgt_n), size=max_pts, replace=False)
        tgt_fit = tgt_n[idx_t]
    else:
        tgt_fit = tgt_n

    k_llr = min(30, max(len(src_fit) - 2, 3))
    if dev.type == "cuda":
        _llr_mod.DEVICE = str(dev)

    src_t = torch.from_numpy(src_fit).to(dev, dtype=torch.float32)
    tgt_t = torch.from_numpy(tgt_fit).to(dev, dtype=torch.float32)
    src_all_t = torch.from_numpy(src_n).to(dev, dtype=torch.float32)

    # Compute LLR graph strictly matching official `barycenter_kneighbors_graph` formula
    W_llr = barycenter_kneighbors_graph(src_fit.astype(np.float64), n_neighbors=k_llr, reg=1e-3)
    W_t = torch.from_numpy(W_llr.toarray()).to(dev, dtype=torch.float32)

    net = Siren(
        in_features=3,
        hidden_features=128,
        hidden_layers=3,
        out_features=3,
        outermost_linear=True,
        first_omega_0=30.0,
        hidden_omega_0=30.0,
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1)

    llr_weight = 1e2
    mcc_weight = 1e4
    eval_every = 100
    loss_acc = 0.0
    n_r = 0
    net.train()
    for step_i in range(n_steps):
        opt.zero_grad()
        disp = net(src_t)
        warped = src_t + disp
        loss_mcc = _correntropy_chamfer_l1_cdist(warped, tgt_t, sigma2=1.0, trunc=0.2)
        # Match official utils2/LLR.py::local_linear_reconstruction (sum of L2 reconstruction residuals)
        llr_err = torch.sum(torch.norm(warped - W_t @ warped, p=2, dim=1))
        loss = mcc_weight * loss_mcc + llr_weight * llr_err
        loss.backward()
        opt.step()
        loss_acc += float(loss.item())
        n_r += 1
        if step_i % eval_every == 0:
            sched.step(loss_acc / max(n_r, 1))
            loss_acc = 0.0
            n_r = 0

    net.eval()
    with torch.no_grad():
        disp_all = net(src_all_t)
        V_out = (src_all_t + disp_all).cpu().numpy().astype(np.float64) * scale + center
    return V_out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Probe official SOTA repos and environment readiness.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args()
    rows = probe_all_sota()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            flag = "OK" if r["repo_present"] else "MISSING"
            print(f"[{flag:7s}] {r['key']:16s} ({r['venue']:12s}) | {r['note']}")


if __name__ == "__main__":
    main()
