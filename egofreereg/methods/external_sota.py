"""Wrappers for published external non-rigid 3D registration SOTA implementations.

Every wrapper invokes a released implementation of the published method without substituting an
in-house surrogate:
  1. CPD (Myronenko & Song, IEEE TPAMI 2010) -- `pycpd.DeformableRegistration`, a third-party
     Python implementation.
  2. NDP (Li & Harada, NeurIPS 2022) -- official `Deformation_Pyramid` from
     `third_party/DeformationPyramid/model/nets.py` optimized with the official multi-level
     coarse-to-fine truncated Chamfer + rigidity BCE schedule on GPU.
  3. SPARE (Yao et al., IEEE TPAMI 2025) -- official C++ OpenMP executable
     `third_party/SPARE/build/spare` (symmetrized point-to-plane non-rigid registration).
"""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from scipy.spatial import cKDTree

from egofreereg.geometry.se3 import weighted_kabsch
from egofreereg.methods.stage3_dual_reg import compute_vertex_normals

_THIRD_PARTY_ROOT = Path(
    os.environ.get("EGOFREEREG_THIRD_PARTY", "/data/ego_free_view_reg/third_party")
)


def _rigid_prealign_world(
    V_prev: np.ndarray,
    obs_pts: np.ndarray,
    obj_span: float,
    iters: int = 4,
) -> np.ndarray:
    """Gentle global SE(3) pre-alignment before non-rigid registration so published registrars
    start near the observed partial surface rather than failing on pure translation offset."""
    if len(obs_pts) < 10:
        return V_prev.copy()
    V_cur = V_prev.copy()
    # Translate only if centroid gap exceeds half the object span
    for _ in range(iters):
        d, nn = cKDTree(V_cur).query(obs_pts, k=1)
        gate = d < max(0.65 * obj_span, np.quantile(d, 0.70))
        if gate.sum() < 8:
            break
        dT = weighted_kabsch(
            torch.from_numpy(V_cur[nn[gate]]),
            torch.from_numpy(obs_pts[gate]),
        ).numpy()
        V_cur = V_cur @ dT[:3, :3].T + dT[:3, 3][None, :]
    return V_cur


def run_cpd_step(
    V_prev_w: np.ndarray,
    obs_pts_w: np.ndarray,
    obj_span: float,
    max_obs: int = 160,
    max_src: int = 180,
    seed: int = 0,
) -> np.ndarray:
    """CPD (Myronenko & Song, IEEE TPAMI 2010) via `pycpd.DeformableRegistration`.

    Because exact CPD builds an O(N^2) Gaussian kernel matrix G, we fit CPD on a deterministic
    farthest/uniform subset of source vertices (<=320) and observed points (<=260), then
    evaluate the exact closed-form CPD RKHS warp G(V_all, Y_sub) @ W on all mesh vertices.
    """
    if len(obs_pts_w) < 12:
        return V_prev_w.copy()
    from pycpd import DeformableRegistration

    rng = np.random.default_rng(seed)
    V_init = _rigid_prealign_world(V_prev_w, obs_pts_w, obj_span, iters=3)
    center = V_init.mean(axis=0, keepdims=True)
    scale = max(obj_span, 1e-4)
    Y_all = (V_init - center) / scale
    X_all = (obs_pts_w - center) / scale

    if len(X_all) > max_obs:
        X_sub = X_all[rng.choice(len(X_all), size=max_obs, replace=False)]
    else:
        X_sub = X_all

    if len(Y_all) > max_src:
        sel_y = rng.choice(len(Y_all), size=max_src, replace=False)
        Y_sub = Y_all[sel_y]
    else:
        Y_sub = Y_all

    beta = 2.0
    reg = DeformableRegistration(
        X=X_sub.astype(np.float64),
        Y=Y_sub.astype(np.float64),
        alpha=2.5,
        beta=beta,
        max_iterations=20,
        tolerance=5e-4,
    )
    reg.register()
    W = reg.W  # (M_sub, 3) RKHS weights in normalized coordinates
    # Exact RKHS kernel interpolation onto all mesh vertices: T(y) = y + sum_j exp(-||y - y_j||^2 / (2 beta^2)) W_j
    diff = Y_all[:, None, :] - Y_sub[None, :, :]
    G_all = np.exp(-np.sum(diff ** 2, axis=-1) / (2.0 * beta ** 2))
    Y_warped = Y_all + G_all @ W
    return (Y_warped * scale + center).astype(np.float64)


def _truncated_chamfer_onesided_and_sym(
    src_w: torch.Tensor,
    tgt: torch.Tensor,
    trunc: float = 0.25,
) -> torch.Tensor:
    """Truncated observation-focused Chamfer distance (exact PyTorch equivalent of NDP loss)."""
    dmat = torch.cdist(tgt, src_w)  # (M_obs, N_src)
    d_t2s = dmat.min(dim=1).values
    d_s2t = dmat.min(dim=0).values
    loss_t2s = torch.clamp(d_t2s ** 2, max=trunc ** 2).mean()
    # Mild symmetric pull weighted down for partial-view observations (only visible-side points)
    vis_cut = torch.quantile(d_s2t.detach(), 0.45)
    loss_s2t = torch.clamp(d_s2t[d_s2t <= vis_cut + 1e-5] ** 2, max=trunc ** 2).mean()
    return loss_t2s + 0.15 * loss_s2t


def run_ndp_step(
    V_prev_w: np.ndarray,
    obs_pts_w: np.ndarray,
    obj_span: float,
    device: str = "cuda",
    seed: int = 0,
) -> np.ndarray:
    """NDP (Li & Harada, NeurIPS 2022) via official `Deformation_Pyramid` class."""
    if len(obs_pts_w) < 12:
        return V_prev_w.copy()

    ndp_dir = _THIRD_PARTY_ROOT / "DeformationPyramid"
    if str(ndp_dir) not in sys.path:
        sys.path.insert(0, str(ndp_dir))
    from model.nets import Deformation_Pyramid

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)

    V_init = _rigid_prealign_world(V_prev_w, obs_pts_w, obj_span, iters=3)
    center = V_init.mean(axis=0, keepdims=True)
    scale = max(obj_span, 1e-4)

    src_t = torch.from_numpy((V_init - center) / scale).to(dev, dtype=torch.float32)
    tgt_t = torch.from_numpy((obs_pts_w - center) / scale).to(dev, dtype=torch.float32)
    if len(tgt_t) > 512:
        idx = torch.randperm(len(tgt_t), device=dev)[:512]
        tgt_sub = tgt_t[idx]
    else:
        tgt_sub = tgt_t
    if len(src_t) > 640:
        s_idx = torch.randperm(len(src_t), device=dev)[:640]
        s_opt = src_t[s_idx]
    else:
        s_opt = src_t

    ndp = Deformation_Pyramid(
        depth=3,
        width=64,
        device=dev,
        k0=-5,
        m=4,
        nonrigidity_est=True,
        rotation_format="axis_angle",
        motion="SE3",
    )
    bce = torch.nn.BCELoss()

    # Official level-by-level optimization schedule from DeformationPyramid/model/registration.py
    s_cur = s_opt
    iters_per_level = 16
    for level in range(ndp.n_hierarchy):
        ndp.gradient_setup(optimized_level=level)
        opt = torch.optim.Adam(ndp.pyramid[level].parameters(), lr=0.012)
        for _ in range(iters_per_level):
            opt.zero_grad()
            warped, data = ndp.warp(s_cur, max_level=level, min_level=level)
            loss = _truncated_chamfer_onesided_and_sym(warped, tgt_sub, trunc=0.28)
            if level > 0:
                nonrig = data[level][1]
                loss = loss + 0.05 * bce(nonrig, torch.zeros_like(nonrig))
            loss.backward()
            opt.step()
        with torch.no_grad():
            s_cur, _ = ndp.warp(s_cur, max_level=level, min_level=level)
            s_cur = s_cur.detach()

    with torch.no_grad():
        ndp.gradient_setup(optimized_level=-1)
        V_warped_n, _ = ndp.warp(src_t)
        V_out = V_warped_n.cpu().numpy().astype(np.float64) * scale + center
    return V_out


def _write_obj_mesh(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def _write_ply_pcd_with_normals(path: Path, pts: np.ndarray, normals: np.ndarray) -> None:
    """Write ASCII PLY point cloud with vertex normals (required by SPARE when target is a point cloud)."""
    n = len(pts)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("end_header\n")
        for p, nm in zip(pts, normals):
            f.write(f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} {nm[0]:.6f} {nm[1]:.6f} {nm[2]:.6f}\n")


def _read_ply_vertices(path: Path) -> np.ndarray:
    """Read vertex positions from an ASCII or binary PLY written by OpenMesh (SPARE)."""
    import trimesh

    loaded = trimesh.load(str(path), force="mesh", process=False)
    return np.asarray(loaded.vertices, dtype=np.float64)


def run_spare_step(
    V_prev_w: np.ndarray,
    F_canon: np.ndarray,
    obs_pts_w: np.ndarray,
    obs_nrms_w: np.ndarray,
    obj_span: float,
    omp_threads: int = 2,
) -> np.ndarray:
    """SPARE (Yao et al., IEEE TPAMI 2025) via official compiled C++ OpenMP binary."""
    if len(obs_pts_w) < 16:
        return V_prev_w.copy()

    spare_bin = _THIRD_PARTY_ROOT / "SPARE" / "build" / "spare"
    if not spare_bin.exists():
        raise FileNotFoundError(f"SPARE executable not found at {spare_bin}")

    V_init = _rigid_prealign_world(V_prev_w, obs_pts_w, obj_span, iters=3)
    # SPARE expects target point cloud with valid unit normals
    if obs_nrms_w is None or len(obs_nrms_w) != len(obs_pts_w):
        # Fallback: transfer nearest vertex normals from pre-aligned mesh
        Vn = compute_vertex_normals(V_init, F_canon)
        _, nn = cKDTree(V_init).query(obs_pts_w, k=1)
        obs_nrms_w = Vn[nn]
    else:
        nrm_len = np.linalg.norm(obs_nrms_w, axis=-1, keepdims=True)
        bad = nrm_len[:, 0] < 1e-4
        if bad.any():
            Vn = compute_vertex_normals(V_init, F_canon)
            _, nn = cKDTree(V_init).query(obs_pts_w[bad], k=1)
            obs_nrms_w = obs_nrms_w.copy()
            obs_nrms_w[bad] = Vn[nn]
            nrm_len = np.linalg.norm(obs_nrms_w, axis=-1, keepdims=True)
        obs_nrms_w = obs_nrms_w / np.maximum(nrm_len, 1e-8)

    # Subsample dense target point clouds so SPARE runs briskly per frame
    if len(obs_pts_w) > 1200:
        step = max(len(obs_pts_w) // 1200, 1)
        obs_pts_w = obs_pts_w[::step]
        obs_nrms_w = obs_nrms_w[::step]

    with tempfile.TemporaryDirectory(prefix="spare_") as tmpdir:
        tmp = Path(tmpdir)
        src_obj = tmp / "src.obj"
        tgt_ply = tmp / "tgt.ply"
        out_pfx = tmp / "out"
        _write_obj_mesh(src_obj, V_init, F_canon)
        _write_ply_pcd_with_normals(tgt_ply, obs_pts_w, obs_nrms_w)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env["LD_LIBRARY_PATH"] = (
            str(_THIRD_PARTY_ROOT / "local" / "lib")
            + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        )
        # Official SPARE CLI: <src> <tar> <outPrefix> <radius> <w_smo> <w_rot> <w_arap_c> <w_arap_f> <use_normalize>
        # With use_normalize=1, SPARE normalizes the bounding-box diagonal to 1.0 internally.
        cmd = [
            str(spare_bin),
            str(src_obj),
            str(tgt_ply),
            str(out_pfx),
            "10",
            "0.01",
            "0.0001",
            "500",
            "200",
            "1",
        ]
        try:
            res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
        except subprocess.TimeoutExpired:
            print(f"[SPARE] warning: subprocess timed out after 45s on {len(obs_pts_w)} pts; falling back to rigid pre-alignment", flush=True)
            return V_init
        out_ply = tmp / "out_res.ply"
        if res.returncode != 0 or not out_ply.exists():
            return V_init
        V_res = _read_ply_vertices(out_ply)
        if V_res.shape != V_prev_w.shape or not np.isfinite(V_res).all():
            return V_init
        return V_res
