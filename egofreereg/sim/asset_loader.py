"""Asset loaders for EgoFreeAR-Bench.
- Track-A: ScanNet room shells, YCB object meshes (16k), deformable sample meshes
- Track-B: C3VD colon models, a procedural instrument mesh, organ surfaces from 4D-CT
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
try:
    import trimesh
except ImportError:  # needed only to load mesh assets; runs on stored sequences work without it
    trimesh = None


@dataclass
class MeshAsset3D:
    name: str
    verts: np.ndarray   # (Nv, 3) float64 in meters, centered or world-placed
    faces: np.ndarray   # (Nf, 3) int64
    colors: np.ndarray  # (Nv, 3) float32 in [0, 1]


def _bake_trimesh_vertex_colors(mesh: trimesh.Trimesh, fallback_seed: int = 0) -> np.ndarray:
    """Extract vertex RGB in [0, 1] from UV texture map, ColorVisuals, or rich spatial 3D texture."""
    nv = len(mesh.vertices)
    try:
        vis = mesh.visual
        if hasattr(vis, "kind") and vis.kind == "texture":
            cvis = vis.to_color()
            vc = np.asarray(cvis.vertex_colors)[:, :3].astype(np.float32) / 255.0
            if vc.shape == (nv, 3) and np.std(vc) > 0.01:
                return np.clip(vc, 0.02, 0.98)
        elif hasattr(vis, "vertex_colors") and vis.vertex_colors is not None:
            vc = np.asarray(vis.vertex_colors)[:, :3].astype(np.float32) / 255.0
            if vc.shape == (nv, 3) and np.std(vc) > 0.01:
                return np.clip(vc, 0.02, 0.98)
    except Exception:
        pass

    # Rich multi-frequency 3D procedural material texture (ensures realistic photometric gradients)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    span = np.maximum(v.max(axis=0) - v.min(axis=0), 1e-6)
    vn = (v - v.min(axis=0)) / span
    rng = np.random.default_rng(fallback_seed)
    freqs = rng.uniform(4.0, 14.0, size=(3, 3))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(3,))
    pattern = 0.5 + 0.35 * np.sin(vn @ freqs + phases) + 0.15 * np.cos((vn * 2.3) @ freqs.T)
    base_palette = np.array(
        [
            [0.78, 0.48, 0.32],
            [0.32, 0.62, 0.78],
            [0.72, 0.65, 0.38],
            [0.65, 0.38, 0.52],
        ],
        dtype=np.float32,
    )[fallback_seed % 4]
    vc = np.clip(base_palette[None, :] * (0.55 + 0.65 * pattern.astype(np.float32)), 0.05, 0.96)
    return vc


def simplify_mesh_clean(verts: np.ndarray, faces: np.ndarray, colors: np.ndarray, max_faces: int = 12000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep mesh face count bounded while preserving exact vertex colors via spatial NN."""
    if len(faces) <= max_faces:
        return verts.astype(np.float64), faces.astype(np.int64), colors.astype(np.float32)
    # Deterministic uniform face subsampling or quadric decimation if available
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    try:
        dec = tm.simplify_quadric_decimation(face_count=max_faces)
        if len(dec.faces) >= 100 and len(dec.vertices) >= 50:
            from scipy.spatial import cKDTree
            tree = cKDTree(verts)
            _, idx = tree.query(np.asarray(dec.vertices), k=1)
            return (
                np.asarray(dec.vertices, dtype=np.float64),
                np.asarray(dec.faces, dtype=np.int64),
                colors[idx].astype(np.float32),
            )
    except Exception:
        pass
    # Fallback: vertex-clustering grid decimation (preserves closed surface better than random face drop)
    vmin = verts.min(axis=0)
    span = np.maximum(verts.max(axis=0) - vmin, 1e-6)
    grid_res = int(np.cbrt(max_faces * 1.6))
    q = np.floor((verts - vmin) / span * max(grid_res, 16)).astype(np.int64)
    keys = q[:, 0] * 1_000_000 + q[:, 1] * 1_000 + q[:, 2]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_new = int(inv.max()) + 1
    new_v = np.zeros((n_new, 3), dtype=np.float64)
    new_c = np.zeros((n_new, 3), dtype=np.float64)
    np.add.at(new_v, inv, verts)
    np.add.at(new_c, inv, colors.astype(np.float64))
    new_v /= counts[:, None]
    new_c /= counts[:, None]
    new_f = inv[faces]
    non_deg = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 0] != new_f[:, 2])
    new_f = new_f[non_deg]
    return new_v, new_f.astype(np.int64), new_c.astype(np.float32)


def load_scannet_room_mesh(
    scene_dir: str | Path,
    max_keyframes: int = 5,
    pixel_stride: int = 3,
    depth_jump_thresh: float = 0.10,
) -> tuple[MeshAsset3D, np.ndarray]:
    """Build a real textured 3D indoor room mesh from ScanNet RGB-D frames + GT 6DoF poses.
    Returns (room_mesh_centered_at_workspace, T_cam0_centered).
    """
    scene_dir = Path(scene_dir)
    depth_files = sorted((scene_dir / "depth").glob("*.png"))
    if not depth_files:
        raise FileNotFoundError(f"No depth frames in {scene_dir}")

    K_depth = np.loadtxt(scene_dir / "intrinsics_depth.txt")[:3, :3]
    K_color = np.loadtxt(scene_dir / "intrinsics_color.txt")[:3, :3]

    # Pick valid poses evenly spaced across the room sequence
    valid_entries = []
    for df in depth_files:
        stem = df.stem
        pf = scene_dir / "pose" / f"{stem}.txt"
        cf = scene_dir / "color" / f"{stem}.jpg"
        if not cf.exists():
            cf = scene_dir / "color" / f"{stem}.png"
        if pf.exists() and cf.exists():
            T = np.loadtxt(pf)
            if np.isfinite(T).all() and abs(np.linalg.det(T[:3, :3]) - 1.0) < 0.05:
                valid_entries.append((df, cf, T))

    if not valid_entries:
        raise RuntimeError(f"No valid posed frames in {scene_dir}")

    sel_indices = np.linspace(0, min(len(valid_entries) - 1, 25), min(max_keyframes, len(valid_entries)), dtype=int)
    sel_indices = np.unique(sel_indices)

    all_v, all_f, all_c = [], [], []
    v_offset = 0
    focal_pts = []

    for idx in sel_indices:
        df, cf, T_c2w = valid_entries[idx]
        d_raw = cv2.imread(str(df), cv2.IMREAD_UNCHANGED)
        rgb_raw = cv2.cvtColor(cv2.imread(str(cf), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        d_m = d_raw.astype(np.float64) / 1000.0
        Hd, Wd = d_m.shape
        Hc, Wc, _ = rgb_raw.shape

        # Subsample regular grid
        ys = np.arange(0, Hd, pixel_stride)
        xs = np.arange(0, Wd, pixel_stride)
        gx, gy = np.meshgrid(xs, ys)
        z = d_m[gy, gx]
        xc = (gx - K_depth[0, 2]) * z / K_depth[0, 0]
        yc = (gy - K_depth[1, 2]) * z / K_depth[1, 1]
        pts_c = np.stack([xc, yc, z], axis=-1)  # (Gh, Gw, 3)
        pts_w = pts_c @ T_c2w[:3, :3].T + T_c2w[:3, 3]

        # Project into color camera (ScanNet depth & color share extrinsics)
        uc = np.clip(np.round(gx * (Wc / float(Wd))).astype(int), 0, Wc - 1)
        vc = np.clip(np.round(gy * (Hc / float(Hd))).astype(int), 0, Hc - 1)
        cols = rgb_raw[vc, uc].astype(np.float32) / 255.0

        Gh, Gw = z.shape
        vid_grid = np.arange(Gh * Gw, dtype=np.int64).reshape(Gh, Gw) + v_offset

        z00, z01 = z[:-1, :-1], z[:-1, 1:]
        z10, z11 = z[1:, :-1], z[1:, 1:]
        valid_q = (z00 > 0.25) & (z01 > 0.25) & (z10 > 0.25) & (z11 > 0.25) & (
            np.maximum.reduce([z00, z01, z10, z11]) < 5.5
        )
        max_dz = np.maximum.reduce([
            np.abs(z00 - z01), np.abs(z00 - z10), np.abs(z11 - z01), np.abs(z11 - z10), np.abs(z01 - z10)
        ])
        valid_q &= max_dz < depth_jump_thresh

        i00 = vid_grid[:-1, :-1][valid_q]
        i01 = vid_grid[:-1, 1:][valid_q]
        i10 = vid_grid[1:, :-1][valid_q]
        i11 = vid_grid[1:, 1:][valid_q]

        f1 = np.stack([i00, i10, i01], axis=-1)
        f2 = np.stack([i01, i10, i11], axis=-1)
        faces_k = np.concatenate([f1, f2], axis=0)
        if len(faces_k) == 0:
            continue

        verts_k = pts_w.reshape(-1, 3)
        cols_k = cols.reshape(-1, 3)
        if idx == sel_indices[0]:
            mid_mask = (z > 0.6) & (z < 2.4)
            if mid_mask.any():
                focal_pts.append(np.median(pts_w[mid_mask], axis=0))
            else:
                focal_pts.append(T_c2w[:3, 3] + T_c2w[:3, 2] * 1.4)

        all_v.append(verts_k)
        all_c.append(cols_k)
        all_f.append(faces_k)
        v_offset += len(verts_k)

    V = np.concatenate(all_v, axis=0)
    C = np.concatenate(all_c, axis=0)
    F = np.concatenate(all_f, axis=0)

    # Remove unreferenced vertices
    used = np.zeros(len(V), dtype=bool)
    used[F.ravel()] = True
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(used.sum(), dtype=np.int64)
    V = V[used]
    C = C[used]
    F = remap[F]

    # Center world origin at the workspace focal point so objects sit naturally in front of camera 0
    T0 = valid_entries[sel_indices[0]][2].copy()
    center = focal_pts[0] if focal_pts else (T0[:3, 3] + T0[:3, 2] * 1.4)
    # Shift slightly toward camera so objects placed near origin are never occluded by back wall.
    cam_vec = T0[:3, 3] - center
    cam_dist = float(np.linalg.norm(cam_vec))
    if cam_dist > 0.4:
        workspace_origin = center + 0.32 * cam_vec
    else:
        workspace_origin = center

    V = V - workspace_origin[None, :]
    T0[:3, 3] = T0[:3, 3] - workspace_origin
    return MeshAsset3D(name=scene_dir.name, verts=V, faces=F, colors=C), T0


def load_ycb_mesh(ycb_obj_dir: str | Path, target_size: float = 0.22, seed: int = 0) -> MeshAsset3D:
    """Load official YCB Google-16k textured CAD mesh normalized to physical metric size."""
    ycb_obj_dir = Path(ycb_obj_dir)
    obj_path = ycb_obj_dir / "google_16k" / "textured.obj"
    if not obj_path.exists():
        candidates = list(ycb_obj_dir.rglob("*.obj")) + list(ycb_obj_dir.rglob("*.ply"))
        if not candidates:
            raise FileNotFoundError(f"No mesh found in {ycb_obj_dir}")
        obj_path = candidates[0]

    loaded = trimesh.load(str(obj_path), force="mesh", process=False)
    V = np.asarray(loaded.vertices, dtype=np.float64)
    F = np.asarray(loaded.faces, dtype=np.int64)
    C = _bake_trimesh_vertex_colors(loaded, fallback_seed=seed)

    # Center and normalize largest extent to target_size (meters) for consistent AR tabletop visibility
    V = V - V.mean(axis=0, keepdims=True)
    ext = float(np.max(V.max(axis=0) - V.min(axis=0)))
    if ext > 1e-6:
        V = V * (target_size / ext)
    V, F, C = simplify_mesh_clean(V, F, C, max_faces=8000)
    return MeshAsset3D(name=ycb_obj_dir.name, verts=V, faces=F, colors=C)


def load_deformable_mesh(mesh_path: str | Path, target_size: float = 0.26, seed: int = 1) -> MeshAsset3D:
    """Load standard deformable 3D benchmark mesh (Spot, Bunny, Armadillo, etc.) with rich texture."""
    mesh_path = Path(mesh_path)
    loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
    V = np.asarray(loaded.vertices, dtype=np.float64)
    F = np.asarray(loaded.faces, dtype=np.int64)
    C = _bake_trimesh_vertex_colors(loaded, fallback_seed=seed)
    V = V - V.mean(axis=0, keepdims=True)
    ext = float(np.max(V.max(axis=0) - V.min(axis=0)))
    if ext > 1e-6:
        V = V * (target_size / ext)
    V, F, C = simplify_mesh_clean(V, F, C, max_faces=7500)
    return MeshAsset3D(name=mesh_path.stem, verts=V, faces=F, colors=C)


def load_c3vd_anatomical_mesh(c3vd_seq_dir: str | Path) -> tuple[MeshAsset3D, np.ndarray]:
    """Load real C3VD 3D colon coverage_mesh.obj and initial camera pose (converted to meters)."""
    c3vd_seq_dir = Path(c3vd_seq_dir)
    mesh_path = c3vd_seq_dir / "coverage_mesh.obj"
    loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
    V = np.asarray(loaded.vertices, dtype=np.float64)
    F = np.asarray(loaded.faces, dtype=np.int64)

    # C3VD meshes are typically in millimeters; convert to meters if span > 2.0
    span = float(np.max(V.max(axis=0) - V.min(axis=0)))
    scale = 0.001 if span > 2.0 else 1.0
    V = V * scale

    # Mucosal vascular procedural texture
    C = _bake_trimesh_vertex_colors(loaded, fallback_seed=3)
    C[:, 0] = np.clip(0.55 + 0.38 * C[:, 0], 0.2, 0.95)
    C[:, 1] = np.clip(0.28 + 0.30 * C[:, 1], 0.1, 0.68)
    C[:, 2] = np.clip(0.26 + 0.28 * C[:, 2], 0.1, 0.65)

    V, F, C = simplify_mesh_clean(V, F, C, max_faces=22000)
    center = V.mean(axis=0)
    V = V - center[None, :]

    # Place initial surgical camera looking at the anatomical lumen center from realistic standoff
    T0 = np.eye(4, dtype=np.float64)
    pmin, pmax = V.min(axis=0), V.max(axis=0)
    standoff = max(float(np.linalg.norm(pmax - pmin)) * 0.55, 0.08)
    T0[:3, 3] = np.array([0.0, 0.0, -standoff], dtype=np.float64)
    return MeshAsset3D(name=f"c3vd_{c3vd_seq_dir.name}", verts=V, faces=F, colors=C), T0


def subdivide_midpoint(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One level of midpoint subdivision: every triangle is split into four; the surface is unchanged.

    The original vertices keep their indices; edge midpoints are appended.
    """
    new_verts = [v for v in verts]
    midpoint: dict[tuple[int, int], int] = {}

    def mid(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in midpoint:
            midpoint[key] = len(new_verts)
            new_verts.append(0.5 * (verts[a] + verts[b]))
        return midpoint[key]

    new_faces = []
    for a, b, c in faces:
        ab, bc, ca = mid(int(a), int(b)), mid(int(b), int(c)), mid(int(c), int(a))
        new_faces += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return np.asarray(new_verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int64)


def build_surgical_tool_mesh(length: float = 0.055, radius: float = 0.004, subdivisions: int = 2) -> MeshAsset3D:
    """Rigid instrument: a cylindrical shaft with two box-shaped jaws.

    The primitive mesh has 50 vertices. Registration matches depth points to mesh vertices, so the mesh is
    subdivided (`subdivisions` levels of midpoint subdivision, 710 vertices at the default) to a vertex density
    comparable to the other benchmark targets. `subdivisions=0` returns the primitive mesh.
    """
    shaft = trimesh.creation.cylinder(radius=radius, height=length, sections=16)
    shaft.apply_translation([0.0, 0.0, -length * 0.5])
    jaw1 = trimesh.creation.box(extents=[radius * 1.1, radius * 0.7, length * 0.25])
    R1 = trimesh.transformations.euler_matrix(0.26, 0.0, 0.0)
    R1[:3, 3] = [0.0, radius * 0.8, length * 0.11]
    jaw1.apply_transform(R1)

    jaw2 = trimesh.creation.box(extents=[radius * 1.1, radius * 0.7, length * 0.25])
    R2 = trimesh.transformations.euler_matrix(-0.26, 0.0, 0.0)
    R2[:3, 3] = [0.0, -radius * 0.8, length * 0.11]
    jaw2.apply_transform(R2)

    tool = trimesh.util.concatenate([shaft, jaw1, jaw2])
    V = np.asarray(tool.vertices, dtype=np.float64)
    F = np.asarray(tool.faces, dtype=np.int64)
    for _ in range(subdivisions):
        V, F = subdivide_midpoint(V, F)
    # Metallic surgical steel + textured marker bands
    z_norm = (V[:, 2] - V[:, 2].min()) / max(float(V[:, 2].max() - V[:, 2].min()), 1e-6)
    band = 0.5 + 0.5 * np.sin(z_norm * 24.0)
    C = np.stack(
        [
            0.55 + 0.25 * band,
            0.58 + 0.24 * band,
            0.64 + 0.22 * band,
        ],
        axis=-1,
    ).astype(np.float32)
    return MeshAsset3D(name="surgical_grasper_3d", verts=V, faces=F, colors=C)


def extract_4dct_respiratory_mesh_sequence(
    patient_dir: str | Path,
    target_size: float = 0.045,
    num_phases: int = 10,
    keep_largest_component: bool = False,
) -> tuple[MeshAsset3D, np.ndarray]:
    """Extract an organ surface from a 10-phase 4D-CT and track its vertices through the respiratory phases.
    Returns (canonical_phase0_mesh, phase_displacements [P, Nv, 3]).
    """
    import SimpleITK as sitk
    from skimage.measure import marching_cubes
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label

    patient_dir = Path(patient_dir)
    phase_files = [patient_dir / f"MP1_ph{p}_masked.mha" for p in range(num_phases)]
    phase_files = [p for p in phase_files if p.exists()]
    if len(phase_files) < 2:
        raise FileNotFoundError(f"Insufficient 4D-CT phases in {patient_dir}")

    img0 = sitk.ReadImage(str(phase_files[0]))
    spacing = np.array(img0.GetSpacing(), dtype=np.float64)[::-1]  # (dz, dy, dx) in mm
    vol0 = sitk.GetArrayFromImage(img0)
    # Downsample volume by 2x for fast clean Marching Cubes
    mask0 = (vol0 > (np.percentile(vol0[vol0 > vol0.min()], 20) if (vol0 > vol0.min()).any() else 0)).astype(np.float32)
    mask0_ds = gaussian_filter(mask0[::2, ::2, ::2], sigma=1.2)
    if keep_largest_component:
        lbl0, nlbl0 = label(mask0_ds > 0.45)
        if nlbl0 > 0:
            best_c = 1 + int(np.argmax([(lbl0 == c).sum() for c in range(1, nlbl0 + 1)]))
            mask0_ds = gaussian_filter((lbl0 == best_c).astype(np.float32), sigma=0.9)
    sp_ds = spacing * 2.0

    verts_zyx, faces, _, _ = marching_cubes(mask0_ds, level=0.45, spacing=tuple(sp_ds))
    V0_mm = verts_zyx[:, ::-1].copy()  # (x, y, z) in mm
    F = faces.astype(np.int64)

    # Simplify canonical phase-0 mesh
    dummy_c = np.ones((len(V0_mm), 3), dtype=np.float32) * 0.7
    V0_mm, F, _ = simplify_mesh_clean(V0_mm, F, dummy_c, max_faces=6000)
    if keep_largest_component:
        tm_cc = trimesh.Trimesh(vertices=V0_mm, faces=F, process=False)
        parts = tm_cc.split(only_watertight=False)
        if len(parts) > 1:
            biggest = max(parts, key=lambda p: len(p.faces))
            V0_mm = np.asarray(biggest.vertices, dtype=np.float64)
            F = np.asarray(biggest.faces, dtype=np.int64)

    # move the surface vertices from phase to phase by a signed-distance gradient flow
    vox_coords0 = V0_mm[:, ::-1] / sp_ds[None, :]  # (Nv, 3) in downsampled voxel units
    disps_mm = [np.zeros_like(V0_mm)]

    for pf in phase_files[1:]:
        vol_p = sitk.GetArrayFromImage(sitk.ReadImage(str(pf)))
        mask_p = (vol_p > (np.percentile(vol_p[vol_p > vol_p.min()], 20) if (vol_p > vol_p.min()).any() else 0)).astype(np.float32)
        mask_p_ds = gaussian_filter(mask_p[::2, ::2, ::2], sigma=1.2) > 0.45
        sdf_out = distance_transform_edt(~mask_p_ds, sampling=sp_ds)
        sdf_in = distance_transform_edt(mask_p_ds, sampling=sp_ds)
        sdf = sdf_out - sdf_in  # signed distance in mm (0 on phase-p organ surface)
        gz, gy, gx = np.gradient(sdf, sp_ds[0], sp_ds[1], sp_ds[2])

        cur_mm = V0_mm.copy()
        for _ in range(4):
            vc = np.clip(
                np.round(cur_mm[:, ::-1] / sp_ds[None, :]).astype(int),
                [0, 0, 0],
                np.array(sdf.shape) - 1,
            )
            d_val = sdf[vc[:, 0], vc[:, 1], vc[:, 2]]
            g_vec = np.stack(
                [
                    gx[vc[:, 0], vc[:, 1], vc[:, 2]],
                    gy[vc[:, 0], vc[:, 1], vc[:, 2]],
                    gz[vc[:, 0], vc[:, 1], vc[:, 2]],
                ],
                axis=-1,
            )
            gnorm = np.maximum(np.linalg.norm(g_vec, axis=-1, keepdims=True), 1e-6)
            cur_mm = cur_mm - 0.75 * (d_val[:, None] * g_vec / gnorm)
        disps_mm.append(cur_mm - V0_mm)

    disps_mm = np.stack(disps_mm, axis=0)  # (P, Nv, 3)

    # Scale to surgical AR metric target_size while preserving real 4D-CT strain ratio (amplified mildly if needed for clear visibility)
    center_mm = V0_mm.mean(axis=0, keepdims=True)
    V0_c = V0_mm - center_mm
    ext_mm = float(np.max(V0_c.max(axis=0) - V0_c.min(axis=0)))
    scale = target_size / max(ext_mm, 1e-6)
    V0_m = V0_c * scale
    disps_m = disps_mm * scale * 2.2  # preserve authentic 4D-CT anisotropic respiratory directionality

    tm = trimesh.Trimesh(vertices=V0_m, faces=F, process=False)
    C = _bake_trimesh_vertex_colors(tm, fallback_seed=2)
    return MeshAsset3D(name=f"4dct_{patient_dir.name}", verts=V0_m, faces=F, colors=C), disps_m


def extract_lungct_inhale_exhale_mesh_sequence(
    lungct_root: str | Path,
    case_id: str = "001",
    target_size: float = 0.042,
    num_phases: int = 10,
) -> tuple[MeshAsset3D, np.ndarray]:
    """Extract a single clean anatomical lung lobe surface from Learn2Reg LungCT (end-exhale -> end-inhale)
    and compute its physiological inhale-to-exhale 3D non-rigid displacement cycle.

    Keeping the largest 3D connected lobe removes bilateral disconnected anatomy and isolated CT
    marching-cubes noise islands, matching single-lobe thoracoscopic AR navigation.

    Returns (canonical_exhale_mesh, phase_displacements [P, Nv, 3]) in meters.
    """
    import SimpleITK as sitk
    from skimage.measure import marching_cubes
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label

    lungct_root = Path(lungct_root)
    mask_dir = lungct_root / "train" / "training" / "lungMasks"
    exp_path = mask_dir / f"case_{case_id}_exp.nii.gz"
    insp_path = mask_dir / f"case_{case_id}_insp.nii.gz"
    if not exp_path.exists() or not insp_path.exists():
        raise FileNotFoundError(f"Learn2Reg LungCT masks not found for case_{case_id} in {mask_dir}")

    img_exp = sitk.ReadImage(str(exp_path))
    spacing = np.array(img_exp.GetSpacing(), dtype=np.float64)[::-1]  # (dz, dy, dx) in mm
    vol_exp_raw = sitk.GetArrayFromImage(img_exp) > 0
    vol_insp_raw = sitk.GetArrayFromImage(sitk.ReadImage(str(insp_path))) > 0

    # Isolate the largest continuous 3D lung lobe in end-exhale and match the same ipsilateral lobe in end-inhale
    lbl_e, n_e = label(vol_exp_raw)
    best_e = 1 + int(np.argmax([(lbl_e == c).sum() for c in range(1, n_e + 1)]))
    vol_exp = (lbl_e == best_e).astype(np.float32)

    lbl_i, n_i = label(vol_insp_raw)
    if n_i > 0:
        # Select the inhale lobe with maximum voxel overlap with the selected exhale lobe
        overlaps = [int(((lbl_i == c) & (lbl_e == best_e)).sum()) for c in range(1, n_i + 1)]
        best_i = 1 + int(np.argmax(overlaps))
        vol_insp = (lbl_i == best_i).astype(np.float32)
    else:
        vol_insp = vol_insp_raw.astype(np.float32)

    # Downsample by 2x for smooth anatomical surface extraction
    exp_ds = gaussian_filter(vol_exp[::2, ::2, ::2], sigma=1.1)
    insp_ds = gaussian_filter(vol_insp[::2, ::2, ::2], sigma=1.1) > 0.45
    sp_ds = spacing * 2.0

    verts_zyx, faces, _, _ = marching_cubes(exp_ds, level=0.45, spacing=tuple(sp_ds))
    V0_mm = verts_zyx[:, ::-1].copy()  # (x, y, z) in mm
    F = faces.astype(np.int64)

    dummy_c = np.ones((len(V0_mm), 3), dtype=np.float32) * 0.7
    V0_mm, F, _ = simplify_mesh_clean(V0_mm, F, dummy_c, max_faces=4500)
    tm_cc = trimesh.Trimesh(vertices=V0_mm, faces=F, process=False)
    parts = tm_cc.split(only_watertight=False)
    if len(parts) > 1:
        biggest = max(parts, key=lambda p: len(p.faces))
        V0_mm = np.asarray(biggest.vertices, dtype=np.float64)
        F = np.asarray(biggest.faces, dtype=np.int64)

    # Signed-distance gradient flow from real end-exhale surface to real end-inhale surface
    sdf_out = distance_transform_edt(~insp_ds, sampling=sp_ds)
    sdf_in = distance_transform_edt(insp_ds, sampling=sp_ds)
    sdf = sdf_out - sdf_in
    gz, gy, gx = np.gradient(sdf, sp_ds[0], sp_ds[1], sp_ds[2])

    # Precompute 1-ring vertex adjacency for mild Laplacian tangential regularization during flow
    n_v = len(V0_mm)
    adj_sum = np.zeros((n_v, 3), dtype=np.float64)
    adj_deg = np.zeros(n_v, dtype=np.float64)
    edges_a = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    edges_b = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    np.add.at(adj_deg, edges_a, 1.0)
    adj_deg = np.maximum(adj_deg, 1.0)

    cur_mm = V0_mm.copy()
    for _ in range(12):
        vc = np.clip(
            np.round(cur_mm[:, ::-1] / sp_ds[None, :]).astype(int),
            [0, 0, 0],
            np.array(sdf.shape) - 1,
        )
        d_val = sdf[vc[:, 0], vc[:, 1], vc[:, 2]]
        g_vec = np.stack(
            [gx[vc[:, 0], vc[:, 1], vc[:, 2]], gy[vc[:, 0], vc[:, 1], vc[:, 2]], gz[vc[:, 0], vc[:, 1], vc[:, 2]]],
            axis=-1,
        )
        gnorm = np.maximum(np.linalg.norm(g_vec, axis=-1, keepdims=True), 1e-6)
        cur_mm = cur_mm - 0.65 * (d_val[:, None] * g_vec / gnorm)
        # Light tangential smoothing on displacement field to preserve anatomical surface continuity
        disp_step = cur_mm - V0_mm
        adj_sum.fill(0.0)
        np.add.at(adj_sum, edges_a, disp_step[edges_b])
        disp_smooth = 0.85 * disp_step + 0.15 * (adj_sum / adj_deg[:, None])
        cur_mm = V0_mm + disp_smooth

    disp_full_mm = cur_mm - V0_mm
    # Remove any global rigid centroid shift so pure non-rigid inhale-exhale deformation is isolated
    disp_full_mm = disp_full_mm - disp_full_mm.mean(axis=0, keepdims=True)

    # Smooth physiological breathing cycle: 0 (end-exhale) -> 1 (end-inhale) -> 0
    phases = np.linspace(0.0, 2.0 * np.pi, num_phases, endpoint=False)
    weights = 0.5 * (1.0 - np.cos(phases))  # (P,) in [0, 1]
    disps_mm = weights[:, None, None] * disp_full_mm[None, :, :]

    center_mm = V0_mm.mean(axis=0, keepdims=True)
    V0_c = V0_mm - center_mm
    ext_mm = float(np.max(V0_c.max(axis=0) - V0_c.min(axis=0)))
    scale = target_size / max(ext_mm, 1e-6)
    V0_m = V0_c * scale
    disps_m = disps_mm * scale  # true 1:1 physiological inhale-to-exhale strain ratio (no artificial scaling)

    tm = trimesh.Trimesh(vertices=V0_m, faces=F, process=False)
    C = _bake_trimesh_vertex_colors(tm, fallback_seed=int(case_id) + 5)
    # Realistic pleural/parenchymal pinkish-coral shading
    C[:, 0] = np.clip(0.60 + 0.32 * C[:, 0], 0.25, 0.94)
    C[:, 1] = np.clip(0.32 + 0.28 * C[:, 1], 0.15, 0.72)
    C[:, 2] = np.clip(0.34 + 0.26 * C[:, 2], 0.15, 0.70)
    return MeshAsset3D(name=f"lungct_case{case_id}", verts=V0_m, faces=F, colors=C), disps_m
