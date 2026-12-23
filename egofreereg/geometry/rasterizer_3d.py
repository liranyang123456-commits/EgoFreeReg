"""Ray-casting renderer for triangle meshes (one ray per pixel) with barycentric attribute interpolation."""
from __future__ import annotations
from dataclasses import dataclass
import torch


@dataclass
class FrameRender3D:
    rgb: torch.Tensor            # (H, W, 3) float32 in [0, 1]
    depth: torch.Tensor          # (H, W) float64 exact metric Z in camera frame (0 = invalid/sky)
    normal_world: torch.Tensor   # (H, W, 3) float32 unit world normal
    instance_id: torch.Tensor    # (H, W) int32 (-1 = empty, 0 = static bg, >=1 = dynamic targets)
    face_id: torch.Tensor        # (H, W) int64 global face index (-1 = empty)
    bary_3d: torch.Tensor        # (H, W, 3) float64 perspective-correct 3D material-point barycentrics
    valid_mask: torch.Tensor     # (H, W) bool


def render_meshes_exact(
    verts_world: torch.Tensor,      # (Nv, 3) float64/float32
    faces: torch.Tensor,            # (Nf, 3) int64
    vert_colors: torch.Tensor,      # (Nv, 3) float32 in [0, 1]
    face_instance_id: torch.Tensor, # (Nf,) int32
    T_cam_to_world: torch.Tensor,   # (4, 4) float64/float32
    K: torch.Tensor,                # (3, 3) float64/float32
    H: int,
    W: int,
    z_near: float = 0.04,
    z_far: float = 30.0,
    max_pairs_per_chunk: int = 6_000_000,
) -> FrameRender3D:
    """Render the combined triangle meshes by casting one ray per pixel (barycentric interpolation in 3D)."""
    device = verts_world.device
    Vw = verts_world.to(torch.float64)
    Tw2c = torch.eye(4, dtype=torch.float64, device=device)
    Tc2w = T_cam_to_world.to(torch.float64)
    R_c2w = Tc2w[:3, :3]
    t_c2w = Tc2w[:3, 3]
    Tw2c[:3, :3] = R_c2w.T
    Tw2c[:3, 3] = -(R_c2w.T @ t_c2w)

    Vc = Vw @ Tw2c[:3, :3].T + Tw2c[:3, 3].unsqueeze(0)  # (Nv, 3)
    Kd = K.to(torch.float64)
    fx, fy, cx, cy = Kd[0, 0], Kd[1, 1], Kd[0, 2], Kd[1, 2]

    # Gather triangle camera-space vertices: (Nf, 3, 3)
    tri_Vc = Vc[faces]
    z0, z1, z2 = tri_Vc[:, 0, 2], tri_Vc[:, 1, 2], tri_Vc[:, 2, 2]
    vis = (z0 > z_near) & (z1 > z_near) & (z2 > z_near) & (
        (z0 < z_far) | (z1 < z_far) | (z2 < z_far)
    )

    vis_fids = torch.nonzero(vis, as_tuple=False).squeeze(-1)
    num_pix = H * W
    best_z = torch.full((num_pix,), float("inf"), dtype=torch.float64, device=device)
    best_fid = torch.full((num_pix,), -1, dtype=torch.int64, device=device)
    best_w = torch.zeros((num_pix, 3), dtype=torch.float64, device=device)

    if vis_fids.numel() > 0:
        tv = tri_Vc[vis_fids]  # (M, 3, 3)
        iz = 1.0 / tv[:, :, 2]
        u = fx * tv[:, :, 0] * iz + cx  # (M, 3)
        v = fy * tv[:, :, 1] * iz + cy  # (M, 3)

        umin = torch.clamp(torch.floor(u.min(dim=1).values).to(torch.int64), min=0, max=W)
        umax = torch.clamp(torch.ceil(u.max(dim=1).values).to(torch.int64), min=-1, max=W - 1)
        vmin = torch.clamp(torch.floor(v.min(dim=1).values).to(torch.int64), min=0, max=H)
        vmax = torch.clamp(torch.ceil(v.max(dim=1).values).to(torch.int64), min=-1, max=H - 1)

        bw = torch.clamp(umax - umin + 1, min=0)
        bh = torch.clamp(vmax - vmin + 1, min=0)
        area2 = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (v[:, 1] - v[:, 0]) * (u[:, 2] - u[:, 0])
        counts = bw * bh
        keep = (counts > 0) & (torch.abs(area2) > 1e-10)

        if keep.any():
            vis_fids = vis_fids[keep]
            u, v, iz = u[keep], v[keep], iz[keep]
            umin, vmin, bw, counts, area2 = umin[keep], vmin[keep], bw[keep], counts[keep], area2[keep]

            # Split into bounded-memory chunks over faces
            cum = torch.cumsum(counts, dim=0)
            total_pairs = int(cum[-1].item())
            num_chunks = max(1, (total_pairs + max_pairs_per_chunk - 1) // max_pairs_per_chunk)
            edges = torch.linspace(0, total_pairs, num_chunks + 1, device=device)

            start_idx = 0
            M_keep = vis_fids.shape[0]
            for c_idx in range(num_chunks):
                end_idx = int(torch.searchsorted(cum, edges[c_idx + 1], right=True).item())
                end_idx = max(end_idx, start_idx + 1) if start_idx < M_keep else M_keep
                if start_idx >= end_idx:
                    continue

                c_counts = counts[start_idx:end_idx]
                n_sub = c_counts.shape[0]
                local_tri = torch.repeat_interleave(
                    torch.arange(n_sub, device=device, dtype=torch.int64), c_counts
                )
                offsets = torch.arange(int(c_counts.sum().item()), device=device, dtype=torch.int64)
                starts = torch.cumsum(c_counts, dim=0) - c_counts
                local_off = offsets - starts[local_tri]

                c_bw = bw[start_idx:end_idx][local_tri]
                px_u = umin[start_idx:end_idx][local_tri] + (local_off % c_bw)
                px_v = vmin[start_idx:end_idx][local_tri] + (local_off // c_bw)

                pu = px_u.to(torch.float64)
                pv = px_v.to(torch.float64)

                cu = u[start_idx:end_idx][local_tri]
                cv = v[start_idx:end_idx][local_tri]
                c_area2 = area2[start_idx:end_idx][local_tri]

                # Exact 2D screen barycentrics at integer pixel centers (pu, pv)
                l0 = ((cu[:, 1] - pu) * (cv[:, 2] - pv) - (cv[:, 1] - pv) * (cu[:, 2] - pu)) / c_area2
                l1 = ((cu[:, 2] - pu) * (cv[:, 0] - pv) - (cv[:, 2] - pv) * (cu[:, 0] - pu)) / c_area2
                l2 = 1.0 - l0 - l1

                inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
                if inside.any():
                    l0, l1, l2 = l0[inside], l1[inside], l2[inside]
                    px_u, px_v = px_u[inside], px_v[inside]
                    lt = local_tri[inside]
                    c_iz = iz[start_idx:end_idx][lt]

                    q0 = l0 * c_iz[:, 0]
                    q1 = l1 * c_iz[:, 1]
                    q2 = l2 * c_iz[:, 2]
                    inv_z = q0 + q1 + q2
                    valid_z = inv_z > 1e-9
                    if valid_z.any():
                        q0, q1, q2, inv_z = q0[valid_z], q1[valid_z], q2[valid_z], inv_z[valid_z]
                        z_hit = 1.0 / inv_z
                        pix_idx = px_v[valid_z] * W + px_u[valid_z]
                        fids_hit = vis_fids[start_idx:end_idx][lt[valid_z]]

                        chunk_min_z = best_z.clone()
                        chunk_min_z.scatter_reduce_(0, pix_idx, z_hit, reduce="amin", include_self=True)

                        # Keep winners matching chunk_min_z (tie-break by lowest hit order)
                        is_win = z_hit <= (chunk_min_z[pix_idx] + 1e-12)
                        if is_win.any():
                            win_pix = pix_idx[is_win]
                            win_idx = torch.nonzero(is_win, as_tuple=False).squeeze(-1)
                            first_hit = torch.full((num_pix,), win_idx.shape[0] + 1, dtype=torch.int64, device=device)
                            order = torch.arange(win_idx.shape[0], dtype=torch.int64, device=device)
                            first_hit.scatter_reduce_(0, win_pix, order, reduce="amin", include_self=True)
                            uniq_mask = order == first_hit[win_pix]

                            sel = win_idx[uniq_mask]
                            upix = pix_idx[sel]
                            best_z[upix] = z_hit[sel]
                            best_fid[upix] = fids_hit[sel]
                            iz_s = inv_z[sel]
                            best_w[upix, 0] = q0[sel] / iz_s
                            best_w[upix, 1] = q1[sel] / iz_s
                            best_w[upix, 2] = q2[sel] / iz_s

                start_idx = end_idx

    valid_flat = best_fid >= 0
    depth = torch.where(valid_flat, best_z, torch.zeros_like(best_z)).reshape(H, W)
    face_id = best_fid.reshape(H, W)
    bary_3d = best_w.reshape(H, W, 3)
    valid_mask = valid_flat.reshape(H, W)

    # Compute shaded RGB, world normals, and instance IDs
    rgb = torch.zeros((num_pix, 3), dtype=torch.float32, device=device)
    normal_world = torch.zeros((num_pix, 3), dtype=torch.float32, device=device)
    inst_flat = torch.full((num_pix,), -1, dtype=torch.int32, device=device)

    if valid_flat.any():
        vf = best_fid[valid_flat]
        vw = best_w[valid_flat].to(torch.float32)  # (N_hit, 3)
        f_verts = faces[vf]                        # (N_hit, 3)
        inst_flat[valid_flat] = face_instance_id[vf]

        # Face world normals + Lambertian + ambient headlight shading
        p0 = Vw[f_verts[:, 0]]
        p1 = Vw[f_verts[:, 1]]
        p2 = Vw[f_verts[:, 2]]
        fn = torch.cross(p1 - p0, p2 - p0, dim=-1)
        fn = fn / torch.clamp(torch.linalg.norm(fn, dim=-1, keepdim=True), min=1e-12)

        # Orient normal toward camera optical center
        p_world = (
            best_w[valid_flat, 0:1] * p0
            + best_w[valid_flat, 1:2] * p1
            + best_w[valid_flat, 2:3] * p2
        )
        view_dir = t_c2w.unsqueeze(0) - p_world
        view_dir = view_dir / torch.clamp(torch.linalg.norm(view_dir, dim=-1, keepdim=True), min=1e-12)
        flip = (fn * view_dir).sum(dim=-1, keepdim=True) < 0
        fn = torch.where(flip, -fn, fn)
        normal_world[valid_flat] = fn.to(torch.float32)

        base_col = (
            vw[:, 0:1] * vert_colors[f_verts[:, 0]]
            + vw[:, 1:2] * vert_colors[f_verts[:, 1]]
            + vw[:, 2:3] * vert_colors[f_verts[:, 2]]
        )
        light_dir = torch.tensor([0.35, -0.45, 0.82], dtype=torch.float64, device=device)
        light_dir = R_c2w @ (light_dir / torch.linalg.norm(light_dir))
        ndotl = torch.clamp((fn * light_dir.unsqueeze(0)).sum(dim=-1, keepdim=True), min=0.0).to(torch.float32)
        ndotv = torch.clamp((fn * view_dir).sum(dim=-1, keepdim=True), min=0.0).to(torch.float32)
        shade = 0.38 + 0.42 * ndotl + 0.25 * ndotv
        rgb[valid_flat] = torch.clamp(base_col * shade, 0.0, 1.0)

    return FrameRender3D(
        rgb=rgb.reshape(H, W, 3),
        depth=depth,
        normal_world=normal_world.reshape(H, W, 3),
        instance_id=inst_flat.reshape(H, W),
        face_id=face_id,
        bary_3d=bary_3d,
        valid_mask=valid_mask,
    )


def backproject_depth(
    depth: torch.Tensor,
    K: torch.Tensor,
    T_cam_to_world: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backproject (H, W) metric depth to 3D points (N, 3) and pixel coords (N, 2) [u, v]."""
    H, W = depth.shape
    device = depth.device
    d = depth.to(torch.float64)
    valid = d > 1e-6 if mask is None else ((d > 1e-6) & mask)
    vs, us = torch.nonzero(valid, as_tuple=True)
    z = d[vs, us]
    Kd = K.to(torch.float64)
    x = (us.to(torch.float64) - Kd[0, 2]) * z / Kd[0, 0]
    y = (vs.to(torch.float64) - Kd[1, 2]) * z / Kd[1, 1]
    pts_c = torch.stack([x, y, z], dim=-1)
    if T_cam_to_world is not None:
        Tc2w = T_cam_to_world.to(torch.float64)
        pts_w = pts_c @ Tc2w[:3, :3].T + Tc2w[:3, 3].unsqueeze(0)
        return pts_w, torch.stack([us, vs], dim=-1)
    return pts_c, torch.stack([us, vs], dim=-1)


def query_material_points_world(
    verts_world_t: torch.Tensor,
    faces: torch.Tensor,
    face_id_map: torch.Tensor,
    bary_map: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact world-space 3D positions at frame t for pixels anchored by (face_id, bary_3d)."""
    fids = face_id_map[mask]
    w = bary_map[mask].to(torch.float64)
    Vw = verts_world_t.to(torch.float64)
    f_v = faces[fids]
    return w[:, 0:1] * Vw[f_v[:, 0]] + w[:, 1:2] * Vw[f_v[:, 1]] + w[:, 2:3] * Vw[f_v[:, 2]]
