"""Stage 3: dual-mode world-frame registration.

- Branch A (`WorldRigidFactorGraphRegistrar`): object-centred Gauss-Newton on SE(3) with front-shell
  point-to-plane and point-to-point terms and a damping term towards the flow-predicted pose.
- Branch B (`SoftAnchoredPolyrigidRegistrar`): global SE(3) frame plus a K-node Log-Euclidean polyrigid warp
  with graph smoothness, edge-length and volume preservation, and the soft anchor of Theorem 4,
  a* = v_corr / (sigma_ego^2 + rho * d_bar^2).
"""
from __future__ import annotations
import numpy as np
import torch
from scipy.spatial import cKDTree

from egofreereg.geometry.se3 import (
    polyrigid_blend_se3,
    se3_exp,
    se3_log,
    transform_points,
    weighted_kabsch,
)
from egofreereg.sim.benchmark_gen import farthest_point_sampling


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals (Nv, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    nrm = np.linalg.norm(vn, axis=-1, keepdims=True)
    return vn / np.maximum(nrm, 1e-12)


class WorldRigidFactorGraphRegistrar:
    """Branch A: World-frame SE(3) Rigid Free-View Registrar."""

    def __init__(self, V_canon: np.ndarray, F_canon: np.ndarray, use_inertial_factor: bool = True):
        self.V_canon = V_canon.astype(np.float64)
        self.F_canon = F_canon.astype(np.int64)
        self.N_canon = compute_vertex_normals(self.V_canon, self.F_canon)
        self.use_inertial_factor = use_inertial_factor
        self.T_hist: list[np.ndarray] = []

    def initialize_pose(self, T_obj0_world: np.ndarray):
        self.T_hist = [T_obj0_world.astype(np.float64).copy()]

    def register_frame(
        self,
        obs_pts_world: np.ndarray,        # (M, 3) observed target surface points in ego-decoupled World W
        cam_center_world: np.ndarray,     # (3,) current camera center in World W (for front-facing visibility gating)
        T_rel_flow_world: np.ndarray,     # (4, 4) Stage-2 optical-flow 3D rigid motion estimate in W
        Sigma_ego: np.ndarray,            # (6, 6) Stage-1 ego pose covariance
        max_iters: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_obj_world [4, 4], V_registered_world [Nv, 3])."""
        T_prev = self.T_hist[-1]
        # World-frame kinematic constant-velocity prediction
        if len(self.T_hist) >= 2:
            dT_kin = self.T_hist[-1] @ np.linalg.inv(self.T_hist[-2])
            xi_kin = se3_log(torch.from_numpy(dT_kin).to(torch.float64)).numpy() * 0.75
            T_kin_pred = se3_exp(torch.from_numpy(xi_kin)).numpy() @ T_prev
        else:
            T_kin_pred = T_prev.copy()

        T_flow_pred = T_rel_flow_world @ T_prev
        # Blend flow seed with inertial seed based on ego uncertainty
        ego_var = float(np.trace(Sigma_ego[:3, :3]))
        alpha_kin = float(np.clip(ego_var / (ego_var + 4e-4), 0.10, 0.80)) if self.use_inertial_factor else 0.0
        xi_diff = se3_log(torch.from_numpy(T_kin_pred @ np.linalg.inv(T_flow_pred)).to(torch.float64)).numpy()
        T_cur = se3_exp(torch.from_numpy(alpha_kin * xi_diff)).numpy() @ T_flow_pred

        if len(obs_pts_world) < 10:
            self.T_hist.append(T_cur)
            Vw = self.V_canon @ T_cur[:3, :3].T + T_cur[:3, 3][None, :]
            return T_cur, Vw

        rng = np.random.default_rng(17)
        pts_obs = obs_pts_world if len(obs_pts_world) <= 1500 else obs_pts_world[rng.choice(len(obs_pts_world), 1500, replace=False)]
        obj_span = max(float(np.linalg.norm(self.V_canon.max(axis=0) - self.V_canon.min(axis=0))), 0.012)
        cauchy_s = 0.06 * obj_span
        rot_scale2 = max((0.5 * obj_span) ** 2, 1e-5)
        D_scale = np.diag([1.0, 1.0, 1.0, rot_scale2, rot_scale2, rot_scale2])

        for _ in range(max_iters):
            R = T_cur[:3, :3]
            t = T_cur[:3, 3]
            V_model_w = self.V_canon @ R.T + t[None, :]
            N_model_w = self.N_canon @ R.T

            # Front-facing visibility filter: only match observed points to model vertices facing the camera.
            view_vecs = cam_center_world[None, :] - V_model_w
            view_vecs /= np.maximum(np.linalg.norm(view_vecs, axis=-1, keepdims=True), 1e-9)
            front_mask = np.sum(N_model_w * view_vecs, axis=-1) > -0.15
            if front_mask.sum() < 20:
                front_mask = np.ones(len(V_model_w), dtype=bool)

            Vf = V_model_w[front_mask]
            Nf = N_model_w[front_mask]
            tree = cKDTree(Vf)
            dists, nn = tree.query(pts_obs, k=1)
            gate = dists < (0.38 * obj_span)
            if gate.sum() < 8:
                break

            p_o = pts_obs[gate]
            v_m = Vf[nn[gate]]
            n_m = Nf[nn[gate]]

            # Linearize in object-centered world frame (v_rel = v_m - t) so translation & rotation are scale-decoupled.
            v_rel = v_m - t[None, :]
            diff = v_m - p_o
            r_plane = np.sum(diff * n_m, axis=-1)
            w_rob = 1.0 / (1.0 + (r_plane / cauchy_s) ** 2 + np.sum(diff ** 2, axis=-1) / (4.0 * cauchy_s ** 2))

            vxn = np.cross(v_rel, n_m)
            J = np.concatenate([n_m, vxn], axis=-1)  # (M_g, 6)
            H = J.T @ (w_rob[:, None] * J)
            g = J.T @ (w_rob * r_plane)

            w_p = 0.25 * w_rob
            sw = float(np.sum(w_p))
            H_p = np.zeros((6, 6), dtype=np.float64)
            H_p[0, 0] = H_p[1, 1] = H_p[2, 2] = sw
            wx, wy, wz = v_rel[:, 0], v_rel[:, 1], v_rel[:, 2]
            sx, sy, sz = float(np.sum(w_p * wx)), float(np.sum(w_p * wy)), float(np.sum(w_p * wz))
            Sc = np.array([[0.0, sz, -sy], [-sz, 0.0, sx], [sy, -sx, 0.0]], dtype=np.float64)
            H_p[:3, 3:] = Sc
            H_p[3:, :3] = Sc.T
            xx, yy, zz = float(np.sum(w_p * wx * wx)), float(np.sum(w_p * wy * wy)), float(np.sum(w_p * wz * wz))
            xy, xz, yz = float(np.sum(w_p * wx * wy)), float(np.sum(w_p * wx * wz)), float(np.sum(w_p * wy * wz))
            H_p[3:, 3:] = np.array([[yy + zz, -xy, -xz], [-xy, xx + zz, -yz], [-xz, -yz, xx + yy]], dtype=np.float64)
            g_p = np.zeros(6, dtype=np.float64)
            g_p[:3] = np.sum(w_p[:, None] * diff, axis=0)
            g_p[3:] = np.sum(w_p[:, None] * np.cross(v_rel, diff), axis=0)

            H = H + H_p + D_scale * 1e-3
            g = g + g_p

            if self.use_inertial_factor:
                # Scale-invariant momentum smoothness regularizer
                lam_kin = 1.8 + 80.0 * min(ego_var / max(obj_span ** 2, 1e-4), 0.05)
                dR_err = R @ T_flow_pred[:3, :3].T
                dt_err = t - T_flow_pred[:3, 3]
                T_cent_err = np.eye(4, dtype=np.float64)
                T_cent_err[:3, :3] = dR_err
                T_cent_err[:3, 3] = dt_err
                xi_kin_err = se3_log(torch.from_numpy(T_cent_err).to(torch.float64)).numpy()
                H = H + D_scale * lam_kin
                g = g + (D_scale * lam_kin) @ xi_kin_err

            delta = -np.linalg.solve(H, g)
            if np.linalg.norm(delta) < 1e-7:
                break
            d_se3 = se3_exp(torch.from_numpy(delta)).numpy()
            T_next = np.eye(4, dtype=np.float64)
            T_next[:3, :3] = d_se3[:3, :3] @ R
            T_next[:3, 3] = d_se3[:3, :3] @ (np.zeros(3)) + t + d_se3[:3, 3]
            T_cur = T_next

        self.T_hist.append(T_cur)
        Vw_final = self.V_canon @ T_cur[:3, :3].T + T_cur[:3, 3][None, :]
        return T_cur, Vw_final


class SoftAnchoredPolyrigidRegistrar:
    """Branch B: global SE(3) frame plus a K-node Log-Euclidean polyrigid warp.

    The per-frame objective combines a front-shell surface term, a 3D flow term, node-graph smoothness,
    edge-length and volume preservation, and a soft anchor whose weight follows Theorem 4 of the paper
    (``anchoring_mode='closed_form_optimal'``). ``'none'`` sets the anchor weight to zero, ``'hard'`` sets it
    to 1800, and ``'fixed'`` uses the constant ``anchor_value``. ``reg_scale`` scales the graph, edge-length
    and volume regularisers and is independent of the anchoring mode.
    """

    def __init__(
        self,
        V_canon: np.ndarray,
        F_canon: np.ndarray,
        num_nodes: int = 12,
        anchoring_mode: str = "closed_form_optimal",  # 'closed_form_optimal', 'none', 'hard', 'fixed'
        device: str = "cuda",
        anchor_value: float | None = None,
        reg_scale: float = 1.0,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.V_canon_np = V_canon.astype(np.float64)
        self.F_canon_np = F_canon.astype(np.int64)
        self.N_canon_np = compute_vertex_normals(self.V_canon_np, self.F_canon_np)
        if anchoring_mode not in ("closed_form_optimal", "none", "hard", "fixed"):
            raise ValueError(f"Unknown anchoring mode: {anchoring_mode}")
        if anchoring_mode == "fixed" and anchor_value is None:
            raise ValueError("anchoring_mode='fixed' requires anchor_value")
        self.anchoring_mode = anchoring_mode
        self.anchor_value = anchor_value
        self.reg_scale = float(reg_scale)
        self.last_a_star = float("nan")   # anchor weight used in the most recent frame (diagnostic)

        self.V_canon = torch.from_numpy(self.V_canon_np).to(self.device, dtype=torch.float64)
        self.F_canon = torch.from_numpy(self.F_canon_np).to(self.device, dtype=torch.int64)
        self.v_center = self.V_canon.mean(dim=0, keepdim=True)
        self.V_canon_centered = self.V_canon - self.v_center

        self.obj_span = max(float(np.linalg.norm(self.V_canon_np.max(axis=0) - self.V_canon_np.min(axis=0))), 0.012)
        self.twist_scale = torch.tensor(
            [self.obj_span, self.obj_span, self.obj_span, 1.0, 1.0, 1.0],
            dtype=torch.float64,
            device=self.device,
        )
        self.K = min(num_nodes, len(self.V_canon_np))
        node_idx = farthest_point_sampling(self.V_canon_np, self.K, seed=7)
        self.node_index = np.asarray(node_idx, dtype=np.int64)
        self.nodes_np = self.V_canon_np[node_idx]
        self.nodes = torch.from_numpy(self.nodes_np).to(self.device, dtype=torch.float64)

        # Skinning weights (Nv, K) & node-to-node spatial Laplacian weights (K, K)
        sigma_s = 0.36 * self.obj_span
        d2 = np.sum((self.V_canon_np[:, None, :] - self.nodes_np[None, :, :]) ** 2, axis=-1)
        W_skin = np.exp(-d2 / (2.0 * sigma_s ** 2))
        W_skin /= np.maximum(W_skin.sum(axis=-1, keepdims=True), 1e-12)
        self.W_skin = torch.from_numpy(W_skin).to(self.device, dtype=torch.float64)

        nd2 = np.sum((self.nodes_np[:, None, :] - self.nodes_np[None, :, :]) ** 2, axis=-1)
        W_graph = np.exp(-nd2 / (2.0 * (0.45 * self.obj_span) ** 2))
        np.fill_diagonal(W_graph, 0.0)
        self.W_graph = torch.from_numpy(W_graph).to(self.device, dtype=torch.float64)

        # Mesh edges for isometric ARAP preservation
        e01 = self.F_canon_np[:, [0, 1]]
        e12 = self.F_canon_np[:, [1, 2]]
        e20 = self.F_canon_np[:, [2, 0]]
        edges = np.concatenate([e01, e12, e20], axis=0)
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)
        if len(edges) > 9000:
            rng = np.random.default_rng(11)
            edges = edges[rng.choice(len(edges), 9000, replace=False)]
        self.edges = torch.from_numpy(edges).to(self.device, dtype=torch.int64)
        self.rest_edge_len = torch.linalg.norm(
            self.V_canon[self.edges[:, 0]] - self.V_canon[self.edges[:, 1]], dim=-1
        )
        self.rest_vol = self._signed_mesh_volume(self.V_canon)

        self.T_global = np.eye(4, dtype=np.float64)
        self.T_hist: list[np.ndarray] = []
        # Dimensionless normalized twists: [v / obj_span, omega]
        self.node_xis_norm = torch.zeros((self.K, 6), dtype=torch.float64, device=self.device)
        self.V_prev_world = self.V_canon_np.copy()

    def _signed_mesh_volume(self, V: torch.Tensor) -> torch.Tensor:
        p0 = V[self.F_canon[:, 0]]
        p1 = V[self.F_canon[:, 1]]
        p2 = V[self.F_canon[:, 2]]
        return torch.sum(p0 * torch.cross(p1, p2, dim=-1)) / 6.0

    def initialize_pose(self, T_obj0_world: np.ndarray):
        self.T_global = T_obj0_world.astype(np.float64).copy()
        self.T_hist = [self.T_global.copy()]
        self.node_xis_norm = torch.zeros((self.K, 6), dtype=torch.float64, device=self.device)
        self.V_prev_world = self.V_canon_np @ self.T_global[:3, :3].T + self.T_global[:3, 3][None, :]

    def _solve_rigid_base_gn(
        self,
        V_loc_np: np.ndarray,
        N_loc_np: np.ndarray,
        pts_obs_np: np.ndarray,
        cam_center_world: np.ndarray,
        T_rel_flow_world: np.ndarray,
        Sigma_ego: np.ndarray,
        max_iters: int = 6,
    ) -> np.ndarray:
        """Step B1: exact object-centered 2nd-order Gauss-Newton on SE(3) for the global base frame."""
        T_prev = self.T_hist[-1] if self.T_hist else self.T_global
        if len(self.T_hist) >= 2:
            dT_kin = self.T_hist[-1] @ np.linalg.inv(self.T_hist[-2])
            xi_kin = se3_log(torch.from_numpy(dT_kin).to(torch.float64)).numpy() * 0.75
            T_kin_pred = se3_exp(torch.from_numpy(xi_kin)).numpy() @ T_prev
        else:
            T_kin_pred = T_prev.copy()

        T_flow_pred = T_rel_flow_world @ T_prev
        ego_var = float(np.trace(Sigma_ego[:3, :3]))
        alpha_kin = float(np.clip(ego_var / (ego_var + 4e-4), 0.12, 0.75))
        xi_diff = se3_log(torch.from_numpy(T_kin_pred @ np.linalg.inv(T_flow_pred)).to(torch.float64)).numpy()
        T_cur = se3_exp(torch.from_numpy(alpha_kin * xi_diff)).numpy() @ T_flow_pred

        cauchy_s = 0.06 * self.obj_span
        rot_scale2 = max((0.5 * self.obj_span) ** 2, 1e-5)
        D_scale = np.diag([1.0, 1.0, 1.0, rot_scale2, rot_scale2, rot_scale2])

        for _ in range(max_iters):
            R = T_cur[:3, :3]
            t = T_cur[:3, 3]
            Vw = V_loc_np @ R.T + t[None, :]
            Nw = N_loc_np @ R.T
            view_vecs = cam_center_world[None, :] - Vw
            view_vecs /= np.maximum(np.linalg.norm(view_vecs, axis=-1, keepdims=True), 1e-9)
            front_mask = np.sum(Nw * view_vecs, axis=-1) > -0.15
            if front_mask.sum() < 20:
                front_mask = np.ones(len(Vw), dtype=bool)
            Vf, Nf = Vw[front_mask], Nw[front_mask]
            dists, nn = cKDTree(Vf).query(pts_obs_np, k=1)
            gate = dists < (0.38 * self.obj_span)
            if gate.sum() < 8:
                break
            p_o, v_m, n_m = pts_obs_np[gate], Vf[nn[gate]], Nf[nn[gate]]
            v_rel = v_m - t[None, :]
            diff = v_m - p_o
            r_plane = np.sum(diff * n_m, axis=-1)
            w_rob = 1.0 / (1.0 + (r_plane / cauchy_s) ** 2 + np.sum(diff ** 2, axis=-1) / (4.0 * cauchy_s ** 2))

            J = np.concatenate([n_m, np.cross(v_rel, n_m)], axis=-1)
            H = J.T @ (w_rob[:, None] * J)
            g = J.T @ (w_rob * r_plane)

            w_p = 0.25 * w_rob
            sw = float(np.sum(w_p))
            H_p = np.zeros((6, 6), dtype=np.float64)
            H_p[0, 0] = H_p[1, 1] = H_p[2, 2] = sw
            wx, wy, wz = v_rel[:, 0], v_rel[:, 1], v_rel[:, 2]
            sx, sy, sz = float(np.sum(w_p * wx)), float(np.sum(w_p * wy)), float(np.sum(w_p * wz))
            Sc = np.array([[0.0, sz, -sy], [-sz, 0.0, sx], [sy, -sx, 0.0]], dtype=np.float64)
            H_p[:3, 3:] = Sc
            H_p[3:, :3] = Sc.T
            xx, yy, zz = float(np.sum(w_p * wx * wx)), float(np.sum(w_p * wy * wy)), float(np.sum(w_p * wz * wz))
            xy, xz, yz = float(np.sum(w_p * wx * wy)), float(np.sum(w_p * wx * wz)), float(np.sum(w_p * wy * wz))
            H_p[3:, 3:] = np.array([[yy + zz, -xy, -xz], [-xy, xx + zz, -yz], [-xz, -yz, xx + yy]], dtype=np.float64)
            g_p = np.zeros(6, dtype=np.float64)
            g_p[:3] = np.sum(w_p[:, None] * diff, axis=0)
            g_p[3:] = np.sum(w_p[:, None] * np.cross(v_rel, diff), axis=0)

            lam_kin = 1.5 + 60.0 * min(ego_var / max(self.obj_span ** 2, 1e-4), 0.05)
            T_cent_err = np.eye(4, dtype=np.float64)
            T_cent_err[:3, :3] = R @ T_flow_pred[:3, :3].T
            T_cent_err[:3, 3] = t - T_flow_pred[:3, 3]
            xi_kin_err = se3_log(torch.from_numpy(T_cent_err).to(torch.float64)).numpy()

            H = H + H_p + D_scale * (1e-3 + lam_kin)
            g = g + g_p + (D_scale * lam_kin) @ xi_kin_err
            delta = -np.linalg.solve(H, g)
            if np.linalg.norm(delta) < 1e-7:
                break
            d_se3 = se3_exp(torch.from_numpy(delta)).numpy()
            T_next = np.eye(4, dtype=np.float64)
            T_next[:3, :3] = d_se3[:3, :3] @ R
            T_next[:3, 3] = t + d_se3[:3, 3]
            T_cur = T_next
        return T_cur

    def register_frame(
        self,
        obs_pts_world: np.ndarray,
        cam_center_world: np.ndarray,
        T_rel_flow_world: np.ndarray,
        Sigma_ego: np.ndarray,
        flow_corr_world: tuple[np.ndarray, np.ndarray] | None = None,
        opt_steps: int = 27,
        freeze_twists: bool = False,
        sigma_z_rel: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Coarse-to-fine Branch B: Step B1 solves global SE(3) via 2nd-order Gauss-Newton on the current
        deformed shape; Step B2 refines the K-node Log-Euclidean polyrigid twists with visibility-gated
        correspondences and the closed-form soft anchor of Theorem 4.
        """
        with torch.no_grad():
            xis_m0 = self.node_xis_norm * self.twist_scale[None, :]
            V_loc_init = (polyrigid_blend_se3(xis_m0, self.W_skin, self.V_canon_centered) + self.v_center).cpu().numpy()
            N_loc_init = compute_vertex_normals(V_loc_init, self.F_canon_np)

        if len(obs_pts_world) < 12:
            self.T_global = T_rel_flow_world @ self.T_global
            self.T_hist.append(self.T_global.copy())
            Vw = V_loc_init @ self.T_global[:3, :3].T + self.T_global[:3, 3][None, :]
            self.V_prev_world = Vw
            return self.T_global.copy(), Vw

        rng = np.random.default_rng(29)
        pts_obs_np = obs_pts_world if len(obs_pts_world) <= 1400 else obs_pts_world[rng.choice(len(obs_pts_world), 1400, replace=False)]
        pts_obs = torch.from_numpy(pts_obs_np).to(self.device, dtype=torch.float64)

        # Step B1: exact 2nd-order SE(3) Gauss-Newton rigid base alignment
        T_base = self._solve_rigid_base_gn(
            V_loc_init, N_loc_init, pts_obs_np, cam_center_world, T_rel_flow_world, Sigma_ego, max_iters=6
        )
        self.T_global = T_base

        if freeze_twists:
            self.last_a_star = float("nan")
            self.T_hist.append(T_base.copy())
            Vw_f = V_loc_init @ T_base[:3, :3].T + T_base[:3, 3][None, :]
            self.V_prev_world = Vw_f
            return T_base.copy(), Vw_f

        V_w_init = V_loc_init @ T_base[:3, :3].T + T_base[:3, 3][None, :]
        N_w_init = N_loc_init @ T_base[:3, :3].T
        vdir = cam_center_world[None, :] - V_w_init
        vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-9)
        front_idx = np.nonzero(np.sum(N_w_init * vdir, axis=-1) > -0.15)[0]
        if len(front_idx) < 25:
            front_idx = np.arange(len(V_w_init))

        dists0, _ = cKDTree(V_w_init[front_idx]).query(pts_obs_np, k=1)
        valid0 = dists0 < (0.34 * self.obj_span)
        if valid0.sum() < 10:
            self.T_hist.append(T_base.copy())
            self.V_prev_world = V_w_init
            return T_base.copy(), V_w_init

        flow_vids = None
        flow_targets = None
        if flow_corr_world is not None and len(flow_corr_world[0]) >= 10:
            p_prev_f, p_curr_f = flow_corr_world
            df, nn_f = cKDTree(self.V_prev_world).query(p_prev_f, k=1)
            ok_f = df < (0.12 * self.obj_span)
            if ok_f.sum() >= 8:
                flow_vids = torch.from_numpy(nn_f[ok_f]).to(self.device, dtype=torch.int64)
                flow_targets = torch.from_numpy(p_curr_f[ok_f]).to(self.device, dtype=torch.float64)

        # Theorem 4: closed-form soft-anchoring weight a* = v_corr / (sigma_ego^2 + rho * d_bar^2)
        # Estimate non-rigid deformation energy from BOTH incremental flow residuals and
        # cumulative front-shell surface residual after rigid base alignment (crucial for
        # cyclic medical breathing where per-frame increments are smooth but cumulative strain is large).
        span2 = self.obj_span ** 2
        v_blind = 0.0
        if sigma_z_rel > 0.0:
            z_med_obj = float(np.median(np.linalg.norm(pts_obs_np - cam_center_world[None, :], axis=-1)))
            v_blind = (sigma_z_rel * z_med_obj) ** 2 / span2
        v_corr = max(float(np.median(dists0[valid0]) ** 2) / span2, v_blind) + 1e-5
        sigma_ego2 = float(np.trace(Sigma_ego[:3, :3])) / span2
        # Canonical-to-observed residual after rigid base alignment measures true cumulative strain energy
        V_can_w = self.V_canon_np @ T_base[:3, :3].T + T_base[:3, 3][None, :]
        d_can, _ = cKDTree(V_can_w[front_idx]).query(pts_obs_np, k=1)
        d_can_v = d_can[d_can < (0.34 * self.obj_span)]
        cum_rho = float(np.mean(d_can_v > (0.018 * self.obj_span))) if len(d_can_v) >= 8 else 0.0
        cum_d_bar2 = float(np.mean(d_can_v ** 2)) / span2 if len(d_can_v) >= 8 else 0.0
        if flow_corr_world is not None and len(flow_corr_world[0]) >= 8:
            p_prev_f, p_curr_f = flow_corr_world
            p_prev_trans = p_prev_f @ T_rel_flow_world[:3, :3].T + T_rel_flow_world[:3, 3][None, :]
            local_disp = np.linalg.norm(p_curr_f - p_prev_trans, axis=-1)
            rho = max(float(np.mean(local_disp > (0.020 * self.obj_span))), cum_rho)
            d_bar2 = max(float(np.mean(local_disp ** 2)) / span2, cum_d_bar2)
        else:
            local_disp = None
            rho = max(0.35, cum_rho)
            d_bar2 = max(0.06 ** 2, cum_d_bar2)

        if self.anchoring_mode == "none":
            a_star = 0.0
        elif self.anchoring_mode == "hard":
            a_star = 1800.0
        elif self.anchoring_mode == "fixed":
            a_star = float(self.anchor_value)
        else:
            a_star = float(np.clip(v_corr / max(sigma_ego2 + 0.85 * rho * d_bar2, 1e-5), 0.12, 2.4))

        node_w_stat = torch.ones((self.K, 1), dtype=torch.float64, device=self.device)
        self.last_a_star = a_star
        if local_disp is not None and self.anchoring_mode in ("closed_form_optimal", "fixed"):
            p_curr_f = flow_corr_world[1]
            nodes_w_cur = self.nodes_np @ T_base[:3, :3].T + T_base[:3, 3][None, :]
            d_n2f = np.linalg.norm(nodes_w_cur[:, None, :] - p_curr_f[None, :, :], axis=-1)
            near_w = np.exp(-(d_n2f ** 2) / (2.0 * (0.25 * self.obj_span) ** 2))
            node_speed = (near_w @ local_disp) / np.maximum(near_w.sum(axis=-1), 1e-8)
            w_stat_np = np.exp(-((node_speed / max(0.035 * self.obj_span, 1e-4)) ** 2))
            node_w_stat = torch.from_numpy(np.clip(w_stat_np, 0.08, 1.0)[:, None]).to(self.device, dtype=torch.float64)

        # Step B2: multi-outer-iteration visibility-gated soft-anchored polyrigid residual optimization
        node_prev_norm = self.node_xis_norm.detach().clone()
        delta_loc_norm = torch.zeros(6, dtype=torch.float64, device=self.device, requires_grad=True)
        xis_norm_param = self.node_xis_norm.detach().clone().requires_grad_(True)
        T_glob_t = torch.from_numpy(T_base).to(self.device, dtype=torch.float64)

        n_outer = 3
        n_inner = max(opt_steps // n_outer, 6)
        total_steps = n_outer * n_inner
        lr_xi0, lr_xi1 = 0.018, 0.0020
        lr_g0, lr_g1 = 0.0025, 0.0003
        optimizer = torch.optim.Adam([
            {"params": [xis_norm_param], "lr": lr_xi0},
            {"params": [delta_loc_norm], "lr": lr_g0},
        ])
        cauchy_norm2 = 0.085 ** 2
        reg_scale = self.reg_scale
        step_idx = 0

        for _outer in range(n_outer):
            with torch.no_grad():
                T_g0 = T_glob_t @ se3_exp(delta_loc_norm * self.twist_scale)
                V_loc0 = polyrigid_blend_se3(xis_norm_param * self.twist_scale[None, :], self.W_skin, self.V_canon_centered) + self.v_center
                Vw0 = transform_points(T_g0, V_loc0).cpu().numpy()
                Nw0 = compute_vertex_normals(Vw0, self.F_canon_np)
                vdir0 = cam_center_world[None, :] - Vw0
                vdir0 /= np.maximum(np.linalg.norm(vdir0, axis=-1, keepdims=True), 1e-9)
                fidx = np.nonzero(np.sum(Nw0 * vdir0, axis=-1) > -0.15)[0]
                if len(fidx) < 25:
                    fidx = np.arange(len(Vw0))
                dm, nnm = cKDTree(Vw0[fidx]).query(pts_obs_np, k=1)
                vm = dm < (0.28 * self.obj_span)
                if vm.sum() < 10:
                    break
                matched_vids = torch.from_numpy(fidx[nnm[vm]]).to(self.device, dtype=torch.int64)
                matched_obs = pts_obs[torch.from_numpy(vm).to(self.device)]
                matched_nrm = torch.from_numpy(Nw0[fidx[nnm[vm]]]).to(self.device, dtype=torch.float64)
                # Visibility gate: only pull front vertices that are actually observed (prevents occlusion crumpling)
                df2o, nn_f2o = cKDTree(pts_obs_np).query(Vw0[fidx], k=1)
                vis_mask = df2o < (0.12 * self.obj_span)
                vis_fidx = torch.from_numpy(fidx[vis_mask]).to(self.device, dtype=torch.int64)
                vis_obs = pts_obs[torch.from_numpy(nn_f2o[vis_mask]).to(self.device, dtype=torch.int64)]
                vis_nrm = torch.from_numpy(Nw0[fidx[vis_mask]]).to(self.device, dtype=torch.float64)

            for _inner in range(n_inner):
                c = 0.5 * (1.0 + np.cos(np.pi * step_idx / max(total_steps - 1, 1)))
                optimizer.param_groups[0]["lr"] = lr_xi1 + (lr_xi0 - lr_xi1) * c
                optimizer.param_groups[1]["lr"] = lr_g1 + (lr_g0 - lr_g1) * c
                step_idx += 1

                optimizer.zero_grad()
                T_g = T_glob_t @ se3_exp(delta_loc_norm * self.twist_scale)
                V_loc = polyrigid_blend_se3(xis_norm_param * self.twist_scale[None, :], self.W_skin, self.V_canon_centered) + self.v_center
                V_w = transform_points(T_g, V_loc)

                # 1. Bidirectional point-to-plane visibility-gated surface term (eliminates coarse-mesh tangential drift)
                diff_obs = (V_w[matched_vids] - matched_obs) / self.obj_span
                r_plane = torch.sum(diff_obs * matched_nrm, dim=-1)
                loss_m2o = torch.mean(torch.log1p((r_plane ** 2 + 0.03 * torch.sum(diff_obs ** 2, dim=-1)) / cauchy_norm2)) * cauchy_norm2
                if len(vis_fidx) >= 10:
                    diff_f2o = (V_w[vis_fidx] - vis_obs) / self.obj_span
                    r_f2o_pl = torch.sum(diff_f2o * vis_nrm, dim=-1)
                    loss_f2o = 0.35 * torch.mean(torch.log1p((r_f2o_pl ** 2 + 0.02 * torch.sum(diff_f2o ** 2, dim=-1)) / cauchy_norm2)) * cauchy_norm2
                else:
                    loss_f2o = 0.0
                loss_data = loss_m2o + loss_f2o

                # 2. Forward-backward gated 3D flow correspondence (gentle tangential tie-breaker, never overrides 3D surface)
                if flow_vids is not None:
                    diff_fl = (V_w[flow_vids] - flow_targets) / self.obj_span
                    loss_flow = 0.12 * torch.mean(torch.log1p(torch.sum(diff_fl ** 2, dim=-1) / cauchy_norm2)) * cauchy_norm2
                else:
                    loss_flow = 0.0

                # 3. Geodesic Polyrigid Laplacian smoothness + small global-base drift guard
                xi_diff = xis_norm_param.unsqueeze(1) - xis_norm_param.unsqueeze(0)
                loss_graph = reg_scale * 0.005 * torch.sum(self.W_graph.unsqueeze(-1) * (xi_diff ** 2)) / (self.K ** 2)
                loss_base = 0.06 * torch.mean(delta_loc_norm ** 2)

                # 4. Isometric edge-length ARAP & gentle volumetric stability (permits physiological respiratory expansion)
                cur_len = torch.linalg.norm(V_loc[self.edges[:, 0]] - V_loc[self.edges[:, 1]], dim=-1)
                loss_arap = reg_scale * 0.018 * torch.mean(((cur_len - self.rest_edge_len) / self.obj_span) ** 2)
                cur_vol = self._signed_mesh_volume(V_loc)
                loss_vol = reg_scale * 0.004 * ((cur_vol - self.rest_vol) / max(abs(float(self.rest_vol.item())), 1e-9)) ** 2

                # 5. Soft anchor (Theorem 4), temporal continuity + mild canonical drift guard
                loss_anchor = a_star * 0.009 * (
                    torch.mean(node_w_stat * ((xis_norm_param - node_prev_norm) ** 2 + 0.04 * (xis_norm_param ** 2)))
                )

                loss = loss_data + loss_flow + loss_graph + loss_base + loss_arap + loss_vol + loss_anchor
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            T_final = (T_glob_t @ se3_exp(delta_loc_norm * self.twist_scale)).cpu().numpy()
            self.T_global = T_final
            self.T_hist.append(T_final.copy())
            self.node_xis_norm = xis_norm_param.detach().clone()
            V_loc_f = polyrigid_blend_se3(self.node_xis_norm * self.twist_scale[None, :], self.W_skin, self.V_canon_centered) + self.v_center
            V_w_f = transform_points(torch.from_numpy(T_final).to(self.device, dtype=torch.float64), V_loc_f).cpu().numpy()
            self.V_prev_world = V_w_f
        return T_final, V_w_f
