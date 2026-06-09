# fem_plate_single_hole_9pos_T3_random_force_and_test_transolver.py
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from scipy.fftpack import idct
from scipy.spatial import Delaunay
from scipy import sparse
from scipy.sparse.linalg import spsolve

import torch
from model_dict import get_model


# ============================================================
# 1) GRF via DCT (2D / 1D)
# ============================================================
def GRF(alpha, tau, s1, s2=None, seed=None):
    if s2 is None:
        s2 = s1
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    xi = rng.standard_normal((s1, s2))

    k1, k2 = np.meshgrid(np.arange(s1), np.arange(s2), indexing="ij")
    coef = tau ** (alpha - 1) * (np.pi ** 2 * (k1 ** 2 + k2 ** 2) + tau ** 2) ** (-alpha / 2)

    l = np.sqrt(s1 * s2) * coef * xi
    l[0, 0] = 0.0
    u = idct(idct(l, axis=0, norm="ortho"), axis=1, norm="ortho")
    return u


def GRF_1D(alpha, tau, n, seed=None):
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    xi = rng.standard_normal(n)

    k = np.arange(n)
    coef = tau ** (alpha - 1) * (np.pi ** 2 * k ** 2 + tau ** 2) ** (-alpha / 2)

    l = np.sqrt(n) * coef * xi
    l[0] = 0.0
    u = idct(l, norm="ortho")
    return u


# ============================================================
# 2) single circle hole: 9 candidate centers
# ============================================================
def hole_centers_9pos(Lx=5.0, Ly=5.0, frac_pts=(2/5, 3/5, 4/5)):
    centers = []
    for px in frac_pts:
        for py in frac_pts:
            centers.append((px * Lx, py * Ly))
    return centers  # length 9


def hole_mask_single_circle(X, Y, cx, cy, r):
    return ((X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2)


# ============================================================
# 3) Delaunay -> tri mesh, with filters
# ============================================================
def triangle_circumradius(p0, p1, p2):
    a = np.linalg.norm(p1 - p0)
    b = np.linalg.norm(p2 - p1)
    c = np.linalg.norm(p0 - p2)
    s = 0.5 * (a + b + c)
    area2 = s * (s - a) * (s - b) * (s - c)
    if area2 <= 1e-30:
        return np.inf
    A = np.sqrt(area2)
    R = (a * b * c) / (4.0 * A)
    return R


def build_tri_mesh_from_grid_mask_with_material(
    X, Y, solid_node_mask, E_field_grid, nu_field_grid,
    alpha_factor=2.5,
    hole_center=None, hole_r=None
):
    pts = np.stack([X[solid_node_mask], Y[solid_node_mask]], axis=1).astype(np.float32)
    E_nodes = E_field_grid[solid_node_mask].astype(np.float32)
    nu_nodes = nu_field_grid[solid_node_mask].astype(np.float32)

    dela = Delaunay(pts)
    tri = dela.simplices.copy().astype(np.int64)

    # estimate grid spacing
    hx = np.min(np.diff(np.unique(X[0, :])))
    hy = np.min(np.diff(np.unique(Y[:, 0])))
    h = float(min(hx, hy))

    # (1) circumradius filter
    keep = np.ones(tri.shape[0], dtype=bool)
    for t in range(tri.shape[0]):
        i, j, k = tri[t]
        R = triangle_circumradius(pts[i], pts[j], pts[k])
        if (not np.isfinite(R)) or (R > alpha_factor * h):
            keep[t] = False
    tri = tri[keep]

    # (2) centroid-in-hole filter (extra safety)
    if hole_center is not None and hole_r is not None:
        cx, cy = hole_center
        r2 = float(hole_r) ** 2
        tri2 = []
        for (i, j, k) in tri:
            c = (pts[i] + pts[j] + pts[k]) / 3.0
            if (c[0] - cx) ** 2 + (c[1] - cy) ** 2 <= 0.98 * r2:
                continue
            tri2.append([i, j, k])
        tri = np.asarray(tri2, dtype=np.int64)

    return pts, tri, E_nodes, nu_nodes


def boundary_edges_from_tri(tri):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.ascontiguousarray(edges)
    edges_view = edges.view([("e0", edges.dtype), ("e1", edges.dtype)])
    uniq, cnt = np.unique(edges_view, return_counts=True)
    bnd = uniq[cnt == 1].view(edges.dtype).reshape(-1, 2)
    return bnd


# ============================================================
# 4) FEM assembly (T3, node-wise material avg per element)
# ============================================================
def D_matrix(E, nu, plane_stress=True):
    if plane_stress:
        fac = E / (1.0 - nu ** 2)
        D = fac * np.array([[1.0, nu, 0.0],
                            [nu, 1.0, 0.0],
                            [0.0, 0.0, (1.0 - nu) / 2.0]])
    else:
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = fac * np.array([[1.0 - nu, nu, 0.0],
                            [nu, 1.0 - nu, 0.0],
                            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]])
    return D


def assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, thickness=1.0, plane_stress=True):
    nnode = xy.shape[0]
    ndof = 2 * nnode
    rows, cols, vals = [], [], []

    for (i, j, k) in tri:
        x1, y1 = xy[i]
        x2, y2 = xy[j]
        x3, y3 = xy[k]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if A <= 1e-20:
            continue

        E_avg = (E_nodes[i] + E_nodes[j] + E_nodes[k]) / 3.0
        nu_avg = (nu_nodes[i] + nu_nodes[j] + nu_nodes[k]) / 3.0
        D = D_matrix(E_avg, nu_avg, plane_stress=plane_stress)

        b1 = y2 - y3
        b2 = y3 - y1
        b3 = y1 - y2
        c1 = x3 - x2
        c2 = x1 - x3
        c3 = x2 - x1

        B = (1.0 / (2.0 * A)) * np.array([
            [b1, 0,  b2, 0,  b3, 0],
            [0,  c1, 0,  c2, 0,  c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        Ke = thickness * A * (B.T @ D @ B)

        dofs = np.array([2*i, 2*i+1, 2*j, 2*j+1, 2*k, 2*k+1], dtype=int)
        for a in range(6):
            for b in range(6):
                rows.append(dofs[a]); cols.append(dofs[b]); vals.append(Ke[a, b])

    K = sparse.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K


def apply_dirichlet(K, f, fixed_dofs):
    K = K.tolil()
    for dof in fixed_dofs:
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0
        f[dof] = 0.0
    return K.tocsr(), f


# ============================================================
# 5) Right-boundary random node forces
# ============================================================
def generate_random_nodal_force_on_boundary(
    boundary_nodes, xy,
    force_mean=1.0, force_std=0.2,
    alpha=3.0, tau=5.0, seed=0,
    thickness=1.0
):
    """
    返回:
      y_sorted: (n,) 边界节点y坐标（升序）
      force_density_sorted: (n,) 边界力场 profile (traction / density)
      node_forces: (N,2) 节点力（用于组装）
      sorted_nodes: (n,) 对应的节点编号（升序y）
    """
    boundary_y = xy[boundary_nodes, 1]
    order = np.argsort(boundary_y)
    sorted_nodes = boundary_nodes[order]

    n = len(sorted_nodes)
    grf = GRF_1D(alpha=alpha, tau=tau, n=n, seed=seed)
    grf = (grf - grf.mean()) / (grf.std() + 1e-12)

    # traction / density profile (NOT nodal force)
    force_density = force_mean + force_std * grf
    force_density = np.maximum(force_density, 0.1 * force_mean)

    node_forces = np.zeros((xy.shape[0], 2), dtype=np.float32)

    y_sorted = boundary_y[order]
    seg_len = np.zeros(n)

    if n >= 2:
        seg_len[0] = y_sorted[1] - y_sorted[0]
        seg_len[-1] = y_sorted[-1] - y_sorted[-2]
        for i in range(1, n-1):
            seg_len[i] = 0.5 * (y_sorted[i+1] - y_sorted[i-1])
    else:
        seg_len[0] = 1.0

    # nodal force = density * control length * thickness
    for i, node in enumerate(sorted_nodes):
        fx = force_density[i] * seg_len[i] * thickness
        node_forces[node, 0] = fx

    return (
        y_sorted.astype(np.float32),
        force_density.astype(np.float32),
        node_forces,
        sorted_nodes.astype(np.int64),
    )


def apply_node_forces_to_global_f(f, node_forces, thickness=1.0):
    fx = node_forces[:, 0]
    for i in range(node_forces.shape[0]):
        if fx[i] != 0:
            f[2*i] += float(fx[i]) * thickness
    return f


# ============================================================
# 6) Solve one case: single hole with 9-position choice
# ============================================================
def solve_plate_single_hole_9pos(
    Lx=5.0, Ly=5.0,
    Nx=181, Ny=181,
    circle_r=0.6,
    hole_id=0,              # 0..8
    alpha_factor=2.5,
    # material GRF
    E_mean=100.0, E_std=20.0,
    nu_mean=0.30, nu_std=0.05,
    material_alpha=3.0, material_tau=6.0,
    material_seed=0,
    # force GRF
    force_mean=1.0, force_std=0.2,
    force_alpha=3.0, force_tau=5.0,
    force_seed=1234,
    thickness=1.0,
    plane_stress=True,
    plot=True
):
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys)

    # material fields
    rng = np.random.default_rng(material_seed)
    seed_E = int(rng.integers(0, 2**31-1))
    seed_nu = int(rng.integers(0, 2**31-1))
    grf_E = GRF(alpha=material_alpha, tau=material_tau, s1=Ny, s2=Nx, seed=seed_E)
    grf_nu = GRF(alpha=material_alpha, tau=material_tau, s1=Ny, s2=Nx, seed=seed_nu)

    grf_E = (grf_E - grf_E.mean()) / (grf_E.std() + 1e-12)
    grf_nu = (grf_nu - grf_nu.mean()) / (grf_nu.std() + 1e-12)

    E_grid = E_mean + E_std * grf_E
    nu_grid = nu_mean + nu_std * grf_nu
    E_grid = np.clip(E_grid, E_mean - 3*E_std, E_mean + 3*E_std)
    nu_grid = np.clip(nu_grid, 0.0, 0.49 if plane_stress else 0.5 - 1e-3)

    # choose hole center from 9 candidates
    centers = hole_centers_9pos(Lx=Lx, Ly=Ly, frac_pts=(2/5, 3/5, 4/5))
    hole_id = int(hole_id)
    if hole_id < 0 or hole_id >= len(centers):
        raise ValueError(f"hole_id must be in [0,8], got {hole_id}")
    cx, cy = centers[hole_id]

    # hole mask
    hole = hole_mask_single_circle(X, Y, cx=cx, cy=cy, r=circle_r)
    solid_node_mask = ~hole

    # mesh
    xy, tri, E_nodes, nu_nodes = build_tri_mesh_from_grid_mask_with_material(
        X, Y, solid_node_mask, E_grid, nu_grid,
        alpha_factor=alpha_factor,
        hole_center=(cx, cy), hole_r=circle_r
    )

    # boundary classification
    bnd_edges = boundary_edges_from_tri(tri)
    x = xy[:, 0]
    left_nodes = np.where(np.abs(x - 0.0) < 1e-12)[0]
    right_nodes = np.where(np.abs(x - Lx) < 1e-12)[0]

    right_edges = []
    for (i, j) in bnd_edges:
        if (abs(xy[i, 0] - Lx) < 1e-12) and (abs(xy[j, 0] - Lx) < 1e-12):
            right_edges.append([i, j])
    right_edges = np.array(right_edges, dtype=np.int64)

    # random force
    y_sorted, force_density_sorted, node_forces, sorted_nodes = generate_random_nodal_force_on_boundary(
        right_nodes, xy,
        force_mean=force_mean, force_std=force_std,
        alpha=force_alpha, tau=force_tau, seed=force_seed
    )

    boundary_info = {
        "right_nodes_sorted": sorted_nodes,
        "y_sorted": y_sorted,
        "force_density_sorted": force_density_sorted,   # 这才是“边界力场”
        "node_forces_on_right": node_forces[sorted_nodes].astype(np.float32),  # 若你还想保留
    }


    # FEM solve
    K = assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, thickness=thickness, plane_stress=plane_stress)
    ndof = K.shape[0]
    f = np.zeros(ndof, dtype=np.float64)
    f = apply_node_forces_to_global_f(f, node_forces, thickness=thickness)

    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]
    fixed_dofs = np.array(fixed_dofs, dtype=np.int64)

    Kbc, fbc = apply_dirichlet(K, f, fixed_dofs)
    u = spsolve(Kbc, fbc)
    U = u.reshape(-1, 2).astype(np.float32)


    return xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, node_forces, boundary_info, (cx, cy)


# ============================================================
# 7) Transolver inference + metrics/plot
# ============================================================
def transolver_predict_uv(xy, E_nodes, nu_nodes, node_forces,
                          model, device, Lx=5.0, use_soft_dirichlet=True, dtype=torch.float32):
    xy_t = torch.tensor(xy, device=device, dtype=dtype)
    E_t = torch.tensor(E_nodes, device=device, dtype=dtype)
    nu_t = torch.tensor(nu_nodes, device=device, dtype=dtype)
    f_t = torch.tensor(node_forces, device=device, dtype=dtype)

    xy_domain = xy_t.unsqueeze(0)  # (1,N,2)
    fun = torch.cat([E_t[:, None], nu_t[:, None], f_t[:, 0:1]], dim=1).unsqueeze(0)  # (1,N,3)

    with torch.no_grad():
        uv_raw = model(xy_domain, fun)
        if uv_raw.dim() == 3:
            uv_raw = uv_raw[0]
        if use_soft_dirichlet:
            free = (xy_t[:, 0] / Lx).clamp(0.0, 1.0)
        else:
            free = torch.ones(xy_t.shape[0], device=device, dtype=dtype)
        uv = uv_raw * free[:, None]

    return uv.detach().cpu().numpy()


def rel_l2(a, b, eps=1e-12):
    num = np.sqrt(np.mean((a - b) ** 2))
    den = np.sqrt(np.mean(b ** 2)) + eps
    return float(num / den)


def plot_compare_umag(xy, tri, U_fem, U_pred, title="", save_path=None):
    x = xy[:, 0]; y = xy[:, 1]
    um_fem = np.sqrt(U_fem[:, 0]**2 + U_fem[:, 1]**2)
    um_pred = np.sqrt(U_pred[:, 0]**2 + U_pred[:, 1]**2)
    um_err = np.sqrt((U_pred[:, 0]-U_fem[:, 0])**2 + (U_pred[:, 1]-U_fem[:, 1])**2)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    vmin = min(um_fem.min(), um_pred.min())
    vmax = max(um_fem.max(), um_pred.max())

    t0 = axes[0].tricontourf(x, y, tri, um_fem, levels=40, vmin=vmin, vmax=vmax)
    plt.colorbar(t0, ax=axes[0]); axes[0].set_aspect("equal", "box"); axes[0].set_title("FEM |u|")

    t1 = axes[1].tricontourf(x, y, tri, um_pred, levels=40, vmin=vmin, vmax=vmax)
    plt.colorbar(t1, ax=axes[1]); axes[1].set_aspect("equal", "box"); axes[1].set_title("Transolver |u|")

    t2 = axes[2].tricontourf(x, y, tri, um_err, levels=40)
    plt.colorbar(t2, ax=axes[2]); axes[2].set_aspect("equal", "box"); axes[2].set_title("|u_pred - u_fem|")

    for ax in axes:
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.suptitle(title)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"[Saved] {save_path}")
    plt.show()

def plot_compare_umag_with_bc_curve_firstrow(
    xy, tri,
    U_fem, U_pred,
    E_nodes, nu_nodes,
    boundary_info,
    title="", save_path=None
):
    x = xy[:, 0]
    y = xy[:, 1]

    um_fem = np.sqrt(U_fem[:, 0]**2 + U_fem[:, 1]**2)
    um_pred = np.sqrt(U_pred[:, 0]**2 + U_pred[:, 1]**2)
    um_err = np.sqrt((U_pred[:, 0]-U_fem[:, 0])**2 +
                     (U_pred[:, 1]-U_fem[:, 1]**2) + (U_pred[:, 1]-U_fem[:, 1])**2)

    umin = min(um_fem.min(), um_pred.min())
    umax = max(um_fem.max(), um_pred.max())

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # =========================
    # Row 1: inputs
    # =========================
    y_sorted = np.asarray(boundary_info["y_sorted"], dtype=float)
    fd = np.asarray(boundary_info["force_density_sorted"], dtype=float)

    ax = axes[0, 0]
    ax.plot(fd, y_sorted, lw=2.0)
    ax.set_title("Right boundary traction profile $t_x(y)$")
    ax.set_xlabel("$t_x$")
    ax.set_ylabel("$y$")
    ax.grid(True, alpha=0.3)

    tE = axes[0, 1].tricontourf(x, y, tri, E_nodes, levels=40, cmap="viridis")
    plt.colorbar(tE, ax=axes[0, 1])
    axes[0, 1].set_title("Young's modulus $E$")

    tnu = axes[0, 2].tricontourf(x, y, tri, nu_nodes, levels=40, cmap="plasma")
    plt.colorbar(tnu, ax=axes[0, 2])
    axes[0, 2].set_title("Poisson ratio $\\nu$")

    # =========================
    # Row 2: outputs
    # =========================
    t0 = axes[1, 0].tricontourf(x, y, tri, um_fem, levels=40, vmin=umin, vmax=umax, cmap="rainbow")
    plt.colorbar(t0, ax=axes[1, 0])
    axes[1, 0].set_title("FEM $|u|$")

    t1 = axes[1, 1].tricontourf(x, y, tri, um_pred, levels=40, vmin=umin, vmax=umax, cmap="rainbow")
    plt.colorbar(t1, ax=axes[1, 1])
    axes[1, 1].set_title("Transolver $|u|$")

    # 误差
    um_err = np.sqrt((U_pred[:, 0]-U_fem[:, 0])**2 + (U_pred[:, 1]-U_fem[:, 1])**2)
    t2 = axes[1, 2].tricontourf(x, y, tri, um_err, levels=40, cmap="rainbow")
    plt.colorbar(t2, ax=axes[1, 2])
    axes[1, 2].set_title("$|u_{pred}-u_{fem}|$")

    # cosmetics
    for ax in axes[0, 1:].ravel():
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    for ax in axes[1, :].ravel():
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    # fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 1.0])

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"[Saved] {save_path}")
    plt.show()


# 8) Main
# ============================================================
def main():
    p = argparse.ArgumentParser("Single-hole extrapolation test with 9 candidate positions (FEM + Transolver)")

    # checkpoint
    p.add_argument("--ckpt", type=str, default="./results_pino_transolver_materials_random_force/model_final.pt")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out_dir", type=str, default="./extrap_singlehole_9pos")

    # domain
    p.add_argument("--Lx", type=float, default=5.0)
    p.add_argument("--Ly", type=float, default=5.0)

    # hole
    p.add_argument("--circle_r", type=float, default=0.5)
    p.add_argument("--hole_mode", type=str, default="fixed", choices=["fixed", "random"])
    p.add_argument("--hole_id", type=int, default=0, help="0..8 (row-major in x then y of {2/5,3/5,4/5})")
    p.add_argument("--hole_seed", type=int, default=0, help="used if hole_mode=random")

    # mesh gen
    p.add_argument("--Nx", type=int, default=201)
    p.add_argument("--Ny", type=int, default=201)
    p.add_argument("--alpha_factor", type=float, default=2.5)
    p.add_argument("--plane_stress", type=int, default=1)
    p.add_argument("--use_soft_dirichlet", type=int, default=1)

    # material GRF (你可以故意改参数做外插)
    p.add_argument("--E_mean", type=float, default=110.0)
    p.add_argument("--E_std", type=float, default=24.0)
    p.add_argument("--nu_mean", type=float, default=0.27)
    p.add_argument("--nu_std", type=float, default=0.03)
    p.add_argument("--material_alpha", type=float, default=4.5)
    p.add_argument("--material_tau", type=float, default=7.5)
    p.add_argument("--material_seed", type=int, default=2026)

    # force GRF
    p.add_argument("--force_mean", type=float, default=1.1)
    p.add_argument("--force_std", type=float, default=0.1)
    p.add_argument("--force_alpha", type=float, default=2.5)
    p.add_argument("--force_tau", type=float, default=4.5)
    p.add_argument("--force_seed", type=int, default=2026)

    # transolver arch (必须和训练一致)
    p.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--unified_pos", type=int, default=0)
    p.add_argument("--ref", type=int, default=16)
    p.add_argument("--slice_num", type=int, default=128)
    p.add_argument("--fun_dim", type=int, default=3)

    args = p.parse_args()
    args.plane_stress = bool(args.plane_stress)
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)

    device = torch.device("cpu" if args.cpu or (not torch.cuda.is_available()) else "cuda")
    dtype = torch.float32

    # build model
    model = get_model(args).Model(
        space_dim=2,
        n_layers=args.n_layers,
        n_hidden=args.n_hidden,
        dropout=args.dropout,
        n_head=args.n_heads,
        Time_Input=False,
        mlp_ratio=args.mlp_ratio,
        fun_dim=args.fun_dim,
        out_dim=2,
        slice_num=args.slice_num,
        ref=args.ref,
        unified_pos=args.unified_pos
    ).to(device)

    sd = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"[Loaded] {args.ckpt} on {device}")

    # choose hole_id
    if args.hole_mode == "random":
        rng = np.random.default_rng(args.hole_seed)
        hole_id = int(rng.integers(0, 9))
    else:
        hole_id = int(args.hole_id)

    # FEM solve
    xy, tri, U_fem, right_edges, left_nodes, E_nodes, nu_nodes, node_forces, boundary_info, (cx, cy) = solve_plate_single_hole_9pos(
        Lx=args.Lx, Ly=args.Ly,
        Nx=args.Nx, Ny=args.Ny,
        circle_r=args.circle_r,
        hole_id=hole_id,
        alpha_factor=args.alpha_factor,
        E_mean=args.E_mean, E_std=args.E_std,
        nu_mean=args.nu_mean, nu_std=args.nu_std,
        material_alpha=args.material_alpha, material_tau=args.material_tau,
        material_seed=args.material_seed,
        force_mean=args.force_mean, force_std=args.force_std,
        force_alpha=args.force_alpha, force_tau=args.force_tau,
        force_seed=args.force_seed,
        thickness=1.0,
        plane_stress=args.plane_stress,
        plot=True
    )

    # Transolver predict
    U_pred = transolver_predict_uv(
        xy, E_nodes, nu_nodes, node_forces,
        model, device=device, Lx=args.Lx,
        use_soft_dirichlet=args.use_soft_dirichlet, dtype=dtype
    )

    # metrics
    rel_u = rel_l2(U_pred[:, 0], U_fem[:, 0])
    rel_v = rel_l2(U_pred[:, 1], U_fem[:, 1])
    rel_umag = rel_l2(np.sqrt(np.sum(U_pred**2, axis=1)), np.sqrt(np.sum(U_fem**2, axis=1)))
    linf = float(np.max(np.sqrt(np.sum((U_pred - U_fem) ** 2, axis=1))))

    print("\n" + "="*80)
    print("[Extrapolation metrics: single hole, 9-pos]")
    print(f"hole_id={hole_id} center=({cx:.4f},{cy:.4f}) r={args.circle_r}")
    print(f"Rel L2(u_x):  {rel_u:.3e}")
    print(f"Rel L2(u_y):  {rel_v:.3e}")
    print(f"Rel L2(|u|):  {rel_umag:.3e}")
    print(f"Linf(|e|):    {linf:.3e}")
    print("="*80 + "\n")

    # plots
    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, f"compare_umag_hole{hole_id}.png")
    plot_compare_umag_with_bc_curve_firstrow(
        xy, tri,
        U_fem, U_pred,
        E_nodes, nu_nodes,
        boundary_info,
        title=f"center=({cx:.2f},{cy:.2f}), radius={args.circle_r}",
        save_path=save_path
    )

    # save one case as npz (same fields style as your dataset)
    npz_path = os.path.join(args.out_dir, f"one_case_singlehole9pos_hole{hole_id}.npz")
    np.savez(
        npz_path,
        coord=np.array([xy], dtype=object),
        tri=np.array([tri.astype(np.int32)], dtype=object),
        disp2D=np.array([U_fem], dtype=object),
        right_edges=np.array([right_edges.astype(np.int32)], dtype=object),
        left_nodes=np.array([left_nodes.astype(np.int32)], dtype=object),
        E_node=np.array([E_nodes], dtype=object),
        nu_node=np.array([nu_nodes], dtype=object),
        boundary_info=np.array([boundary_info], dtype=object),
    )
    print(f"[Saved case npz] {npz_path}")


if __name__ == "__main__":
    main()
