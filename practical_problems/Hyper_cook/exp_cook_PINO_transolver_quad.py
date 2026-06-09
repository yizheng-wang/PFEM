# train_hyperelastic_transolver_Q8_cook_with_materials_and_random_force.py
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import random
from model_dict import get_model

# ============================================================
# 0) Utility: Q8 -> tri (for scatter/tricontour plots only)
#    (use only corner nodes 0-1-2-3, split into 2 triangles)
# ============================================================
def q8_to_tri(elements_q8: np.ndarray) -> np.ndarray:
    """
    elements_q8: (Ne,8) -> tri: (2*Ne,3) using corners (0,1,2,3)
    """
    e = elements_q8
    t1 = np.stack([e[:, 0], e[:, 1], e[:, 2]], axis=1)
    t2 = np.stack([e[:, 0], e[:, 2], e[:, 3]], axis=1)
    tri = np.concatenate([t1, t2], axis=0)
    return tri


# ============================================================
# 1) Neo-Hookean energy density (vectorized)
# ============================================================
def neo_hookean_energy_density_vectorized(F, mu, lam, dtype=torch.float32):
    """
    F: (Ne, 2, 2)
    mu, lam: (Ne,)
    return psi: (Ne,)
    """
    J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
    J = torch.clamp(J, min=1e-8)

    I1 = torch.sum(F ** 2, dim=(1, 2))  # tr(F^T F)
    lnJ = torch.log(J)

    # plane strain form
    psi = (mu / 2.0) * (I1 - 2.0 - 2.0 * lnJ) + (lam / 2.0) * (lnJ ** 2)
    return psi


def E_nu_to_mu_lam(E, nu, mode="plane_strain"):
    if mode == "plane_strain":
        mu = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    else:
        # "plane_stress": do a naive conversion (keep your previous behavior)
        mu = E / (2.0 * (1.0 + nu))
        nu_star = nu / (1.0 + nu)
        lam = E * nu_star / ((1.0 + nu_star) * (1.0 - 2.0 * nu_star))
    return mu, lam


# ============================================================
# 2) Q8 shape functions on [-1,1]^2 (Serendipity)
#    node order:
#      0(-1,-1), 1(1,-1), 2(1,1), 3(-1,1),
#      4(0,-1), 5(1,0), 6(0,1), 7(-1,0)
# ============================================================
def shape_Q8_torch(xi, eta, device, dtype):
    xi = xi.to(device=device, dtype=dtype)
    eta = eta.to(device=device, dtype=dtype)

    N = torch.zeros(8, device=device, dtype=dtype)

    # corners
    N[0] = 0.25*(1-xi)*(1-eta)*(-xi-eta-1)
    N[1] = 0.25*(1+xi)*(1-eta)*( xi-eta-1)
    N[2] = 0.25*(1+xi)*(1+eta)*( xi+eta-1)
    N[3] = 0.25*(1-xi)*(1+eta)*(-xi+eta-1)

    # midsides
    N[4] = 0.5*(1-xi*xi)*(1-eta)
    N[5] = 0.5*(1+xi)*(1-eta*eta)
    N[6] = 0.5*(1-xi*xi)*(1+eta)
    N[7] = 0.5*(1-xi)*(1-eta*eta)

    dN = torch.zeros((8, 2), device=device, dtype=dtype)

    # derivatives for corners (standard serendipity Q8)
    dN[0, 0] = 0.25*( ( - (1-eta))*(-xi-eta-1) + (1-xi)*(1-eta)*(-1) )
    dN[0, 1] = 0.25*( ( - (1-xi))*(-xi-eta-1) + (1-xi)*(1-eta)*(-1) )

    dN[1, 0] = 0.25*( (  (1-eta))*( xi-eta-1) + (1+xi)*(1-eta)*( 1) )
    dN[1, 1] = 0.25*( ( - (1+xi))*( xi-eta-1) + (1+xi)*(1-eta)*(-1) )

    dN[2, 0] = 0.25*( (  (1+eta))*( xi+eta-1) + (1+xi)*(1+eta)*( 1) )
    dN[2, 1] = 0.25*( (  (1+xi))*( xi+eta-1) + (1+xi)*(1+eta)*( 1) )

    dN[3, 0] = 0.25*( ( - (1+eta))*(-xi+eta-1) + (1-xi)*(1+eta)*(-1) )
    dN[3, 1] = 0.25*( (  (1-xi))*(-xi+eta-1) + (1-xi)*(1+eta)*( 1) )

    # midsides
    dN[4, 0] = -xi*(1-eta)
    dN[4, 1] = -0.5*(1-xi*xi)

    dN[5, 0] = 0.5*(1-eta*eta)
    dN[5, 1] = -eta*(1+xi)

    dN[6, 0] = -xi*(1+eta)
    dN[6, 1] = 0.5*(1-xi*xi)

    dN[7, 0] = -0.5*(1-eta*eta)
    dN[7, 1] = -eta*(1-xi)

    return N, dN


# ============================================================
# 3) Hyperelastic energy on Q8 mesh (TL, 2x2 Gauss)
# ============================================================
def compute_hyperelastic_energy_Q8(
    xy, quad8, uv, mu_nodes, lam_nodes,
    mode="plane_strain", dtype=torch.float32,
):
    """
    xy: (N,2) torch
    quad8: (Ne,8) torch long
    uv: (N,2) torch
    mu_nodes, lam_nodes: (N,)
    return:
      U: scalar
      F_g: (Ne*4,2,2) deformation gradients at Gauss points (debug)
    """
    device = xy.device
    Ne = quad8.shape[0]

    Xe = xy[quad8]  # (Ne,8,2)
    ue = uv[quad8]  # (Ne,8,2)

    g = 1.0 / np.sqrt(3.0)
    gps = [(-g, -g), (g, -g), (g, g), (-g, g)]
    w = 1.0

    U = torch.zeros((), device=device, dtype=dtype)
    F_list = []

    # element material: average nodal (you can change to N-weight at GP if you want)
    mu_e = torch.mean(mu_nodes[quad8], dim=1)    # (Ne,)
    lam_e = torch.mean(lam_nodes[quad8], dim=1)  # (Ne,)

    for (xi, eta) in gps:
        xi_t = torch.tensor(float(xi), device=device, dtype=dtype)
        eta_t = torch.tensor(float(eta), device=device, dtype=dtype)
        N, dN_dxi = shape_Q8_torch(xi_t, eta_t, device, dtype)  # (8,), (8,2)

        # J0 = dX/dxi  -> (Ne,2,2)
        J0 = torch.einsum("eai,aj->eij", Xe, dN_dxi)  # (Ne,2,2)

        detJ0 = J0[:, 0, 0] * J0[:, 1, 1] - J0[:, 0, 1] * J0[:, 1, 0]
        detJ0 = torch.clamp(detJ0, min=1e-12)

        invJ0 = torch.zeros_like(J0)
        invJ0[:, 0, 0] =  J0[:, 1, 1] / detJ0
        invJ0[:, 1, 1] =  J0[:, 0, 0] / detJ0
        invJ0[:, 0, 1] = -J0[:, 0, 1] / detJ0
        invJ0[:, 1, 0] = -J0[:, 1, 0] / detJ0

        # dN/dX = dN/dxi * invJ0  -> (Ne,8,2)
        dN_dX = torch.einsum("aj,ejk->eak", dN_dxi, invJ0)  # (Ne,8,2)

        # grad_X u = sum_a u_a ⊗ grad_X N_a  -> (Ne,2,2)
        grad_u = torch.einsum("eai,eaj->eij", ue, dN_dX)

        I = torch.eye(2, device=device, dtype=dtype).unsqueeze(0).expand(Ne, 2, 2)
        F = I + grad_u

        psi = neo_hookean_energy_density_vectorized(F, mu_e, lam_e, dtype=dtype)  # (Ne,)
        U = U + torch.sum(psi * detJ0 * w)

        F_list.append(F.detach())

    F_g = torch.cat(F_list, dim=0)  # (4*Ne,2,2)
    return U, F_g

def compute_boundary_length_from_edges(xy: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """
    xy:    (N,2) float
    edges: (Nr,2) long
    return: scalar length (float tensor)
    """
    if edges is None or edges.numel() == 0:
        return torch.tensor(1.0, device=xy.device, dtype=xy.dtype)

    pi = xy[edges[:, 0]]  # (Nr,2)
    pj = xy[edges[:, 1]]  # (Nr,2)
    seg = torch.linalg.norm(pj - pi, dim=1)  # (Nr,)
    L = torch.sum(seg)
    return torch.clamp(L, min=1e-12)

# ============================================================
# 4) Total potential energy Π = U - W  (Q8 Cook)
# ============================================================
def total_potential_energy_Q8_hyperelastic(
    xy, quad8, right_edges, left_nodes,
    model, E_nodes, nu_nodes, node_forces,
    use_soft_dirichlet=True,
    Lx=48.0,
    mode="plane_strain",
    dtype=torch.float32,
    fun_dim=4,  # 3->[E,nu,fy], 4->[E,nu,fx,fy]
):
    device = xy.device

    xy_domain = xy.unsqueeze(0)  # (1,N,2)

    if fun_dim == 3:
        fun_material = torch.cat([
            E_nodes.unsqueeze(1),
            nu_nodes.unsqueeze(1),
            node_forces[:, 1].unsqueeze(1),
        ], dim=1).unsqueeze(0)  # (1,N,3)
    else:
        fun_material = torch.cat([
            E_nodes.unsqueeze(1),
            nu_nodes.unsqueeze(1),
            node_forces[:, 0].unsqueeze(1),
            node_forces[:, 1].unsqueeze(1),
        ], dim=1).unsqueeze(0)  # (1,N,4)

    uv_raw = model(xy_domain, fun_material)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)

    # Dirichlet: left boundary fixed (Cook: x=0 is still true)
    if use_soft_dirichlet:
        free = (xy[:, 0] / float(Lx)).clamp(0.0, 1.0)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        if left_nodes.numel() > 0:
            free[left_nodes] = 0.0
    uv = uv_raw * free[:, None]

    # material
    mu_nodes, lam_nodes = E_nu_to_mu_lam(E_nodes, nu_nodes, mode=mode)

    # internal energy
    U, Fg = compute_hyperelastic_energy_Q8(
        xy, quad8, uv, mu_nodes, lam_nodes, mode=mode, dtype=dtype
    )

    # external work: W = sum_i f_i · u_i   (only traction nodes nonzero)
    # (normalize mildly to keep scale stable across meshes)
    traction_mask = (torch.sum(torch.abs(node_forces), dim=1) > 0)
    n_trac = int(torch.sum(traction_mask).item())
    n_trac = max(n_trac, 1)
    L_right = compute_boundary_length_from_edges(xy, right_edges)  # scalar
    W = torch.sum(node_forces * uv) / float(n_trac) * L_right

    Pi = U - W
    return Pi, U.detach(), W.detach(), uv, Fg


# ============================================================
# 5) Visualization helpers (Cook Q8)
# ============================================================
def plot_mesh_with_materials_and_forces_q8(samples, args, sid=0, tag="mesh_material_force_check"):
    os.makedirs(args.out_dir, exist_ok=True)

    s = samples[sid]
    xy = s["xy"]
    quad8 = s["quad"]
    left_nodes = s["left_nodes"]
    right_edges = s["right_edges"]
    E_node = s.get("E_node", None)
    nu_node = s.get("nu_node", None)
    node_forces = s.get("node_forces", None)

    x = xy[:, 0]
    y = xy[:, 1]

    left_mask = np.zeros(x.shape[0], dtype=bool)
    if left_nodes is not None and len(left_nodes) > 0:
        left_mask[left_nodes] = True

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1) mesh (draw Q8 element outlines)
    ax = axes[0, 0]
    order = [0, 4, 1, 5, 2, 6, 3, 7, 0]
    for e in quad8:
        pts = np.array([[x[e[i]], y[e[i]]] for i in order])
        ax.plot(pts[:, 0], pts[:, 1], color="gray", linewidth=0.3, alpha=0.6)
    ax.scatter(x, y, s=6, c="k", alpha=0.7)
    if left_mask.any():
        ax.scatter(x[left_mask], y[left_mask], s=18, c="lime", label="Fixed (left)")
    if right_edges is not None and right_edges.shape[0] > 0:
        for (i, j) in right_edges:
            ax.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=1.5)
        ax.plot([], [], "r-", linewidth=1.5, label="Traction edges (right)")
    ax.set_aspect("equal")
    ax.set_title(f"Cook Q8 Mesh - sid={sid}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="best")

    # 2) E
    if E_node is not None:
        ax = axes[0, 1]
        sc = ax.scatter(x, y, c=E_node, s=10, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title(f"E Distribution\nMean={E_node.mean():.1f}, Std={E_node.std():.1f}")
        plt.colorbar(sc, ax=ax)

    # 3) force magnitude
    if node_forces is not None:
        ax = axes[0, 2]
        fm = np.sqrt(node_forces[:, 0]**2 + node_forces[:, 1]**2)
        mask = fm > 0
        if np.any(mask):
            sc = ax.scatter(x[mask], y[mask], c=fm[mask], s=30, cmap="hot", alpha=0.8)
            ax.set_aspect("equal")
            ax.set_title(f"Force |f|\nMean={fm[mask].mean():.3f}")
            plt.colorbar(sc, ax=ax)
        else:
            ax.set_aspect("equal")
            ax.set_title("No force applied")

    # 4) hist E
    if E_node is not None:
        ax = axes[1, 0]
        ax.hist(E_node, bins=30, alpha=0.7, edgecolor="black")
        ax.set_title("E Histogram")

    # 5) hist nu
    if nu_node is not None:
        ax = axes[1, 1]
        ax.hist(nu_node, bins=30, alpha=0.7, edgecolor="black")
        ax.set_title("nu Histogram")

    # 6) hist force
    ax = axes[1, 2]
    if node_forces is not None:
        fm = np.sqrt(node_forces[:, 0]**2 + node_forces[:, 1]**2)
        nz = fm[fm > 0]
        if len(nz) > 0:
            ax.hist(nz, bins=30, alpha=0.7, edgecolor="black")
            ax.set_title(f"Force |f| Histogram\nMean={nz.mean():.3f}")
        else:
            ax.set_title("No force applied")
    else:
        ax.set_title("No force field")

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"mesh_materials_forces_{tag}_sid{sid}.png"), dpi=300)
    plt.close()
    print(f"[Saved] mesh_materials_forces_{tag}_sid{sid}.png in {args.out_dir}")


# ============================================================
# 6) Dataset loader (Cook Q8 NPZ)
# ============================================================
def _as_dict(obj):
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def load_fem_dataset_Q8_with_materials_and_random_force(path, ntrain, ntest):
    """
    Expect NPZ fields (Cook Q8):
      coord, quad(Ne,8), disp2D, right_edges, left_nodes, E_node, nu_node, boundary_info
    boundary_info: dict with keys node_indices, force_vectors, coordinates
    """
    data = np.load(path, allow_pickle=True)

    coords = data["coord"]
    quads = data["quad"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    E_nodes_list = data["E_node"]
    nu_nodes_list = data["nu_node"]
    boundary_info_list = data["boundary_info"]

    N = len(coords)
    assert ntrain + ntest <= N, f"ntrain+ntest={ntrain+ntest} exceeds dataset size N={N}"

    def build_sample(i):
        binfo = _as_dict(boundary_info_list[i])
        boundary_nodes = np.array(binfo["node_indices"], dtype=np.int64)
        boundary_forces = np.array(binfo["force_vectors"], dtype=np.float32)  # (nb,2)
        boundary_coords = np.array(binfo["coordinates"], dtype=np.float32)

        n_nodes = len(coords[i])
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        if len(boundary_nodes) > 0:
            node_forces[boundary_nodes] = boundary_forces

        return {
            "gid": int(i),
            "xy": coords[i].astype(np.float32),
            "quad": quads[i].astype(np.int64),          # (Ne,8)
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
            "E_node": E_nodes_list[i].astype(np.float32),
            "nu_node": nu_nodes_list[i].astype(np.float32),
            "node_forces": node_forces,
            "boundary_nodes": boundary_nodes,
            "boundary_forces": boundary_forces,
            "boundary_coords": boundary_coords,
        }

    Train_samples = [build_sample(i) for i in range(ntrain)]
    Test_samples = [build_sample(ntrain + i) for i in range(ntest)]

    # stats
    print("\nMaterial statistics in training set:")
    all_E = np.concatenate([s["E_node"] for s in Train_samples], axis=0)
    all_nu = np.concatenate([s["nu_node"] for s in Train_samples], axis=0)
    print(f"  E: mean={all_E.mean():.2f}, std={all_E.std():.2f}, min={all_E.min():.2f}, max={all_E.max():.2f}")
    print(f"  nu: mean={all_nu.mean():.4f}, std={all_nu.std():.4f}, min={all_nu.min():.4f}, max={all_nu.max():.4f}")

    print("\nForce statistics in training set:")
    all_forces = np.concatenate([s["node_forces"] for s in Train_samples], axis=0)
    fm = np.sqrt(all_forces[:, 0]**2 + all_forces[:, 1]**2)
    nz = fm[fm > 0]
    if len(nz) > 0:
        print(f"  Force: mean={nz.mean():.3f}, std={nz.std():.3f}, min={nz.min():.3f}, max={nz.max():.3f}")
        print(f"  Nodes with force: {len(nz)} / {len(fm)}")
    else:
        print("  No nonzero forces found.")

    return Train_samples, Test_samples


# ============================================================
# 7) Eval + Viz
# ============================================================
@torch.no_grad()
def evaluate_dataset_hyperelastic_Q8(samples, model, args, device, dtype):
    model.eval()
    rel_l2_u_list, rel_l2_v_list = [], []
    E_mean_list, nu_mean_list, f_mean_list = [], [], []

    for sid in range(len(samples)):
        s = samples[sid]
        xy = torch.tensor(s["xy"], device=device, dtype=dtype)
        quad8 = torch.tensor(s["quad"], device=device, dtype=torch.long)
        right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
        left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
        uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)
        E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
        nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
        node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)

        _, _, _, uv_pred, _ = total_potential_energy_Q8_hyperelastic(
            xy, quad8, right_edges, left_nodes,
            model, E_node, nu_node, node_forces,
            use_soft_dirichlet=args.use_soft_dirichlet,
            Lx=args.Lx,
            mode=args.mode,
            dtype=dtype,
            fun_dim=args.fun_dim
        )

        err = uv_pred - uv_exact
        l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2))
        l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2))
        ref_u = torch.sqrt(torch.mean(uv_exact[:, 0] ** 2)) + 1e-12
        ref_v = torch.sqrt(torch.mean(uv_exact[:, 1] ** 2)) + 1e-12

        rel_l2_u_list.append((l2_u / ref_u).item())
        rel_l2_v_list.append((l2_v / ref_v).item())

        E_mean_list.append(E_node.mean().item())
        nu_mean_list.append(nu_node.mean().item())

        fm = torch.sqrt(torch.sum(node_forces ** 2, dim=1))
        nz = fm[fm > 0]
        if len(nz) > 0:
            f_mean_list.append(nz.mean().item())

    return {
        "mean_rel_L2_u": float(np.mean(rel_l2_u_list)) if rel_l2_u_list else 0.0,
        "mean_rel_L2_v": float(np.mean(rel_l2_v_list)) if rel_l2_v_list else 0.0,
        "std_rel_L2_u":  float(np.std(rel_l2_u_list)) if rel_l2_u_list else 0.0,
        "std_rel_L2_v":  float(np.std(rel_l2_v_list)) if rel_l2_v_list else 0.0,
        "mean_E": float(np.mean(E_mean_list)) if E_mean_list else 0.0,
        "mean_nu": float(np.mean(nu_mean_list)) if nu_mean_list else 0.0,
        "mean_force": float(np.mean(f_mean_list)) if f_mean_list else 0.0,
    }


def dump_bad_case_q8(samples, sid, epoch, it, args, reason="nonfinite"):
    os.makedirs(args.out_dir, exist_ok=True)
    s = samples[sid]
    gid = s.get("gid", sid)

    save_path = os.path.join(args.out_dir, f"bad_case_{reason}_epoch{epoch}_it{it}_sid{sid}_gid{gid}.npz")
    np.savez(
        save_path,
        gid=gid,
        xy=s["xy"],
        quad=s["quad"],
        uv_exact=s.get("uv_exact", None),
        right_edges=s.get("right_edges", None),
        left_nodes=s.get("left_nodes", None),
        E_node=s.get("E_node", None),
        nu_node=s.get("nu_node", None),
        node_forces=s.get("node_forces", None),
    )

    plot_mesh_with_materials_and_forces_q8(samples, args, sid=sid, tag=f"bad_{reason}_epoch{epoch}_it{it}")

    print("\n" + "="*80)
    print(f"[NaN/Inf DETECTED] reason={reason}")
    print(f"  epoch={epoch}, it={it}, sid(in split)={sid}, gid(in original npz)={gid}")
    print(f"  saved bad sample: {save_path}")
    print("="*80 + "\n")


@torch.no_grad()
def visualize_one_hyperelastic_Q8(samples, model, args, device, dtype, sid=0, tag="final"):
    model.eval()
    s = samples[sid]
    xy = torch.tensor(s["xy"], device=device, dtype=dtype)
    quad8 = torch.tensor(s["quad"], device=device, dtype=torch.long)
    right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
    left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
    uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)
    E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
    nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
    node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)

    Pi, U, W, uv_pred, Fg = total_potential_energy_Q8_hyperelastic(
        xy, quad8, right_edges, left_nodes,
        model, E_node, nu_node, node_forces,
        use_soft_dirichlet=args.use_soft_dirichlet,
        Lx=args.Lx,
        mode=args.mode,
        dtype=dtype,
        fun_dim=args.fun_dim
    )

    err = uv_pred - uv_exact
    l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2)).item()
    l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2)).item()
    ref_u = torch.sqrt(torch.mean(uv_exact[:, 0] ** 2)).item() + 1e-12
    ref_v = torch.sqrt(torch.mean(uv_exact[:, 1] ** 2)).item() + 1e-12
    rel_l2_u = l2_u / ref_u
    rel_l2_v = l2_v / ref_v
    linf = torch.max(torch.linalg.norm(err, dim=1)).item()

    fm = torch.sqrt(torch.sum(node_forces ** 2, dim=1))
    nz = fm[fm > 0]
    force_mean = nz.mean().item() if len(nz) > 0 else 0.0

    Jg = Fg[:, 0, 0] * Fg[:, 1, 1] - Fg[:, 0, 1] * Fg[:, 1, 0]
    J_mean, J_min, J_max = Jg.mean().item(), Jg.min().item(), Jg.max().item()

    print(f"[viz sid={sid} tag={tag}] Pi={Pi.item():.3e}  U={U.item():.3e}  W={W.item():.3e}")
    print(f"                L2(u)={rel_l2_u:.3e}  L2(v)={rel_l2_v:.3e}  Linf(|e|)={linf:.3e}")
    print(f"                E_mean={E_node.mean().item():.1f}  nu_mean={nu_node.mean().item():.3f}  Force_mean={force_mean:.3f}")
    print(f"                det(F)@GP: mean={J_mean:.3f}, min={J_min:.3f}, max={J_max:.3f}")

    # ---- save scatter fields
    x_np = s["xy"][:, 0]
    y_np = s["xy"][:, 1]
    uvp = uv_pred.detach().cpu().numpy()
    uve = uv_exact.detach().cpu().numpy()
    ep = uvp - uve

    u_pred, v_pred = uvp[:, 0], uvp[:, 1]
    u_exact, v_exact = uve[:, 0], uve[:, 1]
    u_err, v_err = ep[:, 0], ep[:, 1]

    umag_pred = np.sqrt(u_pred*u_pred + v_pred*v_pred)
    umag_exact = np.sqrt(u_exact*u_exact + v_exact*v_exact)
    umag_err = np.sqrt(u_err*u_err + v_err*v_err)

    E_np = s["E_node"]
    nu_np = s["nu_node"]
    forces_np = s["node_forces"]
    force_mag_np = np.sqrt(forces_np[:, 0]**2 + forces_np[:, 1]**2)

    def save_scatter(val, name, cmap="coolwarm"):
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(x_np, y_np, c=val, s=8, cmap=cmap)
        plt.gca().set_aspect("equal")
        plt.colorbar(sc)
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    def save_combined_scatter(pred, exact, err_, name, err_label, cmap="coolwarm"):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        vmin = min(pred.min(), exact.min())
        vmax = max(pred.max(), exact.max())

        sc1 = axes[0].scatter(x_np, y_np, c=pred, s=8, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[0].set_aspect("equal"); axes[0].set_title("Prediction")
        plt.colorbar(sc1, ax=axes[0])

        sc2 = axes[1].scatter(x_np, y_np, c=exact, s=8, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[1].set_aspect("equal"); axes[1].set_title("Exact")
        plt.colorbar(sc2, ax=axes[1])

        sc3 = axes[2].scatter(x_np, y_np, c=err_, s=8, cmap=cmap)
        axes[2].set_aspect("equal"); axes[2].set_title(f"Error ({err_label})")
        plt.colorbar(sc3, ax=axes[2])

        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_combined_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    save_scatter(u_pred, "ux_pred")
    save_scatter(u_exact, "ux_exact")
    save_scatter(u_err, "ux_error")

    save_scatter(v_pred, "uy_pred")
    save_scatter(v_exact, "uy_exact")
    save_scatter(v_err, "uy_error")

    save_scatter(umag_pred, "umag_pred")
    save_scatter(umag_exact, "umag_exact")
    save_scatter(umag_err, "umag_error")

    save_scatter(E_np, "E_distribution", cmap="viridis")
    save_scatter(nu_np, "nu_distribution", cmap="plasma")
    save_scatter(force_mag_np, "force_magnitude", cmap="hot")

    save_combined_scatter(u_pred, u_exact, u_err, "ux", f"L2={rel_l2_u:.3e}")
    save_combined_scatter(v_pred, v_exact, v_err, "uy", f"L2={rel_l2_v:.3e}")
    save_combined_scatter(umag_pred, umag_exact, umag_err, "umag", f"Linf={linf:.3e}")


# ============================================================
# 8) Train (Cook Q8)
# ============================================================
def train_hyperelastic_Q8(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    os.makedirs(args.out_dir, exist_ok=True)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    Train_samples, Test_samples = load_fem_dataset_Q8_with_materials_and_random_force(
        args.path, args.ntrain, args.ntest
    )
    print(f"Loaded Cook Q8 dataset: ntrain={len(Train_samples)}, ntest={len(Test_samples)}")

    # quick check
    for i in range(min(3, len(Train_samples))):
        s = Train_samples[i]
        fm = np.sqrt(np.sum(s["node_forces"]**2, axis=1))
        nz = fm[fm > 0]
        fmean = nz.mean() if len(nz) > 0 else 0.0
        print(f"Sample {i}: nodes={s['xy'].shape[0]}, elems(Q8)={s['quad'].shape[0]}, "
              f"E_mean={s['E_node'].mean():.1f}, nu_mean={s['nu_node'].mean():.3f}, "
              f"Force_mean={fmean:.3f}, Force_nodes={len(nz)}")

    plot_mesh_with_materials_and_forces_q8(Train_samples, args, sid=0, tag="train_sample0")
    if len(Test_samples) > 0:
        plot_mesh_with_materials_and_forces_q8(Test_samples, args, sid=0, tag="test_sample0")

    # model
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

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ntrain = len(Train_samples)
    bs = max(int(args.batch_size), 1)
    metrics_history = []

    for epoch in range(1, args.epochs + 1):
        order = np.random.permutation(ntrain) if getattr(args, "shuffle", 1) else np.arange(ntrain)

        model.train()
        opt.zero_grad(set_to_none=True)

        accum = 0
        skipped = 0

        for it, sid in enumerate(order):
            s = Train_samples[sid]

            xy = torch.tensor(s["xy"], device=device, dtype=dtype)
            quad8 = torch.tensor(s["quad"], device=device, dtype=torch.long)
            right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
            left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
            E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
            nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
            node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)

            Pi, U, W, uv_pred, Fg = total_potential_energy_Q8_hyperelastic(
                xy, quad8, right_edges, left_nodes,
                model, E_node, nu_node, node_forces,
                use_soft_dirichlet=args.use_soft_dirichlet,
                Lx=args.Lx,
                mode=args.mode,
                dtype=dtype,
                fun_dim=args.fun_dim
            )

            if (not torch.isfinite(Pi)) or (not torch.isfinite(uv_pred).all()):
                skipped += 1
                dump_bad_case_q8(Train_samples, sid, epoch, it, args, reason="nonfinite")
                opt.zero_grad(set_to_none=True)
                accum = 0
                continue

            loss = Pi / float(bs)
            loss.backward()
            accum += 1

            do_step = (accum == bs) or (it == ntrain - 1)
            if do_step:
                bad_grad = False
                for p in model.parameters():
                    if p.grad is not None and (not torch.isfinite(p.grad).all()):
                        bad_grad = True
                        break
                if bad_grad:
                    skipped += accum
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    continue

                if args.grad_clip is not None and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0

            if it % args.print_every == 0:
                fm = torch.sqrt(torch.sum(node_forces ** 2, dim=1))
                nz = fm[fm > 0]
                fmean = nz.mean().item() if len(nz) > 0 else 0.0
                Jg = Fg[:, 0, 0] * Fg[:, 1, 1] - Fg[:, 0, 1] * Fg[:, 1, 0]
                Jmean = Jg.mean().item()
                print(f"[{it:6d}] (epoch={epoch}) Pi={Pi.item():.6e}  U={U.item():.6e}  W={W.item():.6e}  "
                      f"E={E_node.mean().item():.1f}  nu={nu_node.mean().item():.3f}  "
                      f"Force={fmean:.3f}  detF@GP={Jmean:.3f}")

        if skipped > 0:
            print(f"[epoch {epoch}] skipped={skipped} bad samples")

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.out_dir, f"model_epoch{epoch}.pt"))

            viz_sid = random.randint(0, ntrain - 1)
            visualize_one_hyperelastic_Q8(
                Train_samples, model, args, device, dtype,
                sid=viz_sid, tag=f"epoch{epoch}"
            )

            metrics = evaluate_dataset_hyperelastic_Q8(Test_samples, model, args, device, dtype)
            print("===== Test-set Evaluation =====")
            print(f"Mean Rel L2(u): {metrics['mean_rel_L2_u']:.3e}")
            print(f"Mean Rel L2(v): {metrics['mean_rel_L2_v']:.3e}")
            print(f"Std  Rel L2(u): {metrics['std_rel_L2_u']:.3e}")
            print(f"Std  Rel L2(v): {metrics['std_rel_L2_v']:.3e}")
            print(f"Avg E: {metrics['mean_E']:.1f}")
            print(f"Avg nu: {metrics['mean_nu']:.3f}")
            print(f"Avg Force: {metrics['mean_force']:.3f}")

            metrics_record = {"epoch": int(epoch), **metrics}
            metrics_history.append(metrics_record)
            with open(os.path.join(args.out_dir, "metrics_history.json"), "w") as f:
                json.dump(metrics_history, f, indent=2)

        if epoch % 1000 == 0 and epoch < args.epochs:
            for pg in opt.param_groups:
                pg["lr"] *= 0.9
            print(f"[epoch {epoch}] lr -> {opt.param_groups[0]['lr']:.2e}")

    torch.save(model.state_dict(), os.path.join(args.out_dir, "model_final.pt"))

    final_metrics = evaluate_dataset_hyperelastic_Q8(Test_samples, model, args, device, dtype)
    print("\n" + "="*80)
    print("FINAL RESULTS:")
    print(f"Mean Rel L2(u): {final_metrics['mean_rel_L2_u']:.3e}")
    print(f"Mean Rel L2(v): {final_metrics['mean_rel_L2_v']:.3e}")
    print(f"Avg E: {final_metrics['mean_E']:.1f}")
    print(f"Avg nu: {final_metrics['mean_nu']:.3f}")
    print(f"Avg Force: {final_metrics['mean_force']:.3f}")
    print("="*80)
    print("\nTraining completed!")
    print(f"Results saved to: {args.out_dir}")


# ============================================================
# 9) Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        "PINO/Transolver on Cook Q8 meshes with geometry/material variations and random traction (Hyperelastic)"
    )

    # IMPORTANT: set your Cook Q8 NPZ here
    parser.add_argument("--path", type=str, default="./data/hyper/training_data_cook_q8/hyperelastic_training_data_q8.npz")
    parser.add_argument("--Lx", type=float, default=48.0)
    parser.add_argument("--Ly", type=float, default=60.0)  # not essential, kept for interface

    parser.add_argument("--mode", type=str, default="plane_strain", choices=["plane_stress", "plane_strain"])

    # train
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out_dir", type=str, default="./results_hyperelastic_transolver_materials_random_force_cook_q8")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--shuffle", type=int, default=0)

    # dataset split
    parser.add_argument("--ntrain", type=int, default=800)
    parser.add_argument("--ntest", type=int, default=200)

    # Dirichlet
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)

    # ---- Transolver args
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)

    # fun_dim: if you want [E, nu, fy] use 3; if [E, nu, fx, fy] use 4
    parser.add_argument("--fun_dim", type=int, default=4)

    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)

    if not os.path.exists(args.path):
        raise FileNotFoundError(f"Dataset file not found: {args.path}")

    print(f"Using dataset: {args.path}")
    print(f"Output dir: {args.out_dir}")
    print(f"fun_dim={args.fun_dim}  (3->[E,nu,fy], 4->[E,nu,fx,fy])")

    train_hyperelastic_Q8(args)


if __name__ == "__main__":
    main()
