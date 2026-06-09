import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import spsolve
import json
from model_dict import get_model
import time

# -------------------------
# Q4 shape functions (xi,eta in [-1,1])
# -------------------------
def shape_Q4(xi, eta):
    N = 0.25 * np.array([
        (1 - xi) * (1 - eta),
        (1 + xi) * (1 - eta),
        (1 + xi) * (1 + eta),
        (1 - xi) * (1 + eta)
    ])
    dN_dxi = 0.25 * np.array([
        [-(1 - eta), -(1 - xi)],
        [ +(1 - eta), -(1 + xi)],
        [ +(1 + eta), +(1 + xi)],
        [-(1 + eta), +(1 - xi)]
    ])
    return N, dN_dxi


# -------------------------
# Neo-Hookean PK1 + tangent (2D)
# -------------------------
def neo_hookean_PK1_and_tangent(F, mu, lam):
    Finv = np.linalg.inv(F)
    FinvT = Finv.T
    J = np.linalg.det(F)
    if J <= 0:
        raise ValueError(f"Nonphysical J={J} (det(F)<=0).")

    lnJ = np.log(J)
    P = mu * (F - FinvT) + lam * lnJ * FinvT

    A = np.zeros((2, 2, 2, 2), dtype=float)
    delta = np.eye(2)
    for i in range(2):
        for J_ in range(2):
            for k in range(2):
                for L in range(2):
                    term1 = mu * delta[i, k] * delta[J_, L]
                    term2 = (mu - lam * lnJ) * FinvT[i, L] * FinvT[k, J_]
                    term3 = lam * FinvT[k, L] * FinvT[i, J_]
                    A[i, J_, k, L] = term1 + term2 + term3
    return P, A


# -------------------------
# Element routine (Q4, TL, 2x2 Gauss)
# -------------------------
def element_K_and_fint_TL(Xe, ue, mu, lam):
    g = 1.0 / np.sqrt(3.0)
    gauss = [(-g, -g), (g, -g), (g, g), (-g, g)]
    w = 1.0

    ke = np.zeros((8, 8), dtype=float)
    fe = np.zeros(8, dtype=float)

    xe = Xe + ue.reshape(4, 2)

    for (xi, eta) in gauss:
        N, dN_dxi = shape_Q4(xi, eta)

        # J0 = dX/dxi
        J0 = np.zeros((2, 2), dtype=float)
        for a in range(4):
            J0[0, 0] += Xe[a, 0] * dN_dxi[a, 0]
            J0[1, 0] += Xe[a, 1] * dN_dxi[a, 0]
            J0[0, 1] += Xe[a, 0] * dN_dxi[a, 1]
            J0[1, 1] += Xe[a, 1] * dN_dxi[a, 1]

        detJ0 = np.linalg.det(J0)
        if detJ0 <= 0:
            raise ValueError("Reference det(J0) <= 0.")

        invJ0 = np.linalg.inv(J0)
        dN_dX = dN_dxi @ invJ0  # (4,2)

        # F = sum_a x_a ⊗ grad_X N_a
        F = np.zeros((2, 2), dtype=float)
        for a in range(4):
            F[0, 0] += xe[a, 0] * dN_dX[a, 0]
            F[0, 1] += xe[a, 0] * dN_dX[a, 1]
            F[1, 0] += xe[a, 1] * dN_dX[a, 0]
            F[1, 1] += xe[a, 1] * dN_dX[a, 1]

        P, A = neo_hookean_PK1_and_tangent(F, mu, lam)

        # internal force
        for a in range(4):
            gNa = dN_dX[a]
            fi = P @ gNa
            fe[2*a:2*a+2] += fi * (w * detJ0)

        # tangent
        for a in range(4):
            for b in range(4):
                gNa = dN_dX[a]
                gNb = dN_dX[b]
                Kab = np.zeros((2, 2), dtype=float)
                for i in range(2):
                    for k in range(2):
                        s = 0.0
                        for J_ in range(2):
                            for L in range(2):
                                s += gNa[J_] * A[i, J_, k, L] * gNb[L]
                        Kab[i, k] = s
                ke[2*a:2*a+2, 2*b:2*b+2] += Kab * (w * detJ0)

    return ke, fe


# -------------------------
# Apply Dirichlet BC
# -------------------------
def apply_dirichlet(K, R, fixed_dofs):
    fixed_dofs = np.array(sorted(set(fixed_dofs)), dtype=int)
    all_dofs = np.arange(K.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed_dofs)
    Kff = K[free][:, free]
    Rf = R[free]
    return free, Kff, Rf


# -------------------------
# Build traction profile ty(y) from boundary_info (node-wise ty) with linear interp
# -------------------------
def build_ty_interp_from_boundary_info(boundary_info):
    # boundary_info: dict with node_indices, force_vectors, coordinates
    coords = np.asarray(boundary_info["coordinates"], dtype=float)   # (nb,2)
    ty_vals = np.asarray(boundary_info["force_vectors"], dtype=float)[:, 1]  # (nb,)
    y = coords[:, 1]

    # sort by y
    order = np.argsort(y)
    y_sorted = y[order]
    ty_sorted = ty_vals[order]

    def ty_of_y(yq):
        # numpy.interp does 1D linear, with boundary clamping
        return np.interp(yq, y_sorted, ty_sorted)

    return ty_of_y


# -------------------------
# Assemble external force by integrating traction on right edges (xi=+1, eta in [-1,1])
# using ty(y) recovered from boundary_info.
# -------------------------
def assemble_traction_right_from_edges(nodes, right_edges, Lx, ty_of_y):
    n_nodes = nodes.shape[0]
    Fext = np.zeros(2 * n_nodes, dtype=float)

    g = 1.0 / np.sqrt(3.0)
    gps = [-g, g]
    ws = [1.0, 1.0]

    for (i, j) in right_edges:
        X2 = nodes[i]
        X3 = nodes[j]
        # right edge length in reference
        edge_len = np.linalg.norm(X3 - X2)
        Jedge = edge_len / 2.0

        # On right edge: xi=+1, eta in [-1,1]
        for eta, w1d in zip(gps, ws):
            xi = 1.0
            N, _ = shape_Q4(xi, eta)  # N for all 4 nodes, but for xi=1 only node2&3 nonzero
            # physical y at this GP (reference)
            # For structured Q4, only nodes 2&3 contribute, but we keep general form:
            y_pos = 0.0
            # We don't have the full element connectivity here, only edge nodes.
            # For xi=1 edge, only N2,N3 matter, and their weights are:
            # N2 = 0.5*(1-eta), N3 = 0.5*(1+eta)
            N2 = 0.5 * (1 - eta)
            N3 = 0.5 * (1 + eta)
            y_pos = N2 * X2[1] + N3 * X3[1]

            ty = float(ty_of_y(y_pos))
            t = np.array([0.0, ty], dtype=float)

            # consistent nodal force on the edge nodes (i,j) using N2,N3
            fi = N2 * t * (w1d * Jedge)
            fj = N3 * t * (w1d * Jedge)

            Fext[2*i:2*i+2] += fi
            Fext[2*j:2*j+2] += fj

    return Fext


# -------------------------
# Nonlinear solver (TL) for one sample, with load stepping
# material: element-center average of nodal E,nu
# -------------------------
def solve_TL_newton_from_sample(sample, u0=None, nsteps=10, newton_max=30, tol=1e-8, verbose=False, Lx=None, u_exact=None, err_on_free=True):
    nodes = sample["xy"].astype(float)
    elements = sample["quad"].astype(int)
    right_edges = sample["right_edges"].astype(int)
    left_nodes = sample["left_nodes"].astype(int)
    E_node = sample["E_node"].astype(float)
    nu_node = sample["nu_node"].astype(float)
    boundary_info = sample["boundary_info"]

    n_nodes = nodes.shape[0]
    ndof = 2 * n_nodes
    u = np.zeros(ndof, dtype=float) if u0 is None else u0.copy().reshape(-1)

    # fixed dofs: left edge u=v=0
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]

    # external load (full)
    ty_of_y = build_ty_interp_from_boundary_info(boundary_info)
    Fext_full = assemble_traction_right_from_edges(nodes, right_edges, Lx=float(nodes[:,0].max()), ty_of_y=ty_of_y)

    iters_per_step = []
    res_hist = []  # store residual norms (free dofs) over all Newton its
    err_hist = []  # store relative error per Newton iter over all steps
    def rel_error_of_u(u_vec):
        if u_exact is None:
            return None
        u_now = u_vec.reshape(n_nodes, 2)
        uex = np.asarray(u_exact, dtype=float)
        du = (u_now - uex).reshape(-1)

        if err_on_free:
            # 这里用“与最终系统一致”的 free dofs
            free_dofs = np.setdiff1d(np.arange(ndof), np.array(sorted(set(fixed_dofs)), dtype=int))
            denom = np.linalg.norm(uex.reshape(-1)[free_dofs]) + 1e-14
            return np.linalg.norm(du[free_dofs]) / denom
        else:
            denom = np.linalg.norm(uex.reshape(-1)) + 1e-14
            return np.linalg.norm(du) / denom
    fail_reason = None

    # ---- add iter-0 (initial guess) error point ----
    if u_exact is not None:
        err0 = rel_error_of_u(u)
        err_hist.append(err0)

    for step in range(1, nsteps + 1):
        alpha = step / nsteps
        Fext = alpha * Fext_full

        converged = False
        for it in range(1, newton_max + 1):
            rows, cols, vals = [], [], []
            fint = np.zeros(ndof, dtype=float)

            # assemble K and fint
            try:
                for e in elements:
                    Xe = nodes[e]
                    ue = u.reshape(n_nodes, 2)[e].reshape(-1)

                    # element-center material (avg nodal)
                    Ee = float(np.mean(E_node[e]))
                    nue = float(np.mean(nu_node[e]))
                    mu = Ee / (2.0 * (1.0 + nue))
                    lam = Ee * nue / ((1.0 + nue) * (1.0 - 2.0 * nue))

                    ke, fe_int = element_K_and_fint_TL(Xe, ue, mu, lam)

                    edofs = []
                    for a in e:
                        edofs += [2*a, 2*a+1]

                    for i_local, I in enumerate(edofs):
                        fint[I] += fe_int[i_local]
                        for j_local, J in enumerate(edofs):
                            rows.append(I); cols.append(J); vals.append(ke[i_local, j_local])
            except ValueError as e:
                fail_reason = f"invalid deformation: {e}"
                iters_per_step.append(newton_max)
                converged = False
                break
            K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()
            R = fint - Fext

            free, Kff, Rf = apply_dirichlet(K, R, fixed_dofs)
            res_norm = np.linalg.norm(Rf)/(np.linalg.norm(Fext) + 1e-14)
            res_hist.append(res_norm)

            if verbose:
                print(f"[step {step:02d}/{nsteps}] it={it:02d}  ||R_free||={res_norm:.3e}")

            if res_norm < tol:
                converged = True
                iters_per_step.append(it-1)
                break

            try:
                du_free = spsolve(Kff, -Rf)
            except Exception as e:
                fail_reason = f"spsolve failed: {e}"
                iters_per_step.append(newton_max)
                converged = False
                break

            u[free] += du_free
            # -------- relative error w.r.t. exact (per-iteration) --------
            if u_exact is not None:
                u_now = u.reshape(n_nodes, 2)               # (N,2)
                uex = np.asarray(u_exact, dtype=float)      # (N,2)
                du = (u_now - uex).reshape(-1)              # (2N,)

                if err_on_free:
                    du_f = du[free]
                    uex_f = uex.reshape(-1)[free]
                    denom = np.linalg.norm(uex_f) + 1e-14
                    rel_err = np.linalg.norm(du_f) / denom
                else:
                    denom = np.linalg.norm(uex.reshape(-1)) + 1e-14
                    rel_err = np.linalg.norm(du) / denom

                err_hist.append(rel_err)

                if verbose:
                    print(f"            rel_err={rel_err:.3e}")
        if not converged:
            if fail_reason is None:
                fail_reason = f"not converged at step {step} (last ||R||={res_norm:.3e})"
            break

    converged_all = (fail_reason is None) and (len(iters_per_step) == nsteps)
    res_final = float(res_hist[-1]) if len(res_hist) > 0 else None

    return {
        "u": u.reshape(n_nodes, 2),
        "iters_per_step": iters_per_step,
        "total_iters": int(np.sum(iters_per_step)) if len(iters_per_step) == nsteps else None,
        "res_hist": np.array(res_hist, dtype=float),
        "err_hist": np.array(err_hist, dtype=float),
        "fail_reason": fail_reason,
        "nsteps_done": len(iters_per_step),

        # NEW:
        "converged": bool(converged_all),
        "res_final": res_final,
    }


# -------------------------
# Transolver predict u0
# -------------------------
@torch.no_grad()
def transolver_predict_u0(sample, args, device):
    xy = torch.tensor(sample["xy"], device=device, dtype=torch.float32)
    E = torch.tensor(sample["E_node"], device=device, dtype=torch.float32)
    nu = torch.tensor(sample["nu_node"], device=device, dtype=torch.float32)

    # recover node_forces feature from boundary_info (ty at right boundary nodes)
    n_nodes = xy.shape[0]
    node_forces = torch.zeros((n_nodes, 2), device=device, dtype=torch.float32)
    binfo = sample["boundary_info"]
    bnodes = torch.tensor(binfo["node_indices"], device=device, dtype=torch.long)
    bforces = torch.tensor(binfo["force_vectors"], device=device, dtype=torch.float32)
    if bnodes.numel() > 0:
        node_forces[bnodes] = bforces

    # fun_dim
    if args.fun_dim == 3:
        fun = torch.cat([E[:, None], nu[:, None], node_forces[:, 1:2]], dim=1)[None, ...]  # (1,N,3)
    else:
        fun = torch.cat([E[:, None], nu[:, None], node_forces[:, 0:1], node_forces[:, 1:2]], dim=1)[None, ...]  # (1,N,4)

    xy_in = xy[None, ...]  # (1,N,2)
    uv = args.model_net(xy_in, fun)
    if uv.dim() == 3:
        uv = uv[0]
    uv = uv.detach().cpu().numpy()  # (N,2)

    # IMPORTANT: if you used soft dirichlet in training, apply it here too
    if args.use_soft_dirichlet:
        free = np.clip(sample["xy"][:, 0] / args.Lx, 0.0, 1.0)
        uv = uv * free[:, None]
    else:
        # hard: left nodes fixed
        uv[sample["left_nodes"]] = 0.0

    return uv


def load_npz_sample(npz_path, sid):
    data = np.load(npz_path, allow_pickle=True)
    s = {
        "xy": data["coord"][sid].astype(np.float32),
        "quad": data["quad"][sid].astype(np.int64),
        "uv_exact": data["disp2D"][sid].astype(np.float32),
        "right_edges": data["right_edges"][sid].astype(np.int64),
        "left_nodes": data["left_nodes"][sid].astype(np.int64),
        "E_node": data["E_node"][sid].astype(np.float32),
        "nu_node": data["nu_node"][sid].astype(np.float32),
        "boundary_info": data["boundary_info"][sid],
    }
    return s


# ============================================================
# 0) Utility: quad -> tri (for plotting only)
# ============================================================
def quad_to_tri(quad):
    """
    quad: (Q,4) -> tri: (2Q,3) with (n1,n2,n3) and (n1,n3,n4)
    """
    q = quad
    t1 = np.stack([q[:, 0], q[:, 1], q[:, 2]], axis=1)
    t2 = np.stack([q[:, 0], q[:, 2], q[:, 3]], axis=1)
    tri = np.concatenate([t1, t2], axis=0)
    return tri


# ============================================================
#  Plot: 6-row N-col cloudmaps with right-side colorbars
# ============================================================
def plot_6rowN_cloudmaps(
    cases_pack, save_path,
    levels=64,
    cmap_force="hot",
    cmap_E="viridis",
    cmap_nu="plasma",
    cmap_ref="rainbow",      # None -> matplotlib default
    cmap_err="magma",
    add_soft_mask_to_force=True,  # 与你训练时soft-dirichlet一致时更直观
    Lx=4.0,
    colorbar_width=0.012,
    cbar_pad=0.008,
    tick_size=8
):
    """
    6行N列：
      row1: boundary ty scatter
      row2: E field (nodal)
      row3: nu field (nodal)
      row4: exact displacement magnitude (umag)
      row5: error of transolver init (|u0-u_exact|)
      row6: error of finetuned (|u_newton-u_exact|)
    colorbar:
      - row1-4 each has its own colorbar at far right
      - row5&6 share ONE colorbar with same norm
    """
    import matplotlib.tri as mtri
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    N = len(cases_pack)
    if N == 0:
        raise ValueError("cases_pack is empty")

    # ---- gather global min/max for consistent norms per row ----
    # row1 force (nodewise scalar)
    force_all = []
    E_all, nu_all = [], []
    umag_all = []
    err0_all, errT_all = [], []

    for c in cases_pack:
        xy = c["xy"]
        # force display
        fdisp = c["force_display"]
        force_all.append(fdisp)

        E_all.append(c["E_node"])
        nu_all.append(c["nu_node"])

        uex = c["u_exact"]
        umag_all.append(np.sqrt(uex[:, 0]**2 + uex[:, 1]**2))

        err0_all.append(c["err_init"])
        errT_all.append(c["err_finetune"])

    force_all = np.concatenate(force_all)
    E_all = np.concatenate(E_all)
    nu_all = np.concatenate(nu_all)
    umag_all = np.concatenate(umag_all)

    err_all = np.concatenate([np.concatenate(err0_all), np.concatenate(errT_all)])

    norm_force = Normalize(vmin=float(np.min(force_all)), vmax=float(np.max(force_all)) + 1e-14)
    norm_E     = Normalize(vmin=float(np.min(E_all)),     vmax=float(np.max(E_all)) + 1e-14)
    norm_nu    = Normalize(vmin=float(np.min(nu_all)),    vmax=float(np.max(nu_all)) + 1e-14)
    norm_ref   = Normalize(vmin=float(np.min(umag_all)),  vmax=float(np.max(umag_all)) + 1e-14)

    # shared norm for row5&6
    norm_err   = Normalize(vmin=float(np.min(err_all)),   vmax=float(np.max(err_all)) + 1e-14)

    # ---- build figure ----
    fig_w = max(10, 3.0 * N)
    fig_h = 5
    fig, axes = plt.subplots(6, N, figsize=(fig_w, fig_h), squeeze=False)

    last_force = None
    last_E = None
    last_nu = None
    last_ref = None
    last_err = None

    for j, c in enumerate(cases_pack):
        xy = c["xy"]
        quad = c["quad"]
        tri = quad_to_tri(quad)
        triang = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)

        # ---------------- row1: boundary force scatter ----------------
        ax = axes[0, j]
        n_nodes = xy.shape[0]
        fdisp = np.asarray(c["force_display"], dtype=float)

        last_force = ax.scatter(
            xy[:, 0], xy[:, 1],
            c=fdisp,
            s=8,
            cmap=cmap_force,
            norm=norm_force,
            edgecolors="none"
        )
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")

        # ---------------- row2: E field ----------------
        ax = axes[1, j]
        last_E = ax.tricontourf(
            triang, c["E_node"],
            levels=levels, cmap=cmap_E, norm=norm_E
        )
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")

        # ---------------- row3: nu field ----------------
        ax = axes[2, j]
        last_nu = ax.tricontourf(
            triang, c["nu_node"],
            levels=levels, cmap=cmap_nu, norm=norm_nu
        )
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")

        # ---------------- row4: exact umag ----------------
        ax = axes[3, j]
        uex = c["u_exact"]
        umag = np.sqrt(uex[:, 0]**2 + uex[:, 1]**2)
        last_ref = ax.tricontourf(
            triang, umag,
            levels=levels, cmap=cmap_ref, norm=norm_ref
        )
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")

        # ---------------- row5: transolver init error ----------------
        ax = axes[4, j]
        last_err = ax.tricontourf(
            triang, c["err_init"],
            levels=levels, cmap=cmap_err, norm=norm_err
        )
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")

        # ---------------- row6: finetune error ----------------
        ax = axes[5, j]
        last_err = ax.tricontourf(
            triang, c["err_finetune"],
            levels=levels, cmap=cmap_err, norm=norm_err
        )
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")

    # ---- put colorbars on the far right ----
    # 手工布局：每行一个右侧colorbar，row5&6共享一个
    plt.subplots_adjust(wspace=0.02, hspace=0.02, right=0.92)

    # 获取每行在figure中的y范围
    row_boxes = []
    for r in range(6):
        # 取该行第0列轴的bbox
        bb = axes[r, 0].get_position()
        row_boxes.append((bb.y0, bb.y1))

    # row1-4 colorbars
    sm_force = ScalarMappable(norm=norm_force, cmap=cmap_force); sm_force.set_array([])
    sm_E     = ScalarMappable(norm=norm_E,     cmap=cmap_E);     sm_E.set_array([])
    sm_nu    = ScalarMappable(norm=norm_nu,    cmap=cmap_nu);    sm_nu.set_array([])
    sm_ref   = ScalarMappable(norm=norm_ref,   cmap=cmap_ref);   sm_ref.set_array([])

    sms = [sm_force, sm_E, sm_nu, sm_ref]
    for r in range(4):
        y0, y1 = row_boxes[r]
        cax = fig.add_axes([0.92 + cbar_pad, y0, colorbar_width, (y1 - y0)])
        cbar = fig.colorbar(sms[r], cax=cax)
        cbar.ax.tick_params(labelsize=tick_size)

    # shared colorbar for row5&6 (merge their heights)
    y0_5, y1_5 = row_boxes[4]
    y0_6, y1_6 = row_boxes[5]
    y0 = y0_6
    y1 = y1_5
    sm_err = ScalarMappable(norm=norm_err, cmap=cmap_err); sm_err.set_array([])
    cax = fig.add_axes([0.92 + cbar_pad, y0, colorbar_width, (y1 - y0)])
    cbar = fig.colorbar(sm_err, cax=cax)
    cbar.ax.tick_params(labelsize=tick_size)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {save_path}")

def plot_res_err_compare_curves(cases_pack, save_path, use_logy=True):
    import matplotlib.pyplot as plt

    n = len(cases_pack)
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.2 * n), squeeze=False)

    for i, c in enumerate(cases_pack):
        sid = c["sid"]
        out0 = c["out_zero"]
        outT = c["out_trans"]

        # --- left: residual ---
        ax = axes[i, 0]
        r0 = out0["res_hist"]
        rT = outT["res_hist"]
        x0 = np.arange(1, len(r0)+1)
        xT = np.arange(1, len(rT)+1)

        if use_logy:
            ax.semilogy(x0, r0, label="Zero init (res)")
            ax.semilogy(xT, rT, label="Transolver init (res)")
        else:
            ax.plot(x0, r0, label="Zero init (res)")
            ax.plot(xT, rT, label="Transolver init (res)")

        ax.set_title(f"sid={sid}  Residual history")
        ax.set_xlabel("Newton iteration")
        ax.set_ylabel(r"$\|R_{free}\| / \|F_{ext}\|$")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend()

        # --- right: relative error ---
        ax = axes[i, 1]
        e0 = out0.get("err_hist", None)
        eT = outT.get("err_hist", None)

        if e0 is None or eT is None:
            ax.text(0.5, 0.5, "err_hist is None (u_exact not provided)",
                    ha="center", va="center")
            ax.set_axis_off()
        else:
            x0 = np.arange(0, len(e0))
            xT = np.arange(0, len(eT))
            if use_logy:
                ax.semilogy(x0, e0, label="Zero init (err)")
                ax.semilogy(xT, eT, label="Transolver init (err)")
            else:
                ax.plot(x0, e0, label="Zero init (err)")
                ax.plot(xT, eT, label="Transolver init (err)")

            ax.set_title(f"sid={sid}  Relative error to exact")
            ax.set_xlabel("Newton iteration")
            ax.set_ylabel(r"$\|u-u^*\| / \|u^*\|$")
            ax.grid(True, which="both", ls="--", alpha=0.4)
            ax.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {save_path}")

def _to_jsonable(x):
    """把 numpy / torch / 标量 / dict / list 递归转成 JSON 可序列化对象"""
    if x is None:
        return None
    if isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().tolist()
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    # fallback
    return str(x)

def save_cases_to_json(cases_pack, json_path, save_fields=("meta", "convergence", "errors"), save_u_final=False, filter_failed=True, filter_tol=1e-6, keep_partial=True):
    """
    将每个 sid 的：
      - meta: 网格/材料/边界等基本信息
      - convergence: Newton 残差历史、每步迭代次数、是否收敛、失败原因等
      - errors: 与 exact 的误差历史（每次 Newton iter）等
    写成一个 json 文件。

    参数:
      save_u_final: True 会把最终位移场也存进去（json会比较大）
    """

    def _is_converged(case_method_block, tol=1e-6, require_last_below=True):
        """
        case_method_block: e.g. case["convergence"]["zero_init"]
        expected keys (choose what you actually have):
            - "converged": bool (preferred if you already store)
            - "res_hist": list
            - "res_final" or "res_norm": float
        """
        if case_method_block is None:
            return False

        # 1) explicit flag (best)
        if "converged" in case_method_block:
            return bool(case_method_block["converged"])

        # 2) final residual scalar if exists
        for k in ["res_final", "res_norm", "final_res", "r_final"]:
            if k in case_method_block and case_method_block[k] is not None:
                try:
                    return float(case_method_block[k]) < tol
                except Exception:
                    pass

        # 3) fallback: last item of res_hist
        res_hist = case_method_block.get("res_hist", None)
        if res_hist is None or len(res_hist) == 0:
            return False
        try:
            last = float(res_hist[-1])
        except Exception:
            return False

        return (last < tol) if require_last_below else np.any(np.asarray(res_hist, float) < tol)


    def filter_failed_cases(data, tol=1e-6, keep_partial=True):
        """
        data: the dict you dump to json, containing data["cases"] list.
        keep_partial:
        - True: case里 zero/transolver 哪个收敛就保留哪个，不收敛的method删掉
        - False: case必须两个method都收敛才保留，否则整个case删掉
        """
        new_cases = []
        for c in data.get("cases", []):
            conv = c.get("convergence", {})
            errs = c.get("errors", {})

            zc = conv.get("zero_init", None)
            tc = conv.get("transolver_init", None)

            z_ok = _is_converged(zc, tol=tol)
            t_ok = _is_converged(tc, tol=tol)

            if keep_partial:
                # 删除失败的方法块（convergence + errors）
                if not z_ok:
                    conv.pop("zero_init", None)
                    if isinstance(errs, dict): errs.pop("zero_init", None)
                if not t_ok:
                    conv.pop("transolver_init", None)
                    if isinstance(errs, dict): errs.pop("transolver_init", None)

                # 如果两个都没了，就丢掉整个case
                if ("zero_init" not in conv) and ("transolver_init" not in conv):
                    continue

                c["convergence"] = conv
                c["errors"] = errs
                new_cases.append(c)
            else:
                # 必须两个都收敛
                if z_ok and t_ok:
                    new_cases.append(c)

        data["cases"] = new_cases
        return data

    out = {
        "num_cases": len(cases_pack),
        "cases": []
    }

    for c in cases_pack:
        sid = int(c["sid"])
        case_rec = {"sid": sid}

        # ---------------- meta ----------------
        if "meta" in save_fields:
            xy = c["xy"]
            case_rec["meta"] = {
                "n_nodes": int(xy.shape[0]),
                "n_elems": int(c["quad"].shape[0]),
                "bbox": {
                    "xmin": float(np.min(xy[:, 0])),
                    "xmax": float(np.max(xy[:, 0])),
                    "ymin": float(np.min(xy[:, 1])),
                    "ymax": float(np.max(xy[:, 1])),
                },
                # 这些可能很大，你若不想存可删掉
                "E_node_minmax": [float(np.min(c["E_node"])), float(np.max(c["E_node"]))],
                "nu_node_minmax": [float(np.min(c["nu_node"])), float(np.max(c["nu_node"]))],
            }

        # ---------------- convergence ----------------
        if "convergence" in save_fields:
            z = c["out_zero"]
            t = c["out_trans"]

            def pack_solver(out_one):
                return {
                    "nsteps_done": int(out_one["nsteps_done"]),
                    "iters_per_step": _to_jsonable(out_one["iters_per_step"]),
                    "total_iters": _to_jsonable(out_one["total_iters"]),
                    "fail_reason": _to_jsonable(out_one["fail_reason"]),
                    "res_hist": _to_jsonable(out_one["res_hist"]),

                    # NEW:
                    "converged": _to_jsonable(out_one.get("converged", None)),
                    "res_final": _to_jsonable(out_one.get("res_final", None)),
                }

            case_rec["convergence"] = {
                "zero_init": pack_solver(z),
                "transolver_init": pack_solver(t),
            }

        # ---------------- errors ----------------
        if "errors" in save_fields:
            z = c["out_zero"]
            t = c["out_trans"]
            case_rec["errors"] = {
                # 你在 solve_TL_newton_from_sample 里已经算了 err_hist (per Newton iter)
                "zero_init": {
                    "err_hist": _to_jsonable(z.get("err_hist", None)),
                },
                "transolver_init": {
                    "err_hist": _to_jsonable(t.get("err_hist", None)),
                },
                # 下面是你算的“场误差幅值”（逐点 |u-u*| ）：init 与 finetune
                "field_err_init_mag": _to_jsonable(c.get("err_init", None)),
                "field_err_finetune_mag": _to_jsonable(c.get("err_finetune", None)),
            }

        # ---------------- optional: store final displacements ----------------
        if save_u_final:
            case_rec["u_exact"] = _to_jsonable(c.get("u_exact", None))
            case_rec["u_init"] = _to_jsonable(c.get("u_init", None))
            case_rec["u_finetune"] = _to_jsonable(c.get("u_finetune", None))

        out["cases"].append(case_rec)

    os.makedirs(os.path.dirname(json_path) if os.path.dirname(json_path) else ".", exist_ok=True)


    # NEW: filter out failed cases/methods before dumping
    if filter_failed:
        out = filter_failed_cases(out, tol=filter_tol, keep_partial=keep_partial)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[Saved JSON] {json_path}")

# ============================================================
#  main(): 改成支持 N列（多个sid）
# ============================================================
def main():
    parser = argparse.ArgumentParser("Compare FEM Newton iterations: Transolver init vs zero init (Q4 hyperelastic)")

    parser.add_argument("--npz", type=str, default="./data/hyper/training_data_beam_q4/hyperelastic_training_data_q4.npz")
    # 单个sid仍然支持；也支持--sids "0,1,2,3"
    parser.add_argument("--sid", type=int, default=4)
    parser.add_argument("--sids", type=int, default=np.arange(150))  # e.g. "0,1,2,3"

    parser.add_argument("--ckpt", type=str, default="./results_hyperelastic_transolver_materials_random_force_beam_quad/model_epoch10000.pt")

    parser.add_argument("--Lx", type=float, default=4.0)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)
    parser.add_argument("--fun_dim", type=int, default=4)

    # transolver arch args (must match training)
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)

    # newton
    parser.add_argument("--nsteps", type=int, default=1)
    parser.add_argument("--newton_max", type=int, default=15)
    parser.add_argument("--tol", type=float, default=1e-2)
    parser.add_argument("--verbose", type=int, default=0)

    # plot
    parser.add_argument("--plot_levels", type=int, default=64)

    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    verbose = bool(args.verbose)

    assert os.path.exists(args.npz), f"npz not found: {args.npz}"
    assert os.path.exists(args.ckpt), f"ckpt not found: {args.ckpt}"

    # decide sid list

    sid_list = args.sids

    # load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    args.model_net = model

    cases_pack = []

    for sid in sid_list:
        s = load_npz_sample(args.npz, sid)

        # ---------------- timing: PFEM transolver inference ----------------
        t0 = time.perf_counter()
        uv0 = transolver_predict_u0(s, args, device=device)  # (N,2)
        t_transolver = time.perf_counter() - t0
        u0_vec = uv0.reshape(-1)

        # ---------------- timing: FEM (zero init) ----------------
        t0 = time.perf_counter()
        out0 = solve_TL_newton_from_sample(
            s, u0=np.zeros_like(u0_vec),
            nsteps=args.nsteps, newton_max=args.newton_max, tol=args.tol,
            verbose=verbose, u_exact=s["uv_exact"], err_on_free=True
        )
        t_fem_zero = time.perf_counter() - t0
        out0["time_sec"] = {"total": float(t_fem_zero)}  # 写入结果，便于json保存

        # ---------------- timing: PFEM (Newton from transolver init) ----------------
        t0 = time.perf_counter()
        outT = solve_TL_newton_from_sample(
            s, u0=u0_vec,
            nsteps=args.nsteps, newton_max=args.newton_max, tol=args.tol,
            verbose=verbose, u_exact=s["uv_exact"], err_on_free=True
        )
        t_pfem_newton = time.perf_counter() - t0
        outT["time_sec"] = {
            "transolver_infer": float(t_transolver),
            "newton": float(t_pfem_newton),
            "total": float(t_transolver + t_pfem_newton),
        }

        print(f"[sid={sid}] time FEM_zero={t_fem_zero:.4f}s | PFEM_transolver={t_transolver:.4f}s | PFEM_newton={t_pfem_newton:.4f}s | PFEM_total={t_transolver+t_pfem_newton:.4f}s")

        # ---- after computing out0/outT ----
        def is_bad_jacobian(out):
            r = out.get("fail_reason", "")
            if r is None:
                return False
            r = str(r)
            return ("det(F)<=0" in r) or ("det(J0)" in r) or ("Nonphysical J" in r) or ("Reference det(J0)" in r) or ("invalid deformation" in r)

        if is_bad_jacobian(out0) or is_bad_jacobian(outT):
            print(f"[sid={sid}] skipped due to invalid J/detJ0. out0_fail={out0.get('fail_reason')} | outT_fail={outT.get('fail_reason')}")
            continue
        u_exact = s["uv_exact"]
        uT_end = outT["u"]   # (N,2)

        # errors (magnitude of vector error)
        err_init = np.sqrt((uv0[:,0]-u_exact[:,0])**2 + (uv0[:,1]-u_exact[:,1])**2)
        err_finetune = np.sqrt((uT_end[:,0]-u_exact[:,0])**2 + (uT_end[:,1]-u_exact[:,1])**2)

        # boundary force display (scatter)
        # 我们只显示ty；若soft mask则让左侧逐渐变小，跟你前面做法一致
        n_nodes = s["xy"].shape[0]
        force_node_magnitudes = np.zeros(n_nodes, dtype=float)
        binfo = s["boundary_info"]
        bnodes = np.asarray(binfo["node_indices"], dtype=int)
        bforces = np.asarray(binfo["force_vectors"], dtype=float)
        if bnodes.size > 0:
            # ty
            force_node_magnitudes[bnodes] = bforces[:, 1]

        if True:
            x_coords = s["xy"][:, 0]
            free_mask = np.clip(x_coords / args.Lx, 0.0, 1.0)
            force_display = force_node_magnitudes * free_mask
        else:
            force_display = force_node_magnitudes

        cases_pack.append({
            "sid": sid,
            "xy": s["xy"].astype(float),
            "quad": s["quad"].astype(int),
            "E_node": s["E_node"].astype(float),
            "nu_node": s["nu_node"].astype(float),
            "u_exact": u_exact.astype(float),
            "u_init": uv0.astype(float),
            "u_finetune": uT_end.astype(float),
            "err_init": err_init.astype(float),
            "err_finetune": err_finetune.astype(float),
            "force_display": force_display.astype(float),
            "out_zero": out0,
            "out_trans": outT,
        })

        print(f"\n[sid={sid}] ZERO iters_per_step={out0['iters_per_step']}  fail={out0['fail_reason']}")
        print(f"[sid={sid}] TRAN iters_per_step={outT['iters_per_step']}  fail={outT['fail_reason']}")

    # ---- make 6xN plot ----
    os.makedirs("compare_out", exist_ok=True)
    figpath = os.path.join("compare_out", f"cloud_6row.png")
    plot_6rowN_cloudmaps(
        cases_pack[:6],
        save_path=figpath,
        levels=args.plot_levels,
        cmap_force="hot_r",
        cmap_E="viridis",
        cmap_nu="plasma",
        cmap_ref="rainbow",
        cmap_err="magma",
        Lx=args.Lx,
        colorbar_width=0.008
    )

    curve_path = os.path.join("compare_out", f"curves_res_err.png")
    # plot_res_err_compare_curves(cases_pack, curve_path, use_logy=True)

    # ---- save json ----
    json_path = os.path.join("compare_out", f"cases_convergence.json")
    save_cases_to_json(
        cases_pack,
        json_path=json_path,
        save_fields=("meta", "convergence", "errors"),
        save_u_final=False,
        filter_failed=True,
        filter_tol=args.tol,      # 关键：用同一个 tol
        keep_partial=True         # True=只删掉失败method；False=失败就整case不存
    )


if __name__ == "__main__":
    main()