# compare_newton_transolver_init_q8.py
# ------------------------------------------------------------
# Compare Newton iterations for Cook hyperelastic Q8 problem:
#   (A) zero initial guess
#   (B) Transolver initial guess
#
# Requirements:
#   - Your operator-format NPZ (coord/quad/disp2D/right_edges/left_nodes/E_node/nu_node/boundary_info)
#   - model_dict.py providing get_model(args).Model(...)
#   - A trained Transolver checkpoint .pt (state_dict)
#
# Outputs:
#   - results_newton_compare_q8.json  (per-case iteration history)
#   - 6-row plot for selected cases:
#       row1: traction profile ty vs y on right boundary
#       row2: E cloud (scatter)
#       row3: nu cloud (scatter)
#       row4: reference displacement |u| (scatter)
#       row5: Transolver init error |u_pred-u_ref| (scatter)
#       row6: Newton refined error |u_newton-u_ref| (scatter)
#     NOTE: row5 & row6 share identical colorbar range.
#
# Print progress:
#   - prints case index, and per-Newton-iteration residual norms + rel error
# ------------------------------------------------------------

import os
import json
import argparse
import numpy as np
import time
import torch

import matplotlib.pyplot as plt

from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

from model_dict import get_model


# ============================================================
# 1) Helpers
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


def l2_rel(u_pred, u_ref, eps=1e-12):
    """
    u_pred, u_ref: (N,2)
    """
    e = u_pred - u_ref
    num = np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2))
    den = np.sqrt(np.mean(u_ref[:, 0] ** 2 + u_ref[:, 1] ** 2)) + eps
    return float(num / den)


def norm2(x):
    return float(np.linalg.norm(x))


# ============================================================
# 2) Q8 shape functions (Serendipity) in [-1,1]^2
# ============================================================
def shape_Q8(xi, eta):
    """
    node order:
      0(-1,-1), 1(1,-1), 2(1,1), 3(-1,1),
      4(0,-1), 5(1,0), 6(0,1), 7(-1,0)
    return:
      N: (8,)
      dN: (8,2) -> [dN/dxi, dN/deta]
    """
    N = np.zeros(8, dtype=float)

    # corners
    N[0] = 0.25 * (1 - xi) * (1 - eta) * (-xi - eta - 1)
    N[1] = 0.25 * (1 + xi) * (1 - eta) * ( xi - eta - 1)
    N[2] = 0.25 * (1 + xi) * (1 + eta) * ( xi + eta - 1)
    N[3] = 0.25 * (1 - xi) * (1 + eta) * (-xi + eta - 1)

    # midsides
    N[4] = 0.5 * (1 - xi * xi) * (1 - eta)
    N[5] = 0.5 * (1 + xi) * (1 - eta * eta)
    N[6] = 0.5 * (1 - xi * xi) * (1 + eta)
    N[7] = 0.5 * (1 - xi) * (1 - eta * eta)

    dN = np.zeros((8, 2), dtype=float)

    # derivatives for corners
    dN[0, 0] = 0.25 * ( (-(1 - eta)) * (-xi - eta - 1) + (1 - xi) * (1 - eta) * (-1) )
    dN[0, 1] = 0.25 * ( (-(1 - xi))  * (-xi - eta - 1) + (1 - xi) * (1 - eta) * (-1) )

    dN[1, 0] = 0.25 * ( ( (1 - eta)) * ( xi - eta - 1) + (1 + xi) * (1 - eta) * ( 1) )
    dN[1, 1] = 0.25 * ( (-(1 + xi))  * ( xi - eta - 1) + (1 + xi) * (1 - eta) * (-1) )

    dN[2, 0] = 0.25 * ( ( (1 + eta)) * ( xi + eta - 1) + (1 + xi) * (1 + eta) * ( 1) )
    dN[2, 1] = 0.25 * ( ( (1 + xi))  * ( xi + eta - 1) + (1 + xi) * (1 + eta) * ( 1) )

    dN[3, 0] = 0.25 * ( (-(1 + eta)) * (-xi + eta - 1) + (1 - xi) * (1 + eta) * (-1) )
    dN[3, 1] = 0.25 * ( ( (1 - xi))  * (-xi + eta - 1) + (1 - xi) * (1 + eta) * ( 1) )

    # midsides
    dN[4, 0] = -xi * (1 - eta)
    dN[4, 1] = -0.5 * (1 - xi * xi)

    dN[5, 0] = 0.5 * (1 - eta * eta)
    dN[5, 1] = -eta * (1 + xi)

    dN[6, 0] = -xi * (1 + eta)
    dN[6, 1] = 0.5 * (1 - xi * xi)

    dN[7, 0] = -0.5 * (1 - eta * eta)
    dN[7, 1] = -eta * (1 - xi)

    return N, dN


# ============================================================
# 3) Neo-Hookean (plane strain) PK1 + tangent (2D)
# ============================================================
def neo_hookean_PK1_and_tangent(F, mu, lam):
    J = np.linalg.det(F)
    if not np.isfinite(J) or J <= 0.0:
        raise ValueError(f"Nonphysical det(F)={J}")

    Finv = np.linalg.inv(F)
    FinvT = Finv.T
    lnJ = np.log(J)

    # P = mu (F - F^{-T}) + lam lnJ F^{-T}
    P = mu * (F - FinvT) + lam * lnJ * FinvT

    # consistent tangent A_{iJkL} = dP_{iJ}/dF_{kL}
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


# ============================================================
# 4) Q8 element routine (TL), 2x2 Gauss
#    returns ke (16x16), fe_int (16,)
# ============================================================
def element_K_and_fint_Q8_TL(Xe, ue16, mu, lam):
    g = 1.0 / np.sqrt(3.0)
    gps = [(-g, -g), (g, -g), (g, g), (-g, g)]
    ws = [1.0, 1.0, 1.0, 1.0]

    ke = np.zeros((16, 16), dtype=float)
    fe = np.zeros(16, dtype=float)

    ue = ue16.reshape(8, 2)
    xe = Xe + ue  # current

    for (xi, eta), w in zip(gps, ws):
        _, dN_dxi = shape_Q8(xi, eta)

        # J0 = dX/dxi
        J0 = np.zeros((2, 2), dtype=float)
        for a in range(8):
            J0[0, 0] += Xe[a, 0] * dN_dxi[a, 0]
            J0[0, 1] += Xe[a, 0] * dN_dxi[a, 1]
            J0[1, 0] += Xe[a, 1] * dN_dxi[a, 0]
            J0[1, 1] += Xe[a, 1] * dN_dxi[a, 1]

        detJ0 = np.linalg.det(J0)
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            raise ValueError(f"detJ0 <= 0 : {detJ0}")

        invJ0 = np.linalg.inv(J0)

        # dN/dX
        dN_dX = dN_dxi @ invJ0  # (8,2)

        # F = dx/dX = sum_a x_a ⊗ grad_X N_a
        F = np.zeros((2, 2), dtype=float)
        for a in range(8):
            F[0, 0] += xe[a, 0] * dN_dX[a, 0]
            F[0, 1] += xe[a, 0] * dN_dX[a, 1]
            F[1, 0] += xe[a, 1] * dN_dX[a, 0]
            F[1, 1] += xe[a, 1] * dN_dX[a, 1]

        P, A = neo_hookean_PK1_and_tangent(F, mu, lam)

        # internal force: f_a = \int P · grad N_a dV0
        for a in range(8):
            fi = P @ dN_dX[a]  # (2,)
            fe[2 * a:2 * a + 2] += fi * (w * detJ0)

        # tangent
        for a in range(8):
            for b in range(8):
                Kab = np.zeros((2, 2), dtype=float)
                for i in range(2):
                    for k in range(2):
                        s = 0.0
                        for J_ in range(2):
                            for L in range(2):
                                s += dN_dX[a, J_] * A[i, J_, k, L] * dN_dX[b, L]
                        Kab[i, k] = s
                ke[2 * a:2 * a + 2, 2 * b:2 * b + 2] += Kab * (w * detJ0)

    return ke, fe


# ============================================================
# 5) Dirichlet BC (big number)
# ============================================================
def apply_dirichlet_big(K_lil, R, fixed_dofs, big=1e20):
    K = K_lil.tolil()
    Rb = R.copy()
    for dof in fixed_dofs:
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = big
        Rb[dof] = 0.0
    return K.tocsc(), Rb


# ============================================================
# 6) Surface traction -> equivalent nodal force vector Fext
#    (IMPORTANT: Fext is from surface traction, NOT "given nodal forces")
#
# We will:
#   - read traction values ty at right boundary nodes from boundary_info
#   - build an interpolant ty(y) along right boundary (sorted by y)
#   - integrate traction on each right_edge segment with 2-pt Gauss
#     using 2-node line shape (N1,N2) on the segment endpoints.
#
# right_edges in your NPZ are segments like (1-5) and (5-2).
# ============================================================
def assemble_Fext_from_surface_traction(nodes, right_edges, boundary_info, tx=0.0):
    """
    nodes: (N,2)
    right_edges: (Nr,2) int
    boundary_info: dict with
        node_indices: (Nb,)
        force_vectors: (Nb,2)  -- interpreted as traction vector [tx,ty] at those boundary nodes
    returns:
        Fext: (2N,) equivalent nodal forces
    """
    n_nodes = nodes.shape[0]
    Fext = np.zeros(2 * n_nodes, dtype=float)

    if right_edges is None or len(right_edges) == 0:
        return Fext

    b_nodes = np.asarray(boundary_info["node_indices"], dtype=np.int64)
    fvec = np.asarray(boundary_info["force_vectors"], dtype=float)  # traction at nodes
    if fvec.ndim != 2 or fvec.shape[1] != 2:
        raise ValueError("boundary_info['force_vectors'] must be (Nb,2) traction vectors")

    # We'll use ty component; tx fixed or also from data if provided
    # If the data has tx too, we can use it; otherwise use the given tx.
    tx_data = fvec[:, 0]
    ty_data = fvec[:, 1]

    yb = nodes[b_nodes, 1]
    order = np.argsort(yb)
    y_sorted = yb[order]
    ty_sorted = ty_data[order]
    tx_sorted = tx_data[order]

    # robust 1D interpolation (piecewise linear)
    def interp_1d(yq, x, v):
        # numpy suggests x sorted; we enforce above
        return np.interp(yq, x, v)

    # 2-pt Gauss
    g = 1.0 / np.sqrt(3.0)
    gps = [-g, g]
    ws = [1.0, 1.0]

    for (i, j) in right_edges:
        i = int(i); j = int(j)
        Xi = nodes[i]
        Xj = nodes[j]
        seg = Xj - Xi
        L = float(np.linalg.norm(seg))
        if not np.isfinite(L) or L < 1e-14:
            continue
        Jedge = L / 2.0

        for gp, w in zip(gps, ws):
            # line shape functions on segment endpoints
            N1 = 0.5 * (1.0 - gp)
            N2 = 0.5 * (1.0 + gp)

            # physical point
            Xg = N1 * Xi + N2 * Xj
            yg = float(Xg[1])

            # traction at yg
            tyg = float(interp_1d(yg, y_sorted, ty_sorted))
            txg = float(interp_1d(yg, y_sorted, tx_sorted)) if np.any(np.abs(tx_sorted) > 0) else float(tx)

            tvec = np.array([txg, tyg], dtype=float)  # surface traction

            # equivalent nodal force contribution: \int N_a * t dGamma
            fi = N1 * tvec * (w * Jedge)
            fj = N2 * tvec * (w * Jedge)

            Fext[2 * i:2 * i + 2] += fi
            Fext[2 * j:2 * j + 2] += fj

    return Fext


# ============================================================
# 7) Newton solver (single load step by default)
# ============================================================
def newton_solve_hyperelastic_Q8(
    nodes, elements, right_edges, left_nodes,
    E_node, nu_node, boundary_info,
    u0_nodes,
    u_ref_nodes=None,   # <<< add this
    newton_max=30, tol=3e-6,
    line_search=True, ls_beta=0.5, ls_max=10,
    big_dirichlet=1e20,
    print_every=1,
    verbose=True,
    tag="",
):
    """
    nodes: (N,2)
    elements: (Ne,8)
    E_node, nu_node: (N,)
    u0_nodes: (N,2) initial guess
    boundary_info provides surface traction samples on right boundary nodes.

    returns:
      u_nodes: (N,2)
      history: dict with lists: it, res_norm, rel_err (filled outside), alpha_ls
    """
    n_nodes = nodes.shape[0]
    ndof = 2 * n_nodes

    # fixed dofs (left nodes)
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2 * int(n), 2 * int(n) + 1]
    fixed_set = set(fixed_dofs)

    free_dofs = np.array([i for i in range(ndof) if i not in fixed_set], dtype=int)

    # convert nodal init
    u = np.asarray(u0_nodes, dtype=float).reshape(n_nodes, 2).copy()
    # enforce BC strongly in initial guess for stability
    u[left_nodes, :] = 0.0

    # surface traction -> equivalent nodal forces
    Fext = assemble_Fext_from_surface_traction(nodes, right_edges, boundary_info, tx=0.0)

    # material per element: mean of nodal values in element (consistent with your Transolver energy code)
    # (this differs from dataset generation "element-center interpolator", but is robust without st-grid.)
    E_node = np.asarray(E_node, dtype=float)
    nu_node = np.asarray(nu_node, dtype=float)

    history = {
        "it": [],
        "res_norm": [],
        "rel_err": [],     # <<< add
        "alpha_ls": [],
    }

    for it in range(1, newton_max + 1):
        K = lil_matrix((ndof, ndof), dtype=float)
        fint = np.zeros(ndof, dtype=float)

        # element loop
        for e in elements:
            e = np.asarray(e, dtype=np.int64)
            Xe = nodes[e]  # (8,2)
            ue16 = u[e].reshape(-1)  # (16,)

            # element material
            Ee = float(np.mean(E_node[e]))
            nue = float(np.mean(nu_node[e]))
            # clamp nu for plane strain stability
            nue = float(np.clip(nue, 0.0, 0.499))

            mu = Ee / (2.0 * (1.0 + nue))
            lam = Ee * nue / ((1.0 + nue) * (1.0 - 2.0 * nue))

            ke, fe = element_K_and_fint_Q8_TL(Xe, ue16, mu, lam)

            edofs = []
            for a in e:
                a = int(a)
                edofs += [2 * a, 2 * a + 1]

            # assemble
            for i_local, I in enumerate(edofs):
                fint[I] += fe[i_local]
                for j_local, J in enumerate(edofs):
                    K[I, J] += ke[i_local, j_local]

        R = fint - Fext
        K_bc, R_bc = apply_dirichlet_big(K, R, fixed_dofs, big=big_dirichlet)

        res = float(np.linalg.norm(R_bc[free_dofs])) if free_dofs.size > 0 else 0.0

        history["it"].append(int(it))
        history["res_norm"].append(res)

        # <<< add: relative error at current iterate u
        if u_ref_nodes is not None:
            history["rel_err"].append(l2_rel(u, u_ref_nodes))
        else:
            history["rel_err"].append(None)

        if verbose and (it % print_every == 0 or it == 1):
            if u_ref_nodes is not None:
                print(f"{tag}  it {it:02d}/{newton_max}  ||R||={res:.3e}  rel={history['rel_err'][-1]:.3e}")
            else:
                print(f"{tag}  it {it:02d}/{newton_max}  ||R||={res:.3e}")

        if (not np.isfinite(res)) or (not np.isfinite(u).all()):
            raise RuntimeError(f"{tag} non-finite encountered at it={it}, res={res}")

        if res < tol:
            if verbose:
                print(f"{tag}  converged at it={it}  ||R||={res:.3e}")
            history["alpha_ls"].append(0.0)
            break

        # Newton solve
        du = spsolve(K_bc, -R_bc)  # (ndof,)
        if not np.isfinite(du).all():
            raise RuntimeError(f"{tag} du contains NaN/Inf at it={it}")

        # line search (recompute residual with updated fint only)
        alpha_ls = 1.0
        if line_search:
            ok = False
            for _ in range(ls_max):
                u_try = (u.reshape(-1) + alpha_ls * du).reshape(n_nodes, 2)
                u_try[left_nodes, :] = 0.0

                # compute fint_try only
                fint_try = np.zeros(ndof, dtype=float)
                try:
                    for e in elements:
                        e = np.asarray(e, dtype=np.int64)
                        Xe = nodes[e]
                        ue16_try = u_try[e].reshape(-1)

                        Ee = float(np.mean(E_node[e]))
                        nue = float(np.mean(nu_node[e]))
                        nue = float(np.clip(nue, 0.0, 0.499))

                        mu = Ee / (2.0 * (1.0 + nue))
                        lam = Ee * nue / ((1.0 + nue) * (1.0 - 2.0 * nue))

                        _, fe_try = element_K_and_fint_Q8_TL(Xe, ue16_try, mu, lam)
                        edofs = []
                        for a in e:
                            a = int(a)
                            edofs += [2 * a, 2 * a + 1]
                        for i_local, I in enumerate(edofs):
                            fint_try[I] += fe_try[i_local]

                    R_try = fint_try - Fext
                    # apply BC for norm
                    R_try[fixed_dofs] = 0.0
                    res_try = float(np.linalg.norm(R_try[free_dofs])) if free_dofs.size > 0 else 0.0

                    if np.isfinite(res_try) and (res_try < res):
                        u = u_try
                        ok = True
                        break
                except Exception:
                    pass

                alpha_ls *= ls_beta

            if not ok:
                # still update with the last (small) alpha
                u = (u.reshape(-1) + alpha_ls * du).reshape(n_nodes, 2)
                u[left_nodes, :] = 0.0
        else:
            u = (u.reshape(-1) + du).reshape(n_nodes, 2)
            u[left_nodes, :] = 0.0

        history["alpha_ls"].append(float(alpha_ls))

    return u, history


# ============================================================
# 8) Load operator NPZ (Cook Q8)
# ============================================================
def load_operator_npz_q8(path, nmax=None):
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
    if nmax is not None:
        N = min(N, int(nmax))

    samples = []
    for i in range(N):
        binfo = _as_dict(boundary_info_list[i])
        samples.append({
            "gid": int(i),
            "xy": coords[i].astype(np.float64),
            "quad": quads[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float64),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
            "E_node": E_nodes_list[i].astype(np.float64),
            "nu_node": nu_nodes_list[i].astype(np.float64),
            "boundary_info": binfo,
        })

    print(f"[load] {path}")
    print(f"       samples={len(samples)}")
    return samples


# ============================================================
# 9) Transolver inference (initial guess)
# ============================================================
@torch.no_grad()
def transolver_predict_u0(model, sample, device, dtype, fun_dim=4, Lx_soft=None):
    """
    Build fun_material like your training script:
      fun_dim=4 -> [E, nu, fx, fy] at nodes
    But here: boundary_info force_vectors are surface traction samples (tx,ty) on right nodes,
    not nodal forces. For the model input, you previously used node_forces as a feature.
    We'll create node_feature_force by *placing traction values* on right boundary nodes
    and zeros elsewhere (same as your loader did). This matches your training format.
    """
    xy = torch.tensor(sample["xy"], device=device, dtype=dtype)  # (N,2)
    E_node = torch.tensor(sample["E_node"], device=device, dtype=dtype)  # (N,)
    nu_node = torch.tensor(sample["nu_node"], device=device, dtype=dtype)  # (N,)

    N = xy.shape[0]

    binfo = sample["boundary_info"]
    node_idx = np.asarray(binfo["node_indices"], dtype=np.int64)
    fvec = np.asarray(binfo["force_vectors"], dtype=np.float32)  # traction samples on right nodes
    node_forces = torch.zeros((N, 2), device=device, dtype=dtype)
    if len(node_idx) > 0:
        node_forces[node_idx, 0] = torch.tensor(fvec[:, 0], device=device, dtype=dtype)
        node_forces[node_idx, 1] = torch.tensor(fvec[:, 1], device=device, dtype=dtype)

    xy_domain = xy.unsqueeze(0)  # (1,N,2)

    if fun_dim == 3:
        fun_material = torch.cat(
            [E_node.unsqueeze(1), nu_node.unsqueeze(1), node_forces[:, 1].unsqueeze(1)],
            dim=1
        ).unsqueeze(0)  # (1,N,3)
    else:
        fun_material = torch.cat(
            [E_node.unsqueeze(1), nu_node.unsqueeze(1),
             node_forces[:, 0].unsqueeze(1), node_forces[:, 1].unsqueeze(1)],
            dim=1
        ).unsqueeze(0)  # (1,N,4)

    uv = model(xy_domain, fun_material)
    if uv.dim() == 3:
        uv = uv[0]
    uv = uv.detach()

    # apply same soft Dirichlet if requested
    if Lx_soft is not None:
        free = (xy[:, 0] / float(Lx_soft)).clamp(0.0, 1.0)
        uv = uv * free[:, None]

    return uv.cpu().numpy()

def plot_6rowN_cases(
    samples_pack,
    u0_trans_pack,
    uN_trans_pack,
    out_png,
    s_point=6,
    cmap_E="viridis",
    cmap_nu="plasma",
    cmap_ref="viridis",
    cmap_err="hot",
):
    """
    6行N列（N=cases），列对应不同case：
      row1: traction profile ty vs y (line)
      row2: E cloud (scatter)
      row3: nu cloud (scatter)
      row4: reference |u| (scatter)
      row5: |e| (Transolver init) (scatter)
      row6: |e| (Newton refined from Transolver init) (scatter)
    NOTE: row5 & row6 共享同一套 vmin/vmax，并且用同一个colorbar（跨所有case）。
    """
    assert len(samples_pack) == len(u0_trans_pack) == len(uN_trans_pack)
    N = len(samples_pack)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    # ---------- 先算全局误差范围（跨所有case，保证可比） ----------
    all_err = []
    for sample, u0, uN in zip(samples_pack, u0_trans_pack, uN_trans_pack):
        uref = np.asarray(sample["uv_exact"], dtype=float)
        e0 = np.asarray(u0, dtype=float) - uref
        eN = np.asarray(uN, dtype=float) - uref
        emag0 = np.sqrt(e0[:, 0] ** 2 + e0[:, 1] ** 2)
        emagN = np.sqrt(eN[:, 0] ** 2 + eN[:, 1] ** 2)
        all_err.append(emag0)
        all_err.append(emagN)
    all_err = np.concatenate(all_err, axis=0) if len(all_err) > 0 else np.array([0.0])
    vmin_err = float(np.nanmin(all_err))
    vmax_err = float(np.nanmax(all_err))
    if not np.isfinite(vmin_err): vmin_err = 0.0
    if not np.isfinite(vmax_err): vmax_err = 1.0
    if vmax_err <= vmin_err + 1e-14:
        vmax_err = vmin_err + 1.0

    # ---------- 建图：6行N列 ----------
    fig, axes = plt.subplots(
        6, N,
        figsize=(3.2 * N, 22.0),
        squeeze=False
    )

    last_sc_err = None  # 用于共享colorbar

    for j, (sample, u0, uN) in enumerate(zip(samples_pack, u0_trans_pack, uN_trans_pack)):
        xy = np.asarray(sample["xy"], dtype=float)
        x = xy[:, 0]
        y = xy[:, 1]
        E = np.asarray(sample["E_node"], dtype=float)
        nu = np.asarray(sample["nu_node"], dtype=float)
        uref = np.asarray(sample["uv_exact"], dtype=float)

        # row1 traction profile
        binfo = sample["boundary_info"]
        node_idx = np.asarray(binfo["node_indices"], dtype=np.int64)
        fvec = np.asarray(binfo["force_vectors"], dtype=float)
        y_right = y[node_idx]
        ty_right = fvec[:, 1]
        order = np.argsort(y_right)
        y_right_s = y_right[order]
        ty_right_s = ty_right[order]

        ax = axes[0, j]
        ax.plot(y_right_s, ty_right_s, "-k", lw=1.6)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("y")
        ax.set_ylabel("ty")
        # ax.set_title(f"case {j+1}")

        # helper scatter
        def _scatter(ax, val, cmap, vmin=None, vmax=None, title=None, add_cbar=False):
            sc = ax.scatter(
                x, y, c=val, s=s_point,
                cmap=cmap, vmin=vmin, vmax=vmax,
                edgecolors="none"
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_axis_off()
            # if title is not None:
            #     ax.set_title(title)
            if add_cbar:
                plt.colorbar(sc, ax=ax, fraction=0.08, pad=0.03)
            return sc

        # row2 E
        _scatter(axes[1, j], E, cmap_E, title="E", add_cbar=(j == N-1))
        # row3 nu
        _scatter(axes[2, j], nu, cmap_nu, title="nu", add_cbar=(j == N-1))
        # row4 |u| ref
        umag_ref = np.sqrt(uref[:, 0] ** 2 + uref[:, 1] ** 2)
        _scatter(axes[3, j], umag_ref, cmap_ref, title="|u| ref", add_cbar=(j == N-1))

        # row5/6 errors (shared scale)
        e0 = np.asarray(u0, dtype=float) - uref
        eN = np.asarray(uN, dtype=float) - uref
        emag0 = np.sqrt(e0[:, 0] ** 2 + e0[:, 1] ** 2)
        emagN = np.sqrt(eN[:, 0] ** 2 + eN[:, 1] ** 2)

        sc5 = _scatter(axes[4, j], emag0, cmap_err, vmin=vmin_err, vmax=vmax_err, title="|e| init", add_cbar=False)
        sc6 = _scatter(axes[5, j], emagN, cmap_err, vmin=vmin_err, vmax=vmax_err, title="|e| refined", add_cbar=False)

        last_sc_err = sc6  # 随便记一个mappable，用于共享colorbar

    # ---------- 给最后两行加一个共享colorbar（同一套vmin/vmax） ----------
    # 把 row5+row6 的所有axes一起交给 colorbar，让它看起来“跨两行”
    fig.tight_layout(rect=[0.0, 0.0, 0.97, 1.0])  # 右侧留 6% 空白给 colorbar
    # 用最后一列的 row5 和 row6 的 bbox 来定义 colorbar 位置
    pos5 = axes[4, -1].get_position()   # Bbox of row5 last col
    pos6 = axes[5, -1].get_position()   # Bbox of row6 last col

    # colorbar 轴：贴在最后一列右侧，纵向从 row6 底到 row5 顶
    cax_left = pos5.x1 + 0.01           # 右侧偏移一点
    cax_bottom = pos6.y0
    cax_width = 0.08
    cax_height = pos5.y1 - pos6.y0

    cax = fig.add_axes([cax_left, cax_bottom, cax_width, cax_height])
    cbar = fig.colorbar(last_sc_err, cax=cax)


    # err_axes = []
    # for j in range(N):
        # err_axes.append(axes[4, j])
        # err_axes.append(axes[5, j])

    # cbar = fig.colorbar(last_sc_err, ax=err_axes, fraction=0.02, pad=0.01)
    # cbar.set_label("|e| (shared for last two rows)")

    # fig.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)


# ============================================================
# 10) 6-row plotting
# ============================================================
def plot_6row_case(
    sample, u0_trans, u_newton_trans, out_png,
    levels=128
):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    xy = sample["xy"]
    x = xy[:, 0]
    y = xy[:, 1]
    E = sample["E_node"]
    nu = sample["nu_node"]
    uref = sample["uv_exact"]

    # traction profile (right boundary)
    binfo = sample["boundary_info"]
    node_idx = np.asarray(binfo["node_indices"], dtype=np.int64)
    fvec = np.asarray(binfo["force_vectors"], dtype=float)  # traction samples
    y_right = y[node_idx]
    ty_right = fvec[:, 1]
    order = np.argsort(y_right)
    y_right_s = y_right[order]
    ty_right_s = ty_right[order]

    # fields
    umag_ref = np.sqrt(uref[:, 0] ** 2 + uref[:, 1] ** 2)

    e0 = u0_trans - uref
    eN = u_newton_trans - uref
    emag0 = np.sqrt(e0[:, 0] ** 2 + e0[:, 1] ** 2)
    emagN = np.sqrt(eN[:, 0] ** 2 + eN[:, 1] ** 2)

    # shared error colorbar range
    vmin_err = float(min(np.min(emag0), np.min(emagN)))
    vmax_err = float(max(np.max(emag0), np.max(emagN)))
    if not np.isfinite(vmin_err): vmin_err = 0.0
    if not np.isfinite(vmax_err): vmax_err = 1.0
    if vmax_err <= vmin_err + 1e-14:
        vmax_err = vmin_err + 1.0

    fig, axes = plt.subplots(6, 1, figsize=(3.6, 22.0))

    # row1: traction profile
    ax = axes[0]
    ax.plot(y_right_s, ty_right_s, "-k", lw=1.8)
    ax.set_xlabel("Right Boundary Y")
    ax.set_ylabel("ty")
    ax.grid(True, alpha=0.25)

    def _scatter(ax, val, title, cmap, vmin=None, vmax=None, add_cbar=True):
        sc = ax.scatter(x, y, c=val, s=8, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="none")
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        if add_cbar:
            plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        return sc

    _scatter(axes[1], E, "E (node)", "viridis")
    _scatter(axes[2], nu, "nu (node)", "plasma")
    _scatter(axes[3], umag_ref, "|u| reference", "viridis")

    sc5 = _scatter(axes[4], emag0, "|e| (Transolver init)", "hot", vmin=vmin_err, vmax=vmax_err, add_cbar=False)
    sc6 = _scatter(axes[5], emagN, "|e| (Newton refined from Transolver init)", "hot", vmin=vmin_err, vmax=vmax_err, add_cbar=False)

    # two consistent colorbars on the right (same scale)
    cb1 = fig.colorbar(sc5, ax=axes[4], fraction=0.035, pad=0.02)
    cb2 = fig.colorbar(sc6, ax=axes[5], fraction=0.035, pad=0.02)
    cb1.set_label("|e|")
    cb2.set_label("|e|")

    fig.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)


# ============================================================
# 11) Main compare routine
# ============================================================
def main():
    parser = argparse.ArgumentParser("Compare Newton: zero-init vs Transolver-init (Cook Q8 hyperelastic)")

    # data
    parser.add_argument("--npz", type=str, default='./data/hyper/training_data_cook_q8/hyperelastic_training_data_q8.npz', help="operator-format Cook Q8 NPZ")
    parser.add_argument("--ncase", type=int, default=150, help="how many cases to run")
    parser.add_argument("--case_start", type=int, default=0, help="start index in NPZ")

    # transolver model
    parser.add_argument("--ckpt", type=str, default='./results_hyperelastic_transolver_materials_random_force_cook_q8/model_final.pt', help="Transolver checkpoint .pt (state_dict)")
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--fun_dim", type=int, default=4)
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)
    parser.add_argument("--Lx_soft", type=float, default=48.0)

    # newton
    parser.add_argument("--newton_max", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--line_search", type=int, default=1)
    parser.add_argument("--print_every", type=int, default=1)
    parser.add_argument("--tol_ref", type=float, default=1e-8)
    parser.add_argument("--newton_max_ref", type=int, default=30)
    # output
    parser.add_argument("--out_dir", type=str, default="./compare_newton_q8_out")
    parser.add_argument("--save_json", type=str, default="results_newton_compare_q8.json")
    parser.add_argument("--plot_every", type=int, default=1, help="plot every k cases")
    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # device
    device = torch.device("cpu" if args.cpu or (not torch.cuda.is_available()) else "cuda")
    dtype = torch.float32

    # load samples
    all_samples = load_operator_npz_q8(args.npz)
    s0 = int(args.case_start)
    s1 = min(len(all_samples), s0 + int(args.ncase))
    samples = all_samples[s0:s1]
    print(f"[cases] using indices [{s0}, {s1})  count={len(samples)}")

    # build model args object for get_model
    # (your get_model(args) expects args.model and related fields)
    class _A: pass
    margs = _A()
    for k, v in vars(args).items():
        setattr(margs, k, v)

    model = get_model(margs).Model(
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

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    print(f"[model] loaded ckpt: {args.ckpt}")
    print(f"[device] {device}")

    results = {
        "meta": {
            "npz": args.npz,
            "ckpt": args.ckpt,
            "case_range": [s0, s1],
            "newton_max": args.newton_max,
            "tol": args.tol,
            "line_search": bool(args.line_search),
        },
        "cases": []
    }
    samples_pack = []
    u0_trans_pack = []
    uN_trans_pack = []
    for local_i, sample in enumerate(samples):
        gid = sample["gid"]
        print("\n" + "=" * 90)
        print(f"[case {local_i+1}/{len(samples)}] gid={gid}")

        nodes = sample["xy"]
        elements = sample["quad"]
        right_edges = sample["right_edges"]
        left_nodes = sample["left_nodes"]
        E_node = sample["E_node"]
        nu_node = sample["nu_node"]
        boundary_info = sample["boundary_info"]
        uref = sample["uv_exact"]

        # --- build initial guesses
        u0_zero = np.zeros_like(uref)

        t0_pred = time.perf_counter()
        u0_trans = transolver_predict_u0(
            model, sample, device=device, dtype=dtype,
            fun_dim=args.fun_dim,
            Lx_soft=(args.Lx_soft if args.use_soft_dirichlet else None)
        )
        t_pred = time.perf_counter() - t0_pred
        # enforce left bc
        u0_trans[left_nodes, :] = 0.0


        print("[REF] build reference = Newton(TRANSOLVER init, tighter tol_ref)")
        t0_ref = time.perf_counter()
        u_ref_fast, hist_ref = newton_solve_hyperelastic_Q8(
            nodes, elements, right_edges, left_nodes,
            E_node, nu_node, boundary_info,
            u0_nodes=u0_trans,
            u_ref_nodes=None,                 # ref 本身不需要对齐谁
            newton_max=args.newton_max_ref,
            tol=args.tol_ref,
            line_search=bool(args.line_search),
            print_every=args.print_every,
            verbose=True,
            tag="  [ref-trans]"
        )
        t_ref = time.perf_counter() - t0_ref

        # --- run Newton from zero init
        print("[Newton] init = ZERO")
        t0_zero = time.perf_counter()
        uN_zero, hist_zero = newton_solve_hyperelastic_Q8(
            nodes, elements, right_edges, left_nodes,
            E_node, nu_node, boundary_info,
            u0_nodes=u0_zero,
            u_ref_nodes=u_ref_fast,  
            newton_max=args.newton_max, tol=args.tol,
            line_search=bool(args.line_search),
            print_every=args.print_every,
            verbose=True,
            tag="  [zero]"
        )
        t_zero = time.perf_counter() - t0_zero

        # --- run Newton from transolver init
        print("[Newton] init = TRANSOLVER")
        t0_trans = time.perf_counter()
        uN_trans, hist_trans = newton_solve_hyperelastic_Q8(
            nodes, elements, right_edges, left_nodes,
            E_node, nu_node, boundary_info,
            u0_nodes=u0_trans,
            u_ref_nodes=u_ref_fast,   
            newton_max=args.newton_max, tol=args.tol,
            line_search=bool(args.line_search),
            print_every=args.print_every,
            verbose=True,
            tag="  [trans]"
        )
        t_trans = time.perf_counter() - t0_trans
        # combined PFEM pipeline time (predict + newton)
        t_pfem_total = t_pred + t_trans

        print(f"[time] FEM (zero Newton)          : {t_zero:.3f} s")
        print(f"[time] PFEM predict (Transolver) : {t_pred:.3f} s")
        print(f"[time] PFEM Newton (from pred)   : {t_trans:.3f} s")
        print(f"[time] PFEM total (pred+Newton)  : {t_pfem_total:.3f} s")
        print(f"[time] REF Newton (tight tol)    : {t_ref:.3f} s")
        # --- compute rel error per iteration (based on intermediate iterates not stored)
        # Here we only stored residual norms; we will store init & final errors as the main comparison.
        rel0_zero = l2_rel(u0_zero, u_ref_fast)
        rel0_trans = l2_rel(u0_trans, u_ref_fast)
        relN_zero = l2_rel(uN_zero, u_ref_fast)
        relN_trans = l2_rel(uN_trans, u_ref_fast)

        print(f"[errors] relL2(init): zero={rel0_zero:.3e}  trans={rel0_trans:.3e}")
        print(f"[errors] relL2(final): zero={relN_zero:.3e}  trans={relN_trans:.3e}")

        case_rec = {
            "gid": int(gid),
            "init_relL2": {
                "zero": float(rel0_zero),
                "transolver": float(rel0_trans),
            },
            "final_relL2": {
                "zero": float(relN_zero),
                "transolver": float(relN_trans),
            },
            "iterations": {
                "zero": int(len(hist_zero["res_norm"])),
                "transolver": int(len(hist_trans["res_norm"])),
            },
            "convergence": {
                "zero": hist_zero,
                "transolver": hist_trans,
            }
        }
        results["cases"].append(case_rec)
        results["meta"]["ref_solution"] = {
            "type": "newton_from_transolver_init",
            "tol_ref": args.tol_ref,
            "newton_max_ref": args.newton_max_ref,
        }
        # --- plotting (6-row)
        if args.plot_every > 0 and (local_i % args.plot_every == 0):
            out_png = os.path.join(args.out_dir, f"case_gid{gid:05d}_6row.png")
            plot_6row_case(sample, u0_trans=u0_trans, u_newton_trans=uN_trans, out_png=out_png)
            print(f"[plot] saved: {out_png}")

        # --- save json incrementally (so crash won't lose everything)
        out_json = os.path.join(args.out_dir, args.save_json)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[json] updated: {out_json}")
        samples_pack.append(sample)
        u0_trans_pack.append(u0_trans)
        uN_trans_pack.append(uN_trans)

    out_png = os.path.join(args.out_dir, f"cases_{s0:05d}_{s1-1:05d}_6rowN.png")
    plot_6rowN_cases(samples_pack[:15], u0_trans_pack[:15], uN_trans_pack[:15], out_png=out_png)
    print(f"[plot] saved 6xN: {out_png}")        
    print("\n" + "=" * 90)
    print(f"Done. Saved to: {os.path.join(args.out_dir, args.save_json)}")
    print("=" * 90)

    save_path = os.path.join(args.out_dir, "cases_6rowN_data.npz")

    np.savez_compressed(
        save_path,
        samples_pack=np.array(samples_pack[:15], dtype=object),
        u0_trans_pack=np.array(u0_trans_pack[:15], dtype=object),
        uN_trans_pack=np.array(uN_trans_pack[:15], dtype=object),
    )

    print(f"[save] packed data saved to: {save_path}")
if __name__ == "__main__":
    main()
