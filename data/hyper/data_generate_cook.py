# cook_hyperelastic_Q8_random_fields_dataset.py
import os
import json
import argparse
import numpy as np
import h5py
import warnings

import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RegularGridInterpolator

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 1) Q8 shape functions (Serendipity)
# =============================================================================
def shape_Q8(xi, eta):
    """
    Q8 (8-node serendipity quad)
    node order:
      0(-1,-1), 1(1,-1), 2(1,1), 3(-1,1),
      4(0,-1), 5(1,0), 6(0,1), 7(-1,0)
    return:
      N: (8,)
      dN_dxi: (8,2) -> [dN/dxi, dN/deta]
    """
    N = np.zeros(8, dtype=float)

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

    dN = np.zeros((8, 2), dtype=float)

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


# =============================================================================
# 2) Cook mapping (s,t)->(x,y) with random geometry parameters
# =============================================================================
def cook_map(s, t, L=48.0, H_left=44.0, H_right=60.0, y_right_bottom=44.0):
    """
    s,t in [0,1]
    x = L*s
    bottom: y_b(s) = s*y_right_bottom
    top:    y_t(s) = H_left + s*(H_right-H_left)
    y = (1-t)*y_b + t*y_t
    """
    x = L * s
    y_bottom = s * y_right_bottom
    y_top = H_left + s * (H_right - H_left)
    y = (1.0 - t) * y_bottom + t * y_top
    return x, y


# =============================================================================
# 3) Q8 mesh generator on "fine logical grid" (2*Nx-1, 2*Ny-1)
#    Keep topology fixed, geometry varies through mapping
# =============================================================================
def generate_grid_Q8_cook_simple(Nx_elem, Ny_elem, L, H_left, H_right, y_right_bottom):
    """
    Nx_elem, Ny_elem: number of Q8 elements in x/y
    use fine grid size: (2*Nx_elem+1?) careful:
      If we want Nx_elem elements of Q8, we need (2*Nx_elem+1) fine points? Actually:
      Q8 uses corners and midsides, so along each element we need 2 intervals per element.
      Let Nx_fine = 2*Nx_elem + 1, Ny_fine = 2*Ny_elem + 1
      then elements span 2 fine steps.
    We'll store nodes only on pattern:
      (i even, j even) corners
      (i odd,  j even) horizontal mids
      (i even, j odd ) vertical mids
    return:
      nodes (Nn,2)
      elements (Ne,8)
      st (Nn,2) logical coords for each node
      boundaries: left_nodes, right_nodes (by s=0 or s=1)
    """
    Nx_fine = 2 * Nx_elem + 1
    Ny_fine = 2 * Ny_elem + 1

    s_f = np.linspace(0.0, 1.0, Nx_fine)
    t_f = np.linspace(0.0, 1.0, Ny_fine)

    # pick nodes needed by Q8
    nodes = []
    st = []
    node_id = {}
    idx = 0
    for j in range(Ny_fine):
        for i in range(Nx_fine):
            keep = ((i % 2 == 0 and j % 2 == 0) or
                    (i % 2 == 1 and j % 2 == 0) or
                    (i % 2 == 0 and j % 2 == 1))
            if keep:
                s = s_f[i]
                t = t_f[j]
                x, y = cook_map(s, t, L=L, H_left=H_left, H_right=H_right, y_right_bottom=y_right_bottom)
                nodes.append([x, y])
                st.append([s, t])
                node_id[(i, j)] = idx
                idx += 1

    nodes = np.asarray(nodes, dtype=float)
    st = np.asarray(st, dtype=float)

    # build Q8 elements
    elements = []
    for j in range(0, Ny_fine - 2, 2):
        for i in range(0, Nx_fine - 2, 2):
            # corners
            n0 = node_id[(i,   j  )]  # (0,0)
            n1 = node_id[(i+2, j  )]  # (2,0)
            n2 = node_id[(i+2, j+2)]  # (2,2)
            n3 = node_id[(i,   j+2)]  # (0,2)

            # midsides
            n4 = node_id[(i+1, j  )]  # bottom mid
            n5 = node_id[(i+2, j+1)]  # right mid
            n6 = node_id[(i+1, j+2)]  # top mid
            n7 = node_id[(i,   j+1)]  # left mid

            elements.append([n0, n1, n2, n3, n4, n5, n6, n7])

    elements = np.asarray(elements, dtype=int)

    # boundaries (by s)
    tol = 1e-12
    left_nodes = np.where(np.abs(st[:, 0] - 0.0) < tol)[0]
    right_nodes = np.where(np.abs(st[:, 0] - 1.0) < tol)[0]
    bottom_nodes = np.where(np.abs(st[:, 1] - 0.0) < tol)[0]
    top_nodes = np.where(np.abs(st[:, 1] - 1.0) < tol)[0]

    boundary_info = {
        "left_nodes": left_nodes,
        "right_nodes": right_nodes,
        "bottom_nodes": bottom_nodes,
        "top_nodes": top_nodes,
    }

    return nodes, elements, st, boundary_info


# =============================================================================
# 4) Neo-Hookean (plane strain) PK1 + tangent
# =============================================================================
def neo_hookean_PK1_and_tangent(F, mu, lam):
    J = np.linalg.det(F)
    if J <= 0:
        raise ValueError(f"Nonphysical det(F)={J}")

    Finv = np.linalg.inv(F)
    FinvT = Finv.T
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


# =============================================================================
# 5) Q8 element routine (TL), 2x2 Gauss
# =============================================================================
def element_K_and_fint_Q8_TL(Xe, ue, mu, lam):
    g = 1.0 / np.sqrt(3.0)
    gps = [(-g, -g), (g, -g), (g, g), (-g, g)]
    ws = [1.0, 1.0, 1.0, 1.0]

    ke = np.zeros((16, 16), dtype=float)
    fe = np.zeros(16, dtype=float)

    xe = Xe + ue.reshape(8, 2)

    for (xi, eta), w in zip(gps, ws):
        N, dN_dxi = shape_Q8(xi, eta)

        # J0 = dX/dxi
        J0 = np.zeros((2, 2), dtype=float)
        for a in range(8):
            J0[0, 0] += Xe[a, 0] * dN_dxi[a, 0]
            J0[0, 1] += Xe[a, 0] * dN_dxi[a, 1]
            J0[1, 0] += Xe[a, 1] * dN_dxi[a, 0]
            J0[1, 1] += Xe[a, 1] * dN_dxi[a, 1]

        detJ0 = np.linalg.det(J0)
        if detJ0 <= 0:
            raise ValueError(f"detJ0 <= 0 : {detJ0}")

        invJ0 = np.linalg.inv(J0)

        # dN/dX = dN/dxi * invJ0
        dN_dX = dN_dxi @ invJ0  # (8,2)

        # F = dx/dX
        F = np.zeros((2, 2), dtype=float)
        for a in range(8):
            F[0, 0] += xe[a, 0] * dN_dX[a, 0]
            F[0, 1] += xe[a, 0] * dN_dX[a, 1]
            F[1, 0] += xe[a, 1] * dN_dX[a, 0]
            F[1, 1] += xe[a, 1] * dN_dX[a, 1]

        P, A = neo_hookean_PK1_and_tangent(F, mu, lam)

        # internal force
        for a in range(8):
            fi = P @ dN_dX[a]
            fe[2*a:2*a+2] += fi * (w * detJ0)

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
                ke[2*a:2*a+2, 2*b:2*b+2] += Kab * (w * detJ0)

    return ke, fe


# =============================================================================
# 6) Random fields (beam-style GRF, but we generate on logical (s,t))
# =============================================================================
def generate_gaussian_random_field_2d(Ls, Lt, Ns, Nt, mean, std, correlation_length, seed=None):
    """
    2D GRF by spectral method (like your beam code), on a rectangle [0,Ls]x[0,Lt]
    """
    if seed is not None:
        np.random.seed(seed)

    s = np.linspace(0, Ls, Ns)
    t = np.linspace(0, Lt, Nt)

    ds = s[1] - s[0] if Ns > 1 else 1.0
    dt = t[1] - t[0] if Nt > 1 else 1.0

    ks = 2 * np.pi * np.fft.fftfreq(Ns, d=ds)
    kt = 2 * np.pi * np.fft.fftfreq(Nt, d=dt)
    KS, KT = np.meshgrid(ks, kt, indexing="ij")
    K = np.sqrt(KS**2 + KT**2)

    Lc = correlation_length
    power = (std**2 * Lc**2) / (np.pi * (1 + (K * Lc)**2)**1.5)
    power[0, 0] = 0.0

    phase = np.random.uniform(0, 2*np.pi, size=(Ns, Nt))
    amp = np.sqrt(power) * np.exp(1j * phase)

    field = np.fft.ifft2(amp).real
    fstd = np.std(field)
    if fstd < 1e-12:
        field = np.zeros_like(field)
    else:
        field = field / fstd * std
    field = field + mean

    return field, s, t


def generate_gaussian_random_field_1d(L, N, mean, std, correlation_length, seed=None):
    """
    1D GRF by covariance + cholesky (beam-style)
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, L, N)
    X0, X1 = np.meshgrid(x, x, indexing="ij")
    dist = np.abs(X0 - X1)
    cov = (std**2) * np.exp(-dist / correlation_length)
    Lc = np.linalg.cholesky(cov + 1e-10*np.eye(N))
    f = mean + Lc @ rng.standard_normal(N)
    return f, x


# =============================================================================
# 7) Traction assembly (right boundary) with random ty(t)
#    We evaluate y_pos then convert -> t = (y - yb)/(yt - yb) at s=1
# =============================================================================
def assemble_traction_right_Q8_random(nodes, elements, Lx,
                                     H_right, y_right_bottom,
                                     ty_interp_1d, tx=0.0):
    """
    Right boundary: x=Lx (vertical edge)
    Use Q8 right edge nodes: 1,2,5
    Integrate along edge with 2-pt Gauss on two segments (1-5, 5-2).
    ty depends on t in [0,1] (logical vertical coordinate)
    """
    n_nodes = nodes.shape[0]
    Fext = np.zeros(2*n_nodes, dtype=float)

    g = 1.0 / np.sqrt(3.0)
    gps = [-g, g]
    ws = [1.0, 1.0]

    tol = 1e-8
    for e in elements:
        Xe = nodes[e]

        # check right boundary element: nodes (1,2,5) at x=Lx
        if (abs(Xe[1,0]-Lx) > tol) or (abs(Xe[2,0]-Lx) > tol) or (abs(Xe[5,0]-Lx) > tol):
            continue

        # two segments: 1-5 and 5-2
        X1 = Xe[1]; X5 = Xe[5]; X2 = Xe[2]
        segments = [(X1, X5, (-1.0, 0.0)), (X5, X2, (0.0, 1.0))]  # eta ranges

        for (Xa, Xb, (eta_a, eta_b)) in segments:
            seg_len = np.linalg.norm(Xb - Xa)
            Jedge = seg_len / 2.0

            for gp, w in zip(gps, ws):
                # map gp in [-1,1] -> eta in [eta_a, eta_b]
                eta = 0.5*(eta_b - eta_a)*gp + 0.5*(eta_b + eta_a)
                xi = 1.0

                N, _ = shape_Q8(xi, eta)

                # y at this integration point
                y_pos = 0.0
                for a in range(8):
                    y_pos += N[a] * Xe[a, 1]

                # convert y -> t on right boundary (s=1): y = (1-t)*yb + t*yt
                yb = y_right_bottom
                yt = H_right
                denom = (yt - yb)
                if abs(denom) < 1e-12:
                    t_logical = 0.0
                else:
                    t_logical = (y_pos - yb) / denom
                t_logical = np.clip(t_logical, 0.0, 1.0)

                ty_val = ty_interp_1d(np.array([t_logical]))[0]
                tvec = np.array([tx, ty_val], dtype=float)

                for a in range(8):
                    fa = N[a] * tvec * (w * Jedge)
                    A = e[a]
                    Fext[2*A:2*A+2] += fa

    return Fext


# =============================================================================
# 8) Dirichlet BC (big number)
# =============================================================================
def apply_dirichlet_big(K, R, fixed_dofs, big=1e20):
    K = K.tolil()
    R = R.copy()
    for dof in fixed_dofs:
        K[dof, dof] = big
        R[dof] = 0.0
    return K.tocsc(), R


# =============================================================================
# 9) Nonlinear solver (Newton + line search), with spatially varying materials + random traction
#    Materials E(s,t), nu(s,t): evaluated at element center in (s,t)
# =============================================================================
def solve_cook_hyperelastic_Q8_random(nodes, elements, st,
                                     E_interp, nu_interp,
                                     Lx, H_right, y_right_bottom,
                                     ty_interp_1d,
                                     tx=0.0,
                                     nsteps=10, newton_max=30, tol=1e-8,
                                     verbose=True, sample_tag="", print_every=1):
    n_nodes = nodes.shape[0]
    ndof = 2*n_nodes
    u = np.zeros(ndof, dtype=float)

    # fixed left boundary (s=0) -> use st
    left_nodes = np.where(np.abs(st[:, 0] - 0.0) < 1e-12)[0]
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]

    # full external force at alpha=1
    Fext_full = assemble_traction_right_Q8_random(
        nodes, elements, Lx,
        H_right=H_right, y_right_bottom=y_right_bottom,
        ty_interp_1d=ty_interp_1d, tx=tx
    )

    free_dofs = np.array([i for i in range(ndof) if i not in set(fixed_dofs)], dtype=int)

    for step in range(1, nsteps+1):
        alpha = step / nsteps
        Fext = alpha * Fext_full
        if verbose:
            print(f"[{sample_tag}] step {step}/{nsteps}  load={alpha:.3f}")
        for it in range(1, newton_max+1):
            K = lil_matrix((ndof, ndof), dtype=float)
            fint = np.zeros(ndof, dtype=float)

            u_nodes = u.reshape(n_nodes, 2)

            # element loop
            for e in elements:
                Xe = nodes[e]
                ue = u_nodes[e].reshape(-1)

                # element center in logical coords (s,t)
                st_e = st[e]
                st_c = np.mean(st_e, axis=0)  # (2,)
                E_val = float(E_interp(st_c[None, :])[0])
                nu_val = float(nu_interp(st_c[None, :])[0])

                # Lamé (plane strain)
                mu = E_val / (2.0*(1.0 + nu_val))
                lam = E_val * nu_val / ((1.0 + nu_val)*(1.0 - 2.0*nu_val))

                ke, fe = element_K_and_fint_Q8_TL(Xe, ue, mu, lam)

                edofs = []
                for a in e:
                    edofs += [2*a, 2*a+1]

                for i_local, I in enumerate(edofs):
                    fint[I] += fe[i_local]
                    row = K.rows[I]
                    data = K.data[I]
                    for j_local, J in enumerate(edofs):
                        # lil direct add
                        K[I, J] += ke[i_local, j_local]

            R = fint - Fext
            K_bc, R_bc = apply_dirichlet_big(K, R, fixed_dofs)

            res = np.linalg.norm(R_bc[free_dofs]) if free_dofs.size > 0 else 0.0
            if verbose and (it % print_every == 0 or it == 1):
                print(f"[{sample_tag}]   it {it:02d}/{newton_max}  ||R||={res:.3e}")

            if res < tol:
                if verbose:
                    print(f"[{sample_tag}]   converged at it={it}  ||R||={res:.3e}")
                break

            # Newton solve
            du = spsolve(K_bc, -R_bc)

            # line search
            alpha_ls = 1.0
            beta = 0.5
            max_ls = 10

            ok = False
            for _ in range(max_ls):
                u_try = u + alpha_ls * du
                u_try_nodes = u_try.reshape(n_nodes, 2)

                # recompute residual norm (cheap version: only fint)
                fint_try = np.zeros(ndof, dtype=float)
                try:
                    for e in elements:
                        Xe = nodes[e]
                        ue_try = u_try_nodes[e].reshape(-1)

                        st_e = st[e]
                        st_c = np.mean(st_e, axis=0)
                        E_val = float(E_interp(st_c[None, :])[0])
                        nu_val = float(nu_interp(st_c[None, :])[0])
                        mu = E_val / (2.0*(1.0 + nu_val))
                        lam = E_val * nu_val / ((1.0 + nu_val)*(1.0 - 2.0*nu_val))

                        _, fe_try = element_K_and_fint_Q8_TL(Xe, ue_try, mu, lam)

                        edofs = []
                        for a in e:
                            edofs += [2*a, 2*a+1]
                        for i_local, I in enumerate(edofs):
                            fint_try[I] += fe_try[i_local]

                    R_try = fint_try - Fext
                    res_try = np.linalg.norm(R_try[free_dofs]) if free_dofs.size > 0 else 0.0

                    if np.isfinite(res_try) and (res_try < res):
                        u = u_try
                        ok = True
                        break
                except Exception:
                    pass

                alpha_ls *= beta

            if not ok:
                # 线搜索没找到更好，也更新一下（但步长很小）
                u = u + alpha_ls * du

        # if it == newton_max:
        #     print(f"[step {step}/{nsteps}] not converged, last ||R||={res:.3e}")

    return u.reshape(n_nodes, 2)


# =============================================================================
# 10) Random sample generator (geometry + material fields + traction field)
# =============================================================================
def sample_random_geometry(rng, base, std, clip):
    val = rng.normal(base, std)
    return float(np.clip(val, clip[0], clip[1]))


def generate_random_sample_fields(Ns, Nt, seed,
                                  E_mean=500.0, E_std=80.0, E_corr=0.35,
                                  nu_mean=0.20, nu_std=0.03, nu_corr=0.35,
                                  ty_mean=20.0, ty_std=3.0, ty_corr=0.35):
    """
    Generate random material fields on logical (s,t) in [0,1]^2,
    and traction ty(t) on t in [0,1]
    """
    # 2D fields
    E_field, s_grid, t_grid = generate_gaussian_random_field_2d(
        1.0, 1.0, Ns, Nt, mean=E_mean, std=E_std, correlation_length=E_corr, seed=seed
    )
    nu_field, _, _ = generate_gaussian_random_field_2d(
        1.0, 1.0, Ns, Nt, mean=nu_mean, std=nu_std, correlation_length=nu_corr, seed=seed+1000
    )
    nu_field = np.clip(nu_field, 0.20, 0.49)

    # 1D traction along t
    ty_1d, t_1d = generate_gaussian_random_field_1d(
        1.0, Nt, mean=ty_mean, std=ty_std, correlation_length=ty_corr, seed=seed+2000
    )

    # interpolators on (s,t)
    E_interp = RegularGridInterpolator((s_grid, t_grid), E_field, method="linear",
                                       bounds_error=False, fill_value=None)
    nu_interp = RegularGridInterpolator((s_grid, t_grid), nu_field, method="linear",
                                        bounds_error=False, fill_value=None)
    ty_interp_1d = RegularGridInterpolator((t_1d,), ty_1d, method="linear",
                                          bounds_error=False, fill_value=None)



    return (E_field.astype(np.float32),
            nu_field.astype(np.float32),
            ty_1d.astype(np.float32),
            E_interp, nu_interp, ty_interp_1d,
            s_grid, t_grid, t_1d)


# =============================================================================
# 11) Dataset generator (HDF5)
# =============================================================================
def generate_dataset(num_samples=50, output_dir="cook_random_dataset",
                     Nx_elem=30, Ny_elem=30,
                     Lx=48.0,
                     geom_seed=0,
                     nsteps=10, newton_max=30, tol=1e-7,
                     visualize_first_k=0):
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.default_rng(geom_seed)

    # logical grid resolution for fields:
    Ns = 2 * Nx_elem + 1
    Nt = 2 * Ny_elem + 1

    # We'll build one "reference connectivity" using baseline geometry
    H_left0 = 44.0
    H_right0 = 60.0
    y_rb0 = 44.0
    nodes0, elements, st0, boundary0 = generate_grid_Q8_cook_simple(
        Nx_elem, Ny_elem, L=Lx, H_left=H_left0, H_right=H_right0, y_right_bottom=y_rb0
    )
    n_nodes = nodes0.shape[0]
    n_elems = elements.shape[0]

    # save mesh topology info (connectivity + logical st + baseline)
    np.savez(os.path.join(output_dir, "mesh_info.npz"),
             elements=elements,
             st=st0,
             Nx_elem=Nx_elem, Ny_elem=Ny_elem,
             Lx=Lx,
             n_nodes=n_nodes, n_elems=n_elems)

    np.savez(os.path.join(output_dir, "boundary_info.npz"), **boundary0)

    # HDF5 datasets
    h5_path = os.path.join(output_dir, "cook_hyperelastic_random.h5")
    with h5py.File(h5_path, "w") as f:
        # geometry scalars
        geom = f.create_dataset("geometry_params", (num_samples, 3), dtype=np.float32, compression="gzip")
        # nodes per sample
        nodes_ds = f.create_dataset("nodes", (num_samples, n_nodes, 2), dtype=np.float32, compression="gzip")
        # fields on logical grid
        E_fields = f.create_dataset("E_fields", (num_samples, Ns, Nt), dtype=np.float32, compression="gzip")
        nu_fields = f.create_dataset("nu_fields", (num_samples, Ns, Nt), dtype=np.float32, compression="gzip")
        ty_1d_ds = f.create_dataset("ty_1d", (num_samples, Nt), dtype=np.float32, compression="gzip")
        # displacement
        disp = f.create_dataset("displacements", (num_samples, n_nodes, 2), dtype=np.float32, compression="gzip")
        # nodewise material (for PINO/physics loss)
        E_nodes = f.create_dataset("E_nodes", (num_samples, n_nodes), dtype=np.float32, compression="gzip")
        nu_nodes = f.create_dataset("nu_nodes", (num_samples, n_nodes), dtype=np.float32, compression="gzip")
        # right boundary traction at right nodes (ty)
        right_nodes = boundary0["right_nodes"]
        right_ty = f.create_dataset("right_traction", (num_samples, len(right_nodes)), dtype=np.float32, compression="gzip")

        # meta
        f.attrs["num_samples"] = num_samples
        f.attrs["Ns"] = Ns
        f.attrs["Nt"] = Nt
        f.attrs["Nx_elem"] = Nx_elem
        f.attrs["Ny_elem"] = Ny_elem
        f.attrs["Lx"] = Lx
        f.attrs["n_nodes"] = n_nodes
        f.attrs["n_elems"] = n_elems
        f.attrs["boundary_right_count"] = len(right_nodes)

        successful = 0
        failed = []

        for i in range(num_samples):
            print(f"\n=== Sample {i+1}/{num_samples} ===")

            try:
                # --- random geometry (Gaussian)
                H_left = sample_random_geometry(rng, base=44.0, std=4.0, clip=(30.0, 80.0))
                H_right = sample_random_geometry(rng, base=60.0, std=4.0, clip=(35.0, 95.0))
                y_rb = sample_random_geometry(rng, base=44.0, std=4.0, clip=(5.0, 80.0))

                # enforce basic feasibility: right top > right bottom
                if H_right <= y_rb + 1.0:
                    H_right = y_rb + 1.0

                # --- build mesh for this geometry
                nodes, _, st, boundary = generate_grid_Q8_cook_simple(
                    Nx_elem, Ny_elem, L=Lx, H_left=H_left, H_right=H_right, y_right_bottom=y_rb
                )

                # --- random fields (materials + traction), same resolution Nt matches right boundary t sampling
                (E_field, nu_field, ty_1d,
                 E_interp, nu_interp, ty_interp_1d,
                 s_grid, t_grid, t_1d) = generate_random_sample_fields(
                    Ns, Nt, seed=i + 12345
                )

                # --- solve
                u = solve_cook_hyperelastic_Q8_random(
                    nodes=nodes, elements=elements, st=st,
                    E_interp=E_interp, nu_interp=nu_interp,
                    Lx=Lx, H_right=H_right, y_right_bottom=y_rb,
                    ty_interp_1d=ty_interp_1d,
                    tx=0.0,
                    nsteps=nsteps, newton_max=newton_max, tol=tol
                )

                # --- nodewise materials
                E_node_vals = E_interp(st)   # st is (Nn,2)
                nu_node_vals = nu_interp(st)

                # --- right boundary traction at right nodes (by their t)
                st_right = st[right_nodes]
                t_right = st_right[:, 1]
                ty_right_vals = ty_interp_1d(t_right)

                # store
                geom[i] = np.array([H_left, H_right, y_rb], dtype=np.float32)
                nodes_ds[i] = nodes.astype(np.float32)
                E_fields[i] = E_field
                nu_fields[i] = nu_field
                ty_1d_ds[i] = ty_1d
                disp[i] = u.astype(np.float32)
                E_nodes[i] = E_node_vals.astype(np.float32)
                nu_nodes[i] = nu_node_vals.astype(np.float32)
                right_ty[i] = ty_right_vals.astype(np.float32)

                umag = np.sqrt(u[:, 0]**2 + u[:, 1]**2)
                print(f"Geometry: H_left={H_left:.2f}, H_right={H_right:.2f}, y_rb={y_rb:.2f}")
                print(f"max|u| = {np.max(umag):.3e}")
                successful += 1

                if visualize_first_k > 0 and i < visualize_first_k:
                    visualize_sample_quick(nodes, elements, u, E_node_vals, nu_node_vals, right_nodes, ty_right_vals,
                                           title=f"Sample {i} (random Cook)")

            except Exception as e:
                print(f"FAILED sample {i}: {e}")
                failed.append(i)

                geom[i] = np.nan
                nodes_ds[i] = np.nan
                E_fields[i] = np.nan
                nu_fields[i] = np.nan
                ty_1d_ds[i] = np.nan
                disp[i] = np.nan
                E_nodes[i] = np.nan
                nu_nodes[i] = np.nan
                right_ty[i] = np.nan

        f.attrs["successful_samples"] = successful
        f.attrs["failed_samples"] = str(failed)

    # split
    indices = np.arange(num_samples)
    np.random.default_rng(2025).shuffle(indices)
    n_train = int(0.7*num_samples)
    n_val = int(0.15*num_samples)
    split = {
        "train": indices[:n_train].tolist(),
        "val": indices[n_train:n_train+n_val].tolist(),
        "test": indices[n_train+n_val:].tolist()
    }
    with open(os.path.join(output_dir, "split_indices.json"), "w") as fp:
        json.dump(split, fp, indent=2)

    print("\n====================================")
    print(f"Done. successful={successful}/{num_samples}")
    print(f"Saved to: {output_dir}")
    print("Files:")
    print(f"  - {output_dir}/cook_hyperelastic_random.h5")
    print(f"  - {output_dir}/mesh_info.npz")
    print(f"  - {output_dir}/boundary_info.npz")
    print(f"  - {output_dir}/split_indices.json")
    print("====================================")

    return output_dir


# =============================================================================
# 12) Quick visualization
# =============================================================================
def visualize_sample_quick(nodes, elements, u, E_nodes, nu_nodes, right_nodes, ty_right, title=""):
    umag = np.sqrt(u[:, 0]**2 + u[:, 1]**2)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sc0 = ax[0].scatter(nodes[:, 0] + u[:, 0], nodes[:, 1] + u[:, 1], c=umag, s=8, cmap="viridis")
    ax[0].set_title("|u| (deformed)")
    ax[0].set_aspect("equal", "box")
    plt.colorbar(sc0, ax=ax[0])

    sc1 = ax[1].scatter(nodes[:, 0], nodes[:, 1], c=E_nodes, s=8, cmap="viridis")
    ax[1].set_title("E at nodes")
    ax[1].set_aspect("equal", "box")
    plt.colorbar(sc1, ax=ax[1])

    sc2 = ax[2].scatter(nodes[:, 0], nodes[:, 1], c=nu_nodes, s=8, cmap="plasma")
    ax[2].scatter(nodes[right_nodes, 0], nodes[right_nodes, 1], s=15, c="red", label="right")
    ax[2].set_title("nu + right boundary")
    ax[2].set_aspect("equal", "box")
    ax[2].legend()

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

    # right traction profile
    y_right = nodes[right_nodes, 1]
    order = np.argsort(y_right)
    plt.figure(figsize=(4, 4))
    plt.plot(y_right[order], ty_right[order], "-k")
    plt.xlabel("y on right boundary")
    plt.ylabel("ty")
    plt.title("Right traction (random)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# 13) Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser("Random Cook's membrane dataset (Q8) with random geometry/material/traction fields")
    parser.add_argument("--out", type=str, default="cook_random_dataset_finetune")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--Nx_elem", type=int, default=30)
    parser.add_argument("--Ny_elem", type=int, default=30)
    parser.add_argument("--Lx", type=float, default=48.0)
    parser.add_argument("--geom_seed", type=int, default=0)
    parser.add_argument("--nsteps", type=int, default=1)
    parser.add_argument("--newton_max", type=int, default=30)
    # parser.add_argument("--tol", type=float, default=3e-6)
    parser.add_argument("--tol", type=float, default=3e-8)
    parser.add_argument("--viz_k", type=int, default=0, help="visualize first k samples")
    args = parser.parse_args()

    generate_dataset(
        num_samples=args.num_samples,
        output_dir=args.out,
        Nx_elem=args.Nx_elem,
        Ny_elem=args.Ny_elem,
        Lx=args.Lx,
        geom_seed=args.geom_seed,
        nsteps=args.nsteps,
        newton_max=args.newton_max,
        tol=args.tol,
        visualize_first_k=args.viz_k
    )


if __name__ == "__main__":
    main()
