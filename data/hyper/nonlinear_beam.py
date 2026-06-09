import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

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
    # dN_dxi[a,0]=dN/dxi, dN_dxi[a,1]=dN/deta
    return N, dN_dxi

# -------------------------
# Grid generator: structured Q4
# -------------------------
def generate_grid_Q4(Lx, Ly, Nx, Ny):
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.vstack([X.ravel(), Y.ravel()]).T  # (Nn,2)

    elements = []
    for j in range(Ny - 1):
        for i in range(Nx - 1):
            n1 = j * Nx + i
            n2 = n1 + 1
            n3 = (j + 1) * Nx + i + 1
            n4 = (j + 1) * Nx + i
            elements.append([n1, n2, n3, n4])
    return nodes, np.array(elements, dtype=int)

# -------------------------
# Compressible Neo-Hookean (Total Lagrangian): P and A = dP/dF
# W = mu/2 (F:F - 2 - 2 lnJ) + lam/2 (lnJ)^2                        这是二维的能量密度
# P = mu(F - F^{-T}) + lam lnJ F^{-T}
# A_{iJkL} = dP_{iJ}/dF_{kL}
# -------------------------
def neo_hookean_PK1_and_tangent(F, mu, lam):
    Finv = np.linalg.inv(F)
    FinvT = Finv.T
    J = np.linalg.det(F)
    if J <= 0:
        raise ValueError(f"Nonphysical J={J} (det(F) <= 0). Try smaller load steps / better initial guess.")

    lnJ = np.log(J)

    P = mu * (F - FinvT) + lam * lnJ * FinvT

    # Tangent: A_{iJkL}
    # A = mu * δ_{ik}δ_{JL} + (mu - lam lnJ) * FinvT_{iL} FinvT_{kJ} + lam * FinvT_{kL} FinvT_{iJ}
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
# Element routine (Q4, TL formulation)
# returns ke (8x8), fe_int (8,)
# -------------------------
def element_K_and_fint_TL(Xe, ue, mu, lam):
    # 2x2 Gauss
    g = 1.0 / np.sqrt(3.0)
    gauss = [(-g, -g), (g, -g), (g, g), (-g, g)]
    w = 1.0

    ke = np.zeros((8, 8), dtype=float)
    fe = np.zeros(8, dtype=float)

    # current positions
    xe = Xe + ue.reshape(4, 2)

    for (xi, eta) in gauss:
        N, dN_dxi = shape_Q4(xi, eta)

        # Reference mapping Jacobian J0 = dX/dxi
        J0 = np.zeros((2, 2), dtype=float)
        for a in range(4):
            # J0[:,0] = sum X_a * dN/dxi, J0[:,1] = sum X_a * dN/deta
            J0[0, 0] += Xe[a, 0] * dN_dxi[a, 0]
            J0[1, 0] += Xe[a, 1] * dN_dxi[a, 0]
            J0[0, 1] += Xe[a, 0] * dN_dxi[a, 1]
            J0[1, 1] += Xe[a, 1] * dN_dxi[a, 1]

        detJ0 = np.linalg.det(J0)
        if detJ0 <= 0:
            raise ValueError("Reference element has non-positive det(J0). Check mesh orientation.")

        invJ0 = np.linalg.inv(J0)

        # Gradients wrt reference coordinates: dN/dX = dN/dxi * invJ0
        # (4,2) = (4,2) @ (2,2)
        dN_dX = dN_dxi @ invJ0

        # Deformation gradient: F = sum_a x_a ⊗ Grad(N_a)
        # F_{iJ} = sum_a x_{a,i} * dN_a/dX_J
        F = np.zeros((2, 2), dtype=float)
        for a in range(4):
            F[0, 0] += xe[a, 0] * dN_dX[a, 0]
            F[0, 1] += xe[a, 0] * dN_dX[a, 1]
            F[1, 0] += xe[a, 1] * dN_dX[a, 0]
            F[1, 1] += xe[a, 1] * dN_dX[a, 1]

        P, A = neo_hookean_PK1_and_tangent(F, mu, lam)

        # Internal force: f_a,i += ∫ P_{iJ} dN_a/dX_J dV0
        for a in range(4):
            gNa = dN_dX[a]  # (2,)
            fi = P @ gNa    # (2,)
            fe[2*a:2*a+2] += fi * (w * detJ0)

        # Tangent: K_{ai,bk} += ∫ (dN_a/dX_J) A_{iJkL} (dN_b/dX_L) dV0
        for a in range(4):
            for b in range(4):
                gNa = dN_dX[a]  # J
                gNb = dN_dX[b]  # L
                # build 2x2 block Kab (for dofs i,k)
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
# External traction on right boundary (reference edge)
# For structured mesh: right edges are element local edge (n2->n3) in ordering [n1,n2,n3,n4]
# Use 2-pt Gauss on edge, distribute to the two edge nodes (n2,n3)
# -------------------------
def assemble_traction_right(nodes, elements, Lx, tx, ty):
    n_nodes = nodes.shape[0]
    Fext = np.zeros(2 * n_nodes, dtype=float)

    # 1D Gauss (2-pt)
    g = 1.0 / np.sqrt(3.0)
    gps = [-g, g]
    ws = [1.0, 1.0]

    # Find boundary edges at x=Lx
    tol = 1e-12
    for e in elements:
        Xe = nodes[e]  # (4,2)
        # local right edge nodes are (n2, n3) -> indices 1 and 2
        x2, x3 = Xe[1, 0], Xe[2, 0] # 左下，右下，右上，左上
        if abs(x2 - Lx) < tol and abs(x3 - Lx) < tol:
            # edge endpoints in reference config 
            X2 = Xe[1]
            X3 = Xe[2]
            edge_len = np.linalg.norm(X3 - X2)

            # On right edge of Q4: xi=+1, eta in [-1,1]
            for (eta, w1d) in zip(gps, ws):
                xi = 1.0
                N, _ = shape_Q4(xi, eta)
                # traction vector (reference)
                t = np.array([tx, ty], dtype=float)

                # line Jacobian = |dX/deta| along edge = edge_len/2
                Jedge = edge_len / 2.0
                # distribute to all 4 nodes using N (only nodes 2&3 nonzero ideally, but we keep general)
                for a in range(4):
                    fa = N[a] * t * (w1d * Jedge)
                    A = e[a]
                    Fext[2*A:2*A+2] += fa
    return Fext

# -------------------------
# Apply Dirichlet BC by elimination
# fixed_dofs: list/array of dof indices
# -------------------------
def apply_dirichlet(K, R, fixed_dofs):
    fixed_dofs = np.array(sorted(set(fixed_dofs)), dtype=int)
    all_dofs = np.arange(K.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed_dofs)

    Kff = K[free][:, free]
    Rf = R[free]
    return free, Kff, Rf

# -------------------------
# Nonlinear solver (Newton)
# -------------------------
def solve_hyperelastic_TL(nodes, elements, E, nu, Lx,
                          tx=1e3, ty=0.0,
                          nsteps=10, newton_max=25, tol=1e-8):
    # Lamé params
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    n_nodes = nodes.shape[0]
    ndof = 2 * n_nodes
    u = np.zeros(ndof, dtype=float)

    # Dirichlet: left edge fixed (u=v=0)
    tolx = 1e-12
    left_nodes = np.where(np.abs(nodes[:, 0]) < tolx)[0]
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]

    # Load stepping
    Fext_full = assemble_traction_right(nodes, elements, Lx, tx, ty)

    for step in range(1, nsteps + 1): # 加载步长
        alpha = step / nsteps
        Fext = alpha * Fext_full 

        for it in range(1, newton_max + 1):
            # Assemble global K and fint
            rows, cols, vals = [], [], []
            fint = np.zeros(ndof, dtype=float)

            for e in elements:
                Xe = nodes[e]              # (4,2)
                ue = u.reshape(n_nodes, 2)[e].reshape(-1)  # (8,)
                ke, fe_int = element_K_and_fint_TL(Xe, ue, mu, lam)

                # assemble
                edofs = []
                for a in e:
                    edofs += [2*a, 2*a+1]
                for i_local, I in enumerate(edofs):
                    fint[I] += fe_int[i_local]
                    for j_local, J in enumerate(edofs):
                        rows.append(I)
                        cols.append(J)
                        vals.append(ke[i_local, j_local])

            K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()

            # Residual: R = fint - fext
            R = fint - Fext

            # Convergence check (use free dofs residual)
            free, Kff, Rf = apply_dirichlet(K, R, fixed_dofs) # 获得自由节点，刚度矩阵，残差
            res_norm = np.linalg.norm(Rf)
            if res_norm < tol:
                print(f"[step {step}/{nsteps}] converged in {it-1} iters, ||R||={res_norm:.3e}")
                break

            # Newton update: Kff * du = -Rf  牛拉迭代
            du_free = spsolve(Kff, -Rf)
            u[free] += du_free

            if it == newton_max:
                print(f"[step {step}/{nsteps}] NOT converged, last ||R||={res_norm:.3e}")

    return u.reshape(n_nodes, 2)

# -------------------------
# Visualization
# -------------------------
def plot_deformation(nodes, u, scale=1.0, title="Deformation"):
    x = nodes[:, 0]
    y = nodes[:, 1]
    umag = np.sqrt(u[:, 0]**2 + u[:, 1]**2)

    xd = x + scale * u[:, 0]
    yd = y + scale * u[:, 1]

    plt.figure(figsize=(6, 5))
    sc = plt.scatter(xd, yd, c=umag, s=12)
    plt.colorbar(sc, label="|u|")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title(title + f" (scale={scale})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.show()

# -------------------------
# Main
# -------------------------
def main():
    # Material
    E = 1000.0
    nu = 0.3

    # Mesh
    Lx, Ly = 4.0, 1.0
    Nx, Ny = 51, 51  # finer than 10x10 is better for traction
    nodes, elements = generate_grid_Q4(Lx, Ly, Nx, Ny)

    # Traction (reference)
    tx, ty = 0.0, -5.0

    # Solve
    u = solve_hyperelastic_TL(
        nodes, elements, E, nu, Lx,
        tx=tx, ty=ty,
        nsteps=1, newton_max=30, tol=1e-7
    )

    # Visualize
    plot_deformation(nodes, u, scale=1.0, title="Neo-Hookean TL FEM")
    plot_deformation(nodes, u, scale=5.0, title="Neo-Hookean TL FEM")

if __name__ == "__main__":
    main()
