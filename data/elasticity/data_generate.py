# fem_plate_hole_T3.py
import numpy as np
import matplotlib.pyplot as plt

from scipy.fftpack import idct
from scipy.spatial import Delaunay
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import label

# ============================================================
# 1) GRF: 用 DCT 采样 2D 高斯随机场（和你上面一致）
# ============================================================
def GRF(alpha, tau, s1, s2=None, seed=None):
    """
    2D Gaussian Random Field via DCT (supports rectangular grids).
    If s2 is None, use square grid (s1 x s1).
    """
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


# ============================================================
# 2) 孔形状生成：circle / grf_blob
# ============================================================
def hole_mask_circle(X, Y, cx, cy, r):
    return (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2


def hole_mask_grf_blob(X, Y, alpha=3.0, tau=5.0, seed=0, hole_frac=0.12, br=0.5, Lx=5.0):
    Ny, Nx = X.shape
    pad_n1 = Ny // 5
    pad_n2 = Nx // 5
    Ny, Nx = X.shape
    g = GRF(alpha=alpha, tau=tau, s1=Ny- 2 * pad_n1, s2=Nx- 2 * pad_n2, seed=seed)

    x_new_grid, y_new_grid = np.meshgrid(np.linspace(0, 1, Nx - 2 * pad_n1 + 1)[1:], np.linspace(0, 1, Ny - 2 * pad_n2 + 1)[1:], indexing='ij')

    in_data = g * x_new_grid * y_new_grid * (1 - x_new_grid) * (1 - y_new_grid) # 用来满足边界
    in_data = in_data + np.abs(in_data.min()) - 0.5 * in_data.std()
    in_data = np.pad(in_data, ((pad_n1, pad_n1), (pad_n2, pad_n2)), mode='constant', constant_values=1)
    in_data = np.where(in_data >= 0, False, True)

    return in_data

def hole_mask_grf_multi_keep_solid_connected(
    X, Y,
    alpha=3.0, tau=6.0, seed=0,
    hole_frac=0.12,
    Lx=5.0, Ly=5.0,
    br=0.5,        # 右边禁孔带（受力边界）
    bm=0.25,       # 其它边界保护带（左/上/下）
    max_tries=50
):
    """
    多孔，但保证 solid = ~hole 只有 1 个连通域（材料不被切成几块）。
    逻辑：rejection sampling + 边界保护带
    """
    Ny, Nx = X.shape

    # 允许出现孔的区域：远离边界（尤其右边 br）
    allowed = (
        (X >= bm) & (X <= Lx - br) &
        (Y >= bm) & (Y <= Ly - bm)
    )

    # 用 seed 做可复现的“多次尝试”
    rng = np.random.default_rng(seed)

    for _ in range(max_tries):
        # 每次尝试用一个新 seed（但整体可复现）
        s_try = int(rng.integers(0, 2**31 - 1))
        g = GRF(alpha=alpha, tau=tau, s1=Ny, s2=Nx, seed=s_try)

        thr = np.quantile(g[allowed], hole_frac)
        hole = (g <= thr) & allowed

        solid = ~hole

        lab, ncomp = label(solid.astype(np.int32))
        if ncomp == 1:
            return hole

    # 兜底：如果一直失败（通常 hole_frac 太大或保护带太宽）
    # 返回最后一次（不保证连通），同时建议你调小 hole_frac 或增大 alpha/tau
    return hole


# ============================================================
# 3) 由节点点云 Delaunay -> 三角网格，并过滤“跨孔桥接三角形”
#    过滤准则：circumradius < alpha_factor * h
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


def build_tri_mesh_from_grid_mask(X, Y, solid_node_mask, alpha_factor=2.5):
    """
    X,Y: (Ny,Nx) 网格节点坐标
    solid_node_mask: (Ny,Nx) True=保留节点, False=孔内删掉节点
    """
    Ny, Nx = X.shape
    pts = np.stack([X[solid_node_mask], Y[solid_node_mask]], axis=1)

    # Delaunay
    dela = Delaunay(pts)
    tri = dela.simplices.copy()

    # 估计网格间距 h
    hx = np.min(np.diff(np.unique(X[0, :])))
    hy = np.min(np.diff(np.unique(Y[:, 0])))
    h = min(hx, hy)

    # 过滤桥接三角形
    keep = np.ones(tri.shape[0], dtype=bool)
    for t in range(tri.shape[0]):
        i, j, k = tri[t]
        R = triangle_circumradius(pts[i], pts[j], pts[k])
        if not np.isfinite(R) or (R > alpha_factor * h):
            keep[t] = False

    tri = tri[keep]
    return pts, tri


def boundary_edges_from_tri(tri):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.ascontiguousarray(edges)  # 关键！

    edges_view = edges.view([('e0', edges.dtype), ('e1', edges.dtype)])
    uniq, cnt = np.unique(edges_view, return_counts=True)
    bnd = uniq[cnt == 1].view(edges.dtype).reshape(-1, 2)
    return bnd


# ============================================================
# 4) T3 单元刚度装配（2D 线弹性 小变形）
# ============================================================
def D_matrix(E, nu, plane_stress=True):
    if plane_stress:
        fac = E / (1.0 - nu ** 2)
        D = fac * np.array([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ])
    else:  # plane strain
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = fac * np.array([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]
        ])
    return D


def assemble_K_T3(xy, tri, E=210e9, nu=0.3, thickness=1.0, plane_stress=True):
    nnode = xy.shape[0]
    ndof = 2 * nnode
    D = D_matrix(E, nu, plane_stress=plane_stress)

    rows = []
    cols = []
    vals = []

    for (i, j, k) in tri:
        x1, y1 = xy[i]
        x2, y2 = xy[j]
        x3, y3 = xy[k]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if A <= 1e-20:
            continue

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

        Ke = thickness * A * (B.T @ D @ B)  # 6x6

        dofs = np.array([2*i, 2*i+1, 2*j, 2*j+1, 2*k, 2*k+1], dtype=int)
        for a in range(6):
            for b in range(6):
                rows.append(dofs[a])
                cols.append(dofs[b])
                vals.append(Ke[a, b])

    K = sparse.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K


# ============================================================
# 5) Neumann 边界：右边界均布 traction -> 等效结点力
# ============================================================
def add_traction_on_edges(f, xy, edges, traction=(1.0, 0.0), thickness=1.0):
    tx, ty = traction
    for (i, j) in edges:
        xi, yi = xy[i]
        xj, yj = xy[j]
        L = np.sqrt((xj - xi) ** 2 + (yj - yi) ** 2)
        # 线单元上均布面力 -> 端点各一半
        fi = 0.5 * L * thickness * np.array([tx, ty])
        fj = 0.5 * L * thickness * np.array([tx, ty])
        f[2*i:2*i+2] += fi
        f[2*j:2*j+2] += fj
    return f


# ============================================================
# 6) Dirichlet：固支（左边界 u=v=0）
# ============================================================
def apply_dirichlet(K, f, fixed_dofs, fixed_values=None):
    """
    通过“行列清零 + 对角置1 + RHS置值”强制 Dirichlet
    """
    if fixed_values is None:
        fixed_values = np.zeros(len(fixed_dofs))

    K = K.tolil()
    for dof, val in zip(fixed_dofs, fixed_values):
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0
        f[dof] = val
    return K.tocsr(), f


# ============================================================
# 7) 主函数：生成孔 + 网格 + FEM 求解 + 可视化
# ============================================================
def solve_plate_with_hole(
    Lx=5.0, Ly=5.0,
    Nx=121, Ny=121,
    hole_type="grf_blob",         # "circle" or "grf_blob"
    circle_r=0.8,
    grf_alpha=3.0, grf_tau=6.0, grf_seed=0, hole_frac=0.12,
    alpha_factor=2.5,
    E=210e9, nu=0.3, thickness=1.0, plane_stress=True,
    force_right=1.0,  # 右边总力=1N（向右），自动换算成均布 traction
    tol=1e-8,
    plot=True
):
    # ---- 规则网格节点 ----
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys)  # (Ny,Nx)

    # ---- 孔 mask（在节点上定义） True=孔内 ----
    if hole_type == "circle":
        hole = hole_mask_circle(X, Y, cx=Lx/2, cy=Ly/2, r=circle_r)
    elif hole_type == "grf_blob":
       hole = hole_mask_grf_blob(X, Y, alpha=grf_alpha, tau=grf_tau, seed=grf_seed, hole_frac=hole_frac)
        # hole = hole_mask_grf_multi_keep_solid_connected(
        #     X, Y,
        #     alpha=grf_alpha, tau=grf_tau, seed=grf_seed,
        #     hole_frac=hole_frac,
        #     Lx=Lx, Ly=Ly,
        #     br=0.5,   # 右边受力边界保护
        #     bm=0.25,  # 左/上/下保护（也能显著减少“材料断开”）
        #     max_tries=50
        # )
    else:
        raise ValueError("hole_type must be 'circle' or 'grf_blob'")

    solid_node_mask = ~hole  # True=保留节点

    # ---- 网格生成（三角） ----
    xy, tri = build_tri_mesh_from_grid_mask(X, Y, solid_node_mask, alpha_factor=alpha_factor)

    # ---- 边界边 ----
    bnd_edges = boundary_edges_from_tri(tri)

    # 分类：左边界 / 右边界
    x = xy[:, 0]
    left_nodes = np.where(np.abs(x - 0.0) < 1e-12)[0]

    # 右边界边：两端点 x ~ Lx
    right_edges = []
    for (i, j) in bnd_edges:
        if (abs(xy[i, 0] - Lx) < 1e-12) and (abs(xy[j, 0] - Lx) < 1e-12):
            right_edges.append([i, j])
    right_edges = np.array(right_edges, dtype=int)

    # ---- 装配 ----
    K = assemble_K_T3(xy, tri, E=E, nu=nu, thickness=thickness, plane_stress=plane_stress)
    ndof = K.shape[0]
    f = np.zeros(ndof)

    # ---- 右边界 traction：按“总力=1N”转均布 traction ----
    # 2D plane stress 常用：总力 = traction * (边界长度) * thickness
    traction_x = force_right / (thickness)
    f = add_traction_on_edges(f, xy, right_edges, traction=(traction_x, 0.0), thickness=thickness)

    # ---- 左边固支 ----
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]
    fixed_dofs = np.array(fixed_dofs, dtype=int)

    Kbc, fbc = apply_dirichlet(K, f, fixed_dofs)

    # ---- 求解 ----
    u = spsolve(Kbc, fbc)  # (2*nnode,)
    U = u.reshape(-1, 2)   # (nnode,2)

    if plot:
        umag = np.sqrt(U[:, 0]**2 + U[:, 1]**2)

        plt.figure(figsize=(6, 5))
        plt.tricontourf(xy[:, 0], xy[:, 1], tri, umag, levels=30)
        plt.colorbar(label="|u|")
        plt.gca().set_aspect("equal", "box")
        plt.title(f"T3 FEM displacement magnitude (hole_type={hole_type})")
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(6, 5))
        plt.triplot(xy[:, 0], xy[:, 1], tri, linewidth=0.3)
        plt.gca().set_aspect("equal", "box")
        plt.title("Triangular mesh (after alpha filtering)")
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.show()

    return xy, tri, U, right_edges, left_nodes


if __name__ == "__main__":
    # 例1：随机孔（GRF）
    # solve_plate_with_hole(
    #     Nx=121, Ny=121,
    #     hole_type="grf_blob",
    #     grf_alpha=3.0, grf_tau=6.0, grf_seed=3, hole_frac=0.12,
    #     alpha_factor=2.5,
    #     E=210, nu=0.3,
    #     force_right=1.0,
    #     plot=True
    # )

    Nsamples = 1300
    seed0 = 0

    coords, tris, disp2Ds, right_edges_list, left_nodes_list = [], [], [], [], []

    for i in range(Nsamples):
        xy, tri, U, right_edges, left_nodes = solve_plate_with_hole(
            Nx=200, Ny=200,
            hole_type="grf_blob",
            grf_alpha=10.0, grf_tau=7.0, grf_seed=seed0+i, hole_frac=0.12,
            alpha_factor=2.5,
            E=100, nu=0.25,        
            force_right=1.0,
            plot=False              
        )
        coords.append(xy)
        tris.append(tri.astype(np.int32))
        disp2Ds.append(U)
        right_edges_list.append(right_edges.astype(np.int32))
        left_nodes_list.append(left_nodes.astype(np.int32))
        print(f"Saved {i}/{Nsamples}")

    np.savez("dataset.npz",
            coord=np.array(coords, dtype=object),
            tri=np.array(tris, dtype=object),
            disp2D=np.array(disp2Ds, dtype=object),
            right_edges=np.array(right_edges_list, dtype=object),
            left_nodes=np.array(left_nodes_list, dtype=object))

