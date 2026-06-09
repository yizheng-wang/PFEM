# fem_plate_hole_T3.py
import numpy as np
import matplotlib.pyplot as plt

from scipy.fftpack import idct
from scipy.spatial import Delaunay
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import label
from scipy.interpolate import griddata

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

def generate_material_fields_on_nodes(xy, X_grid, Y_grid, E_mean=100.0, E_std=20.0, 
                                     nu_mean=0.3, nu_std=0.05, 
                                     alpha=3.0, tau=6.0, seed=0, plane_stress=True):
    """
    生成 E 和 nu 的高斯随机场，并插值到节点坐标上
    xy: 节点坐标 (nnode, 2)
    X_grid, Y_grid: 原始网格坐标 (Ny, Nx)
    返回: E_nodes, nu_nodes 在每个节点上的值 (nnode,)
    """
    Ny, Nx = X_grid.shape
    
    # 生成两个独立的随机场
    rng = np.random.default_rng(seed)
    seed_E = rng.integers(0, 2**31-1)
    seed_nu = rng.integers(0, 2**31-1)
    
    # 生成归一化的随机场 (均值为0，标准差为1)
    grf_E = GRF(alpha=alpha, tau=tau, s1=Ny, s2=Nx, seed=seed_E)
    grf_nu = GRF(alpha=alpha, tau=tau, s1=Ny, s2=Nx, seed=seed_nu)
    
    # 标准化
    grf_E = (grf_E - grf_E.mean()) / grf_E.std()
    grf_nu = (grf_nu - grf_nu.mean()) / grf_nu.std()
    
    # 应用均值和标准差
    E_field = E_mean + E_std * grf_E
    nu_field = nu_mean + nu_std * grf_nu
    
    # 确保材料参数在物理范围内
    E_field = np.clip(E_field, E_mean - 3*E_std, E_mean + 3*E_std)
    nu_field = np.clip(nu_field, 0.0, 0.49 if plane_stress else 0.5-1e-3)
    
    # 将网格上的场插值到节点坐标上
    # 首先展平网格点
    grid_points = np.column_stack([X_grid.flatten(), Y_grid.flatten()])
    E_flat = E_field.flatten()
    nu_flat = nu_field.flatten()
    
    # 插值到节点坐标
    E_nodes = griddata(grid_points, E_flat, xy, method='linear', fill_value=E_mean)
    nu_nodes = griddata(grid_points, nu_flat, xy, method='linear', fill_value=nu_mean)
    
    return E_nodes, nu_nodes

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

# ============================================================
# 3) 由节点点云 Delaunay -> 三角网格，并过滤"跨孔桥接三角形"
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

def build_tri_mesh_from_grid_mask_with_material(X, Y, solid_node_mask, E_field_grid, nu_field_grid, alpha_factor=2.5):
    """
    X,Y: (Ny,Nx) 网格节点坐标
    solid_node_mask: (Ny,Nx) True=保留节点, False=孔内删掉节点
    E_field_grid, nu_field_grid: (Ny,Nx) 网格上的材料场
    返回: pts, tri, E_nodes, nu_nodes
    """
    Ny, Nx = X.shape
    pts = np.stack([X[solid_node_mask], Y[solid_node_mask]], axis=1)
    
    # 获取节点对应的材料属性
    E_nodes = E_field_grid[solid_node_mask]
    nu_nodes = nu_field_grid[solid_node_mask]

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
    return pts, tri, E_nodes, nu_nodes

def boundary_edges_from_tri(tri):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.ascontiguousarray(edges)  # 关键！

    edges_view = edges.view([('e0', edges.dtype), ('e1', edges.dtype)])
    uniq, cnt = np.unique(edges_view, return_counts=True)
    bnd = uniq[cnt == 1].view(edges.dtype).reshape(-1, 2)
    return bnd

# ============================================================
# 4) T3 单元刚度装配（2D 线弹性 小变形）- 支持每个节点材料属性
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

def assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, 
                               thickness=1.0, plane_stress=True):
    """
    装配刚度矩阵，支持每个节点不同的材料属性
    xy: 节点坐标 (nnode, 2)
    tri: 三角形单元 (nelem, 3)
    E_nodes: 每个节点的弹性模量 (nnode,)
    nu_nodes: 每个节点的泊松比 (nnode,)
    """
    nnode = xy.shape[0]
    ndof = 2 * nnode
    
    rows = []
    cols = []
    vals = []
    
    for elem_idx, (i, j, k) in enumerate(tri):
        # 获取节点坐标
        x1, y1 = xy[i]
        x2, y2 = xy[j]
        x3, y3 = xy[k]
        
        # 三角形面积
        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if A <= 1e-20:
            continue
        
        # 获取节点材料属性并计算单元平均值
        E_avg = (E_nodes[i] + E_nodes[j] + E_nodes[k]) / 3.0
        nu_avg = (nu_nodes[i] + nu_nodes[j] + nu_nodes[k]) / 3.0
        
        # 刚度矩阵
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
    通过"行列清零 + 对角置1 + RHS置值"强制 Dirichlet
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
    # 材料参数（现在是随机场）
    E_mean=100.0, E_std=20.0,
    nu_mean=0.3, nu_std=0.05,
    material_alpha=3.0, material_tau=6.0,
    thickness=1.0, plane_stress=True,
    force_right=1.0,  # 右边总力=1N（向右），自动换算成均布 traction
    tol=1e-8,
    plot=True
):
    # ---- 规则网格节点 ----
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys)  # (Ny,Nx)

    # ---- 生成材料随机场（在完整网格上） ----
    # 先生成材料场
    rng = np.random.default_rng(grf_seed)
    seed_E = rng.integers(0, 2**31-1)
    seed_nu = rng.integers(0, 2**31-1)
    
    # 生成归一化的随机场
    grf_E = GRF(alpha=material_alpha, tau=material_tau, s1=Ny, s2=Nx, seed=seed_E)
    grf_nu = GRF(alpha=material_alpha, tau=material_tau, s1=Ny, s2=Nx, seed=seed_nu)
    
    # 标准化
    grf_E = (grf_E - grf_E.mean()) / grf_E.std()
    grf_nu = (grf_nu - grf_nu.mean()) / grf_nu.std()
    
    # 应用均值和标准差
    E_field_grid = E_mean + E_std * grf_E
    nu_field_grid = nu_mean + nu_std * grf_nu
    
    # 确保材料参数在物理范围内
    E_field_grid = np.clip(E_field_grid, E_mean - 3*E_std, E_mean + 3*E_std)
    nu_field_grid = np.clip(nu_field_grid, 0.0, 0.49 if plane_stress else 0.5-1e-3)

    # ---- 孔 mask（在节点上定义） True=孔内 ----
    if hole_type == "circle":
        hole = hole_mask_circle(X, Y, cx=Lx/2, cy=Ly/2, r=circle_r)
    elif hole_type == "grf_blob":
        hole = hole_mask_grf_blob(X, Y, alpha=grf_alpha, tau=grf_tau, 
                                 seed=grf_seed, hole_frac=hole_frac)
    else:
        raise ValueError("hole_type must be 'circle' or 'grf_blob'")

    solid_node_mask = ~hole  # True=保留节点

    # ---- 网格生成（三角）并获取节点材料属性 ----
    xy, tri, E_nodes, nu_nodes = build_tri_mesh_from_grid_mask_with_material(
        X, Y, solid_node_mask, E_field_grid, nu_field_grid, alpha_factor=alpha_factor
    )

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
    K = assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, 
                                   thickness=thickness, plane_stress=plane_stress)
    ndof = K.shape[0]
    f = np.zeros(ndof)

    # ---- 右边界 traction：按"总力=1N"转均布 traction ----
    traction_x = force_right / thickness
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
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 位移幅值
        umag = np.sqrt(U[:, 0]**2 + U[:, 1]**2)
        ax = axes[0, 0]
        t = ax.tricontourf(xy[:, 0], xy[:, 1], tri, umag, levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title("Displacement magnitude")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # E场在节点上
        ax = axes[0, 1]
        t = ax.tricontourf(xy[:, 0], xy[:, 1], tri, E_nodes, levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title(f"E at nodes (mean={E_nodes.mean():.1f})")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # nu场在节点上
        ax = axes[0, 2]
        t = ax.tricontourf(xy[:, 0], xy[:, 1], tri, nu_nodes, levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title(f"ν at nodes (mean={nu_nodes.mean():.3f})")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 网格
        ax = axes[1, 0]
        ax.triplot(xy[:, 0], xy[:, 1], tri, linewidth=0.3)
        # 用颜色表示E
        scatter = ax.scatter(xy[:, 0], xy[:, 1], c=E_nodes, s=20, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title("Mesh with E at nodes")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 孔形状
        ax = axes[1, 1]
        ax.imshow(hole, extent=[0, Lx, 0, Ly], origin='lower', aspect='auto', cmap='gray')
        ax.set_title("Hole pattern")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 材料场统计
        ax = axes[1, 2]
        ax.hist(E_nodes, bins=30, alpha=0.7, label=f'E: mean={E_nodes.mean():.2f}')
        ax.hist(nu_nodes, bins=30, alpha=0.7, label=f'ν: mean={nu_nodes.mean():.3f}')
        ax.set_title("Material distribution at nodes")
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
        ax.legend()
        
        plt.tight_layout()
        plt.show()
        
        # 打印统计信息
        print(f"Number of nodes: {len(xy)}")
        print(f"Number of elements: {len(tri)}")
        print(f"E statistics - Min: {E_nodes.min():.2f}, Max: {E_nodes.max():.2f}, Mean: {E_nodes.mean():.2f}, Std: {E_nodes.std():.2f}")
        print(f"ν statistics - Min: {nu_nodes.min():.4f}, Max: {nu_nodes.max():.4f}, Mean: {nu_nodes.mean():.4f}, Std: {nu_nodes.std():.4f}")

    return xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole

if __name__ == "__main__":
    # 测试单个样本
    # xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole = solve_plate_with_hole(
    #     Nx=200, Ny=200,
    #     hole_type="grf_blob",
    #     grf_alpha=3.0, grf_tau=6.0, grf_seed=42, hole_frac=0.12,
    #     alpha_factor=2.5,
    #     E_mean=100.0, E_std=20.0,
    #     nu_mean=0.3, nu_std=0.05,
    #     material_alpha=3.0, material_tau=6.0,
    #     force_right=1.0,
    #     plot=True
    # )
    
    # # 生成多个样本
    Nsamples = 3000
    seed0 = 0

    coords, tris, disp2Ds, right_edges_list, left_nodes_list = [], [], [], [], []
    E_nodes_list, nu_nodes_list, hole_masks_list = [], [], []

    for i in range(Nsamples):
        xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole = solve_plate_with_hole(
            Nx=200, Ny=200,
            hole_type="grf_blob",
            grf_alpha=10.0, grf_tau=7.0, grf_seed=seed0+i, hole_frac=0.12,
            alpha_factor=2.5,
            E_mean=100.0, E_std=20.0,
            nu_mean=0.25, nu_std=0.04,
            material_alpha=5.0, material_tau=8.0,
            force_right=1.0,
            plot=False
        )
        
        # 存储数据
        coords.append(xy)
        tris.append(tri.astype(np.int32))
        disp2Ds.append(U)
        right_edges_list.append(right_edges.astype(np.int32))
        left_nodes_list.append(left_nodes.astype(np.int32))
        E_nodes_list.append(E_nodes)
        nu_nodes_list.append(nu_nodes)
        hole_masks_list.append(hole)
        
        print(f"Generated sample {i+1}/{Nsamples}: "
              f"Nodes: {len(xy)}, Elements: {len(tri)}, "
              f"E_mean={E_nodes.mean():.2f}, ν_mean={nu_nodes.mean():.3f}")

    # 保存数据 - 现在是节点形式的材料属性
    np.savez("dataset_with_node_materials.npz",
            coord=np.array(coords, dtype=object),      # 节点坐标 (nnode, 2)
            tri=np.array(tris, dtype=object),          # 三角形单元 (nelem, 3)
            disp2D=np.array(disp2Ds, dtype=object),    # 节点位移 (nnode, 2)
            right_edges=np.array(right_edges_list, dtype=object),
            left_nodes=np.array(left_nodes_list, dtype=object),
            E_node=np.array(E_nodes_list, dtype=object),    # 节点E值 (nnode,)
            nu_node=np.array(nu_nodes_list, dtype=object),  # 节点nu值 (nnode,)
            hole_mask=np.array(hole_masks_list, dtype=object))  # 孔掩码 (Ny, Nx)
    
    print(f"\nDataset saved with {Nsamples} samples")
    print("Data structure:")
    print("  - coord: list of (nnode, 2) node coordinates")
    print("  - tri: list of (nelem, 3) triangle elements")
    print("  - disp2D: list of (nnode, 2) node displacements")
    print("  - E_node: list of (nnode,) Young's modulus at each node")
    print("  - nu_node: list of (nnode,) Poisson's ratio at each node")
    print("  - hole_mask: list of (Ny, Nx) hole masks")