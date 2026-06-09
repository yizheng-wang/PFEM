# fem_plate_hole_T3_with_random_force.py
import numpy as np
import matplotlib.pyplot as plt

from scipy.fftpack import idct
from scipy.spatial import Delaunay
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import label
from scipy.interpolate import griddata

# ============================================================
# 1) GRF: 用 DCT 采样 2D 高斯随机场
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
# 2) 生成1D高斯随机场（用于力边界条件）
# ============================================================
def GRF_1D(alpha, tau, n, seed=None):
    """
    1D Gaussian Random Field via DCT
    """
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    xi = rng.standard_normal(n)
    
    k = np.arange(n)
    coef = tau ** (alpha - 1) * (np.pi ** 2 * k ** 2 + tau ** 2) ** (-alpha / 2)
    
    l = np.sqrt(n) * coef * xi
    l[0] = 0.0
    
    u = idct(l, norm='ortho')
    return u

def generate_random_force_on_boundary(boundary_nodes, xy, 
                                     force_mean=1.0, force_std=0.2,
                                     alpha=3.0, tau=5.0, seed=0):
    """
    在边界节点上生成随机力场
    boundary_nodes: 边界节点索引列表
    xy: 所有节点坐标
    force_mean: 力均值
    force_std: 力标准差
    alpha, tau: GRF参数
    seed: 随机种子
    
    返回:
    force_magnitudes: 每个边界节点的力大小
    force_vectors: 每个边界节点的力向量 (x方向)
    """
    # 获取边界节点的y坐标
    boundary_y = xy[boundary_nodes, 1]
    
    # 对y坐标排序
    sorted_indices = np.argsort(boundary_y)
    sorted_nodes = boundary_nodes[sorted_indices]
    sorted_y = boundary_y[sorted_indices]
    
    # 生成1D随机场
    n_nodes = len(sorted_nodes)
    grf = GRF_1D(alpha=alpha, tau=tau, n=n_nodes, seed=seed)
    
    # 标准化并应用均值和标准差
    grf = (grf - grf.mean()) / grf.std()
    force_magnitudes = force_mean + force_std * grf
    
    # 确保力为正值（向右）
    force_magnitudes = np.maximum(force_magnitudes, 0.1 * force_mean)
    
    # 创建力向量（只有x方向分量）
    force_vectors = np.zeros((len(xy), 2))
    for i, node in enumerate(sorted_nodes):
        force_vectors[node, 0] = force_magnitudes[i]
    
    return force_magnitudes, force_vectors

# ============================================================
# 3) 孔形状生成：circle / grf_blob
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

    in_data = g * x_new_grid * y_new_grid * (1 - x_new_grid) * (1 - y_new_grid)
    in_data = in_data + np.abs(in_data.min()) - 0.5 * in_data.std()
    in_data = np.pad(in_data, ((pad_n1, pad_n1), (pad_n2, pad_n2)), mode='constant', constant_values=1)
    in_data = np.where(in_data >= 0, False, True)

    return in_data

# ============================================================
# 4) 由节点点云 Delaunay -> 三角网格，并过滤"跨孔桥接三角形"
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
    Ny, Nx = X.shape
    pts = np.stack([X[solid_node_mask], Y[solid_node_mask]], axis=1)
    
    E_nodes = E_field_grid[solid_node_mask]
    nu_nodes = nu_field_grid[solid_node_mask]

    dela = Delaunay(pts)
    tri = dela.simplices.copy()

    hx = np.min(np.diff(np.unique(X[0, :])))
    hy = np.min(np.diff(np.unique(Y[:, 0])))
    h = min(hx, hy)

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
    edges = np.ascontiguousarray(edges)

    edges_view = edges.view([('e0', edges.dtype), ('e1', edges.dtype)])
    uniq, cnt = np.unique(edges_view, return_counts=True)
    bnd = uniq[cnt == 1].view(edges.dtype).reshape(-1, 2)
    return bnd

# ============================================================
# 5) T3 单元刚度装配
# ============================================================
def D_matrix(E, nu, plane_stress=True):
    if plane_stress:
        fac = E / (1.0 - nu ** 2)
        D = fac * np.array([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ])
    else:
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = fac * np.array([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]
        ])
    return D

def assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, 
                               thickness=1.0, plane_stress=True):
    nnode = xy.shape[0]
    ndof = 2 * nnode
    
    rows = []
    cols = []
    vals = []
    
    for elem_idx, (i, j, k) in enumerate(tri):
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
                rows.append(dofs[a])
                cols.append(dofs[b])
                vals.append(Ke[a, b])

    K = sparse.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K

# ============================================================
# 6) 施加随机力边界条件
# ============================================================
def apply_random_force_on_boundary(f, xy, tri, boundary_nodes, force_magnitudes, 
                                  thickness=1.0, edge_length_weight=True, lx = 5.0):
    """
    在边界节点上施加随机力
    f: 全局力向量
    xy: 节点坐标
    tri: 三角形单元
    boundary_nodes: 边界节点索引
    force_magnitudes: 每个边界节点的力大小
    thickness: 厚度
    edge_length_weight: 是否根据相邻边长度分配力
    """
    if edge_length_weight:
        # 计算每个边界节点的相邻边长度
        edge_lengths = np.zeros(len(boundary_nodes))
        
        for idx, node in enumerate(boundary_nodes):
            # 找到包含该节点的边界边
            x = xy[:, 0]
            # 获取x坐标接近Lx的节点（假设右边界在x=Lx）
            right_nodes = np.where(np.abs(x - x.max()) < 1e-12)[0]
            
            # 对于右边界节点，计算相邻边长度
            if node in right_nodes:
                # 找到与该节点相邻的边界节点
                connected_nodes = []
                for other_node in right_nodes:
                    if other_node != node:
                        # 检查是否在同一个三角形中
                        if np.any(np.any(tri == node, axis=1) & np.any(tri == other_node, axis=1)):
                            connected_nodes.append(other_node)
                
                if len(connected_nodes) > 0:
                    # 计算到相邻节点的平均距离
                    distances = [np.linalg.norm(xy[node] - xy[other]) for other in connected_nodes]
                    edge_lengths[idx] = np.mean(distances)
                else:
                    edge_lengths[idx] = 1.0
            else:
                edge_lengths[idx] = 1.0
        
        # 根据边长度分配力
        total_length = np.sum(edge_lengths)
        for i, node in enumerate(boundary_nodes):
            weight = edge_lengths[i] / total_length if total_length > 0 else 1.0 / len(boundary_nodes)
            force_x = force_magnitudes[i] * weight * thickness * lx
            f[2*node] += force_x
    else:
        # 均匀分配力
        for i, node in enumerate(boundary_nodes):
            force_x = force_magnitudes[i] * thickness / len(boundary_nodes)
            f[2*node] += force_x
    
    return f

# ============================================================
# 7) Dirichlet 边界条件
# ============================================================
def apply_dirichlet(K, f, fixed_dofs, fixed_values=None):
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
# 8) 主函数：生成孔 + 网格 + FEM 求解 + 可视化
# ============================================================
def solve_plate_with_hole_and_random_force(
    Lx=5.0, Ly=5.0,
    Nx=121, Ny=121,
    hole_type="grf_blob",
    circle_r=0.8,
    grf_alpha=3.0, grf_tau=6.0, grf_seed=0, hole_frac=0.12,
    alpha_factor=2.5,
    # 材料参数
    E_mean=100.0, E_std=20.0,
    nu_mean=0.3, nu_std=0.05,
    material_alpha=3.0, material_tau=6.0,
    # 力边界参数
    force_mean=1.0, force_std=0.2,
    force_alpha=3.0, force_tau=5.0,
    thickness=1.0, plane_stress=True,
    plot=True
):
    # ---- 规则网格节点 ----
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys)

    # ---- 生成材料随机场 ----
    rng = np.random.default_rng(grf_seed)
    seed_E = rng.integers(0, 2**31-1)
    seed_nu = rng.integers(0, 2**31-1)
    
    grf_E = GRF(alpha=material_alpha, tau=material_tau, s1=Ny, s2=Nx, seed=seed_E)
    grf_nu = GRF(alpha=material_alpha, tau=material_tau, s1=Ny, s2=Nx, seed=seed_nu)
    
    grf_E = (grf_E - grf_E.mean()) / grf_E.std()
    grf_nu = (grf_nu - grf_nu.mean()) / grf_nu.std()
    
    E_field_grid = E_mean + E_std * grf_E
    nu_field_grid = nu_mean + nu_std * grf_nu
    
    E_field_grid = np.clip(E_field_grid, E_mean - 3*E_std, E_mean + 3*E_std)
    nu_field_grid = np.clip(nu_field_grid, 0.0, 0.49 if plane_stress else 0.5-1e-3)

    # ---- 孔 mask ----
    if hole_type == "circle":
        hole = hole_mask_circle(X, Y, cx=Lx/2, cy=Ly/2, r=circle_r)
    elif hole_type == "grf_blob":
        hole = hole_mask_grf_blob(X, Y, alpha=grf_alpha, tau=grf_tau, 
                                 seed=grf_seed, hole_frac=hole_frac)
    else:
        raise ValueError("hole_type must be 'circle' or 'grf_blob'")

    solid_node_mask = ~hole

    # ---- 网格生成并获取节点材料属性 ----
    xy, tri, E_nodes, nu_nodes = build_tri_mesh_from_grid_mask_with_material(
        X, Y, solid_node_mask, E_field_grid, nu_field_grid, alpha_factor=alpha_factor
    )

    # ---- 边界边 ----
    bnd_edges = boundary_edges_from_tri(tri)

    # 分类边界
    x = xy[:, 0]
    y = xy[:, 1]
    
    # 左边界节点
    left_nodes = np.where(np.abs(x - 0.0) < 1e-12)[0]
    
    # 右边界节点（用于施加力）
    right_nodes = np.where(np.abs(x - Lx) < 1e-12)[0]
    
    # 右边界边
    right_edges = []
    for (i, j) in bnd_edges:
        if (abs(xy[i, 0] - Lx) < 1e-12) and (abs(xy[j, 0] - Lx) < 1e-12):
            right_edges.append([i, j])
    right_edges = np.array(right_edges, dtype=int)

    # ---- 生成随机力场 ----
    # 使用新的随机种子生成力场
    force_seed = grf_seed + 1000  # 与材料场使用不同的种子
    force_magnitudes, force_vectors = generate_random_force_on_boundary(
        right_nodes, xy, 
        force_mean=force_mean, force_std=force_std,
        alpha=force_alpha, tau=force_tau, seed=force_seed
    )
    
    # 记录边界节点信息和力
    boundary_info = {
        'node_indices': right_nodes,
        'coordinates': xy[right_nodes],
        'force_magnitudes': force_magnitudes,
        'force_vectors': force_vectors[right_nodes]
    }

    # ---- 装配刚度矩阵 ----
    K = assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, 
                                   thickness=thickness, plane_stress=plane_stress)
    ndof = K.shape[0]
    f = np.zeros(ndof)

    # ---- 施加随机力边界条件 ----
    f = apply_random_force_on_boundary(f, xy, tri, right_nodes, force_magnitudes, 
                                      thickness=thickness, edge_length_weight=True)

    # ---- 左边固支 ----
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]
    fixed_dofs = np.array(fixed_dofs, dtype=int)

    Kbc, fbc = apply_dirichlet(K, f, fixed_dofs)

    # ---- 求解 ----
    u = spsolve(Kbc, fbc)
    U = u.reshape(-1, 2)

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
        
        # E场
        ax = axes[0, 1]
        t = ax.tricontourf(xy[:, 0], xy[:, 1], tri, E_nodes, levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title(f"E at nodes (mean={E_nodes.mean():.1f})")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 力分布
        ax = axes[0, 2]
        force_x = force_vectors[:, 0]
        # 只显示有非零力的节点
        force_mask = force_x != 0
        if np.any(force_mask):
            scatter = ax.scatter(xy[force_mask, 0], xy[force_mask, 1], 
                                c=force_x[force_mask], s=50, cmap='hot', alpha=0.8)
            plt.colorbar(scatter, ax=ax)
            ax.set_title(f"Force distribution (mean={force_magnitudes.mean():.3f})")
        else:
            ax.set_title("No force applied")
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 网格
        ax = axes[1, 0]
        ax.triplot(xy[:, 0], xy[:, 1], tri, linewidth=0.3)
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
        
        # 力分布统计
        ax = axes[1, 2]
        ax.hist(force_magnitudes, bins=30, alpha=0.7, color='red', edgecolor='black')
        ax.set_title(f"Force distribution\nMean: {force_magnitudes.mean():.3f}, Std: {force_magnitudes.std():.3f}")
        ax.set_xlabel("Force magnitude")
        ax.set_ylabel("Frequency")
        
        plt.tight_layout()
        plt.show()
        
        # 打印统计信息
        print(f"Number of nodes: {len(xy)}")
        print(f"Number of elements: {len(tri)}")
        print(f"E statistics - Min: {E_nodes.min():.2f}, Max: {E_nodes.max():.2f}, Mean: {E_nodes.mean():.2f}, Std: {E_nodes.std():.2f}")
        print(f"ν statistics - Min: {nu_nodes.min():.4f}, Max: {nu_nodes.max():.4f}, Mean: {nu_nodes.mean():.4f}, Std: {nu_nodes.std():.4f}")
        print(f"Force statistics - Min: {force_magnitudes.min():.4f}, Max: {force_magnitudes.max():.4f}, Mean: {force_magnitudes.mean():.4f}, Std: {force_magnitudes.std():.4f}")
        print(f"Number of boundary nodes with force: {len(right_nodes)}")

    return xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole, boundary_info

if __name__ == "__main__":
    # 测试单个样本
    xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole, boundary_info = solve_plate_with_hole_and_random_force(
        Nx=200, Ny=200,
        hole_type="grf_blob",
        grf_alpha=3.0, grf_tau=6.0, grf_seed=42, hole_frac=0.12,
        alpha_factor=2.5,
        E_mean=100.0, E_std=20.0,
        nu_mean=0.3, nu_std=0.05,
        material_alpha=3.0, material_tau=6.0,
        force_mean=1.0, force_std=0.2,
        force_alpha=3.0, force_tau=5.0,
        plot=True
    )
    
    # 生成多个样本（需要时取消注释）
    Nsamples = 1000
    seed0 = 0

    coords, tris, disp2Ds = [], [], []
    right_edges_list, left_nodes_list = [], []
    E_nodes_list, nu_nodes_list = [], []
    hole_masks_list = []
    boundary_info_list = []  # 存储边界信息

    for i in range(Nsamples):
        xy, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole, boundary_info = solve_plate_with_hole_and_random_force(
            Nx=200, Ny=200,
            hole_type="grf_blob",
            grf_alpha=10.0, grf_tau=7.0, grf_seed=seed0+i, hole_frac=0.12,
            alpha_factor=2.5,
            E_mean=100.0, E_std=20.0,
            nu_mean=0.25, nu_std=0.04,
            material_alpha=5.0, material_tau=8.0,
            force_mean=1.0, force_std=0.2,
            force_alpha=3.0, force_tau=5.0,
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
        boundary_info_list.append(boundary_info)  # 存储边界信息
        
        print(f"Generated sample {i+1}/{Nsamples}: "
              f"Nodes: {len(xy)}, Elements: {len(tri)}, "
              f"E_mean={E_nodes.mean():.2f}, ν_mean={nu_nodes.mean():.3f}, "
              f"Force_mean={boundary_info['force_magnitudes'].mean():.3f}")

    # 保存数据 - 包括边界力信息
    np.savez("dataset_with_node_materials_and_random_force.npz",
            coord=np.array(coords, dtype=object),      # 节点坐标 (nnode, 2)
            tri=np.array(tris, dtype=object),          # 三角形单元 (nelem, 3)
            disp2D=np.array(disp2Ds, dtype=object),    # 节点位移 (nnode, 2)
            right_edges=np.array(right_edges_list, dtype=object),
            left_nodes=np.array(left_nodes_list, dtype=object),
            E_node=np.array(E_nodes_list, dtype=object),    # 节点E值 (nnode,)
            nu_node=np.array(nu_nodes_list, dtype=object),  # 节点nu值 (nnode,)
            hole_mask=np.array(hole_masks_list, dtype=object),  # 孔掩码 (Ny, Nx)
            boundary_info=np.array(boundary_info_list, dtype=object))  # 边界信息
    
    print(f"\nDataset saved with {Nsamples} samples")
    print("Data structure:")
    print("  - coord: list of (nnode, 2) node coordinates")
    print("  - tri: list of (nelem, 3) triangle elements")
    print("  - disp2D: list of (nnode, 2) node displacements")
    print("  - E_node: list of (nnode,) Young's modulus at each node")
    print("  - nu_node: list of (nnode,) Poisson's ratio at each node")
    print("  - hole_mask: list of (Ny, Nx) hole masks")
    print("  - boundary_info: list of dictionaries containing:")
    print("      * node_indices: indices of boundary nodes")
    print("      * coordinates: coordinates of boundary nodes (nbnd, 2)")
    print("      * force_magnitudes: force magnitudes at boundary nodes (nbnd,)")
    print("      * force_vectors: force vectors at boundary nodes (nbnd, 2)")