# fem_plate_hole_T3_fixed_geometry_random_force_2D.py
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import Delaunay
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.fftpack import idct

# ============================================================
# 1) 生成1D高斯随机场（用于力边界条件）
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

def generate_random_force_on_boundary_2D(boundary_nodes, xy, 
                                        force_mean_x=1.0, force_std_x=0.2,
                                        force_mean_y=0.0, force_std_y=0.1,
                                        alpha=3.0, tau=5.0, seed=0):
    """
    在边界节点上生成2D随机力场（x和y方向都随机）
    boundary_nodes: 边界节点索引列表
    xy: 所有节点坐标
    force_mean_x, force_std_x: x方向力的均值和标准差
    force_mean_y, force_std_y: y方向力的均值和标准差
    alpha, tau: GRF参数
    seed: 随机种子
    
    返回:
    force_magnitudes_x: 每个边界节点的x方向力大小
    force_magnitudes_y: 每个边界节点的y方向力大小
    force_vectors: 每个边界节点的力向量 (x和y方向)
    """
    # 获取边界节点的y坐标
    boundary_y = xy[boundary_nodes, 1]
    
    # 对y坐标排序
    sorted_indices = np.argsort(boundary_y)
    sorted_nodes = boundary_nodes[sorted_indices]
    
    # 生成两个独立的1D随机场（x和y方向）
    n_nodes = len(sorted_nodes)
    
    # x方向随机场
    grf_x = GRF_1D(alpha=alpha, tau=tau, n=n_nodes, seed=seed)
    grf_x = (grf_x - grf_x.mean()) / grf_x.std()
    force_magnitudes_x = force_mean_x + force_std_x * grf_x
    # 确保x方向力为正值（向右）
    force_magnitudes_x = np.maximum(force_magnitudes_x, 0.1 * force_mean_x)
    
    # y方向随机场（使用不同的种子）
    grf_y = GRF_1D(alpha=alpha, tau=tau, n=n_nodes, seed=seed+1000)
    grf_y = (grf_y - grf_y.mean()) / grf_y.std()
    force_magnitudes_y = force_mean_y + force_std_y * grf_y
    
    # 创建力向量（x和y方向分量）
    force_vectors = np.zeros((len(xy), 2))
    for i, node in enumerate(sorted_nodes):
        force_vectors[node, 0] = force_magnitudes_x[i]
        force_vectors[node, 1] = force_magnitudes_y[i]
    
    return force_magnitudes_x, force_magnitudes_y, force_vectors

# ============================================================
# 2) 固定孔形状：圆形孔
# ============================================================
def create_circular_hole(Lx=5.0, Ly=5.0, Nx=121, Ny=121, hole_radius=0.8):
    """
    创建固定几何形状：带圆形孔的板
    """
    # 规则网格节点
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys)
    
    # 创建圆形孔
    cx, cy = Lx/2, Ly/2
    hole = (X - cx) ** 2 + (Y - cy) ** 2 <= hole_radius ** 2
    solid_node_mask = ~hole
    
    # 提取实体节点
    pts = np.stack([X[solid_node_mask], Y[solid_node_mask]], axis=1)
    
    return pts, X, Y, hole, solid_node_mask

# ============================================================
# 3) 构建三角形网格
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

def build_tri_mesh_from_points(pts, X, Y, alpha_factor=2.5):
    """
    从点集构建三角形网格
    """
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
    return tri

def boundary_edges_from_tri(tri):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.ascontiguousarray(edges)

    edges_view = edges.view([('e0', edges.dtype), ('e1', edges.dtype)])
    uniq, cnt = np.unique(edges_view, return_counts=True)
    bnd = uniq[cnt == 1].view(edges.dtype).reshape(-1, 2)
    return bnd

# ============================================================
# 4) T3 单元刚度装配（常数材料）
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

def assemble_K_T3_constant_material(xy, tri, E_constant=100.0, nu_constant=0.25, 
                                   thickness=1.0, plane_stress=True):
    """
    装配刚度矩阵，使用常数材料属性
    """
    nnode = xy.shape[0]
    ndof = 2 * nnode
    
    rows = []
    cols = []
    vals = []
    
    # 常数D矩阵（对于所有单元相同）
    D = D_matrix(E_constant, nu_constant, plane_stress=plane_stress)
    
    for elem_idx, (i, j, k) in enumerate(tri):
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
# 5) 施加2D随机力边界条件
# ============================================================
def apply_random_force_on_boundary_2D(f, xy, tri, boundary_nodes, 
                                     force_magnitudes_x, force_magnitudes_y,
                                     thickness=1.0, edge_length_weight=True, Lx=5.0):
    """
    在边界节点上施加2D随机力（x和y方向）
    f: 全局力向量
    xy: 节点坐标
    tri: 三角形单元
    boundary_nodes: 边界节点索引
    force_magnitudes_x: 每个边界节点的x方向力大小
    force_magnitudes_y: 每个边界节点的y方向力大小
    thickness: 厚度
    edge_length_weight: 是否根据相邻边长度分配力
    """
    if edge_length_weight:
        # 计算每个边界节点的相邻边长度
        edge_lengths = np.zeros(len(boundary_nodes))
        
        for idx, node in enumerate(boundary_nodes):
            # 找到与该节点相邻的边界节点
            connected_nodes = []
            for other_node in boundary_nodes:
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
        
        # 根据边长度分配力
        total_length = np.sum(edge_lengths)
        for i, node in enumerate(boundary_nodes):
            weight = edge_lengths[i] / total_length if total_length > 0 else 1.0 / len(boundary_nodes)
            force_x = force_magnitudes_x[i] * weight * thickness * Lx
            force_y = force_magnitudes_y[i] * weight * thickness * Lx
            f[2*node] += force_x
            f[2*node+1] += force_y
    else:
        # 均匀分配力
        for i, node in enumerate(boundary_nodes):
            force_x = force_magnitudes_x[i] * thickness / len(boundary_nodes)
            force_y = force_magnitudes_y[i] * thickness / len(boundary_nodes)
            f[2*node] += force_x
            f[2*node+1] += force_y
    
    return f

# ============================================================
# 6) Dirichlet 边界条件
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
# 7) 主函数：固定几何 + 常数材料 + 2D随机边界力
# ============================================================
def solve_plate_with_fixed_geometry_random_force_2D(
    Lx=5.0, Ly=5.0,
    Nx=121, Ny=121,
    hole_radius=0.8,
    alpha_factor=2.5,
    # 常数材料参数
    E_constant=100.0,
    nu_constant=0.25,
    # 力边界参数
    force_mean_x=1.0, force_std_x=0.2,
    force_mean_y=0.0, force_std_y=0.1,
    force_alpha=3.0, force_tau=5.0,
    force_seed=0,
    thickness=1.0, plane_stress=True,
    plot=True
):
    """
    求解带固定圆形孔的板，使用常数材料，2D随机边界力
    """
    # ---- 创建固定几何（圆形孔） ----
    pts, X, Y, hole, solid_node_mask = create_circular_hole(
        Lx=Lx, Ly=Ly, Nx=Nx, Ny=Ny, hole_radius=hole_radius
    )
    
    # ---- 构建三角形网格 ----
    tri = build_tri_mesh_from_points(pts, X, Y, alpha_factor=alpha_factor)
    
    # 常数材料属性
    E_nodes = np.full(pts.shape[0], E_constant)
    nu_nodes = np.full(pts.shape[0], nu_constant)
    
    # ---- 边界边 ----
    bnd_edges = boundary_edges_from_tri(tri)

    # 分类边界
    x = pts[:, 0]
    y = pts[:, 1]
    
    # 左边界节点
    left_nodes = np.where(np.abs(x - 0.0) < 1e-12)[0]
    
    # 右边界节点（用于施加力）
    right_nodes = np.where(np.abs(x - Lx) < 1e-12)[0]
    
    # 右边界边
    right_edges = []
    for (i, j) in bnd_edges:
        if (abs(pts[i, 0] - Lx) < 1e-12) and (abs(pts[j, 0] - Lx) < 1e-12):
            right_edges.append([i, j])
    right_edges = np.array(right_edges, dtype=int)

    # ---- 生成2D随机力场 ----
    force_magnitudes_x, force_magnitudes_y, force_vectors = generate_random_force_on_boundary_2D(
        right_nodes, pts, 
        force_mean_x=force_mean_x, force_std_x=force_std_x,
        force_mean_y=force_mean_y, force_std_y=force_std_y,
        alpha=force_alpha, tau=force_tau, seed=force_seed
    )
    
    # 记录边界节点信息和力
    boundary_info = {
        'node_indices': right_nodes,
        'coordinates': pts[right_nodes],
        'force_magnitudes_x': force_magnitudes_x,
        'force_magnitudes_y': force_magnitudes_y,
        'force_vectors': force_vectors[right_nodes]
    }

    # ---- 装配刚度矩阵（常数材料） ----
    K = assemble_K_T3_constant_material(pts, tri, 
                                       E_constant=E_constant, 
                                       nu_constant=nu_constant,
                                       thickness=thickness, 
                                       plane_stress=plane_stress)
    ndof = K.shape[0]
    f = np.zeros(ndof)

    # ---- 施加2D随机力边界条件 ----
    f = apply_random_force_on_boundary_2D(f, pts, tri, right_nodes, 
                                         force_magnitudes_x, force_magnitudes_y,
                                         thickness=thickness, edge_length_weight=True, Lx=Lx)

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
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        
        # 位移幅值
        umag = np.sqrt(U[:, 0]**2 + U[:, 1]**2)
        ax = axes[0, 0]
        t = ax.tricontourf(pts[:, 0], pts[:, 1], tri, umag, levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title("Displacement magnitude")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 网格可视化
        ax = axes[0, 1]
        ax.triplot(pts[:, 0], pts[:, 1], tri, linewidth=0.3)
        scatter = ax.scatter(pts[:, 0], pts[:, 1], c=umag, s=10, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title("Mesh with displacement")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 力向量图
        ax = axes[0, 2]
        # 只显示有非零力的节点
        force_mask = (force_vectors[:, 0] != 0) | (force_vectors[:, 1] != 0)
        if np.any(force_mask):
            # 绘制力向量箭头
            scale = 0.05 * Lx / np.max(np.sqrt(force_vectors[force_mask, 0]**2 + force_vectors[force_mask, 1]**2))
            ax.quiver(pts[force_mask, 0], pts[force_mask, 1], 
                     force_vectors[force_mask, 0], force_vectors[force_mask, 1],
                     angles='xy', scale_units='xy', scale=scale, color='red', alpha=0.7)
            ax.set_title("Force vectors on boundary")
        else:
            ax.set_title("No force applied")
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 孔形状
        ax = axes[1, 0]
        ax.imshow(hole, extent=[0, Lx, 0, Ly], origin='lower', aspect='auto', cmap='gray')
        ax.set_title("Fixed hole (circle)")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # x方向力分布统计
        ax = axes[1, 1]
        ax.hist(force_magnitudes_x, bins=30, alpha=0.7, color='red', edgecolor='black')
        ax.set_title(f"X-force distribution\nMean: {force_magnitudes_x.mean():.3f}, Std: {force_magnitudes_x.std():.3f}")
        ax.set_xlabel("X-force magnitude")
        ax.set_ylabel("Frequency")
        
        # y方向力分布统计
        ax = axes[1, 2]
        ax.hist(force_magnitudes_y, bins=30, alpha=0.7, color='blue', edgecolor='black')
        ax.set_title(f"Y-force distribution\nMean: {force_magnitudes_y.mean():.3f}, Std: {force_magnitudes_y.std():.3f}")
        ax.set_xlabel("Y-force magnitude")
        ax.set_ylabel("Frequency")
        
        # 位移x分量
        ax = axes[2, 0]
        t = ax.tricontourf(pts[:, 0], pts[:, 1], tri, U[:, 0], levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title("Displacement in x-direction")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 位移y分量
        ax = axes[2, 1]
        t = ax.tricontourf(pts[:, 0], pts[:, 1], tri, U[:, 1], levels=30)
        plt.colorbar(t, ax=ax)
        ax.set_aspect("equal", "box")
        ax.set_title("Displacement in y-direction")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        # 力向量散点图
        ax = axes[2, 2]
        if np.any(force_mask):
            force_magnitude = np.sqrt(force_vectors[force_mask, 0]**2 + force_vectors[force_mask, 1]**2)
            scatter = ax.scatter(pts[force_mask, 0], pts[force_mask, 1], 
                                c=force_magnitude, s=50, cmap='hot', alpha=0.8)
            plt.colorbar(scatter, ax=ax)
            ax.set_title("Force magnitude on boundary")
        else:
            ax.set_title("No force applied")
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        
        plt.tight_layout()
        plt.show()
        
        # 打印统计信息
        print(f"Number of nodes: {len(pts)}")
        print(f"Number of elements: {len(tri)}")
        print(f"E constant: {E_constant}")
        print(f"ν constant: {nu_constant}")
        print(f"X-force statistics - Min: {force_magnitudes_x.min():.4f}, Max: {force_magnitudes_x.max():.4f}, Mean: {force_magnitudes_x.mean():.4f}, Std: {force_magnitudes_x.std():.4f}")
        print(f"Y-force statistics - Min: {force_magnitudes_y.min():.4f}, Max: {force_magnitudes_y.max():.4f}, Mean: {force_magnitudes_y.mean():.4f}, Std: {force_magnitudes_y.std():.4f}")
        print(f"Number of boundary nodes with force: {len(right_nodes)}")

    return pts, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole, boundary_info

# ============================================================
# 8) 高效生成多个样本的函数（重用网格和材料）
# ============================================================
def generate_multiple_samples_fixed_geometry_2D(
    Lx=5.0, Ly=5.0,
    Nx=200, Ny=200,
    hole_radius=0.8,
    alpha_factor=2.5,
    # 常数材料参数
    E_constant=100.0,
    nu_constant=0.25,
    # 力边界参数
    force_mean_x=1.0, force_std_x=0.2,
    force_mean_y=0.0, force_std_y=0.1,
    force_alpha=3.0, force_tau=5.0,
    Nsamples=1000,
    base_seed=0,
    plot_first=False
):
    """
    高效生成多个样本，重用几何网格和材料属性，只改变边界力
    """
    # 创建固定几何（只做一次）
    print("Generating fixed geometry and mesh...")
    pts, X, Y, hole, solid_node_mask = create_circular_hole(
        Lx=Lx, Ly=Ly, Nx=Nx, Ny=Ny, hole_radius=hole_radius
    )
    
    # 构建三角形网格（只做一次）
    tri = build_tri_mesh_from_points(pts, X, Y, alpha_factor=alpha_factor)
    
    # 常数材料属性
    E_nodes = np.full(pts.shape[0], E_constant)
    nu_nodes = np.full(pts.shape[0], nu_constant)
    
    # 边界边（只计算一次）
    bnd_edges = boundary_edges_from_tri(tri)
    
    # 分类边界（只计算一次）
    x = pts[:, 0]
    y = pts[:, 1]
    
    # 左边界节点
    left_nodes = np.where(np.abs(x - 0.0) < 1e-12)[0]
    
    # 右边界节点（用于施加力）
    right_nodes = np.where(np.abs(x - Lx) < 1e-12)[0]
    
    # 右边界边
    right_edges = []
    for (i, j) in bnd_edges:
        if (abs(pts[i, 0] - Lx) < 1e-12) and (abs(pts[j, 0] - Lx) < 1e-12):
            right_edges.append([i, j])
    right_edges = np.array(right_edges, dtype=int)
    
    # 装配刚度矩阵（只做一次，因为材料常数）
    print("Assembling stiffness matrix...")
    K = assemble_K_T3_constant_material(pts, tri, 
                                       E_constant=E_constant, 
                                       nu_constant=nu_constant,
                                       thickness=1.0, 
                                       plane_stress=True)
    
    # 准备存储列表
    coords, tris, disp2Ds = [], [], []
    right_edges_list, left_nodes_list = [], []
    E_nodes_list, nu_nodes_list = [], []
    hole_masks_list = []
    boundary_info_list = []
    
    # 生成多个样本
    for i in range(Nsamples):
        print(f"Generating sample {i+1}/{Nsamples}...", end="\r")
        
        # 生成2D随机力场（每个样本不同）
        force_magnitudes_x, force_magnitudes_y, force_vectors = generate_random_force_on_boundary_2D(
            right_nodes, pts, 
            force_mean_x=force_mean_x, force_std_x=force_std_x,
            force_mean_y=force_mean_y, force_std_y=force_std_y,
            alpha=force_alpha, tau=force_tau, seed=base_seed + i
        )
        
        # 记录边界信息
        boundary_info = {
            'node_indices': right_nodes,
            'coordinates': pts[right_nodes],
            'force_magnitudes_x': force_magnitudes_x,
            'force_magnitudes_y': force_magnitudes_y,
            'force_vectors': force_vectors[right_nodes]
        }
        
        # 应用边界条件并求解
        ndof = K.shape[0]
        f = np.zeros(ndof)
        
        # 施加2D随机力边界条件
        f = apply_random_force_on_boundary_2D(f, pts, tri, right_nodes, 
                                             force_magnitudes_x, force_magnitudes_y,
                                             thickness=1.0, edge_length_weight=True, Lx=Lx)
        
        # 左边固支
        fixed_dofs = []
        for n in left_nodes:
            fixed_dofs += [2*n, 2*n+1]
        fixed_dofs = np.array(fixed_dofs, dtype=int)
        
        Kbc, fbc = apply_dirichlet(K.copy(), f.copy(), fixed_dofs)
        
        # 求解
        u = spsolve(Kbc, fbc)
        U = u.reshape(-1, 2)
        
        # 存储数据
        coords.append(pts)
        tris.append(tri.astype(np.int32))
        disp2Ds.append(U)
        right_edges_list.append(right_edges.astype(np.int32))
        left_nodes_list.append(left_nodes.astype(np.int32))
        E_nodes_list.append(E_nodes)
        nu_nodes_list.append(nu_nodes)
        hole_masks_list.append(hole)
        boundary_info_list.append(boundary_info)
        
        # 可视化第一个样本
        if i == 0 and plot_first:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            # 位移幅值
            umag = np.sqrt(U[:, 0]**2 + U[:, 1]**2)
            ax = axes[0, 0]
            t = ax.tricontourf(pts[:, 0], pts[:, 1], tri, umag, levels=30)
            plt.colorbar(t, ax=ax)
            ax.set_aspect("equal", "box")
            ax.set_title("First sample: Displacement magnitude")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            
            # 力向量图
            ax = axes[0, 1]
            force_mask = (force_vectors[:, 0] != 0) | (force_vectors[:, 1] != 0)
            if np.any(force_mask):
                scale = 0.05 * Lx / np.max(np.sqrt(force_vectors[force_mask, 0]**2 + force_vectors[force_mask, 1]**2))
                ax.quiver(pts[force_mask, 0], pts[force_mask, 1], 
                         force_vectors[force_mask, 0], force_vectors[force_mask, 1],
                         angles='xy', scale_units='xy', scale=scale, color='red', alpha=0.7)
            ax.set_aspect("equal", "box")
            ax.set_title("Force vectors on boundary")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            
            # x方向力分布统计
            ax = axes[0, 2]
            ax.hist(force_magnitudes_x, bins=30, alpha=0.7, color='red', edgecolor='black')
            ax.set_title(f"X-force distribution\nMean: {force_magnitudes_x.mean():.3f}, Std: {force_magnitudes_x.std():.3f}")
            ax.set_xlabel("X-force magnitude")
            ax.set_ylabel("Frequency")
            
            # y方向力分布统计
            ax = axes[1, 0]
            ax.hist(force_magnitudes_y, bins=30, alpha=0.7, color='blue', edgecolor='black')
            ax.set_title(f"Y-force distribution\nMean: {force_magnitudes_y.mean():.3f}, Std: {force_magnitudes_y.std():.3f}")
            ax.set_xlabel("Y-force magnitude")
            ax.set_ylabel("Frequency")
            
            # 位移x分量
            ax = axes[1, 1]
            t = ax.tricontourf(pts[:, 0], pts[:, 1], tri, U[:, 0], levels=30)
            plt.colorbar(t, ax=ax)
            ax.set_aspect("equal", "box")
            ax.set_title("Displacement in x-direction")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            
            # 位移y分量
            ax = axes[1, 2]
            t = ax.tricontourf(pts[:, 0], pts[:, 1], tri, U[:, 1], levels=30)
            plt.colorbar(t, ax=ax)
            ax.set_aspect("equal", "box")
            ax.set_title("Displacement in y-direction")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            
            plt.tight_layout()
            plt.show()
    
    print(f"\nGenerated {Nsamples} samples with fixed geometry and 2D random forces.")
    
    return (coords, tris, disp2Ds, right_edges_list, left_nodes_list,
            E_nodes_list, nu_nodes_list, hole_masks_list, boundary_info_list)

if __name__ == "__main__":
    # 测试单个样本
    print("Testing single sample with fixed geometry and 2D random force...")
    pts, tri, U, right_edges, left_nodes, E_nodes, nu_nodes, hole, boundary_info = solve_plate_with_fixed_geometry_random_force_2D(
        Nx=100, Ny=100,
        hole_radius=0.8,
        alpha_factor=2.5,
        E_constant=100.0,
        nu_constant=0.25,
        force_mean_x=0.0, force_std_x=0.2,
        force_mean_y=0.0, force_std_y=0.2,  # y方向力均值为0，但有随机波动
        force_alpha=3.0, force_tau=5.0,
        force_seed=42,
        plot=True
    )
    
    # 生成多个样本（高效版本）
    Nsamples = 1000
    print(f"\nGenerating {Nsamples} samples with fixed geometry and 2D random forces...")
    
    (coords, tris, disp2Ds, right_edges_list, left_nodes_list,
     E_nodes_list, nu_nodes_list, hole_masks_list, boundary_info_list) = generate_multiple_samples_fixed_geometry_2D(
        Nx=100, Ny=100,
        hole_radius=0.8,
        alpha_factor=2.5,
        E_constant=100.0,
        nu_constant=0.25,
        force_mean_x=0.0, force_std_x=0.2,
        force_mean_y=0.0, force_std_y=0.2,
        force_alpha=3.0, force_tau=5.0,
        Nsamples=Nsamples,
        base_seed=0,
        plot_first=True
    )
    
    # 保存数据
    print("Saving dataset...")
    np.savez("dataset_fixed_geometry_random_force_2D.npz",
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
    print("  - coord: list of (nnode, 2) node coordinates (all identical)")
    print("  - tri: list of (nelem, 3) triangle elements (all identical)")
    print("  - disp2D: list of (nnode, 2) node displacements (varies with force)")
    print("  - E_node: list of (nnode,) Young's modulus at each node (constant 100.0)")
    print("  - nu_node: list of (nnode,) Poisson's ratio at each node (constant 0.25)")
    print("  - hole_mask: list of (Ny, Nx) hole masks (all identical)")
    print("  - boundary_info: list of dictionaries containing force information")
    print("\nNote: Geometry and material are fixed for all samples.")
    print("Only boundary forces (both x and y directions) vary between samples.")