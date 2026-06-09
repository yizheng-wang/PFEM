# fem_plate_hole_T3_two_samples_same_geometry_material_consistent_structure.py
import numpy as np
import matplotlib.pyplot as plt

from scipy.fftpack import idct
from scipy.spatial import Delaunay
from scipy import sparse
from scipy.sparse.linalg import spsolve

# ============================================================
# 1) GRF: 用 DCT 采样 2D 高斯随机场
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

# ============================================================
# 2) 生成1D高斯随机场（用于力边界条件）
# ============================================================
def GRF_1D(alpha, tau, n, seed=None):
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
    boundary_y = xy[boundary_nodes, 1]
    sorted_indices = np.argsort(boundary_y)
    sorted_nodes = boundary_nodes[sorted_indices]
    
    n_nodes = len(sorted_nodes)
    grf = GRF_1D(alpha=alpha, tau=tau, n=n_nodes, seed=seed)
    
    grf = (grf - grf.mean()) / grf.std()
    force_magnitudes = force_mean + force_std * grf
    force_magnitudes = np.maximum(force_magnitudes, 0.1 * force_mean)
    
    force_vectors = np.zeros((len(xy), 2))
    for i, node in enumerate(sorted_nodes):
        force_vectors[node, 0] = force_magnitudes[i]
    
    return force_magnitudes, force_vectors

# ============================================================
# 3) 孔形状生成
# ============================================================
def hole_mask_grf_blob(X, Y, alpha=3.0, tau=5.0, seed=0, hole_frac=0.12, Lx=5.0):
    Ny, Nx = X.shape
    pad_n1 = Ny // 5
    pad_n2 = Nx // 5
    g = GRF(alpha=alpha, tau=tau, s1=Ny-2*pad_n1, s2=Nx-2*pad_n2, seed=seed)

    x_new_grid, y_new_grid = np.meshgrid(np.linspace(0, 1, Nx-2*pad_n2+1)[1:], 
                                         np.linspace(0, 1, Ny-2*pad_n1+1)[1:], indexing='ij')

    in_data = g * x_new_grid * y_new_grid * (1-x_new_grid) * (1-y_new_grid)
    in_data = in_data + np.abs(in_data.min()) - 0.5 * in_data.std()
    in_data = np.pad(in_data, ((pad_n1, pad_n1), (pad_n2, pad_n2)), mode='constant', constant_values=1)
    in_data = np.where(in_data >= 0, False, True)

    return in_data

# ============================================================
# 4) 网格生成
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
    
    rows, cols, vals = [], [], []
    
    for elem_idx, (i, j, k) in enumerate(tri):
        x1, y1 = xy[i]
        x2, y2 = xy[j]
        x3, y3 = xy[k]
        
        A = 0.5 * ((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
        if A <= 1e-20:
            continue
        
        E_avg = (E_nodes[i] + E_nodes[j] + E_nodes[k]) / 3.0
        nu_avg = (nu_nodes[i] + nu_nodes[j] + nu_nodes[k]) / 3.0
        
        D = D_matrix(E_avg, nu_avg, plane_stress=plane_stress)
        
        b1, b2, b3 = y2-y3, y3-y1, y1-y2
        c1, c2, c3 = x3-x2, x1-x3, x2-x1

        B = (1.0/(2.0*A)) * np.array([
            [b1, 0, b2, 0, b3, 0],
            [0, c1, 0, c2, 0, c3],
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
                                  thickness=1.0, edge_length_weight=True, Lx=5.0):
    if edge_length_weight:
        edge_lengths = np.zeros(len(boundary_nodes))
        for idx, node in enumerate(boundary_nodes):
            x = xy[:, 0]
            right_nodes = np.where(np.abs(x - x.max()) < 1e-12)[0]
            if node in right_nodes:
                connected_nodes = []
                for other_node in right_nodes:
                    if other_node != node:
                        if np.any(np.any(tri == node, axis=1) & np.any(tri == other_node, axis=1)):
                            connected_nodes.append(other_node)
                if len(connected_nodes) > 0:
                    distances = [np.linalg.norm(xy[node]-xy[other]) for other in connected_nodes]
                    edge_lengths[idx] = np.mean(distances)
                else:
                    edge_lengths[idx] = 1.0
            else:
                edge_lengths[idx] = 1.0
        
        total_length = np.sum(edge_lengths)
        for i, node in enumerate(boundary_nodes):
            weight = edge_lengths[i]/total_length if total_length>0 else 1.0/len(boundary_nodes)
            force_x = force_magnitudes[i] * weight * thickness * Lx
            f[2*node] += force_x
    else:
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
# 8) 生成几何和材料（固定）
# ============================================================
def generate_fixed_geometry_and_material(
    Lx=5.0, Ly=5.0, Nx=121, Ny=121,
    geometry_seed=42, material_seed=42,
    hole_frac=0.12, alpha_factor=2.5,
    E_mean=100.0, E_std=20.0,
    nu_mean=0.3, nu_std=0.05
):
    # 规则网格
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys)

    # 材料随机场
    grf_E = GRF(alpha=3.0, tau=6.0, s1=Ny, s2=Nx, seed=material_seed)
    grf_nu = GRF(alpha=3.0, tau=6.0, s1=Ny, s2=Nx, seed=material_seed+100)
    
    grf_E = (grf_E - grf_E.mean()) / grf_E.std()
    grf_nu = (grf_nu - grf_nu.mean()) / grf_nu.std()
    
    E_field_grid = E_mean + E_std * grf_E
    nu_field_grid = nu_mean + nu_std * grf_nu
    
    E_field_grid = np.clip(E_field_grid, E_mean-3*E_std, E_mean+3*E_std)
    nu_field_grid = np.clip(nu_field_grid, 0.0, 0.49)

    # 孔形状
    hole = hole_mask_grf_blob(X, Y, alpha=3.0, tau=6.0, 
                             seed=geometry_seed, hole_frac=hole_frac)
    solid_node_mask = ~hole

    # 网格生成
    xy, tri, E_nodes, nu_nodes = build_tri_mesh_from_grid_mask_with_material(
        X, Y, solid_node_mask, E_field_grid, nu_field_grid, alpha_factor=alpha_factor
    )

    # 边界识别
    bnd_edges = boundary_edges_from_tri(tri)
    x, y = xy[:, 0], xy[:, 1]
    
    left_nodes = np.where(np.abs(x - 0.0) < 1e-12)[0]
    right_nodes = np.where(np.abs(x - Lx) < 1e-12)[0]
    
    right_edges = []
    for (i, j) in bnd_edges:
        if (abs(xy[i, 0]-Lx) < 1e-12) and (abs(xy[j, 0]-Lx) < 1e-12):
            right_edges.append([i, j])
    right_edges = np.array(right_edges, dtype=int)
    
    return xy, tri, E_nodes, nu_nodes, hole, left_nodes, right_nodes, right_edges

# ============================================================
# 9) 求解FEM（使用相同的几何和材料，不同的边界条件）
# ============================================================
def solve_with_fixed_geometry_material(
    xy, tri, E_nodes, nu_nodes, left_nodes, right_nodes,
    boundary_seed=0,
    force_mean=1.0, force_std=0.2,
    thickness=1.0, Lx=5.0
):
    # 生成随机力场
    force_magnitudes, force_vectors = generate_random_force_on_boundary(
        right_nodes, xy, 
        force_mean=force_mean, force_std=force_std,
        alpha=3.0, tau=5.0, seed=boundary_seed
    )
    
    boundary_info = {
        'node_indices': right_nodes,
        'coordinates': xy[right_nodes],
        'force_magnitudes': force_magnitudes,
        'force_vectors': force_vectors[right_nodes]
    }

    # 装配刚度矩阵
    K = assemble_K_T3_node_material(xy, tri, E_nodes, nu_nodes, 
                                   thickness=thickness, plane_stress=True)
    ndof = K.shape[0]
    f = np.zeros(ndof)

    # 施加力边界条件
    f = apply_random_force_on_boundary(f, xy, tri, right_nodes, force_magnitudes, 
                                      thickness=thickness, edge_length_weight=True, Lx=Lx)

    # 左边固支
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]
    fixed_dofs = np.array(fixed_dofs, dtype=int)

    Kbc, fbc = apply_dirichlet(K, f, fixed_dofs)

    # 求解
    u = spsolve(Kbc, fbc)
    U = u.reshape(-1, 2)
    
    return U, boundary_info

# ============================================================
# 10) 主函数：生成两个样本
# ============================================================
def main():
    print("="*60)
    print("生成两个样本：相同的几何和材料，不同的边界条件")
    print("="*60)
    
    # 参数设置
    Lx, Ly = 5.0, 5.0
    Nx, Ny = 200, 200
    geometry_seed = 42
    material_seed = 42
    
    # 生成固定的几何和材料
    print("\n1. 生成固定的几何和材料...")
    xy, tri, E_nodes, nu_nodes, hole, left_nodes, right_nodes, right_edges = generate_fixed_geometry_and_material(
        Lx=Lx, Ly=Ly, Nx=Nx, Ny=Ny,
        geometry_seed=geometry_seed,
        material_seed=material_seed,
        E_mean=100.0, E_std=20.0,
        nu_mean=0.3, nu_std=0.05
    )
    
    print(f"   节点数: {len(xy)}")
    print(f"   单元数: {len(tri)}")
    print(f"   E场: 均值={E_nodes.mean():.2f}, 标准差={E_nodes.std():.2f}")
    print(f"   ν场: 均值={nu_nodes.mean():.4f}, 标准差={nu_nodes.std():.4f}")
    print(f"   左边界节点数: {len(left_nodes)}")
    print(f"   右边界节点数: {len(right_nodes)}")
    
    # 生成样本1
    print("\n2. 生成样本1（边界种子100）...")
    U1, boundary_info1 = solve_with_fixed_geometry_material(
        xy, tri, E_nodes, nu_nodes, left_nodes, right_nodes,
        boundary_seed=100,
        force_mean=1.0, force_std=0.2,
        Lx=Lx
    )
    
    # 生成样本2
    print("3. 生成样本2（边界种子200）...")
    U2, boundary_info2 = solve_with_fixed_geometry_material(
        xy, tri, E_nodes, nu_nodes, left_nodes, right_nodes,
        boundary_seed=200,
        force_mean=1.5, force_std=0.3,
        Lx=Lx
    )
    
    # 计算位移统计
    umag1 = np.sqrt(U1[:,0]**2 + U1[:,1]**2)
    umag2 = np.sqrt(U2[:,0]**2 + U2[:,1]**2)
    
    print("\n4. 统计对比:")
    print(f"   样本1 - 最大位移: {umag1.max():.6f}, 平均位移: {umag1.mean():.6f}")
    print(f"   样本2 - 最大位移: {umag2.max():.6f}, 平均位移: {umag2.mean():.6f}")
    print(f"   样本1 - 力均值: {boundary_info1['force_magnitudes'].mean():.4f}")
    print(f"   样本2 - 力均值: {boundary_info2['force_magnitudes'].mean():.4f}")
    
    # 可视化对比
    print("\n5. 生成可视化对比...")
    fig = plt.figure(figsize=(16, 8))
    
    # 几何和材料
    ax1 = plt.subplot(2, 3, 1)
    tcf1 = ax1.tricontourf(xy[:,0], xy[:,1], tri, E_nodes, levels=30)
    plt.colorbar(tcf1, ax=ax1)
    ax1.set_aspect("equal")
    ax1.set_title("E场（两个样本相同）")
    
    # 样本1的力和位移
    ax2 = plt.subplot(2, 3, 2)
    scatter2 = ax2.scatter(boundary_info1['coordinates'][:,0], boundary_info1['coordinates'][:,1], 
                          c=boundary_info1['force_vectors'][:,0], s=30, cmap='hot', alpha=0.8)
    plt.colorbar(scatter2, ax=ax2)
    ax2.set_aspect("equal")
    ax2.set_title(f"样本1边界力\n均值={boundary_info1['force_magnitudes'].mean():.3f}")
    
    ax3 = plt.subplot(2, 3, 3)
    tcf3 = ax3.tricontourf(xy[:,0], xy[:,1], tri, umag1, levels=30)
    plt.colorbar(tcf3, ax=ax3)
    ax3.set_aspect("equal")
    ax3.set_title(f"样本1位移幅值\n最大={umag1.max():.4f}")
    
    # 样本2的力和位移
    ax4 = plt.subplot(2, 3, 4)
    tcf4 = ax4.tricontourf(xy[:,0], xy[:,1], tri, nu_nodes, levels=30)
    plt.colorbar(tcf4, ax=ax4)
    ax4.set_aspect("equal")
    ax4.set_title("ν场（两个样本相同）")
    
    ax5 = plt.subplot(2, 3, 5)
    scatter5 = ax5.scatter(boundary_info2['coordinates'][:,0], boundary_info2['coordinates'][:,1], 
                          c=boundary_info2['force_vectors'][:,0], s=30, cmap='hot', alpha=0.8)
    plt.colorbar(scatter5, ax=ax5)
    ax5.set_aspect("equal")
    ax5.set_title(f"样本2边界力\n均值={boundary_info2['force_magnitudes'].mean():.3f}")
    
    ax6 = plt.subplot(2, 3, 6)
    tcf6 = ax6.tricontourf(xy[:,0], xy[:,1], tri, umag2, levels=30)
    plt.colorbar(tcf6, ax=ax6)
    ax6.set_aspect("equal")
    ax6.set_title(f"样本2位移幅值\n最大={umag2.max():.4f}")
    
    plt.tight_layout()
    plt.savefig('two_samples_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 保存数据 - 保持与原始代码相同的结构
    print("\n6. 保存数据...")
    
    # 数据结构：列表形式，每个元素对应一个样本
    coords = [xy, xy]  # 两个样本的坐标相同
    tris = [tri.astype(np.int32), tri.astype(np.int32)]
    disp2Ds = [U1, U2]
    right_edges_list = [right_edges.astype(np.int32), right_edges.astype(np.int32)]
    left_nodes_list = [left_nodes.astype(np.int32), left_nodes.astype(np.int32)]
    E_nodes_list = [E_nodes, E_nodes]
    nu_nodes_list = [nu_nodes, nu_nodes]
    hole_masks_list = [hole, hole]
    boundary_info_list = [boundary_info1, boundary_info2]
    
    # 保存为NPZ文件 - 与原始代码相同的结构
    np.savez("two_samples_dataset.npz",
             # 所有列表，每个列表有2个元素（2个样本）
             coord=np.array(coords, dtype=object),
             tri=np.array(tris, dtype=object),
             disp2D=np.array(disp2Ds, dtype=object),
             right_edges=np.array(right_edges_list, dtype=object),
             left_nodes=np.array(left_nodes_list, dtype=object),
             E_node=np.array(E_nodes_list, dtype=object),
             nu_node=np.array(nu_nodes_list, dtype=object),
             hole_mask=np.array(hole_masks_list, dtype=object),
             boundary_info=np.array(boundary_info_list, dtype=object))
    
    print("\n数据保存完成！文件: two_samples_dataset.npz")
    print("\n数据结构:")
    print(f"  coord: {np.array(coords, dtype=object).shape} (2个样本的节点坐标)")
    print(f"  tri: {np.array(tris, dtype=object).shape} (2个样本的单元)")
    print(f"  disp2D: {np.array(disp2Ds, dtype=object).shape} (2个样本的位移)")
    print(f"  E_node: {np.array(E_nodes_list, dtype=object).shape} (2个样本的E场)")
    print(f"  nu_node: {np.array(nu_nodes_list, dtype=object).shape} (2个样本的ν场)")
    print(f"  hole_mask: {np.array(hole_masks_list, dtype=object).shape} (2个样本的孔掩码)")
    
    # 验证保存的数据
    print("\n7. 验证保存的数据...")
    data = np.load("two_samples_dataset.npz", allow_pickle=True)
    
    print(f"\n加载的数据形状:")
    print(f"  坐标数组长度: {len(data['coord'])} (应该是2)")
    print(f"  位移数组长度: {len(data['disp2D'])} (应该是2)")
    
    # 验证几何和材料是否相同
    coord_0 = data['coord'][0]
    coord_1 = data['coord'][1]
    E_0 = data['E_node'][0]
    E_1 = data['E_node'][1]
    
    print(f"\n验证结果:")
    print(f"  两个样本的坐标是否相同: {np.array_equal(coord_0, coord_1)} (应该为True)")
    print(f"  两个样本的E场是否相同: {np.array_equal(E_0, E_1)} (应该为True)")
    print(f"  两个样本的位移是否不同: {not np.array_equal(data['disp2D'][0], data['disp2D'][1])} (应该为True)")
    
    print("\n8. 打印样本1和样本2的详细对比:")
    print(f"  样本1信息:")
    print(f"    - 节点数: {len(coord_0)}")
    print(f"    - 单元数: {len(data['tri'][0])}")
    print(f"    - E均值: {E_0.mean():.2f}")
    print(f"    - 边界力均值: {data['boundary_info'][0]['force_magnitudes'].mean():.4f}")
    print(f"    - 最大位移: {np.sqrt(data['disp2D'][0][:,0]**2 + data['disp2D'][0][:,1]**2).max():.6f}")
    
    print(f"\n  样本2信息:")
    print(f"    - 节点数: {len(coord_1)}")
    print(f"    - 单元数: {len(data['tri'][1])}")
    print(f"    - E均值: {E_1.mean():.2f}")
    print(f"    - 边界力均值: {data['boundary_info'][1]['force_magnitudes'].mean():.4f}")
    print(f"    - 最大位移: {np.sqrt(data['disp2D'][1][:,0]**2 + data['disp2D'][1][:,1]**2).max():.6f}")
    
    print("\n="*60)
    print("生成完成！")
    print("两个样本具有相同的几何和材料，不同的边界条件")
    print("="*60)

if __name__ == "__main__":
    main()