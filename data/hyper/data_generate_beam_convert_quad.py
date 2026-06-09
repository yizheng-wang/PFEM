import numpy as np
import h5py
import os
import json
import matplotlib.pyplot as plt

# -------------------------
# 转换HDF5数据集为训练算子格式（保持四边形）
# -------------------------
def convert_h5_to_training_format_q4(h5_path, output_path, num_samples=None, visualize=False):
    """
    将HDF5格式的超弹性数据集转换为训练算子所需的NPZ格式
    保持四边形(Q4)网格
    """
    print(f"Converting {h5_path} to training format (Q4 mesh)...")
    
    # 加载HDF5数据
    with h5py.File(h5_path, 'r') as f:
        # 获取数据形状
        num_samples_total = f.attrs['num_samples']
        n_nodes = f.attrs['n_nodes']
        Lx = f.attrs['Lx']
        Ly = f.attrs['Ly']
        Nx = f.attrs['Nx']
        Ny = f.attrs['Ny']
        
        # 获取坐标网格信息
        mesh_info = np.load('physics_training_data_beam/mesh_info.npz')
        nodes = mesh_info['nodes']  # (N, 2)
        elements = mesh_info['elements']  # (M, 4) Q4单元
        
        # 限制样本数量
        if num_samples is None:
            num_samples = num_samples_total
        
        # 只使用有效样本
        valid_mask = ~np.isnan(f['displacements'][:, 0, 0])
        valid_indices = np.where(valid_mask)[0]
        num_valid = len(valid_indices)
        
        if num_valid < num_samples:
            print(f"Warning: Only {num_valid} valid samples available, requested {num_samples}")
            num_samples = num_valid
        
        # 选择前num_samples个有效样本
        sample_indices = valid_indices[:num_samples]
        
        print(f"Total samples: {num_samples_total}")
        print(f"Valid samples: {num_valid}")
        print(f"Using samples: {num_samples}")
        print(f"Nodes: {n_nodes}")
        print(f"Domain: {Lx}x{Ly}")
        print(f"Elements: {len(elements)} Q4 elements")
        
        # 识别边界（基于原始Q4网格）
        tol = 1e-12
        left_nodes_original = np.where(nodes[:, 0] < tol)[0]
        right_nodes_original = np.where(np.abs(nodes[:, 0] - Lx) < tol)[0]
        
        # 创建右边界的边列表（用于施加牵引力）
        # 在Q4网格中，右边界由节点对(n2, n3)组成
        right_edges = []
        for elem in elements:
            n1, n2, n3, n4 = elem
            # 检查是否是右边界单元
            if nodes[n2, 0] > Lx - tol and nodes[n3, 0] > Lx - tol:
                right_edges.append([n2, n3])
        right_edges = np.array(right_edges, dtype=np.int64)
        
        print(f"Left boundary nodes: {len(left_nodes_original)}")
        print(f"Right boundary nodes: {len(right_nodes_original)}")
        print(f"Right boundary edges: {len(right_edges)}")
        
        # 准备存储列表
        coords_list = []
        quads_list = []
        disp2Ds_list = []
        right_edges_list = []
        left_nodes_list = []
        E_node_list = []
        nu_node_list = []
        boundary_info_list = []
        
        # 处理每个样本
        for idx, sample_idx in enumerate(sample_indices):
            if idx % 10 == 0:
                print(f"Processing sample {idx+1}/{num_samples} (original index {sample_idx})")
            
            # 获取节点材料属性（从HDF5中读取）
            E_node = f['E_nodes'][sample_idx]  # (N,)
            nu_node = f['nu_nodes'][sample_idx]  # (N,)
            
            # 获取位移场
            displacement = f['displacements'][sample_idx]  # (N, 2)
            
            # 获取右边界牵引力（从HDF5中读取）
            right_traction = f['right_traction'][sample_idx]  # (len(right_nodes_original),)
            
            # 创建边界信息字典
            # 对于右边界的每个节点，力向量为[0, ty]
            boundary_forces = np.zeros((len(right_nodes_original), 2), dtype=np.float32)
            boundary_forces[:, 1] = right_traction  # y方向牵引力
            
            boundary_info = {
                'node_indices': right_nodes_original.astype(np.int64),
                'force_vectors': boundary_forces.astype(np.float32),
                'coordinates': nodes[right_nodes_original].astype(np.float32)
            }
            
            # 存储数据
            coords_list.append(nodes.astype(np.float32))
            quads_list.append(elements.astype(np.int64))
            disp2Ds_list.append(displacement.astype(np.float32))
            right_edges_list.append(right_edges.astype(np.int64))
            left_nodes_list.append(left_nodes_original.astype(np.int64))
            E_node_list.append(E_node.astype(np.float32))
            nu_node_list.append(nu_node.astype(np.float32))
            boundary_info_list.append(boundary_info)
        
        # 转换为numpy数组
        coords_array = np.array(coords_list, dtype=object)
        quads_array = np.array(quads_list, dtype=object)
        disp2Ds_array = np.array(disp2Ds_list, dtype=object)
        right_edges_array = np.array(right_edges_list, dtype=object)
        left_nodes_array = np.array(left_nodes_list, dtype=object)
        E_node_array = np.array(E_node_list, dtype=object)
        nu_node_array = np.array(nu_node_list, dtype=object)
        boundary_info_array = np.array(boundary_info_list, dtype=object)
        
        # 保存为NPZ文件
        print(f"\nSaving to {output_path}...")
        np.savez(
            output_path,
            coord=coords_array,
            quad=quads_array,  # 使用'quad'而不是'tri'
            disp2D=disp2Ds_array,
            right_edges=right_edges_array,
            left_nodes=left_nodes_array,
            E_node=E_node_array,
            nu_node=nu_node_array,
            boundary_info=boundary_info_array
        )
        
        print(f"Successfully saved {num_samples} samples")
        print(f"Data shapes:")
        print(f"  coord: {len(coords_array)} samples")
        print(f"  quad: {len(quads_array)} samples")
        print(f"  disp2D: {disp2Ds_array.shape}")
        print(f"  right_edges: {len(right_edges_array)} samples")
        print(f"  left_nodes: {len(left_nodes_array)} samples")
        print(f"  E_node: {E_node_array.shape}")
        print(f"  nu_node: {nu_node_array.shape}")
        print(f"  boundary_info: {len(boundary_info_array)} samples")
        
        # 可视化第一个样本
        if visualize:
            visualize_converted_sample_q4(
                nodes, elements, left_nodes_original, right_edges,
                E_node_list[0], nu_node_list[0], disp2Ds_list[0],
                boundary_info_list[0], output_path
            )
        
        return coords_array, quads_array, disp2Ds_array


# -------------------------
# 可视化转换后的样本（四边形版本）
# -------------------------
def visualize_converted_sample_q4(nodes, elements, left_nodes, right_edges,
                                 E_node, nu_node, displacement, boundary_info, output_path):
    """
    可视化转换后的样本（四边形网格）
    """
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # 1. 四边形网格图
    ax = axes[0, 0]
    x = nodes[:, 0]
    y = nodes[:, 1]
    
    # 绘制四边形网格
    for elem in elements:
        n1, n2, n3, n4 = elem
        # 绘制四边形
        quad_x = [x[n1], x[n2], x[n3], x[n4], x[n1]]
        quad_y = [y[n1], y[n2], y[n3], y[n4], y[n1]]
        ax.plot(quad_x, quad_y, 'gray', linewidth=0.5, alpha=0.7)
    
    ax.scatter(x, y, s=6, c="k", alpha=0.7)
    
    # 标记左边界
    if len(left_nodes) > 0:
        ax.scatter(x[left_nodes], y[left_nodes], s=18, c="lime", label="Fixed (x=0)")
    
    # 标记右边界边
    if len(right_edges) > 0:
        for (i, j) in right_edges:
            ax.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=2.0, alpha=0.8)
        ax.plot([], [], "r-", linewidth=2.0, label="Traction edges")
    
    ax.set_aspect("equal")
    ax.set_title("Quadrilateral Mesh (Q4)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="best")
    
    # 2. E分布
    ax = axes[0, 1]
    sc = ax.scatter(x, y, c=E_node, s=10, cmap="viridis")
    ax.set_aspect("equal")
    ax.set_title(f"E Distribution\nMean={E_node.mean():.1f}, Std={E_node.std():.1f}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    plt.colorbar(sc, ax=ax)
    
    # 3. ν分布
    ax = axes[0, 2]
    sc = ax.scatter(x, y, c=nu_node, s=10, cmap="plasma")
    ax.set_aspect("equal")
    ax.set_title(f"ν Distribution\nMean={nu_node.mean():.3f}, Std={nu_node.std():.3f}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    plt.colorbar(sc, ax=ax)
    
    # 4. 位移大小
    ax = axes[0, 3]
    u_mag = np.sqrt(displacement[:, 0]**2 + displacement[:, 1]**2)
    sc = ax.scatter(x, y, c=u_mag, s=10, cmap="hot")
    ax.set_aspect("equal")
    ax.set_title(f"Displacement Magnitude\nMax={u_mag.max():.3e}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    plt.colorbar(sc, ax=ax)
    
    # 5. u_x位移
    ax = axes[1, 0]
    sc = ax.scatter(x, y, c=displacement[:, 0], s=10, cmap="RdBu")
    ax.set_aspect("equal")
    ax.set_title("u_x Displacement")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    plt.colorbar(sc, ax=ax)
    
    # 6. u_y位移
    ax = axes[1, 1]
    sc = ax.scatter(x, y, c=displacement[:, 1], s=10, cmap="RdBu")
    ax.set_aspect("equal")
    ax.set_title("u_y Displacement")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    plt.colorbar(sc, ax=ax)
    
    # 7. 力分布
    ax = axes[1, 2]
    boundary_nodes = boundary_info['node_indices']
    boundary_forces = boundary_info['force_vectors']
    
    # 创建完整的节点力向量
    node_forces = np.zeros((len(nodes), 2), dtype=np.float32)
    if len(boundary_nodes) > 0:
        node_forces[boundary_nodes] = boundary_forces
    
    force_magnitudes = np.sqrt(node_forces[:, 0]**2 + node_forces[:, 1]**2)
    force_mask = force_magnitudes > 0
    
    if np.any(force_mask):
        sc = ax.scatter(x[force_mask], y[force_mask], c=force_magnitudes[force_mask], 
                       s=30, cmap="coolwarm", alpha=0.8)
        ax.set_aspect("equal")
        ax.set_title(f"Force Distribution\nMean={force_magnitudes[force_mask].mean():.3f}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        plt.colorbar(sc, ax=ax)
    else:
        ax.set_title("No force applied")
        ax.set_aspect("equal")
    
    # 8. 统计信息
    ax = axes[1, 3]
    ax.axis('off')
    
    # 添加统计信息文本
    stats_text = f"""
    Mesh Statistics:
    - Nodes: {len(nodes)}
    - Elements: {len(elements)} (Q4)
    - Domain: {x.max():.2f} × {y.max():.2f}
    
    Material Properties:
    - E: {E_node.mean():.1f} ± {E_node.std():.1f}
    - ν: {nu_node.mean():.3f} ± {nu_node.std():.3f}
    
    Displacement:
    - u_x: [{displacement[:, 0].min():.3e}, {displacement[:, 0].max():.3e}]
    - u_y: [{displacement[:, 1].min():.3e}, {displacement[:, 1].max():.3e}]
    - Magnitude: {u_mag.max():.3e}
    
    Boundary Conditions:
    - Fixed nodes: {len(left_nodes)}
    - Traction edges: {len(right_edges)}
    """
    ax.text(0.1, 0.5, stats_text, transform=ax.transAxes, 
            verticalalignment='center', fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f"Converted Sample Visualization (Quadrilateral Mesh)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path.replace('.npz', '_visualization.png'), dpi=150, bbox_inches='tight')
    plt.show()


# -------------------------
# 测试转换的数据集（四边形版本）
# -------------------------
def test_converted_dataset_q4(npz_path, sample_idx=0):
    """
    测试转换后的数据集（四边形版本）
    """
    print(f"Testing converted dataset (Q4): {npz_path}")
    
    data = np.load(npz_path, allow_pickle=True)
    
    # 获取第一个样本
    coord = data['coord'][sample_idx]
    quad = data['quad'][sample_idx]  # 注意：这里使用'quad'而不是'tri'
    disp2D = data['disp2D'][sample_idx]
    right_edges = data['right_edges'][sample_idx]
    left_nodes = data['left_nodes'][sample_idx]
    E_node = data['E_node'][sample_idx]
    nu_node = data['nu_node'][sample_idx]
    boundary_info = data['boundary_info'][sample_idx].item()  # 转换为字典
    
    print(f"\nSample {sample_idx}:")
    print(f"  coord shape: {coord.shape}")
    print(f"  quad shape: {quad.shape}")  # 注意：这里输出'quad'
    print(f"  disp2D shape: {disp2D.shape}")
    print(f"  right_edges shape: {right_edges.shape}")
    print(f"  left_nodes shape: {left_nodes.shape}")
    print(f"  E_node shape: {E_node.shape}")
    print(f"  nu_node shape: {nu_node.shape}")
    print(f"  boundary_info keys: {boundary_info.keys()}")
    
    print(f"\nBoundary info:")
    print(f"  node_indices shape: {boundary_info['node_indices'].shape}")
    print(f"  force_vectors shape: {boundary_info['force_vectors'].shape}")
    print(f"  coordinates shape: {boundary_info['coordinates'].shape}")
    
    # 检查数据范围
    print(f"\nData ranges:")
    print(f"  E: min={E_node.min():.2f}, max={E_node.max():.2f}, mean={E_node.mean():.2f}")
    print(f"  ν: min={nu_node.min():.3f}, max={nu_node.max():.3f}, mean={nu_node.mean():.3f}")
    print(f"  u_x: min={disp2D[:, 0].min():.3e}, max={disp2D[:, 0].max():.3e}")
    print(f"  u_y: min={disp2D[:, 1].min():.3e}, max={disp2D[:, 1].max():.3e}")
    
    # 检查边界条件
    print(f"\nBoundary conditions:")
    print(f"  Fixed nodes (left): {len(left_nodes)}")
    print(f"  Traction edges (right): {len(right_edges)}")
    print(f"  Traction nodes (right): {len(boundary_info['node_indices'])}")
    
    # 检查网格质量
    print(f"\nMesh quality:")
    print(f"  Nodes: {coord.shape[0]}")
    print(f"  Quadrilaterals: {quad.shape[0]}")
    
    # 计算四边形面积（通过分割为两个三角形）
    def triangle_area(p1, p2, p3):
        return 0.5 * abs(np.cross(p2-p1, p3-p1))
    
    areas = []
    for q in quad:
        n1, n2, n3, n4 = q
        p1, p2, p3, p4 = coord[n1], coord[n2], coord[n3], coord[n4]
        # 将四边形分割为两个三角形
        area1 = triangle_area(p1, p2, p3)
        area2 = triangle_area(p1, p3, p4)
        areas.append(area1 + area2)
    
    areas = np.array(areas)
    print(f"  Quadrilateral areas: min={areas.min():.3e}, max={areas.max():.3e}, mean={areas.mean():.3e}")
    
    # 检查是否有零或负面积
    if np.any(areas <= 0):
        print(f"  WARNING: Found {np.sum(areas <= 0)} quadrilaterals with non-positive area!")
    else:
        print(f"  All quadrilaterals have positive area ✓")
    
    # 检查四边形形状质量（通过边长比）
    edge_lengths = []
    for q in quad:
        n1, n2, n3, n4 = q
        p1, p2, p3, p4 = coord[n1], coord[n2], coord[n3], coord[n4]
        # 计算四条边的长度
        edges = [
            np.linalg.norm(p2 - p1),
            np.linalg.norm(p3 - p2),
            np.linalg.norm(p4 - p3),
            np.linalg.norm(p1 - p4)
        ]
        edge_lengths.extend(edges)
    
    edge_lengths = np.array(edge_lengths)
    print(f"  Edge lengths: min={edge_lengths.min():.3e}, max={edge_lengths.max():.3e}, mean={edge_lengths.mean():.3e}")
    
    return True


# -------------------------
# 创建训练/测试分割（与原代码相同）
# -------------------------
def create_train_test_split(npz_path, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    创建训练/验证/测试分割
    """
    print(f"Creating train/val/test split from {npz_path}")
    
    # 加载数据
    data = np.load(npz_path, allow_pickle=True)
    num_samples = len(data['coord'])
    
    # 随机打乱索引
    indices = np.arange(num_samples)
    np.random.seed(42)  # 为了可重复性
    np.random.shuffle(indices)
    
    # 计算分割点
    n_train = int(num_samples * train_ratio)
    n_val = int(num_samples * val_ratio)
    n_test = num_samples - n_train - n_val
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train+n_val]
    test_indices = indices[n_train+n_val:]
    
    print(f"Total samples: {num_samples}")
    print(f"Train samples: {len(train_indices)} ({len(train_indices)/num_samples*100:.1f}%)")
    print(f"Val samples: {len(val_indices)} ({len(val_indices)/num_samples*100:.1f}%)")
    print(f"Test samples: {len(test_indices)} ({len(test_indices)/num_samples*100:.1f}%)")
    
    # 保存分割索引
    split_info = {
        'train': train_indices.tolist(),
        'val': val_indices.tolist(),
        'test': test_indices.tolist(),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio
    }
    
    split_path = os.path.join(output_dir, 'split_indices_q4.json')
    with open(split_path, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"Split indices saved to: {split_path}")
    
    return split_info


# -------------------------
# 主函数（四边形版本）
# -------------------------
def main_q4():
    # 参数设置
    h5_path = "./physics_training_data_beam/hyperelastic_dataset_physics.h5"
    output_dir = "./training_data_beam_q4"
    output_npz = os.path.join(output_dir, "hyperelastic_training_data_q4.npz")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 检查HDF5文件是否存在
    if not os.path.exists(h5_path):
        print(f"Error: HDF5 file not found at {h5_path}")
        print("Please run the data generation script first.")
        return
    
    # 检查网格信息文件是否存在
    mesh_info_path = 'physics_training_data_beam/mesh_info.npz'
    if not os.path.exists(mesh_info_path):
        print(f"Error: Mesh info file not found at {mesh_info_path}")
        print("This file should be generated by the data generation script.")
        return
    
    # 转换数据（保持四边形网格）
    convert_h5_to_training_format_q4(
        h5_path=h5_path,
        output_path=output_npz,
        num_samples=1000,  # 可以根据需要调整
        visualize=True
    )
    

if __name__ == "__main__":
    main_q4()