import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
import argparse
from model_dict import get_model

# -----------------------------
# 从训练文件中导入必要的函数
# -----------------------------
def elasticity_matrix_vectorized(E_vec, nu_vec, mode="plane_stress", device="cpu", dtype=torch.float32):
    """
    批量计算材料矩阵 C
    E_vec: (N,) 弹性模量向量
    nu_vec: (N,) 泊松比向量
    返回: (N, 3, 3) 材料矩阵
    """
    if mode == "plane_stress":
        fac = E_vec / (1.0 - nu_vec**2)  # (N,)
        # 构造 C 矩阵
        C = torch.zeros((len(E_vec), 3, 3), device=device, dtype=dtype)
        C[:, 0, 0] = 1.0
        C[:, 1, 1] = 1.0
        C[:, 0, 1] = nu_vec
        C[:, 1, 0] = nu_vec
        C[:, 2, 2] = (1.0 - nu_vec) / 2.0
        C = fac[:, None, None] * C  # 广播乘法
    elif mode == "plane_strain":
        fac = E_vec / ((1.0 + nu_vec) * (1.0 - 2.0 * nu_vec))
        C = torch.zeros((len(E_vec), 3, 3), device=device, dtype=dtype)
        C[:, 0, 0] = 1.0 - nu_vec
        C[:, 1, 1] = 1.0 - nu_vec
        C[:, 0, 1] = nu_vec
        C[:, 1, 0] = nu_vec
        C[:, 2, 2] = (1.0 - 2.0 * nu_vec) / 2.0
        C = fac[:, None, None] * C
    else:
        raise ValueError("mode must be plane_stress or plane_strain")
    return C

def total_potential_energy_T3_with_materials_and_random_force(
    xy, tri, right_edges, left_nodes,
    model, E_nodes, nu_nodes, node_forces, boundary_coords, boundary_forces,
    use_soft_dirichlet=True,
    Lx=5.0,
    mode="plane_stress",
    dtype=torch.float32
):
    """
    考虑材料变化和随机力的总势能计算
    xy: (N,2) torch
    tri: (T,3) torch long
    right_edges: (Eb,2) torch long
    left_nodes: (L,) torch long
    E_nodes: (N,) 节点弹性模量
    nu_nodes: (N,) 节点泊松比
    node_forces: (N,2) 节点力向量
    model(xy[None], None) -> (1,N,2) or (1,N,out)
    """
    device = xy.device

    # ---- predicted displacement
    xy_domain = xy.unsqueeze(0)  # (1,N,2)

    # 将材料属性和力信息作为函数输入传递给模型
    fun_material = torch.cat([E_nodes.unsqueeze(1), nu_nodes.unsqueeze(1), node_forces[:, 0].unsqueeze(1)], dim=1).unsqueeze(0)  # (1,N,3)
    uv_raw = model(xy_domain, fun_material)

    # robust: accept (1,N,2) or (N,2)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)

    # ---- enforce u=v=0 at x=0
    if use_soft_dirichlet:
        # continuous mask: free = x/Lx
        free = (xy[:, 0] / Lx).clamp(0.0, 1.0)  # (N,)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        if left_nodes.numel() > 0:
            free[left_nodes] = 0.0
    uv = uv_raw * free[:, None]  # (N,2)

    # ---- internal energy: sum_e 0.5 * e^T C e * A
    nodes = tri                          # (T,3)
    x1 = xy[nodes[:, 0]]                 # (T,2)
    x2 = xy[nodes[:, 1]]
    x3 = xy[nodes[:, 2]]

    u1 = uv[nodes[:, 0]]                 # (T,2)
    u2 = uv[nodes[:, 1]]
    u3 = uv[nodes[:, 2]]
    
    # 获取节点的材料属性
    E1 = E_nodes[nodes[:, 0]]
    E2 = E_nodes[nodes[:, 1]]
    E3 = E_nodes[nodes[:, 2]]
    nu1 = nu_nodes[nodes[:, 0]]
    nu2 = nu_nodes[nodes[:, 1]]
    nu3 = nu_nodes[nodes[:, 2]]
    
    # 使用三角形中心点的材料属性（平均）
    E_avg = (E1 + E2 + E3) / 3.0
    nu_avg = (nu1 + nu2 + nu3) / 3.0

    x1x, x1y = x1[:, 0], x1[:, 1]
    x2x, x2y = x2[:, 0], x2[:, 1]
    x3x, x3y = x3[:, 0], x3[:, 1]

    det = (x2x - x1x) * (x3y - x1y) - (x2y - x1y) * (x3x - x1x)
    A = 0.5 * torch.abs(det)                      # (T,)
    A = torch.clamp(A, min=1e-12)

    b1 = x2y - x3y
    b2 = x3y - x1y
    b3 = x1y - x2y
    c1 = x3x - x2x
    c2 = x1x - x3x
    c3 = x2x - x1x

    inv2A = 1.0 / (2.0 * A)

    u1xv, u1yv = u1[:, 0], u1[:, 1]
    u2xv, u2yv = u2[:, 0], u2[:, 1]
    u3xv, u3yv = u3[:, 0], u3[:, 1]

    exx = inv2A * (b1 * u1xv + b2 * u2xv + b3 * u3xv)
    eyy = inv2A * (c1 * u1yv + c2 * u2yv + c3 * u3yv)
    gxy = inv2A * (c1 * u1xv + c2 * u2xv + c3 * u3xv + b1 * u1yv + b2 * u2yv + b3 * u3yv)

    strain = torch.stack([exx, eyy, gxy], dim=1)     # (T,3)
    
    # 为每个单元计算材料矩阵
    C_batch = elasticity_matrix_vectorized(E_avg, nu_avg, mode=mode, device=device, dtype=dtype)  # (T,3,3)
    
    # 计算应力
    stress = torch.bmm(C_batch, strain.unsqueeze(-1)).squeeze(-1)  # (T,3)
    
    # 计算应变能密度
    w_int = 0.5 * torch.sum(strain * stress, dim=1)  # (T,)
    U = torch.sum(w_int * A)

    # ---- external work from node forces (随机力边界条件)
    # 节点力点乘位移
    W = torch.sum(node_forces * uv) / (len(boundary_coords)) * Lx  # 标量，所有节点的力做功之和

    Pi = U - W
    return Pi, U.detach(), W.detach(), uv, stress.detach()

def load_model_and_samples(args, device, dtype):
    """加载模型和测试样本，处理模型参数不匹配问题"""
    # 先创建空模型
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
    
    # 加载训练好的模型权重
    model_path = os.path.join(args.out_dir, "model_final.pt")
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        print(f"Loaded final model from {model_path}")
    else:
        # 尝试加载epoch模型
        epochs = [f for f in os.listdir(args.out_dir) 
                 if f.startswith("model_epoch") and f.endswith(".pt")]
        if epochs:
            latest = max(epochs, key=lambda x: int(x.split("epoch")[1].split(".")[0]))
            model_path = os.path.join(args.out_dir, latest)
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint)
            print(f"Loaded model from {model_path}")
        else:
            raise FileNotFoundError(f"No model found in {args.out_dir}")
    
    model.eval()
    
    # 加载数据集
    data = np.load(args.path, allow_pickle=True)
    
    coords = data["coord"]
    tris = data["tri"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    E_nodes_list = data["E_node"]
    nu_nodes_list = data["nu_node"]
    boundary_info_list = data["boundary_info"]
    
    # 获取测试样本
    test_samples = []
    for i in args.pick_samples:
        if i >= len(coords):
            print(f"Warning: Sample index {i} exceeds dataset size {len(coords)}")
            continue
            
        # 获取边界信息
        boundary_info = boundary_info_list[i]
        boundary_nodes = boundary_info['node_indices']
        boundary_forces = boundary_info['force_vectors']
        boundary_coords = boundary_info['coordinates']
        
        # 创建完整的节点力向量
        n_nodes = len(coords[i])
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        if len(boundary_nodes) > 0:
            node_forces[boundary_nodes] = boundary_forces
        
        sample = {
            "gid": int(i),
            "xy": coords[i].astype(np.float32),
            "tri": tris[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
            "E_node": E_nodes_list[i].astype(np.float32),
            "nu_node": nu_nodes_list[i].astype(np.float32),
            "node_forces": node_forces,
            "boundary_nodes": boundary_nodes,
            "boundary_forces": boundary_forces,
            "boundary_coords": boundary_coords,
        }
        test_samples.append(sample)
        print(f"Loaded sample {i}: nodes={len(coords[i])}, E_mean={E_nodes_list[i].mean():.1f}, "
              f"force_nodes={len(boundary_nodes)}")
    
    print(f"Loaded {len(test_samples)} test samples")
    return model, test_samples

def compute_predictions(model, samples, args, device, dtype):
    """计算预测结果"""
    predictions = []
    
    for sid, s in enumerate(samples):
        xy = torch.tensor(s["xy"], device=device, dtype=dtype)
        tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
        right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
        left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
        E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
        nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
        node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)
        boundary_coords = torch.tensor(s["boundary_coords"], device=device, dtype=dtype)
        boundary_forces = torch.tensor(s["boundary_forces"], device=device, dtype=dtype)
        
        with torch.no_grad():
            Pi, U, W, uv_pred, stress = total_potential_energy_T3_with_materials_and_random_force(
                xy, tri, right_edges, left_nodes,
                model, E_node, nu_node, node_forces, boundary_coords, boundary_forces,
                use_soft_dirichlet=args.use_soft_dirichlet,
                Lx=args.Lx,
                mode=args.mode,
                dtype=dtype
            )
        
        # 计算位移幅值
        uv_pred_np = uv_pred.cpu().numpy()
        uv_exact_np = s["uv_exact"]
        
        umag_pred = np.sqrt(uv_pred_np[:, 0]**2 + uv_pred_np[:, 1]**2)
        umag_exact = np.sqrt(uv_exact_np[:, 0]**2 + uv_exact_np[:, 1]**2)
        umag_error = np.abs(umag_pred - umag_exact)
        
        # 计算相对误差
        u_error = np.abs(uv_pred_np[:, 0] - uv_exact_np[:, 0])
        v_error = np.abs(uv_pred_np[:, 1] - uv_exact_np[:, 1])
        
        # 计算相对L2误差
        l2_u = np.sqrt(np.mean(u_error**2))
        l2_v = np.sqrt(np.mean(v_error**2))
        ref_u = np.sqrt(np.mean(uv_exact_np[:, 0]**2)) + 1e-12
        ref_v = np.sqrt(np.mean(uv_exact_np[:, 1]**2)) + 1e-12
        rel_l2_u = l2_u / ref_u
        rel_l2_v = l2_v / ref_v
        
        # 计算力统计
        force_magnitudes = np.sqrt(np.sum(s["node_forces"]**2, axis=1))
        force_nonzero = force_magnitudes[force_magnitudes > 0]
        force_mean = force_nonzero.mean() if len(force_nonzero) > 0 else 0.0
        
        predictions.append({
            "gid": s["gid"],
            "xy": s["xy"],
            "E_node": s["E_node"],
            "nu_node": s["nu_node"],
            "node_forces": s["node_forces"],
            "umag_exact": umag_exact,
            "umag_pred": umag_pred,
            "umag_error": umag_error,
            "rel_l2_u": rel_l2_u,
            "rel_l2_v": rel_l2_v,
            "Pi": Pi.item(),
            "U": U.item(),
            "W": W.item(),
            "force_mean": force_mean,
            "force_nodes": len(force_nonzero),
        })
        
        if sid % 5 == 0:
            print(f"Processed sample {sid}: L2(u)={rel_l2_u:.3e}, L2(v)={rel_l2_v:.3e}, "
                  f"force_mean={force_mean:.3f}")
    
    return predictions

def create_visualization(predictions, args, n_samples=9):
    if len(predictions) < n_samples:
        n_samples = len(predictions)

    indices = np.linspace(0, len(predictions)-1, n_samples, dtype=int)
    selected_samples = [predictions[i] for i in indices]

    fig = plt.figure(figsize=(32, 10))

    # ✅ 多开一列放 colorbar：总列数 = n_samples + 1
    # ✅ width_ratios 控制：最后一列（colorbar列）窄一些
    gs = GridSpec(
        6, n_samples + 1,
        figure=fig,
        hspace=0.05,
        wspace=0.02,
        width_ratios=[1.0]*n_samples + [0.06]
    )

    cmap_E = 'viridis'
    cmap_nu = 'plasma'
    cmap_force = 'hot'
    cmap_disp = 'rainbow'
    cmap_error = 'rainbow'

    # 记录每一行最后一个 scatter，用来做统一 colorbar
    last_sc = [None]*6

    for col_idx, sample in enumerate(selected_samples):
        xy = sample["xy"]
        x = xy[:, 0]
        y = xy[:, 1]

        # row 0 force
        ax = fig.add_subplot(gs[0, col_idx])
        force_mag = np.sqrt(np.sum(sample["node_forces"]**2, axis=1))
        sc0 = ax.scatter(x, y, c=force_mag, s=10, cmap=cmap_force)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        last_sc[0] = sc0

        # row 1 E
        ax = fig.add_subplot(gs[1, col_idx])
        sc1 = ax.scatter(x, y, c=sample["E_node"], s=10, cmap=cmap_E)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        last_sc[1] = sc1

        # row 2 nu
        ax = fig.add_subplot(gs[2, col_idx])
        sc2 = ax.scatter(x, y, c=sample["nu_node"], s=10, cmap=cmap_nu)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        last_sc[2] = sc2

        # row 3 exact disp
        vmin = min(sample["umag_exact"].min(), sample["umag_pred"].min())
        vmax = max(sample["umag_exact"].max(), sample["umag_pred"].max())

        ax = fig.add_subplot(gs[3, col_idx])
        sc3 = ax.scatter(x, y, c=sample["umag_exact"], s=10, cmap=cmap_disp, vmin=vmin, vmax=vmax)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        last_sc[3] = sc3

        # row 4 pred disp
        ax = fig.add_subplot(gs[4, col_idx])
        sc4 = ax.scatter(x, y, c=sample["umag_pred"], s=10, cmap=cmap_disp, vmin=vmin, vmax=vmax)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        last_sc[4] = sc4

        # row 5 error
        ax = fig.add_subplot(gs[5, col_idx])
        sc5 = ax.scatter(x, y, c=sample["umag_error"], s=10, cmap=cmap_error)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        last_sc[5] = sc5

    # ✅ colorbar 放到最后一列（n_samples 这一列），每一行一个
    for r in range(6):
        cax = fig.add_subplot(gs[r, n_samples])
        cb = fig.colorbar(last_sc[r], cax=cax)
        # 可选：让刻度小一点，不然挤
        cb.ax.tick_params(labelsize=8)

    output_path = os.path.join(args.out_dir, "6x18_material_force_analysis.png")
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {output_path}")

def create_statistics_plot(predictions, args):
    """创建统计信息图"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. 误差分布
    rel_l2_u = [p["rel_l2_u"] for p in predictions]
    rel_l2_v = [p["rel_l2_v"] for p in predictions]
    
    ax = axes[0, 0]
    ax.hist(rel_l2_u, bins=30, alpha=0.7, label=f'u (mean={np.mean(rel_l2_u):.2e})')
    ax.hist(rel_l2_v, bins=30, alpha=0.7, label=f'v (mean={np.mean(rel_l2_v):.2e})')
    ax.set_xlabel('Relative L2 Error')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 误差vs材料属性
    E_means = [np.mean(p["E_node"]) for p in predictions]
    nu_means = [np.mean(p["nu_node"]) for p in predictions]
    force_means = [p["force_mean"] for p in predictions]
    
    ax = axes[0, 1]
    sc = ax.scatter(E_means, rel_l2_u, c=force_means, cmap='hot', s=50, alpha=0.7)
    ax.set_xlabel('Mean Elastic Modulus E')
    ax.set_ylabel('Rel L2 Error (u)')
    ax.set_title('Error vs Material & Force')
    plt.colorbar(sc, ax=ax, label='Mean Force Magnitude')
    ax.grid(True, alpha=0.3)
    
    # 3. 能量统计
    Pi_values = [p["Pi"] for p in predictions]
    U_values = [p["U"] for p in predictions]
    W_values = [p["W"] for p in predictions]
    
    ax = axes[0, 2]
    ax.scatter(range(len(Pi_values)), Pi_values, s=20, alpha=0.7, label='Total Energy (Π)')
    ax.scatter(range(len(U_values)), U_values, s=20, alpha=0.7, label='Internal Energy (U)')
    ax.scatter(range(len(W_values)), W_values, s=20, alpha=0.7, label='External Work (W)')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Energy')
    ax.set_title('Energy Statistics')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 材料分布统计
    all_E = np.concatenate([p["E_node"] for p in predictions])
    all_nu = np.concatenate([p["nu_node"] for p in predictions])
    
    ax = axes[1, 0]
    ax.hist(all_E, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax.set_xlabel('Elastic Modulus E')
    ax.set_ylabel('Frequency')
    ax.set_title(f'E Distribution (mean={np.mean(all_E):.1f}, std={np.std(all_E):.1f})')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    ax.hist(all_nu, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    ax.set_xlabel('Poisson Ratio ν')
    ax.set_ylabel('Frequency')
    ax.set_title(f'ν Distribution (mean={np.mean(all_nu):.3f}, std={np.std(all_nu):.3f})')
    ax.grid(True, alpha=0.3)
    
    # 5. 力分布统计
    all_forces = np.concatenate([p["node_forces"] for p in predictions])
    force_magnitudes = np.sqrt(np.sum(all_forces**2, axis=1))
    force_nonzero = force_magnitudes[force_magnitudes > 0]
    
    ax = axes[1, 2]
    if len(force_nonzero) > 0:
        ax.hist(force_nonzero, bins=50, alpha=0.7, color='gold', edgecolor='black')
        ax.set_xlabel('Force Magnitude')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Force Distribution (mean={force_nonzero.mean():.3f})')
    else:
        ax.text(0.5, 0.5, 'No Force Applied', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Force Distribution')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    stats_path = os.path.join(args.out_dir, "material_force_statistics.png")
    plt.savefig(stats_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"Saved statistics plot to {stats_path}")
    
    # 打印汇总统计信息
    print("\n" + "="*80)
    print("SUMMARY STATISTICS:")
    print(f"Mean Relative L2 Error (u): {np.mean(rel_l2_u):.3e} ± {np.std(rel_l2_u):.3e}")
    print(f"Mean Relative L2 Error (v): {np.mean(rel_l2_v):.3e} ± {np.std(rel_l2_v):.3e}")
    print(f"Material Statistics:")
    print(f"  E: mean={np.mean(all_E):.2f}, std={np.std(all_E):.2f}")
    print(f"  ν: mean={np.mean(all_nu):.4f}, std={np.std(all_nu):.4f}")
    print(f"Force Statistics:")
    if len(force_nonzero) > 0:
        print(f"  Force: mean={force_nonzero.mean():.3f}, std={force_nonzero.std():.3f}")
        print(f"  Nodes with force: {len(force_nonzero)}")
    else:
        print(f"  No force applied in any sample")
    print(f"Energy Statistics:")
    print(f"  Π: mean={np.mean(Pi_values):.3e}, std={np.std(Pi_values):.3e}")
    print(f"  U: mean={np.mean(U_values):.3e}, std={np.std(U_values):.3e}")
    print(f"  W: mean={np.mean(W_values):.3e}, std={np.std(W_values):.3e}")
    print("="*80)

def analyze_training_history(args):
    """分析训练历史"""
    metrics_path = os.path.join(args.out_dir, "metrics_history.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            history = json.load(f)
        
        epochs = [entry["epoch"] for entry in history]
        l2_u = [entry["mean_rel_L2_u"] for entry in history]
        l2_v = [entry["mean_rel_L2_v"] for entry in history]
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        color1 = 'tab:blue'
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Rel L2 Error (u)', color=color1)
        ax1.semilogy(epochs, l2_u, color=color1, label='u', linewidth=2)
        ax1.tick_params(axis='y', labelcolor=color1)
        
        ax2 = ax1.twinx()
        color2 = 'tab:red'
        ax2.set_ylabel('Rel L2 Error (v)', color=color2)
        ax2.semilogy(epochs, l2_v, color=color2, label='v', linewidth=2)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        plt.title('Training History - Relative L2 Errors')
        fig.tight_layout()
        
        history_path = os.path.join(args.out_dir, "training_history.png")
        plt.savefig(history_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved training history plot to {history_path}")

def create_individual_sample_plots(predictions, args, sample_indices=None):
    """为个别样本创建详细的可视化"""
    if sample_indices is None:
        sample_indices = [0, min(5, len(predictions)-1)]
    
    for idx in sample_indices:
        if idx >= len(predictions):
            continue
            
        sample = predictions[idx]
        xy = sample["xy"]
        x = xy[:, 0]
        y = xy[:, 1]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. 材料分布
        ax = axes[0, 0]
        sc = ax.scatter(x, y, c=sample["E_node"], s=20, cmap='viridis')
        ax.set_aspect('equal')
        ax.set_title(f'Elastic Modulus E\nMean={sample["E_node"].mean():.1f}')
        plt.colorbar(sc, ax=ax)
        
        ax = axes[0, 1]
        sc = ax.scatter(x, y, c=sample["nu_node"], s=20, cmap='plasma')
        ax.set_aspect('equal')
        ax.set_title(f'Poisson Ratio ν\nMean={sample["nu_node"].mean():.3f}')
        plt.colorbar(sc, ax=ax)
        
        # 2. 力分布
        ax = axes[0, 2]
        force_mag = np.sqrt(np.sum(sample["node_forces"]**2, axis=1))
        sc = ax.scatter(x, y, c=force_mag, s=20, cmap='hot')
        ax.set_aspect('equal')
        ax.set_title(f'Force Distribution\nMean={sample["force_mean"]:.3f}')
        plt.colorbar(sc, ax=ax)
        
        # 3. 参考位移
        ax = axes[1, 0]
        sc = ax.scatter(x, y, c=sample["umag_exact"], s=20, cmap='rainbow')
        ax.set_aspect('equal')
        ax.set_title('Reference Displacement')
        plt.colorbar(sc, ax=ax)
        
        # 4. 预测位移
        ax = axes[1, 1]
        sc = ax.scatter(x, y, c=sample["umag_pred"], s=20, cmap='rainbow')
        ax.set_aspect('equal')
        ax.set_title('Predicted Displacement')
        plt.colorbar(sc, ax=ax)
        
        # 5. 误差
        ax = axes[1, 2]
        sc = ax.scatter(x, y, c=sample["umag_error"], s=20, cmap='rainbow')
        ax.set_aspect('equal')
        ax.set_title(f'Error\nL2(u)={sample["rel_l2_u"]:.3e}, L2(v)={sample["rel_l2_v"]:.3e}')
        plt.colorbar(sc, ax=ax)
        
        plt.suptitle(f'Sample {sample["gid"]} - Detailed Analysis', fontsize=16)
        plt.tight_layout()
        
        output_path = os.path.join(args.out_dir, f"sample_{sample['gid']}_detailed.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved detailed plot for sample {sample['gid']} to {output_path}")

def main():
    parser = argparse.ArgumentParser("Analyze material-aware PINO/Transolver results with random forces")
    
    # 使用与训练时相同的参数
    parser.add_argument("--path", type=str, default="./data/elasticity/dataset_with_node_materials_and_random_force.npz")
    parser.add_argument("--out_dir", type=str, default="./results_pino_transolver_materials_random_force")
    parser.add_argument("--pick_samples", type=int, nargs='+', default=[100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800])
    # parser.add_argument("--pick_samples", type=int, nargs='+', default=[101, 201, 301, 401, 501, 601, 701, 801, 901, 1001, 1101, 1201, 1301, 1401, 1501, 1601, 1701, 1801])
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--mode", type=str, default="plane_stress")
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    
    # 模型参数（需与训练时一致）
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)
    parser.add_argument("--fun_dim", type=int, default=3)  # E + nu + force_x
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    
    print(f"Using device: {device}")
    print(f"Output directory: {args.out_dir}")
    print(f"Dataset: {args.path}")
    print(f"Sample indices: {args.pick_samples}")
    
    # 创建分析目录
    analysis_dir = os.path.join(args.out_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    
    try:
        # 1. 加载模型和样本
        print("\n" + "="*80)
        print("Loading model and samples...")
        model, test_samples = load_model_and_samples(args, device, dtype)
        
        # 2. 计算预测
        print("\n" + "="*80)
        print("Computing predictions...")
        predictions = compute_predictions(model, test_samples, args, device, dtype)
        
        # 3. 创建6x18可视化（包含力分布）
        print("\n" + "="*80)
        print("Creating 6x18 visualization...")
        create_visualization(predictions, args, n_samples=min(18, len(predictions)))
        
        # 4. 创建统计信息图
        print("\n" + "="*80)
        print("Creating statistics plots...")
        create_statistics_plot(predictions, args)
        
        # 5. 分析训练历史
        print("\n" + "="*80)
        print("Analyzing training history...")
        analyze_training_history(args)
        
        # 6. 创建个别样本的详细图
        print("\n" + "="*80)
        print("Creating individual sample plots...")
        create_individual_sample_plots(predictions, args, sample_indices=[0, 1, 2])
        
        # 7. 保存预测结果
        predictions_path = os.path.join(args.out_dir, "predictions_random_force.npz")
        np.savez(predictions_path, predictions=predictions)
        print(f"\nSaved predictions to {predictions_path}")
        
        print("\n" + "="*80)
        print("Analysis completed successfully!")
        print(f"Results saved in: {args.out_dir}")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 