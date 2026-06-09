import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
import argparse
from model_dict import get_model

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
    model_path = os.path.join(args.out_dir, "model_epoch217.pt")
    if os.path.exists(model_path):
        # 先加载权重
        checkpoint = torch.load(model_path, map_location=device)
        
        # 检查是否有缺失的键
        model_state_dict = model.state_dict()
        
        # 方法1: 只加载匹配的键
        pretrained_dict = {k: v for k, v in checkpoint.items() 
                          if k in model_state_dict and v.size() == model_state_dict[k].size()}
        
        # 方法2: 如果有新的参数，用默认值初始化
        for k in model_state_dict:
            if k not in checkpoint:
                print(f"Warning: Parameter '{k}' not found in checkpoint, using default initialization")
        
        # 加载匹配的参数
        model_state_dict.update(pretrained_dict)
        model.load_state_dict(model_state_dict, strict=False)
        
        print(f"Loaded model from {model_path}")
        print(f"Loaded {len(pretrained_dict)}/{len(model_state_dict)} parameters")
    else:
        # 尝试加载最新的epoch
        epochs = [f for f in os.listdir(args.out_dir) 
                 if f.startswith("model_epoch") and f.endswith(".pt")]
        if epochs:
            latest = max(epochs, key=lambda x: int(x.split("epoch")[1].split(".")[0]))
            model_path = os.path.join(args.out_dir, latest)
            checkpoint = torch.load(model_path, map_location=device)
            
            # 使用相同的策略加载
            model_state_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint.items() 
                              if k in model_state_dict and v.size() == model_state_dict[k].size()}
            
            for k in model_state_dict:
                if k not in checkpoint:
                    print(f"Warning: Parameter '{k}' not found in checkpoint, using default initialization")
            
            model_state_dict.update(pretrained_dict)
            model.load_state_dict(model_state_dict, strict=False)
            
            print(f"Loaded model from {model_path}")
            print(f"Loaded {len(pretrained_dict)}/{len(model_state_dict)} parameters")
        else:
            raise FileNotFoundError(f"No model found in {args.out_dir}")
    
    model.eval()
    
    # 加载数据集
    data = np.load(args.path, allow_pickle=True)
    
    # 获取测试样本索引
    test_samples = []
    for i in args.pick_samples:
        print(f"data is start index: {i+1}/{len(args.pick_samples)}")
        if i >= len(data["coord"]):
            break
            
        sample = {
            "gid": int(i),
            "xy": data["coord"][i].astype(np.float32),
            "tri": data["tri"][i].astype(np.int64),
            "uv_exact": data["disp2D"][i].astype(np.float32),
            "right_edges": data["right_edges"][i].astype(np.int64),
            "left_nodes": data["left_nodes"][i].astype(np.int64),
            "E_node": data["E_node"][i].astype(np.float32),
            "nu_node": data["nu_node"][i].astype(np.float32),
        }
        test_samples.append(sample)
    
    print(f"Loaded {len(test_samples)} test samples")
    return model, test_samples

def compute_predictions(model, samples, args, device, dtype):
    """计算预测结果"""
    predictions = []
    
    # 导入训练时使用的能量函数
    from exp_elas_PINO_transolver_g_m import (
        total_potential_energy_T3_with_materials,
        elasticity_matrix_vectorized
    )
    
    for sid, s in enumerate(samples):
        xy = torch.tensor(s["xy"], device=device, dtype=dtype)
        tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
        right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
        left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
        E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
        nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
        
        with torch.no_grad():
            Pi, U, W, uv_pred, stress = total_potential_energy_T3_with_materials(
                xy, tri, right_edges, left_nodes,
                model, E_node, nu_node,
                traction=(args.tx, args.ty),
                Lx=args.Lx,
                use_soft_dirichlet=args.use_soft_dirichlet,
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
        
        predictions.append({
            "gid": s["gid"],
            "xy": s["xy"],
            "E_node": s["E_node"],
            "nu_node": s["nu_node"],
            "umag_exact": umag_exact,
            "umag_pred": umag_pred,
            "umag_error": umag_error,
            "rel_l2_u": rel_l2_u,
            "rel_l2_v": rel_l2_v,
            "Pi": Pi.item(),
            "U": U.item(),
            "W": W.item(),
        })
        
        if sid % 10 == 0:
            print(f"Processed sample {sid}: L2(u)={rel_l2_u:.3e}, L2(v)={rel_l2_v:.3e}")
    
    return predictions

def create_5x9_visualization(predictions, args, n_samples=15):
    """创建5行9列的可视化图"""
    if len(predictions) < n_samples:
        n_samples = len(predictions)
        print(f"Warning: Only {n_samples} samples available")
    
    # 选择9个样本（均匀分布）
    indices = np.linspace(0, len(predictions)-1, n_samples, dtype=int)
    selected_samples = [predictions[i] for i in indices]
    
    # 创建图形
    fig = plt.figure(figsize=(26, 8))
    gs = GridSpec(5, n_samples, figure=fig, hspace=0.05, wspace=0.05)
    
    # 准备颜色映射
    cmap_E = 'viridis'
    cmap_nu = 'plasma'
    cmap_disp = 'rainbow'
    cmap_error = 'rainbow'
    
    for col_idx, sample in enumerate(selected_samples):
        xy = sample["xy"]
        x = xy[:, 0]
        y = xy[:, 1]
        
        # 第1行：弹性模量 E
        ax = fig.add_subplot(gs[0, col_idx])
        sc = ax.scatter(x, y, c=sample["E_node"], s=10, cmap=cmap_E, 
                       vmin=sample["E_node"].min(), vmax=sample["E_node"].max())
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # ========== 去除边框 ==========
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        # 添加颜色条（只在第一列和最后一列显示）
        if col_idx == n_samples-1:
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
        
        # 第2行：泊松比 ν
        ax = fig.add_subplot(gs[1, col_idx])
        sc = ax.scatter(x, y, c=sample["nu_node"], s=10, cmap=cmap_nu,
                       vmin=sample["nu_node"].min(), vmax=sample["nu_node"].max())
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # ========== 去除边框 ==========
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        if col_idx == n_samples-1:
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
        
        # 第3行：参考解 (Reference)
        ax = fig.add_subplot(gs[2, col_idx])
        # 使用位移幅值作为参考
        vmin = min(sample["umag_exact"].min(), sample["umag_pred"].min())
        vmax = max(sample["umag_exact"].max(), sample["umag_pred"].max())
        
        sc = ax.scatter(x, y, c=sample["umag_exact"], s=10, cmap=cmap_disp,
                       vmin=vmin, vmax=vmax)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # ========== 去除边框 ==========
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        if col_idx == n_samples-1:
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
        
        # 第4行：预测解 (Prediction)
        ax = fig.add_subplot(gs[3, col_idx])
        sc = ax.scatter(x, y, c=sample["umag_pred"], s=10, cmap=cmap_disp,
                       vmin=vmin, vmax=vmax)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # ========== 去除边框 ==========
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        if col_idx == n_samples-1:
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
        
        # 第5行：误差 (Error)
        ax = fig.add_subplot(gs[4, col_idx])
        sc = ax.scatter(x, y, c=sample["umag_error"], s=10, cmap=cmap_error,
                       vmin=0, vmax=sample["umag_error"].max())
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # ========== 去除边框 ==========
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        if col_idx == n_samples-1:
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
    
    # 保存图形
    output_path = os.path.join(args.out_dir, "5x9_material_analysis.png")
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
    
    ax = axes[0, 1]
    sc = ax.scatter(E_means, rel_l2_u, c=nu_means, cmap='plasma', s=50, alpha=0.7)
    ax.set_xlabel('Mean Elastic Modulus E')
    ax.set_ylabel('Rel L2 Error (u)')
    ax.set_title('Error vs Material Properties')
    plt.colorbar(sc, ax=ax, label='Mean Poisson Ratio ν')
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
    
    # 5. 材料相关性
    ax = axes[1, 2]
    sc = ax.scatter(all_E, all_nu, s=1, alpha=0.3)
    ax.set_xlabel('Elastic Modulus E')
    ax.set_ylabel('Poisson Ratio ν')
    ax.set_title('Material Correlation')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    stats_path = os.path.join(args.out_dir, "material_statistics.png")
    plt.savefig(stats_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved statistics plot to {stats_path}")
    
    # 打印汇总统计信息
    print("\n" + "="*80)
    print("SUMMARY STATISTICS:")
    print(f"Mean Relative L2 Error (u): {np.mean(rel_l2_u):.3e} ± {np.std(rel_l2_u):.3e}")
    print(f"Mean Relative L2 Error (v): {np.mean(rel_l2_v):.3e} ± {np.std(rel_l2_v):.3e}")
    print(f"Material Statistics:")
    print(f"  E: mean={np.mean(all_E):.2f}, std={np.std(all_E):.2f}, min={np.min(all_E):.2f}, max={np.max(all_E):.2f}")
    print(f"  ν: mean={np.mean(all_nu):.4f}, std={np.std(all_nu):.4f}, min={np.min(all_nu):.4f}, max={np.max(all_nu):.4f}")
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

def main():
    parser = argparse.ArgumentParser("Analyze material-aware PINO/Transolver results")
    
    # 使用与训练时相同的参数
    parser.add_argument("--path", type=str, default="./data/elasticity/dataset_with_node_materials.npz")
    parser.add_argument("--out_dir", type=str, default="./results_pino_transolver_materials")
    parser.add_argument("--pick_samples", type=list, default=[299, 1530, 1051, 1607, 1645, 1980, 200, 1672, 816, 5, 6, 7, 8, 9, 10])
    # parser.add_argument("--pick_samples", type=list, default=[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114])
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--mode", type=str, default="plane_stress")
    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)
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
    parser.add_argument("--fun_dim", type=int, default=2)
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    
    print(f"Using device: {device}")
    print(f"Output directory: {args.out_dir}")
    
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
        
        # 3. 创建5x9可视化
        print("\n" + "="*80)
        print("Creating 5x9 visualization...")
        create_5x9_visualization(predictions, args)
        
        # 4. 分析训练历史
        print("\n" + "="*80)
        print("Analyzing training history...")
        analyze_training_history(args)
        
        # 5. 保存预测结果
        predictions_path = os.path.join(args.out_dir, "predictions.npz")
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