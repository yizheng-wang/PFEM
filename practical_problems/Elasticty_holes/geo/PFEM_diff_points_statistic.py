# test_pino_platehole_T3_transolver_grid_simple_all_samples.py
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import gridspec
from model_dict import get_model
import random
import pandas as pd
from tqdm import tqdm
import seaborn as sns


# -----------------------------
# Material matrix C (仅用于兼容性，实际测试中不需要)
# -----------------------------
def elasticity_matrix(E, nu, mode="plane_stress", device="cpu", dtype=torch.float32):
    if mode == "plane_stress":
        fac = E / (1.0 - nu**2)
        C = fac * torch.tensor([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ], device=device, dtype=dtype)
    elif mode == "plane_strain":
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        C = fac * torch.tensor([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]
        ], device=device, dtype=dtype)
    else:
        raise ValueError("mode must be plane_stress or plane_strain")
    return C


# -----------------------------
# 简化的预测函数 - 只需要预测位移，不需要计算能量
# -----------------------------
def predict_displacement(xy, model, Lx=5.0, use_soft_dirichlet=True, dtype=torch.float32):
    """
    预测点的位移
    xy: (N,2) torch tensor
    model: 训练好的模型
    returns: uv_pred: (N,2) 预测的位移
    """
    device = xy.device
    
    # 模型预测
    xy_b = xy.unsqueeze(0)  # (1,N,2)
    uv_raw = model(xy_b, None)
    
    # robust: accept (1,N,2) or (N,2)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)
    
    # 施加边界条件（如果需要）
    if use_soft_dirichlet:
        # continuous mask: free = x/Lx
        free = (xy[:, 0] / Lx).clamp(0.0, 1.0)  # (N,)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        # 注意：这里我们没有left_nodes信息，所以只是占位符
        # 实际测试中，如果不需要精确的边界条件，可以保持这样
    
    uv = uv_raw * free[:, None]  # (N,2)
    
    return uv


# -----------------------------
# Visualization functions for point clouds
# -----------------------------
def create_4row_grid_plot_points(x_list, y_list, point_count_list, 
                                ref_list, pred_list, err_list, 
                                filename, title="", cmap="rainbow", dpi=100):
    """
    Create a 4-row grid plot with 10 columns + colorbar for each row
    Row 1: Number of Points (as text label)
    Row 2: Reference (Exact) - point cloud
    Row 3: Prediction - point cloud
    Row 4: Error - point cloud
    """
    n_samples = len(x_list)
    assert n_samples == 10, f"Expected 10 samples, got {n_samples}"
    
    # Create figure with appropriate size
    fig = plt.figure(figsize=(21, 6))  # Wider to accommodate 10 columns + colorbar
    
    # Create grid specification: 4 rows, 11 columns (10 for plots, 1 for colorbar)
    gs = gridspec.GridSpec(4, 11, figure=fig, 
                          width_ratios=[1]*10 + [0.1],  # 10 equal plots + colorbar
                          height_ratios=[0.5, 1, 1, 1],  # 4 rows (first row smaller for text)
                          wspace=0.05, hspace=0.05)
    
    # Row 1: Point count labels
    for col_idx in range(10):
        ax = fig.add_subplot(gs[0, col_idx])
        point_count = point_count_list[col_idx]
        
        # Create text annotation in the center
        ax.text(0.5, 0.5, f"{point_count} points", 
                fontsize=12, ha='center', va='center', 
                transform=ax.transAxes, fontweight='bold')
        
        # Remove axes
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_facecolor('lightgray')  # Light background for better visibility
    
    # Rows 2-4: Reference, Prediction, Error plots with points
    for row_idx in range(1, 4):
        for col_idx in range(10):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            
            # Get data for this sample
            x = x_list[col_idx]
            y = y_list[col_idx]
            
            # Different data for each row
            if row_idx == 1:  # Reference
                data = ref_list[col_idx]
                vmin = min(d.min() for d in ref_list)
                vmax = max(d.max() for d in ref_list)
            elif row_idx == 2:  # Prediction
                data = pred_list[col_idx]
                vmin = min(d.min() for d in pred_list)
                vmax = max(d.max() for d in pred_list)
            else:  # Error (row 3)
                data = err_list[col_idx]
                vmin = data.min()
                vmax = data.max()
            
            # Create scatter plot
            sc = ax.scatter(x, y, c=data, s=3, cmap=cmap, 
                          vmin=vmin, vmax=vmax,
                          edgecolors='none')
            
            # Make plot square and remove axes
            ax.set_aspect('equal')
            ax.axis('off')
        
        # Add colorbar for this row
        cbar_ax = fig.add_subplot(gs[row_idx, 10])
        
        # Determine vmin/vmax for colorbar
        if row_idx == 1:  # Reference
            vmin_cbar = min(d.min() for d in ref_list)
            vmax_cbar = max(d.max() for d in ref_list)
        elif row_idx == 2:  # Prediction
            vmin_cbar = min(d.min() for d in pred_list)
            vmax_cbar = max(d.max() for d in pred_list)
        else:  # Error
            vmin_cbar = min(d.min() for d in err_list)
            vmax_cbar = max(d.max() for d in err_list)
        
        sm = plt.cm.ScalarMappable(cmap=cmap, 
                                  norm=plt.Normalize(vmin=vmin_cbar, vmax=vmax_cbar))
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=10)
    
    plt.savefig(filename, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved 4-row grid plot with point clouds: {filename}")


def save_single_point_plot(x, y, values, filename, title="", cmap="coolwarm", dpi=300):
    """
    Save a single point cloud plot
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(x, y, c=values, s=3, cmap=cmap, edgecolors='none')
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=dpi, bbox_inches='tight')
    plt.close()


# -----------------------------
# Load dataset
# -----------------------------
def load_fem_dataset_npz(path, pick_samples=None):
    """
    Load dataset for specific sample indices
    """
    data = np.load(path, allow_pickle=True)
    
    coords = data["coord"]
    tris = data["tri"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    
    samples = []
    
    if pick_samples is not None:
        for i in pick_samples:
            samples.append({
                "gid": int(i),
                "xy": coords[i].astype(np.float32),
                "tri": tris[i].astype(np.int64),
                "uv_exact": disp2Ds[i].astype(np.float32),
                "right_edges": right_edges_list[i].astype(np.int64),
                "left_nodes": left_nodes_list[i].astype(np.int64),
            })
        return samples
    else:
        # Load all samples
        for i in range(len(coords)):
            samples.append({
                "gid": int(i),
                "xy": coords[i].astype(np.float32),
                "tri": tris[i].astype(np.int64),
                "uv_exact": disp2Ds[i].astype(np.float32),
                "right_edges": right_edges_list[i].astype(np.int64),
                "left_nodes": left_nodes_list[i].astype(np.int64),
            })
        return samples


def subsample_points_only(xy, uv_exact, sample_ratio, seed=42):
    """
    随机采样指定比例的点（只采样点，不构建网格）
    xy: (N,2) 原始点坐标
    uv_exact: (N,2) 精确解
    sample_ratio: 采样比例 (0.1, 0.2, ..., 1.0)
    """
    if sample_ratio >= 0.99:  # 100%采样，返回所有点
        return xy, uv_exact
    
    N = len(xy)
    num_points_to_keep = int(N * sample_ratio)
    
    # 设置随机种子以确保可重复性
    rng = np.random.default_rng(seed)
    
    # 随机选择要保留的点的索引
    indices_to_keep = rng.choice(N, size=num_points_to_keep, replace=False)
    indices_to_keep = np.sort(indices_to_keep)
    
    # 提取保留的点
    xy_sampled = xy[indices_to_keep]
    uv_exact_sampled = uv_exact[indices_to_keep]
    
    return xy_sampled, uv_exact_sampled


# -----------------------------
# Plot error statistics across all samples
# -----------------------------
def plot_error_statistics(error_stats_df, output_dir, dpi=150):
    """
    绘制所有样本的误差统计图
    """
    sampling_ratios = sorted(error_stats_df['sampling_ratio'].unique())
    
    # 创建图形
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = ['rel_l2_u_mean',  'rel_l2_mag_mean']
    metric_names = ['Relative L2 Error (u)',  'Relative L2 Error (Magnitude)']
    ylabels = ['Error', 'Error', 'Error']
    
    for idx, (metric, name, ylabel) in enumerate(zip(metrics, metric_names, ylabels)):
        ax = axes[idx]
        
        # 提取均值和标准差
        means = []
        stds = []
        for ratio in sampling_ratios:
            ratio_df = error_stats_df[error_stats_df['sampling_ratio'] == ratio]
            means.append(ratio_df[metric].mean())
            stds.append(ratio_df[f'{metric[:-5]}_std'].mean())  # 使用对应的std列
        
        means = np.array(means)
        stds = np.array(stds)
        
        # 绘制带误差线的曲线
        x_positions = np.arange(len(sampling_ratios))
        ax.errorbar(x_positions, means, yerr=stds, 
                   fmt='o-', capsize=5, capthick=2, linewidth=2,
                   markersize=8, color='steelblue', ecolor='crimson')
        
        # 设置x轴标签
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f'{int(r*100)}%' for r in sampling_ratios])
        
        # 添加网格
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # 设置标题和标签
        ax.set_title(name, fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Sampling Ratio', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        
        # 在点上添加数值标签
        for i, (mean_val, std_val) in enumerate(zip(means, stds)):
            ax.text(i, mean_val + std_val + 0.1*max(means), 
                   f'{mean_val:.2e}\n±{std_val:.1e}', 
                   ha='center', fontsize=8, color='darkblue',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'error_statistics_all_samples.png'), dpi=dpi, bbox_inches='tight')
    plt.close()
    
    # 创建综合图（三个指标在一个图中）
    plt.figure(figsize=(10, 6))
    
    for idx, (metric, name) in enumerate(zip(metrics, ['u', 'Magnitude'])):
        means = []
        stds = []
        for ratio in sampling_ratios:
            ratio_df = error_stats_df[error_stats_df['sampling_ratio'] == ratio]
            means.append(ratio_df[metric].mean())
            stds.append(ratio_df[f'{metric[:-5]}_std'].mean())
        
        means = np.array(means)
        stds = np.array(stds)
        
        x_positions = np.arange(len(sampling_ratios))
        plt.errorbar(x_positions + idx*0.1, means, yerr=stds,
                    fmt='o-', capsize=3, capthick=1.5, linewidth=1.5,
                    markersize=6, label=name, alpha=0.8)
    
    plt.xticks(x_positions, [f'{int(r*100)}%' for r in sampling_ratios])
    plt.xlabel('Sampling Ratio', fontsize=12)
    plt.ylabel('Relative L2 Error', fontsize=12)
    plt.title('Error Statistics Across All Samples (Mean ± STD)', fontsize=14, fontweight='bold', pad=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'combined_error_statistics.png'), dpi=dpi, bbox_inches='tight')
    plt.close()
    
    print(f"Error statistics plots saved to {output_dir}")


# -----------------------------
# Main testing function - ALL SAMPLES VERSION
# -----------------------------
def test_all_samples(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Device: {device}")
    print(f"Output directory: {args.out_dir}")
    
    # Load ALL samples
    print("Loading all samples from dataset...")
    all_samples = load_fem_dataset_npz(args.path)
    print(f"Loaded {len(all_samples)} samples")
    
    if len(all_samples) == 0:
        raise ValueError("No samples loaded!")
    
    # 如果指定了样本子集，则只使用这些样本
    if args.max_samples is not None and args.max_samples > 0:
        if args.max_samples < len(all_samples):
            # 随机选择指定数量的样本
            rng = np.random.default_rng(args.seed)
            selected_indices = rng.choice(len(all_samples), args.max_samples, replace=False)
            all_samples = [all_samples[i] for i in selected_indices]
            print(f"Using {len(all_samples)} randomly selected samples")
    
    # Load model
    model = get_model(args).Model(
        space_dim=2,
        n_layers=args.n_layers,
        n_hidden=args.n_hidden,
        dropout=args.dropout,
        n_head=args.n_heads,
        Time_Input=False,
        mlp_ratio=args.mlp_ratio,
        fun_dim=0,
        out_dim=2,
        slice_num=args.slice_num,
        ref=args.ref,
        unified_pos=args.unified_pos
    ).to(device)
    
    # Load model weights
    if args.model_path:
        # 先加载权重
        checkpoint = torch.load(args.model_path, map_location=device)
        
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
        
        print(f"Loaded model from {args.model_path}")
        print(f"Loaded {len(pretrained_dict)}/{len(model_state_dict)} parameters")
    else:
        raise ValueError("Please provide model path with --model_path")
    
    model.eval()
    
    # 定义10种采样比例 (10%到100%，间隔10%)
    sampling_ratios = [x / 100 for x in range(1, 101)] # [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # 存储所有样本的误差数据
    all_error_data = []
    
    print(f"\nTesting {len(all_samples)} samples with {len(sampling_ratios)} sampling ratios each")
    print("="*80)
    
    # 测试所有样本
    for sample_idx, sample in enumerate(tqdm(all_samples, desc="Processing samples")):
        gid = sample["gid"]
        xy_original = sample["xy"]
        uv_exact_original = sample["uv_exact"]
        
        # 测试每个采样比例
        for ratio in sampling_ratios:
            # 采样点
            xy_sampled, uv_exact_sampled = subsample_points_only(
                xy_original, uv_exact_original, ratio, seed=args.seed + sample_idx
            )
            
            if len(xy_sampled) == 0:
                continue
            
            # 转换为tensor
            xy = torch.tensor(xy_sampled, device=device, dtype=dtype)
            uv_exact = torch.tensor(uv_exact_sampled, device=device, dtype=dtype)
            
            with torch.no_grad():
                # 预测位移
                uv_pred = predict_displacement(
                    xy, model,
                    Lx=args.Lx,
                    use_soft_dirichlet=args.use_soft_dirichlet,
                    dtype=dtype
                )
            
            # 计算误差
            uvp = uv_pred.detach().cpu().numpy()
            uve = uv_exact_sampled
            
            # Extract components
            u_pred, v_pred = uvp[:, 0], uvp[:, 1]
            u_exact, v_exact = uve[:, 0], uve[:, 1]
            u_err, v_err = uvp[:, 0] - uve[:, 0], uvp[:, 1] - uve[:, 1]
            
            # Magnitudes
            umag_pred = np.sqrt(u_pred**2 + v_pred**2)
            umag_exact = np.sqrt(u_exact**2 + v_exact**2)
            umag_err = np.sqrt(u_err**2 + v_err**2)
            
            # 计算误差指标
            l2_u = np.sqrt(np.mean(u_err**2))
            l2_v = np.sqrt(np.mean(v_err**2))
            l2_mag = np.sqrt(np.mean(umag_err**2))
            
            ref_u = np.sqrt(np.mean(u_exact**2)) + 1e-12
            ref_v = np.sqrt(np.mean(v_exact**2)) + 1e-12
            ref_mag = np.sqrt(np.mean(umag_exact**2)) + 1e-12
            
            rel_l2_u = l2_u / ref_u
            rel_l2_v = l2_v / ref_v
            rel_l2_mag = l2_mag / ref_mag
            
            # 存储数据
            all_error_data.append({
                'sample_id': gid,
                'sampling_ratio': ratio,
                'num_points': len(xy_sampled),
                'rel_l2_u': rel_l2_u,
                'rel_l2_v': rel_l2_v,
                'rel_l2_mag': rel_l2_mag,
                'abs_l2_u': l2_u,
                'abs_l2_v': l2_v,
                'abs_l2_mag': l2_mag,
            })
    
    # 转换为DataFrame
    error_df = pd.DataFrame(all_error_data)
    
    # 计算每个采样比例的统计信息
    stats_by_ratio = []
    for ratio in sampling_ratios:
        ratio_df = error_df[error_df['sampling_ratio'] == ratio]
        
        stats = {
            'sampling_ratio': ratio,
            'num_samples': len(ratio_df),
            'avg_points': ratio_df['num_points'].mean(),
            
            # Mean values
            'rel_l2_u_mean': ratio_df['rel_l2_u'].mean(),
            'rel_l2_v_mean': ratio_df['rel_l2_v'].mean(),
            'rel_l2_mag_mean': ratio_df['rel_l2_mag'].mean(),
            
            # Standard deviations
            'rel_l2_u_std': ratio_df['rel_l2_u'].std(),
            'rel_l2_v_std': ratio_df['rel_l2_v'].std(),
            'rel_l2_mag_std': ratio_df['rel_l2_mag'].std(),
            
            # Median values
            'rel_l2_u_median': ratio_df['rel_l2_u'].median(),
            'rel_l2_v_median': ratio_df['rel_l2_v'].median(),
            'rel_l2_mag_median': ratio_df['rel_l2_mag'].median(),
            
            # Min/Max values
            'rel_l2_u_min': ratio_df['rel_l2_u'].min(),
            'rel_l2_v_min': ratio_df['rel_l2_v'].min(),
            'rel_l2_mag_min': ratio_df['rel_l2_mag'].min(),
            
            'rel_l2_u_max': ratio_df['rel_l2_u'].max(),
            'rel_l2_v_max': ratio_df['rel_l2_v'].max(),
            'rel_l2_mag_max': ratio_df['rel_l2_mag'].max(),
        }
        stats_by_ratio.append(stats)
    
    stats_df = pd.DataFrame(stats_by_ratio)
    
    # 保存所有详细数据
    print("\nSaving results...")
    error_df.to_csv(os.path.join(args.out_dir, 'all_sample_errors.csv'), index=False)
    stats_df.to_csv(os.path.join(args.out_dir, 'error_statistics_summary.csv'), index=False)
    
    # 创建可视化
    plot_error_statistics(stats_df, args.out_dir, args.dpi)
    
    # 保存汇总报告
    with open(os.path.join(args.out_dir, 'summary_report.txt'), 'w') as f:
        f.write("ERROR STATISTICS REPORT - ALL SAMPLES\n")
        f.write("="*80 + "\n")
        f.write(f"Total samples tested: {len(all_samples)}\n")
        f.write(f"Sampling ratios tested: {[f'{r*100}%' for r in sampling_ratios]}\n")
        f.write(f"Model used: {args.model_path}\n")
        f.write("\n")
        
        f.write("SUMMARY BY SAMPLING RATIO:\n")
        f.write("-"*80 + "\n")
        f.write("Ratio | Samples | Avg Points | u_error (mean±std) | v_error (mean±std) | mag_error (mean±std)\n")
        f.write("-"*80 + "\n")
        
        for _, row in stats_df.iterrows():
            f.write(f"{row['sampling_ratio']*100:4.0f}% | {row['num_samples']:7d} | {row['avg_points']:10.1f} | "
                   f"{row['rel_l2_u_mean']:.2e}±{row['rel_l2_u_std']:.1e} | "
                   f"{row['rel_l2_v_mean']:.2e}±{row['rel_l2_v_std']:.1e} | "
                   f"{row['rel_l2_mag_mean']:.2e}±{row['rel_l2_mag_std']:.1e}\n")
        
        f.write("\nOVERALL TRENDS:\n")
        f.write("-"*80 + "\n")
        
        # 计算整体趋势
        for metric in ['rel_l2_u_mean', 'rel_l2_v_mean', 'rel_l2_mag_mean']:
            best_ratio_idx = stats_df[metric].idxmin()
            best_ratio = stats_df.loc[best_ratio_idx, 'sampling_ratio']
            best_value = stats_df.loc[best_ratio_idx, metric]
            worst_ratio_idx = stats_df[metric].idxmax()
            worst_ratio = stats_df.loc[worst_ratio_idx, 'sampling_ratio']
            worst_value = stats_df.loc[worst_ratio_idx, metric]
            
            metric_name = metric.replace('rel_l2_', '').replace('_mean', '').upper()
            f.write(f"{metric_name}: Best at {best_ratio*100:.0f}% ({best_value:.2e}), "
                   f"Worst at {worst_ratio*100:.0f}% ({worst_value:.2e})\n")
    
    # 打印汇总信息
    print("\n" + "="*80)
    print("TESTING COMPLETED!")
    print(f"Results saved to: {args.out_dir}")
    print("\nKey files:")
    print(f"  - all_sample_errors.csv: Detailed errors for each sample and ratio")
    print(f"  - error_statistics_summary.csv: Summary statistics by sampling ratio")
    print(f"  - error_statistics_all_samples.png: Visualization of error statistics")
    print(f"  - combined_error_statistics.png: Combined visualization")
    print(f"  - summary_report.txt: Text summary report")
    
    # 显示关键统计信息
    print("\nKEY STATISTICS:")
    print("-"*80)
    print("Sampling Ratio | u Error (mean±std) | v Error (mean±std) | Magnitude Error (mean±std)")
    print("-"*80)
    for _, row in stats_df.iterrows():
        print(f"{row['sampling_ratio']*100:13.0f}% | "
              f"{row['rel_l2_u_mean']:.2e}±{row['rel_l2_u_std']:.1e} | "
              f"{row['rel_l2_v_mean']:.2e}±{row['rel_l2_v_std']:.1e} | "
              f"{row['rel_l2_mag_mean']:.2e}±{row['rel_l2_mag_std']:.1e}")

def only_plot(args):
    csv_path = os.path.join(args.out_dir, "error_statistics_summary.csv")   # 改成你的路径
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------
    # Load data
    # -------------------------------------------------
    df = pd.read_csv(csv_path)
    df = df.sort_values("sampling_ratio")

    x = df["sampling_ratio"].values * 100  # 转成百分比

    # -------------------------------------------------
    # Plot helper
    # -------------------------------------------------
    def plot_mean_std(x, mean, std, ylabel, title, filename):
        plt.figure(figsize=(6, 4))

        plt.plot(x, mean, "-o", lw=2, ms=5, label="Mean")
        plt.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.25,
            label="±1 Std"
        )

        plt.xlabel("Sampling ratio (%)", fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.title(title, fontsize=13)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, filename), dpi=300)
        plt.close()


    # -------------------------------------------------
    # 1) u displacement error
    # -------------------------------------------------
    plot_mean_std(
        x,
        df["rel_l2_u_mean"].values,
        df["rel_l2_u_std"].values,
        ylabel="Relative $L_2$ error",
        title="Relative $L_2$ Error of $u$ vs Sampling Ratio",
        filename="error_u_vs_sampling.png"
    )

    # -------------------------------------------------
    # 2) v displacement error
    # -------------------------------------------------
    plot_mean_std(
        x,
        df["rel_l2_v_mean"].values,
        df["rel_l2_v_std"].values,
        ylabel="Relative $L_2$ error",
        title="Relative $L_2$ Error of $v$ vs Sampling Ratio",
        filename="error_v_vs_sampling.png"
    )

    # -------------------------------------------------
    # 3) displacement magnitude error
    # -------------------------------------------------
    plot_mean_std(
        x,
        df["rel_l2_mag_mean"].values,
        df["rel_l2_mag_std"].values,
        ylabel="Relative $L_2$ error",
        title="Relative $L_2$ Error of $|u|$ vs Sampling Ratio",
        filename="error_mag_vs_sampling.png"
    )

    print(f"Plots saved to: {out_dir}")


def main():
    parser = argparse.ArgumentParser("Test PINO/Transolver on ALL FEM unstructured T3 meshes with Error Statistics")
    
    # Dataset
    parser.add_argument("--path", type=str, default="./data/elasticity/dataset_geometry.npz",
                       help="Path to dataset npz file")
    
    # Sample selection
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to test (if None, test all)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for sample selection and point sampling")
    
    # Model
    parser.add_argument("--model_path", type=str, default="./results_pino_transolver/model.pt",
                       help="Path to trained model weights (.pt file)")
    
    # Physical parameters (仅用于兼容性)
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1,
                       help="1: uv*=x/Lx, 0: no boundary condition")
    
    # Output
    parser.add_argument("--out_dir", type=str, default="./test_results_all_samples_diff_points",
                       help="Output directory for test results")
    parser.add_argument("--cpu", action="store_true",
                       help="Force CPU usage")
    parser.add_argument("--dpi", type=int, default=150,
                       help="DPI for output images")
    
    # Model architecture (must match training)
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=8)
    parser.add_argument("--slice_num", type=int, default=64)
    parser.add_argument("--evaluate", type=int, default=2)
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    print("="*80)
    print("Testing Configuration (All Samples with Error Statistics):")
    print(f"  Testing on ALL samples from dataset")
    if args.max_samples:
        print(f"  Maximum samples to test: {args.max_samples}")
    print(f"  Output directory: {args.out_dir}")
    print(f"  Random seed: {args.seed}")
    print("="*80)
    if args.evaluate == 1:
        test_all_samples(args)
    else:
        only_plot(args)


if __name__ == "__main__":
    main()