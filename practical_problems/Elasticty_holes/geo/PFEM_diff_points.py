# test_pino_platehole_T3_transolver_grid_simple.py
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import gridspec
from model_dict import get_model
import random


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
    fig = plt.figure(figsize=(21, 7))  # Wider to accommodate 10 columns + colorbar
    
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
# Main testing function - SIMPLIFIED VERSION
# -----------------------------
def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Device: {device}")
    print(f"Output directory: {args.out_dir}")
    
    # Load dataset - pick only ONE sample
    if args.single_sample_idx is not None:
        pick_samples = [args.single_sample_idx]
    elif args.pick_samples is not None:
        pick_samples = args.pick_samples[:1]  # 只取第一个样本
    else:
        # 随机选择一个样本
        data = np.load(args.path, allow_pickle=True)
        num_samples = len(data["coord"])
        pick_samples = [random.randint(0, num_samples-1)]
    
    samples = load_fem_dataset_npz(args.path, pick_samples)
    print(f"Loaded {len(samples)} sample(s)")
    
    if len(samples) == 0:
        raise ValueError("No samples loaded!")
    
    # 获取单个样本
    single_sample = samples[0]
    gid = single_sample["gid"]
    print(f"\nUsing single sample with global ID: {gid}")
    print(f"Original number of points: {len(single_sample['xy'])}")
    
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
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded model from: {args.model_path}")
    else:
        raise ValueError("Please provide model path with --model_path")
    
    model.eval()
    
    # 定义10种采样比例 (10%到100%，间隔10%)
    sampling_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Lists to store data for grid plot
    x_list, y_list = [], []
    point_count_list = []
    u_ref_list, u_pred_list, u_err_list = [], [], []
    v_ref_list, v_pred_list, v_err_list = [], [], []
    umag_ref_list, umag_pred_list, umag_err_list = [], [], []
    
    print(f"\nTesting {len(sampling_ratios)} sampling ratios from {sampling_ratios[0]*100:.0f}% to {sampling_ratios[-1]*100:.0f}%")
    print("="*80)
    
    # Test each sampling ratio on the same single example
    for ratio_idx, ratio in enumerate(sampling_ratios):
        print(f"\nProcessing sampling ratio {ratio_idx+1}/{len(sampling_ratios)}: {ratio*100:.0f}%")
        
        # 对原始数据进行采样（只采样点）
        xy_original = single_sample["xy"]
        uv_exact_original = single_sample["uv_exact"]
        
        # 采样点
        xy_sampled, uv_exact_sampled = subsample_points_only(
            xy_original, uv_exact_original, ratio, seed=args.seed
        )
        
        print(f"  Sampled points: {len(xy_sampled)} / {len(xy_original)} ({ratio*100:.0f}%)")
        
        if len(xy_sampled) == 0:
            print(f"  Warning: No points sampled for ratio {ratio}, skipping...")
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
        
        # Convert to numpy for visualization
        x = xy_sampled[:, 0]
        y = xy_sampled[:, 1]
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
        
        # Store data for grid plots
        x_list.append(x)
        y_list.append(y)
        point_count_list.append(len(xy_sampled))
        u_ref_list.append(u_exact)
        u_pred_list.append(u_pred)
        u_err_list.append(u_err)
        v_ref_list.append(v_exact)
        v_pred_list.append(v_pred)
        v_err_list.append(v_err)
        umag_ref_list.append(umag_exact)
        umag_pred_list.append(umag_pred)
        umag_err_list.append(umag_err)
        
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
        
        print(f"  Relative L2 errors: u={rel_l2_u:.3e}, v={rel_l2_v:.3e}, mag={rel_l2_mag:.3e}")
        
        # 保存单个点云图
        sample_dir = os.path.join(args.out_dir, f"individual_point_plots")
        os.makedirs(sample_dir, exist_ok=True)
        
        save_single_point_plot(x, y, u_exact,
                              os.path.join(sample_dir, f"ux_ref_ratio{int(ratio*100):03d}.png"),
                              f"Ref {int(ratio*100)}%", "coolwarm")
        save_single_point_plot(x, y, u_pred,
                              os.path.join(sample_dir, f"ux_pred_ratio{int(ratio*100):03d}.png"),
                              f"Pred {int(ratio*100)}%", "coolwarm")
        save_single_point_plot(x, y, u_err,
                              os.path.join(sample_dir, f"ux_err_ratio{int(ratio*100):03d}.png"),
                              f"Error {int(ratio*100)}%", "coolwarm")
    
    # Now create the 4-row grid plots with point clouds
    print("\n" + "="*80)
    print("Creating 4-row grid plots with point clouds...")
    
    # Create grid plots for u component
    create_4row_grid_plot_points(x_list, y_list, point_count_list, 
                                u_ref_list, u_pred_list, u_err_list,
                                os.path.join(args.out_dir, "ux_4row_grid_points_comparison.png"),
                                "u_x Component Comparison", "rainbow", args.dpi)
    
    # Create grid plots for v component
    create_4row_grid_plot_points(x_list, y_list, point_count_list,
                                v_ref_list, v_pred_list, v_err_list,
                                os.path.join(args.out_dir, "uy_4row_grid_points_comparison.png"),
                                "u_y Component Comparison", "rainbow", args.dpi)
    
    # Create grid plots for magnitude
    create_4row_grid_plot_points(x_list, y_list, point_count_list,
                                umag_ref_list, umag_pred_list, umag_err_list,
                                os.path.join(args.out_dir, "umag_4row_grid_points_comparison.png"),
                                "Displacement Magnitude Comparison", "rainbow", args.dpi)
    
    # Save summary metrics
    with open(os.path.join(args.out_dir, "summary_metrics.txt"), "w") as f:
        f.write("Summary of Test Results - Single Example with Multiple Sampling Ratios\n")
        f.write("="*80 + "\n")
        f.write(f"Example Global ID: {gid}\n")
        f.write(f"Original number of points: {len(single_sample['xy'])}\n\n")
        
        f.write("Sampling Ratio Results:\n")
        f.write("-"*80 + "\n")
        f.write("Ratio | Points | Rel_L2_u | Rel_L2_v | Rel_L2_mag\n")
        f.write("-"*80 + "\n")
        
        for i, ratio in enumerate(sampling_ratios):
            if i < len(point_count_list):
                # 计算误差指标
                if len(u_err_list[i]) > 0:
                    l2_u = np.sqrt(np.mean(u_err_list[i]**2))
                    l2_v = np.sqrt(np.mean(v_err_list[i]**2))
                    l2_mag = np.sqrt(np.mean(umag_err_list[i]**2))
                    
                    ref_u = np.sqrt(np.mean(u_ref_list[i]**2)) + 1e-12
                    ref_v = np.sqrt(np.mean(v_ref_list[i]**2)) + 1e-12
                    ref_mag = np.sqrt(np.mean(umag_ref_list[i]**2)) + 1e-12
                    
                    rel_l2_u = l2_u / ref_u
                    rel_l2_v = l2_v / ref_v
                    rel_l2_mag = l2_mag / ref_mag
                    
                    f.write(f"{ratio*100:4.0f}% | {point_count_list[i]:6d} | {rel_l2_u:.3e} | {rel_l2_v:.3e} | {rel_l2_mag:.3e}\n")
    
    print(f"\nTesting completed! Results saved to: {args.out_dir}")
    print(f"4-row grid plots with point clouds saved as:")
    print(f"  - {os.path.join(args.out_dir, 'ux_4row_grid_points_comparison.png')}")
    print(f"  - {os.path.join(args.out_dir, 'uy_4row_grid_points_comparison.png')}")
    print(f"  - {os.path.join(args.out_dir, 'umag_4row_grid_points_comparison.png')}")
    print(f"Individual point plots saved in: {os.path.join(args.out_dir, 'individual_point_plots')}")
    print(f"Summary metrics saved in: {os.path.join(args.out_dir, 'summary_metrics.txt')}")


def main():
    parser = argparse.ArgumentParser("Test PINO/Transolver on FEM unstructured T3 meshes with Point Cloud Visualization")
    
    # Dataset
    parser.add_argument("--path", type=str, default="./data/elasticity/dataset.npz",
                       help="Path to dataset npz file")
    
    # Single example to test
    parser.add_argument("--single_sample_idx", type=int, default=None,
                       help="Index of single sample to test (if None, will use first from pick_samples or random)")
    parser.add_argument("--pick_samples", type=list, default=[311],
                       help="List of sample indices to pick (will use first one)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for point sampling reproducibility")
    
    # Model
    parser.add_argument("--model_path", type=str, default="./results_pino_transolver/model.pt",
                       help="Path to trained model weights (.pt file)")
    
    # Physical parameters (仅用于兼容性)
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1,
                       help="1: uv*=x/Lx, 0: no boundary condition")
    
    # Output
    parser.add_argument("--out_dir", type=str, default="./test_results_single_example_diff_points",
                       help="Output directory for test results")
    parser.add_argument("--cpu", action="store_true",
                       help="Force CPU usage")
    parser.add_argument("--dpi", type=int, default=100,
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
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    print("="*80)
    print("Testing Configuration (Simplified - Point Cloud Only):")
    print(f"  Single example with multiple sampling ratios (10% to 100%)")
    print(f"  Output directory: {args.out_dir}")
    print(f"  Random seed: {args.seed}")
    print("="*80)
    
    test(args)


if __name__ == "__main__":
    main()