import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import argparse
from model_dict import get_model

# ============================================================
# Q8 -> tri 转换函数 (用于云图绘制)
# ============================================================
def q8_to_tri(elements_q8: np.ndarray) -> np.ndarray:
    """将Q8单元转换为三角形单元用于绘图"""
    e = elements_q8
    t1 = np.stack([e[:, 0], e[:, 1], e[:, 2]], axis=1)
    t2 = np.stack([e[:, 0], e[:, 2], e[:, 3]], axis=1)
    tri = np.concatenate([t1, t2], axis=0)
    return tri

# ============================================================
# 形状函数 (用于计算)
# ============================================================
def shape_Q8_torch(xi, eta, device, dtype):
    """Q8形状函数"""
    xi = xi.to(device=device, dtype=dtype)
    eta = eta.to(device=device, dtype=dtype)
    
    N = torch.zeros(8, device=device, dtype=dtype)
    dN = torch.zeros((8, 2), device=device, dtype=dtype)
    
    # 角节点
    N[0] = 0.25*(1-xi)*(1-eta)*(-xi-eta-1)
    N[1] = 0.25*(1+xi)*(1-eta)*( xi-eta-1)
    N[2] = 0.25*(1+xi)*(1+eta)*( xi+eta-1)
    N[3] = 0.25*(1-xi)*(1+eta)*(-xi+eta-1)
    
    # 中节点
    N[4] = 0.5*(1-xi*xi)*(1-eta)
    N[5] = 0.5*(1+xi)*(1-eta*eta)
    N[6] = 0.5*(1-xi*xi)*(1+eta)
    N[7] = 0.5*(1-xi)*(1-eta*eta)
    
    # 导数 (简化的)
    dN[0, 0] = 0.25*( ( - (1-eta))*(-xi-eta-1) + (1-xi)*(1-eta)*(-1) )
    dN[0, 1] = 0.25*( ( - (1-xi))*(-xi-eta-1) + (1-xi)*(1-eta)*(-1) )
    dN[1, 0] = 0.25*( (  (1-eta))*( xi-eta-1) + (1+xi)*(1-eta)*( 1) )
    dN[1, 1] = 0.25*( ( - (1+xi))*( xi-eta-1) + (1+xi)*(1-eta)*(-1) )
    dN[2, 0] = 0.25*( (  (1+eta))*( xi+eta-1) + (1+xi)*(1+eta)*( 1) )
    dN[2, 1] = 0.25*( (  (1+xi))*( xi+eta-1) + (1+xi)*(1+eta)*( 1) )
    dN[3, 0] = 0.25*( ( - (1+eta))*(-xi+eta-1) + (1-xi)*(1+eta)*(-1) )
    dN[3, 1] = 0.25*( (  (1-xi))*(-xi+eta-1) + (1-xi)*(1+eta)*( 1) )
    
    dN[4, 0] = -xi*(1-eta)
    dN[4, 1] = -0.5*(1-xi*xi)
    dN[5, 0] = 0.5*(1-eta*eta)
    dN[5, 1] = -eta*(1+xi)
    dN[6, 0] = -xi*(1+eta)
    dN[6, 1] = 0.5*(1-xi*xi)
    dN[7, 0] = -0.5*(1-eta*eta)
    dN[7, 1] = -eta*(1-xi)
    
    return N, dN

# ============================================================
# 总势能计算函数 (简化版)
# ============================================================
def compute_displacement_Q8(xy, quad8, right_edges, left_nodes,
                           model, E_node, nu_node, node_forces,
                           Lx=48.0, dtype=torch.float32, fun_dim=4):
    """计算模型预测的位移"""
    device = xy.device
    
    # 准备输入
    xy_domain = xy.unsqueeze(0)  # (1,N,2)
    
    if fun_dim == 3:
        fun_material = torch.cat([
            E_node.unsqueeze(1),
            nu_node.unsqueeze(1),
            node_forces[:, 1].unsqueeze(1),
        ], dim=1).unsqueeze(0)  # (1,N,3)
    else:
        fun_material = torch.cat([
            E_node.unsqueeze(1),
            nu_node.unsqueeze(1),
            node_forces[:, 0].unsqueeze(1),
            node_forces[:, 1].unsqueeze(1),
        ], dim=1).unsqueeze(0)  # (1,N,4)
    
    # 模型预测
    uv_raw = model(xy_domain, fun_material)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)
    
    # Dirichlet边界条件
    free = (xy[:, 0] / float(Lx)).clamp(0.0, 1.0)
    uv = uv_raw * free[:, None]
    
    return uv

# ============================================================
# 生成N列汇总图片的函数
# ============================================================
def generate_n_column_summary_plot(samples, model, args, device, dtype, sample_ids=None, tag="n_column_summary"):
    """
    生成6行N列的汇总图片
    
    参数:
    - samples: 样本列表
    - model: 训练好的模型
    - args: 参数对象
    - device: 计算设备
    - dtype: 数据类型
    - sample_ids: 要绘制的样本ID列表，如果为None则使用前N个样本
    - tag: 图片标签
    """
    
    model.eval()
    
    # 如果没有指定样本ID，使用前N个样本
    if sample_ids is None:
        sample_ids = list(range(min(len(samples), args.num_cols)))
    
    N = len(sample_ids)
    
    if N == 0:
        print("错误：没有指定要绘制的样本ID")
        return
    
    print(f"为 {N} 个样本生成汇总图...")
    
    # 准备数据
    all_data = []
    errors_info = []
    
    for idx, sid in enumerate(sample_ids):
        s = samples[sid]
        
        # 转换为torch tensor
        xy = torch.tensor(s["xy"], device=device, dtype=dtype)
        quad8 = torch.tensor(s["quad"], device=device, dtype=torch.long)
        right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
        left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
        uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)
        E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
        nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
        node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)
        
        # 计算预测位移
        with torch.no_grad():
            uv_pred = compute_displacement_Q8(
                xy, quad8, right_edges, left_nodes,
                model, E_node, nu_node, node_forces,
                Lx=args.Lx, dtype=dtype, fun_dim=args.fun_dim
            )
        
        # 转换为numpy用于绘图
        xy_np = s["xy"]
        uv_pred_np = uv_pred.cpu().numpy()
        uv_exact_np = s["uv_exact"]
        E_node_np = s["E_node"]
        nu_node_np = s["nu_node"]
        node_forces_np = s["node_forces"]
        
        # 计算位移大小和误差
        disp_mag_exact = np.sqrt(uv_exact_np[:, 0]**2 + uv_exact_np[:, 1]**2)
        disp_mag_pred = np.sqrt(uv_pred_np[:, 0]**2 + uv_pred_np[:, 1]**2)
        disp_error = np.abs(disp_mag_pred - disp_mag_exact)
        
        # 计算边界力大小
        force_mag = np.sqrt(node_forces_np[:, 0]**2 + node_forces_np[:, 1]**2)
        
        # 计算三角形网格用于云图
        tri = q8_to_tri(s["quad"])
        
        # 提取右边界节点和力
        right_nodes = set()
        for edge in s["right_edges"]:
            right_nodes.add(edge[0])
            right_nodes.add(edge[1])
        right_nodes = list(right_nodes)
        
        # 计算误差指标
        error_vector = uv_pred_np - uv_exact_np
        rel_l2_u = np.sqrt(np.mean(error_vector[:, 0]**2)) / (np.sqrt(np.mean(uv_exact_np[:, 0]**2)) + 1e-12)
        rel_l2_v = np.sqrt(np.mean(error_vector[:, 1]**2)) / (np.sqrt(np.mean(uv_exact_np[:, 1]**2)) + 1e-12)
        rel_l2_mag = np.sqrt(np.mean(disp_error**2)) / (np.mean(disp_mag_exact) + 1e-12)
        
        # 存储数据和误差信息
        all_data.append({
            'xy_np': xy_np,
            'tri': tri,
            'force_mag': force_mag,
            'right_nodes': right_nodes,
            'E_node_np': E_node_np,
            'nu_node_np': nu_node_np,
            'disp_mag_exact': disp_mag_exact,
            'disp_mag_pred': disp_mag_pred,
            'disp_error': disp_error,
            'sample_id': sid,
            'sample_type': 'test' if sid < args.ntest else 'train'
        })
        
        errors_info.append({
            'sid': sid,
            'rel_l2_u': rel_l2_u,
            'rel_l2_v': rel_l2_v,
            'rel_l2_mag': rel_l2_mag,
            'max_disp_exact': np.max(disp_mag_exact),
            'max_disp_pred': np.max(disp_mag_pred),
            'max_error': np.max(disp_error),
        })
    all_disp_vals = []
    for d in all_data:
        all_disp_vals.append(d['disp_mag_exact'])
        all_disp_vals.append(d['disp_mag_pred'])

    all_disp_vals = np.concatenate(all_disp_vals)
    disp_vmin = all_disp_vals.min()
    disp_vmax = all_disp_vals.max()
    # 创建6行N列的图形
    # 调整图形大小：每列宽度为4英寸，每行高度为3英寸
    fig_width = 30 # N * 4
    fig_height = 18  # 6行 * 3英寸
    
    fig, axes = plt.subplots(6, N, figsize=(fig_width, fig_height))
    
    # 如果只有一列，axes的维度处理
    if N == 1:
        axes = axes.reshape(6, 1)
    
    # 遍历每一列（每个样本）
    for col_idx in range(N):
        data = all_data[col_idx]
        sid = data['sample_id']
        
        # 第1行：边界力曲线图 (横坐标为右端y坐标)
        ax = axes[0, col_idx]
        
        if data['right_nodes']:
            # 获取右边界节点的y坐标和力
            right_y = data['xy_np'][data['right_nodes'], 1]
            right_forces = data['force_mag'][data['right_nodes']]
            
            # 按y坐标排序
            sort_idx = np.argsort(right_y)
            right_y_sorted = right_y[sort_idx]
            right_forces_sorted = right_forces[sort_idx]
            
            # 绘制边界力曲线
            ax.plot(right_y_sorted, right_forces_sorted, 'b-', linewidth=2, marker='o', markersize=4)
            ax.set_xlabel('Right Boundary Y')
            ax.set_ylabel('Force Magnitude')
            ax.grid(True, alpha=0.3)

        
        # 第2行：弹性模量云图
        ax = axes[1, col_idx]
        if len(data['tri']) > 0:
            contour = ax.tricontourf(data['xy_np'][:, 0], data['xy_np'][:, 1], 
                                    data['tri'], data['E_node_np'], 
                                    levels=50, cmap='viridis')
            ax.set_aspect('equal')

        
        # 第3行：泊松比云图
        ax = axes[2, col_idx]
        if len(data['tri']) > 0:
            contour = ax.tricontourf(data['xy_np'][:, 0], data['xy_np'][:, 1], 
                                    data['tri'], data['nu_node_np'], 
                                    levels=50, cmap='plasma')

        
        # 第4行：精确解云图 (位移大小)
        ax = axes[3, col_idx]
        if len(data['tri']) > 0:
            contour = ax.tricontourf(data['xy_np'][:, 0], data['xy_np'][:, 1], 
                                    data['tri'], data['disp_mag_exact'], 
                                    levels=50, cmap='rainbow',
                                    vmin=disp_vmin, vmax=disp_vmax
                                )
            ax.set_aspect('equal')

        
        # 第5行：预测解云图 (位移大小)
        ax = axes[4, col_idx]
        if len(data['tri']) > 0:
            contour = ax.tricontourf(data['xy_np'][:, 0], data['xy_np'][:, 1], 
                                    data['tri'], data['disp_mag_pred'], 
                                    levels=50, cmap='rainbow',
                                    vmin=disp_vmin, vmax=disp_vmax
                                )
            ax.set_aspect('equal')



        
        # 第6行：误差云图
        ax = axes[5, col_idx]
        if len(data['tri']) > 0:
            contour = ax.tricontourf(data['xy_np'][:, 0], data['xy_np'][:, 1], 
                                    data['tri'], data['disp_error'], 
                                    levels=50, cmap='magma')
            ax.set_aspect('equal')




    # 添加颜色条 - 推荐方案
    if N > 0:
        # 为每行云图添加一个颜色条（放在图形最右侧）
        # 颜色条垂直排列，与每行子图对齐
        
        # 计算图形总高度和每行位置
        total_height = 6  # 6行
        colorbar_width = 0.010  # 颜色条宽度
        colorbar_spacing = 0.01  # 颜色条间距
        
        # 计算每行颜色条的垂直位置
        # 从顶部到底部：第2行到第6行
        row_heights = np.array([0.67, 0.51, 0.34, 0.185, 0.02]) # 这些值需要根据实际调整
        

        for i, row_idx in enumerate(range(1, 6)):
            ax = axes[row_idx, 0]  # 使用每行第一列
            
            if len(ax.collections) > 0:
                # 设置颜色条位置
                cbar_bottom = row_heights[i]
                cbar_height = 0.12
                
                # 创建颜色条坐标轴
                cbar_ax = fig.add_axes([0.965, cbar_bottom, colorbar_width, cbar_height])
                
                # 添加颜色条
                cbar = plt.colorbar(ax.collections[0], cax=cbar_ax)

                # 优化外观
                cbar.ax.tick_params(labelsize=7)
                
 

    # 调整布局
    plt.tight_layout(rect=[0, 0, 0.96, 0.96])
    
    # 保存图片
    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, f"{tag}_N{N}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nN列汇总图保存至: {save_path}")
    
    # 打印误差统计
    print("\n误差统计:")
    print("-" * 80)
    print(f"{'Sample ID':<10} {'Type':<8} {'Rel L2(u)':<12} {'Rel L2(v)':<12} {'Rel L2(mag)':<12} {'Max Error':<12}")
    print("-" * 80)
    
    for err_info in errors_info:
        print(f"{err_info['sid']:<10} "
              f"{'test' if err_info['sid'] < args.ntest else 'train':<8} "
              f"{err_info['rel_l2_u']:.3e}    "
              f"{err_info['rel_l2_v']:.3e}    "
              f"{err_info['rel_l2_mag']:.3e}    "
              f"{err_info['max_error']:.3e}")
    
    # 计算平均误差
    avg_rel_l2_u = np.mean([err['rel_l2_u'] for err in errors_info])
    avg_rel_l2_v = np.mean([err['rel_l2_v'] for err in errors_info])
    avg_rel_l2_mag = np.mean([err['rel_l2_mag'] for err in errors_info])
    
    print("-" * 80)
    print(f"平均误差: Rel L2(u)={avg_rel_l2_u:.3e}, Rel L2(v)={avg_rel_l2_v:.3e}, Rel L2(mag)={avg_rel_l2_mag:.3e}")
    
    return errors_info

# ============================================================
# 数据集加载函数
# ============================================================
def _as_dict(obj):
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj

def load_fem_dataset_Q8_with_materials_and_random_force(path, ntrain, ntest):
    """加载数据集"""
    data = np.load(path, allow_pickle=True)
    
    coords = data["coord"]
    quads = data["quad"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    E_nodes_list = data["E_node"]
    nu_nodes_list = data["nu_node"]
    boundary_info_list = data["boundary_info"]
    
    def build_sample(i):
        binfo = _as_dict(boundary_info_list[i])
        boundary_nodes = np.array(binfo["node_indices"], dtype=np.int64)
        boundary_forces = np.array(binfo["force_vectors"], dtype=np.float32)
        
        n_nodes = len(coords[i])
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        if len(boundary_nodes) > 0:
            node_forces[boundary_nodes] = boundary_forces
        
        return {
            "gid": int(i),
            "xy": coords[i].astype(np.float32),
            "quad": quads[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
            "E_node": E_nodes_list[i].astype(np.float32),
            "nu_node": nu_nodes_list[i].astype(np.float32),
            "node_forces": node_forces,
        }
    
    # 只加载前ntrain+ntest个样本
    Train_samples = [build_sample(i) for i in range(ntrain)]
    Test_samples = [build_sample(ntrain + i) for i in range(ntest)]
    
    return Train_samples, Test_samples

# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Generate N-column summary plots for trained hyperelastic Q8 model")
    
    # 模型和数据路径
    parser.add_argument("--model_path", type=str, default="./results_hyperelastic_transolver_materials_random_force_cook_q8/model_epoch3520.pt", help="Path to trained model (.pt file)")
    parser.add_argument("--data_path", type=str, default="./data/hyper/training_data_cook_q8/hyperelastic_training_data_q8.npz", help="Path to dataset")
    parser.add_argument("--out_dir", type=str, default="./summary_plots_n_columns", help="Output directory for plots")
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    # 数据集参数
    parser.add_argument("--ntrain", type=int, default=800, help="Number of training samples")
    parser.add_argument("--ntest", type=int, default=200, help="Number of test samples")
    
    # N列参数
    parser.add_argument("--num_cols", type=int, default=12, help="Number of columns (samples) to display")
    parser.add_argument("--sample_ids", type=str, default="", help="Comma-separated list of specific sample IDs to plot (overrides num_cols if specified)")
    parser.add_argument("--sample_type", type=str, default="test", choices=["test", "train", "selected", "both"], help="Type of samples to plot")
    parser.add_argument("--start_id", type=int, default=0, help="Starting sample ID")
    
    # 模型参数 (需要与训练时一致)
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fun_dim", type=int, default=4)
    parser.add_argument("--slice_num", type=int, default=128)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--unified_pos", type=int, default=0)
    
    # 物理参数
    parser.add_argument("--Lx", type=float, default=48.0, help="Domain length in x-direction")
    parser.add_argument("--mode", type=str, default="plane_strain", choices=["plane_stress", "plane_strain"])
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    
    print(f"使用设备: {device}")
    print(f"将生成 {args.num_cols} 列的汇总图")
    
    # 加载数据集
    print(f"加载数据集: {args.data_path}")
    Train_samples, Test_samples = load_fem_dataset_Q8_with_materials_and_random_force(
        args.data_path, args.ntrain, args.ntest
    )
    print(f"已加载 {len(Train_samples)} 个训练样本和 {len(Test_samples)} 个测试样本")
    
    # 创建模型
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
    
    # 加载模型权重
    print(f"加载模型: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    # 确定要绘制的样本ID
    if args.sample_ids:
        # 使用用户指定的样本ID
        sample_ids = [int(x) for x in args.sample_ids.split(',')]
    else:
        # 根据样本类型和起始ID自动选择
        if args.sample_type == "test":
            max_id = min(args.start_id + args.num_cols, len(Test_samples))
            sample_ids = list(range(args.start_id, max_id))
        elif args.sample_type == "train":
            max_id = min(args.start_id + args.num_cols, len(Train_samples))
            sample_ids = list(range(args.start_id, max_id))
        elif args.sample_type == "selected":
            sample_ids = args.sample_ids_selected
        else:  # "both"
            # 从测试集和训练集中各取一半
            half_cols = args.num_cols // 2
            test_ids = list(range(args.start_id, min(args.start_id + half_cols, len(Test_samples))))
            train_ids = list(range(args.start_id, min(args.start_id + args.num_cols - half_cols, len(Train_samples))))
            sample_ids = test_ids + train_ids
    
    print(f"将绘制以下样本: {sample_ids}")
    
    # 根据样本ID选择数据集
    if args.sample_type == "test" or (args.sample_ids and all(sid < args.ntest for sid in sample_ids)):
        samples_to_plot = Test_samples
        tag = "test"
    elif args.sample_type == "train" or (args.sample_ids and all(sid >= args.ntest for sid in sample_ids)):
        samples_to_plot = Train_samples
        tag = "train"
    elif args.sample_type == "selected":
        samples_to_plot = [Train_samples[sid] for sid in sample_ids]
        tag = "selected"
    else:
        # 混合样本，需要分别从测试集和训练集中获取
        samples_to_plot = []
        for sid in sample_ids:
            if sid < args.ntest:
                samples_to_plot.append(Test_samples[sid])
            else:
                samples_to_plot.append(Train_samples[sid - args.ntest])
        tag = "mixed"
    
    # 生成N列汇总图
    errors_info = generate_n_column_summary_plot(
        samples_to_plot, model, args, device, dtype, 
        sample_ids=sample_ids, tag=f"{tag}_columns"
    )
    
    # 保存误差信息到文件
    if errors_info:
        import json
        errors_path = os.path.join(args.out_dir, f"error_statistics_{tag}.json")
        with open(errors_path, 'w') as f:
            # 将numpy类型转换为Python原生类型
            errors_info_serializable = []
            for err in errors_info:
                err_serializable = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                                   for k, v in err.items()}
                errors_info_serializable.append(err_serializable)
            
            json.dump(errors_info_serializable, f, indent=2)
        print(f"\n误差统计保存至: {errors_path}")
    
    print(f"\n所有结果保存至: {args.out_dir}")

if __name__ == "__main__":
    main()