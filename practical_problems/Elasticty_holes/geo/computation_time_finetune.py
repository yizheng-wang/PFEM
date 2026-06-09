# fem_transolver_time_compare.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve, cg, gmres
from scipy.sparse import coo_matrix, csr_matrix
import os
import argparse
import time
import pandas as pd
from tqdm import tqdm
from model_dict import get_model

# 导入FEM相关函数
from data.elasticity.data_generate import (
    GRF, hole_mask_grf_blob, build_tri_mesh_from_grid_mask,
    boundary_edges_from_tri, D_matrix, assemble_K_T3,
    add_traction_on_edges, apply_dirichlet
)

# 用于Transolver预测的函数
def transolver_predict(xy, model, device, Lx=5.0, use_soft_dirichlet=True):
    """使用Transolver模型预测位移场"""
    with torch.no_grad():
        xy_tensor = torch.tensor(xy, device=device, dtype=torch.float32).unsqueeze(0)  # (1, N, 2)
        uv_raw = model(xy_tensor, None)
        
        if uv_raw.dim() == 3:
            uv_raw = uv_raw[0]  # (N, 2)
        
        # 施加边界条件
        if use_soft_dirichlet:
            x_coords = xy[:, 0]
            free = (x_coords / Lx).clip(0.0, 1.0)
            free_tensor = torch.tensor(free, device=device, dtype=torch.float32)
            uv = uv_raw * free_tensor[:, None]
        else:
            uv = uv_raw
            
    return uv.cpu().numpy()

# 有限元求解（传统方法）
def fem_solve(xy, tri, right_edges, left_nodes, 
              E=100.0, nu=0.25, plane_stress=True,
              traction=(1.0, 0.0), thickness=1.0,
              method='direct', initial_u=None, tol=1e-8, maxiter=1000):
    """
    有限元求解，可选择不同的求解器和初始解
    """
    # 装配刚度矩阵
    K = assemble_K_T3(xy, tri, E=E, nu=nu, thickness=thickness, plane_stress=plane_stress)
    
    # 装配载荷向量
    nnode = xy.shape[0]
    ndof = 2 * nnode
    f = np.zeros(ndof)
    f = add_traction_on_edges(f, xy, right_edges, traction=traction, thickness=thickness)
    
    # 处理Dirichlet边界条件
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs.extend([2*n, 2*n+1])
    fixed_dofs = np.array(fixed_dofs, dtype=int)
    
    Kbc, fbc = apply_dirichlet(K, f, fixed_dofs)
    
    # 选择求解方法
    if method == 'direct':
        # 直接求解
        u = spsolve(Kbc, fbc)
        iterations = 0
        residual = 0.0
        residuals = []
        
    elif method in ['cg', 'gmres']:
        # 迭代求解
        if initial_u is None:
            initial_u = np.zeros(ndof)
        
        # 确保初始解满足边界条件
        for dof in fixed_dofs:
            initial_u[dof] = 0.0
            
        # 回调函数记录迭代信息
        info = {'iterations': 0, 'residuals': []}
        
        def callback(xk):
            info['iterations'] += 1
            r = fbc - Kbc.dot(xk)
            info['residuals'].append(np.max(np.abs(r)))
        
        if method == 'cg':
            u, info_code = cg(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter, 
                             callback=callback)
        elif method == 'gmres':
            u, info_code = gmres(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter,
                               callback=callback, restart=min(100, maxiter))
        
        iterations = info['iterations']
        residuals = info['residuals']
        if residuals:
            residual = residuals[-1]
        else:
            residual = 0.0
            
        if info_code != 0:
            print(f"Warning: {method} did not converge, info={info_code}")
            
    else:
        raise ValueError(f"Unknown method: {method}")
    
    U = u.reshape(-1, 2)
    return U, iterations, residual, residuals

# 加载数据集的函数
def load_dataset(data_path="dataset.npz", n_samples=None):
    """加载已生成的数据集"""
    print(f"Loading dataset from {data_path}...")
    data = np.load(data_path, allow_pickle=True)
    
    # 提取数据
    coords = data['coord']
    tris = data['tri']
    disp2Ds = data['disp2D']
    right_edges_list = data['right_edges']
    left_nodes_list = data['left_nodes']
    
    # 限制样本数量
    if n_samples is not None:
        n_samples = min(n_samples, len(coords))
        coords = coords[:n_samples]
        tris = tris[:n_samples]
        disp2Ds = disp2Ds[:n_samples]
        right_edges_list = right_edges_list[:n_samples]
        left_nodes_list = left_nodes_list[:n_samples]
    else:
        n_samples = len(coords)
    
    print(f"Loaded {n_samples} samples from dataset")
    
    # 构建测试案例列表
    test_cases = []
    for i in range(n_samples):
        test_cases.append({
            'case_id': i,
            'xy': coords[i],
            'tri': tris[i],
            'left_nodes': left_nodes_list[i],
            'right_edges': right_edges_list[i],
            'n_nodes': coords[i].shape[0],
            'n_elements': tris[i].shape[0],
            'U_ref': disp2Ds[i]  # 参考解
        })
    
    return test_cases

# 时间对比主函数
def compare_solution_times(args):
    """对比不同求解方法的时间"""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    
    # 1. 加载训练好的Transolver模型
    print("Loading Transolver model...")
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
    
    # 加载模型权重
    if os.path.exists(args.model_path):
        sd = torch.load(args.model_path, map_location=device)
        
        # 支持不同的模型权重格式
        if isinstance(sd, dict):
            if "state_dict" in sd:
                sd = sd["state_dict"]
            elif "model" in sd:
                sd = sd["model"]
        
        # 移除DDP前缀"module."
        if isinstance(sd, dict) and any(k.startswith("module.") for k in sd.keys()):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        
        model.load_state_dict(sd, strict=False)
        print(f"Model loaded from {args.model_path}")
    else:
        print(f"Warning: Model file {args.model_path} not found. Using random initialization.")
    
    model.eval()
    
    # 2. 加载数据集
    test_cases = load_dataset(args.data_path, args.n_test_cases)
    
    # 3. 对每个测试案例进行时间测量
    results = []
    
    for case in tqdm(test_cases, desc="Processing cases"):
        xy = case['xy']
        tri = case['tri']
        left_nodes = case['left_nodes']
        right_edges = case['right_edges']
        n_nodes = case['n_nodes']
        
        case_result = {
            'case_id': case['case_id'],
            'n_nodes': n_nodes,
            'n_elements': case['n_elements']
        }
        
        # 3.1 Transolver预测时间
        print(f"\nCase {case['case_id']}: Measuring Transolver prediction time...")
        
        # 预热GPU
        if not args.cpu and torch.cuda.is_available():
            with torch.no_grad():
                xy_tensor = torch.tensor(xy, device=device, dtype=torch.float32).unsqueeze(0)
                _ = model(xy_tensor, None)
        
        # 测量Transolver预测时间
        transolver_times = []
        for _ in range(args.num_runs):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.perf_counter()
            
            U_transolver = transolver_predict(
                xy, model, device, 
                Lx=args.Lx, 
                use_soft_dirichlet=args.use_soft_dirichlet
            )
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.perf_counter()
            transolver_times.append(end_time - start_time)
        
        case_result['transolver_time_mean'] = np.mean(transolver_times)
        case_result['transolver_time_std'] = np.std(transolver_times)
        case_result['transolver_time_min'] = np.min(transolver_times)
        case_result['transolver_time_max'] = np.max(transolver_times)
        
        # 3.2 FEM直接求解时间
        if 'direct' in args.fem_methods:
            print(f"Case {case['case_id']}: Measuring FEM direct solver time...")
            direct_times = []
            for _ in range(args.num_runs):
                start_time = time.perf_counter()
                
                U_fem_direct, _, _, _ = fem_solve(
                    xy, tri, right_edges, left_nodes,
                    E=args.E, nu=args.nu,
                    plane_stress=(args.mode == "plane_stress"),
                    traction=(args.tx, args.ty),
                    method='direct'
                )
                
                end_time = time.perf_counter()
                direct_times.append(end_time - start_time)
            
            case_result['fem_direct_time_mean'] = np.mean(direct_times)
            case_result['fem_direct_time_std'] = np.std(direct_times)
            case_result['fem_direct_time_min'] = np.min(direct_times)
            case_result['fem_direct_time_max'] = np.max(direct_times)
        
        # 3.3 FEM迭代求解时间（零初始解）
        if 'cg' in args.fem_methods or 'gmres' in args.fem_methods:
            for method in ['cg', 'gmres']:
                if method in args.fem_methods:
                    print(f"Case {case['case_id']}: Measuring FEM {method} (zero init) time...")
                    zero_times = []
                    zero_iterations = []
                    
                    for _ in range(args.num_runs):
                        start_time = time.perf_counter()
                        
                        U_fem_zero, iterations, _, _ = fem_solve(
                            xy, tri, right_edges, left_nodes,
                            E=args.E, nu=args.nu,
                            plane_stress=(args.mode == "plane_stress"),
                            traction=(args.tx, args.ty),
                            method=method,
                            initial_u=None,
                            tol=args.tol,
                            maxiter=args.maxiter
                        )
                        
                        end_time = time.perf_counter()
                        zero_times.append(end_time - start_time)
                        zero_iterations.append(iterations)
                    
                    case_result[f'fem_{method}_zero_time_mean'] = np.mean(zero_times)
                    case_result[f'fem_{method}_zero_time_std'] = np.std(zero_times)
                    case_result[f'fem_{method}_zero_time_min'] = np.min(zero_times)
                    case_result[f'fem_{method}_zero_time_max'] = np.max(zero_times)
                    case_result[f'fem_{method}_zero_iter_mean'] = np.mean(zero_iterations)
        
        # 3.4 FEM迭代求解时间（Transolver初始解）
        if 'cg' in args.fem_methods or 'gmres' in args.fem_methods:
            for method in ['cg', 'gmres']:
                if method in args.fem_methods:
                    print(f"Case {case['case_id']}: Measuring FEM {method} (transolver init) time...")
                    
                    # 首先获取Transolver预测作为初始解
                    U_transolver = transolver_predict(
                        xy, model, device, 
                        Lx=args.Lx, 
                        use_soft_dirichlet=args.use_soft_dirichlet
                    )
                    initial_u = U_transolver.reshape(-1)
                    
                    transolver_init_times = []
                    transolver_init_iterations = []
                    
                    for _ in range(args.num_runs):
                        start_time = time.perf_counter()
                        
                        U_fem_transolver, iterations, _, _ = fem_solve(
                            xy, tri, right_edges, left_nodes,
                            E=args.E, nu=args.nu,
                            plane_stress=(args.mode == "plane_stress"),
                            traction=(args.tx, args.ty),
                            method=method,
                            initial_u=initial_u.copy(),  # 复制以避免修改
                            tol=args.tol,
                            maxiter=args.maxiter
                        )
                        
                        end_time = time.perf_counter()
                        transolver_init_times.append(end_time - start_time)
                        transolver_init_iterations.append(iterations)
                    
                    case_result[f'fem_{method}_transolver_time_mean'] = np.mean(transolver_init_times)
                    case_result[f'fem_{method}_transolver_time_std'] = np.std(transolver_init_times)
                    case_result[f'fem_{method}_transolver_time_min'] = np.min(transolver_init_times)
                    case_result[f'fem_{method}_transolver_time_max'] = np.max(transolver_init_times)
                    case_result[f'fem_{method}_transolver_iter_mean'] = np.mean(transolver_init_iterations)
        
        results.append(case_result)
        
        # 打印当前案例的结果
        print(f"\nCase {case['case_id']} (n_nodes={n_nodes}):")
        print(f"  Transolver: {case_result['transolver_time_mean']*1000:.2f} ± {case_result['transolver_time_std']*1000:.2f} ms")
        
        if 'direct' in args.fem_methods:
            print(f"  FEM Direct: {case_result.get('fem_direct_time_mean', 0)*1000:.2f} ± {case_result.get('fem_direct_time_std', 0)*1000:.2f} ms")
        
        if 'cg' in args.fem_methods:
            print(f"  FEM CG (Zero): {case_result.get('fem_cg_zero_time_mean', 0)*1000:.2f} ms, {case_result.get('fem_cg_zero_iter_mean', 0):.0f} iters")
            print(f"  FEM CG (Transolver): {case_result.get('fem_cg_transolver_time_mean', 0)*1000:.2f} ms, {case_result.get('fem_cg_transolver_iter_mean', 0):.0f} iters")
    
    # 4. 保存结果并生成图表
    save_and_plot_results(results, args)

def save_and_plot_results(results, args):
    """保存时间对比结果并生成图表"""
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 保存为CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.out_dir, 'time_comparison_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # 1. 总体时间对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Solution Time Comparison', fontsize=16)
    
    # 提取数据
    case_ids = [r['case_id'] for r in results]
    n_nodes = [r['n_nodes'] for r in results]
    
    # 1.1 Transolver时间 vs 节点数
    transolver_times = [r['transolver_time_mean'] * 1000 for r in results]  # 转换为ms
    
    axes[0, 0].scatter(n_nodes, transolver_times, alpha=0.7, s=50)
    axes[0, 0].set_xlabel('Number of Nodes')
    axes[0, 0].set_ylabel('Time (ms)')
    axes[0, 0].set_title('Transolver Prediction Time')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 拟合趋势线
    if len(n_nodes) > 1:
        z = np.polyfit(n_nodes, transolver_times, 1)
        p = np.poly1d(z)
        axes[0, 0].plot(n_nodes, p(n_nodes), "r--", alpha=0.8, 
                       label=f"Trend: {z[0]:.2e}*n + {z[1]:.2f}")
        axes[0, 0].legend()
    
    # 1.2 FEM直接求解时间 vs 节点数
    if 'direct' in args.fem_methods:
        fem_direct_times = [r.get('fem_direct_time_mean', 0) * 1000 for r in results]
        
        axes[0, 1].scatter(n_nodes, fem_direct_times, alpha=0.7, s=50, color='orange')
        axes[0, 1].set_xlabel('Number of Nodes')
        axes[0, 1].set_ylabel('Time (ms)')
        axes[0, 1].set_title('FEM Direct Solver Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        if len(n_nodes) > 1 and any(t > 0 for t in fem_direct_times):
            z = np.polyfit(n_nodes, fem_direct_times, 1)
            p = np.poly1d(z)
            axes[0, 1].plot(n_nodes, p(n_nodes), "r--", alpha=0.8,
                           label=f"Trend: {z[0]:.2e}*n + {z[1]:.2f}")
            axes[0, 1].legend()
    
    # 1.3 CG求解时间对比（零初始 vs Transolver初始）
    if 'cg' in args.fem_methods:
        cg_zero_times = [r.get('fem_cg_zero_time_mean', 0) * 1000 for r in results]
        cg_transolver_times = [r.get('fem_cg_transolver_time_mean', 0) * 1000 for r in results]
        
        width = 0.35
        x = np.arange(len(case_ids))
        
        axes[0, 2].bar(x - width/2, cg_zero_times, width, label='CG (Zero Init)', alpha=0.8)
        axes[0, 2].bar(x + width/2, cg_transolver_times, width, label='CG (Transolver Init)', alpha=0.8)
        axes[0, 2].set_xlabel('Case ID')
        axes[0, 2].set_ylabel('Time (ms)')
        axes[0, 2].set_title('CG Solver Time Comparison')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3, axis='y')
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels([f'{i}' for i in case_ids], rotation=45)
    
    # 1.4 时间对比散点图（Transolver vs FEM）
    axes[1, 0].scatter(transolver_times, fem_direct_times if 'direct' in args.fem_methods else [0]*len(results), 
                      alpha=0.7, s=50, label='FEM Direct')
    
    if 'cg' in args.fem_methods:
        axes[1, 0].scatter(transolver_times, cg_zero_times, 
                          alpha=0.7, s=50, label='CG (Zero)', marker='s')
        axes[1, 0].scatter(transolver_times, cg_transolver_times, 
                          alpha=0.7, s=50, label='CG (Transolver)', marker='^')
    
    max_time = max(max(transolver_times), 
                   max(fem_direct_times if 'direct' in args.fem_methods else [0]),
                   max(cg_zero_times if 'cg' in args.fem_methods else [0]),
                   max(cg_transolver_times if 'cg' in args.fem_methods else [0]))
    
    axes[1, 0].plot([0, max_time], [0, max_time], 'k--', alpha=0.5, label='y=x')
    axes[1, 0].set_xlabel('Transolver Time (ms)')
    axes[1, 0].set_ylabel('FEM Time (ms)')
    axes[1, 0].set_title('Time Comparison: Transolver vs FEM')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_aspect('equal')
    
    # 1.5 加速比（FEM Direct / Transolver）
    if 'direct' in args.fem_methods:
        speedup_direct = [fd/tt if tt > 0 else 0 
                         for fd, tt in zip(fem_direct_times, transolver_times)]
        
        axes[1, 1].bar(case_ids, speedup_direct, alpha=0.7)
        axes[1, 1].axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Speedup = 1')
        axes[1, 1].set_xlabel('Case ID')
        axes[1, 1].set_ylabel('Speedup Ratio')
        axes[1, 1].set_title('Speedup: FEM Direct / Transolver')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].set_xticks(case_ids)
        axes[1, 1].set_xticklabels([f'{i}' for i in case_ids], rotation=45)
        
        # 标注平均加速比
        avg_speedup = np.mean([s for s in speedup_direct if s > 0])
        axes[1, 1].text(0.02, 0.98, f'Average: {avg_speedup:.2f}x', 
                       transform=axes[1, 1].transAxes,
                       verticalalignment='top', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 1.6 迭代次数减少比例（CG）
    if 'cg' in args.fem_methods:
        iter_reduction = []
        for r in results:
            zero_iter = r.get('fem_cg_zero_iter_mean', 0)
            transolver_iter = r.get('fem_cg_transolver_iter_mean', 0)
            if zero_iter > 0:
                reduction = (zero_iter - transolver_iter) / zero_iter * 100
                iter_reduction.append(reduction)
            else:
                iter_reduction.append(0)
        
        axes[1, 2].bar(case_ids, iter_reduction, alpha=0.7, color='green')
        axes[1, 2].axhline(y=0, color='k', linestyle='-', alpha=0.5)
        axes[1, 2].set_xlabel('Case ID')
        axes[1, 2].set_ylabel('Iteration Reduction (%)')
        axes[1, 2].set_title('CG Iteration Reduction with Transolver Init')
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        axes[1, 2].set_xticks(case_ids)
        axes[1, 2].set_xticklabels([f'{i}' for i in case_ids], rotation=45)
        
        # 标注平均减少比例
        avg_reduction = np.mean([r for r in iter_reduction if r > 0])
        axes[1, 2].text(0.02, 0.98, f'Average: {avg_reduction:.1f}%', 
                       transform=axes[1, 2].transAxes,
                       verticalalignment='top', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'time_comparison_summary.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 详细的时间分解图（针对第一个案例）
    if results:
        first_case = results[0]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = []
        times = []
        errors = []
        
        # Transolver
        methods.append('Transolver')
        times.append(first_case['transolver_time_mean'] * 1000)
        errors.append(first_case['transolver_time_std'] * 1000)
        
        # FEM方法
        if 'direct' in args.fem_methods:
            methods.append('FEM Direct')
            times.append(first_case.get('fem_direct_time_mean', 0) * 1000)
            errors.append(first_case.get('fem_direct_time_std', 0) * 1000)
        
        if 'cg' in args.fem_methods:
            methods.append('CG (Zero)')
            times.append(first_case.get('fem_cg_zero_time_mean', 0) * 1000)
            errors.append(first_case.get('fem_cg_zero_time_std', 0) * 1000)
            
            methods.append('CG (Transolver)')
            times.append(first_case.get('fem_cg_transolver_time_mean', 0) * 1000)
            errors.append(first_case.get('fem_cg_transolver_time_std', 0) * 1000)
        
        x_pos = np.arange(len(methods))
        
        bars = ax.bar(x_pos, times, yerr=errors, capsize=5, alpha=0.8, 
                     color=['blue', 'orange', 'green', 'red'][:len(methods)])
        
        # 在每个柱子上添加数值
        for i, (bar, time_val) in enumerate(zip(bars, times)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + errors[i] + 0.1,
                   f'{time_val:.2f} ms', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Solution Method')
        ax.set_ylabel('Time (ms)')
        ax.set_title(f'Detailed Time Comparison - Case {first_case["case_id"]} (n_nodes={first_case["n_nodes"]})')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, 'detailed_time_comparison_case0.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. 时间随节点数变化的趋势图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(n_nodes, transolver_times, label='Transolver', s=50, alpha=0.7)
    
    if 'direct' in args.fem_methods:
        ax.scatter(n_nodes, fem_direct_times, label='FEM Direct', s=50, alpha=0.7)
    
    if 'cg' in args.fem_methods:
        ax.scatter(n_nodes, cg_zero_times, label='CG (Zero)', s=50, alpha=0.7, marker='s')
        ax.scatter(n_nodes, cg_transolver_times, label='CG (Transolver)', s=50, alpha=0.7, marker='^')
    
    ax.set_xlabel('Number of Nodes')
    ax.set_ylabel('Time (ms)')
    ax.set_title('Solution Time vs Problem Size')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加趋势线
    for label, x_data, y_data in [
        ('Transolver', n_nodes, transolver_times),
        ('FEM Direct', n_nodes, fem_direct_times if 'direct' in args.fem_methods else []),
        ('CG (Zero)', n_nodes, cg_zero_times if 'cg' in args.fem_methods else []),
        ('CG (Transolver)', n_nodes, cg_transolver_times if 'cg' in args.fem_methods else [])
    ]:
        if len(x_data) > 1 and len(y_data) > 0 and any(y > 0 for y in y_data):
            z = np.polyfit(x_data, y_data, 1)
            p = np.poly1d(z)
            ax.plot(x_data, p(x_data), '--', alpha=0.5, 
                   label=f'{label}: {z[0]:.2e}n + {z[1]:.2f}')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'time_vs_nodes.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 输出统计摘要
    print("\n" + "="*80)
    print("TIME COMPARISON SUMMARY")
    print("="*80)
    
    # 计算平均时间
    avg_transolver = np.mean(transolver_times)
    print(f"\nAverage Transolver time: {avg_transolver:.2f} ms")
    
    if 'direct' in args.fem_methods:
        avg_direct = np.mean([t for t in fem_direct_times if t > 0])
        print(f"Average FEM Direct time: {avg_direct:.2f} ms")
        print(f"Speedup (FEM Direct / Transolver): {avg_direct/avg_transolver:.2f}x")
    
    if 'cg' in args.fem_methods:
        avg_cg_zero = np.mean([t for t in cg_zero_times if t > 0])
        avg_cg_transolver = np.mean([t for t in cg_transolver_times if t > 0])
        
        print(f"\nAverage CG (Zero init) time: {avg_cg_zero:.2f} ms")
        print(f"Average CG (Transolver init) time: {avg_cg_transolver:.2f} ms")
        print(f"Speedup (CG Zero / CG Transolver): {avg_cg_zero/avg_cg_transolver:.2f}x")
        print(f"Time reduction with Transolver init: {(avg_cg_zero - avg_cg_transolver)/avg_cg_zero*100:.1f}%")
    
    print(f"\nAll results saved to: {args.out_dir}")

def main():
    parser = argparse.ArgumentParser("Compare Transolver and FEM solution times")
    
    # 数据集参数
    parser.add_argument("--data_path", type=str, default="./data/elasticity/dataset_geometry.npz", 
                       help="Path to dataset.npz")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, default="./results_PINO_transolver/model.pt", 
                       help="Path to trained Transolver model") 
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh", 
                       help="Model type")
    
    # 材料参数
    parser.add_argument("--E", type=float, default=100.0)
    parser.add_argument("--nu", type=float, default=0.25)
    parser.add_argument("--mode", type=str, default="plane_stress", 
                       choices=["plane_stress", "plane_strain"])
    
    # 载荷参数
    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)
    
    # 求解参数
    parser.add_argument("--fem_methods", type=str, nargs='+', default=['direct', 'cg'],
                       help="FEM methods to test: direct, cg, gmres")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--maxiter", type=int, default=10000)
    
    # 测试参数
    parser.add_argument("--n_test_cases", type=int, default=10,
                       help="Number of test cases to use from dataset")
    parser.add_argument("--num_runs", type=int, default=3,
                       help="Number of runs for each method (for averaging)")
    
    # 输出参数
    parser.add_argument("--out_dir", type=str, default="./results_time_comparison")
    parser.add_argument("--cpu", action="store_true")
    
    # Transolver参数
    parser.add_argument("--n_hidden", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=8)
    parser.add_argument("--slice_num", type=int, default=64)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)
    
    # 几何参数
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    # 运行时间对比
    compare_solution_times(args)

if __name__ == "__main__":
    main()