# plot_convergence_from_results.py
import json
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from matplotlib.colors import ListedColormap
import seaborn as sns

def load_results(json_path):
    """加载results.json文件"""
    with open(json_path, 'r') as f:
        results = json.load(f)
    return results

def plot_convergence_curves(results, save_path=None, tol=None, show_plot=True):
    """
    绘制收敛曲线对比图
    
    Args:
        results: 加载的results数据
        save_path: 图片保存路径，如果为None则不保存
        tol: 容差线，在图中画一条水平线表示收敛标准
        show_plot: 是否显示图表
    """
    # 设置绘图样式
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # 颜色设置
    color_transolver = '#1f77b4'  # 蓝色
    color_zero = '#ff7f0e'       # 橙色
    alpha_individual = 0.3       # 单个曲线的透明度
    alpha_mean = 0.8             # 平均曲线的透明度
    
    # 收集所有案例的残差序列
    transolver_residuals = []
    zero_residuals = []
    
    # 记录最大迭代次数
    max_iter = 0
    
    for case in results:
        # 获取Transolver初始解的残差序列 - 修正字段名
        if 'residuals' in case and 'transolver_init_seq' in case['residuals']:
            residuals_t = case['residuals']['transolver_init_seq']
            if isinstance(residuals_t, list) and len(residuals_t) > 0:
                # 转换为numpy数组并过滤无效值
                residuals_t = np.array(residuals_t, dtype=float)
                residuals_t = residuals_t[~np.isnan(residuals_t)]
                
                if len(residuals_t) > 0:
                    transolver_residuals.append(residuals_t)
                    max_iter = max(max_iter, len(residuals_t))
        elif 'residuals' in case and 'transolver_init_residuals' in case['residuals']:
            # 也检查旧字段名
            residuals_t = case['residuals']['transolver_init_residuals']
            if isinstance(residuals_t, list) and len(residuals_t) > 0:
                residuals_t = np.array(residuals_t, dtype=float)
                residuals_t = residuals_t[~np.isnan(residuals_t)]
                
                if len(residuals_t) > 0:
                    transolver_residuals.append(residuals_t)
                    max_iter = max(max_iter, len(residuals_t))
        
        # 获取零初始解的残差序列 - 修正字段名
        if 'residuals' in case and 'zero_init_seq' in case['residuals']:
            residuals_z = case['residuals']['zero_init_seq']
            if isinstance(residuals_z, list) and len(residuals_z) > 0:
                residuals_z = np.array(residuals_z, dtype=float)
                residuals_z = residuals_z[~np.isnan(residuals_z)]
                
                if len(residuals_z) > 0:
                    zero_residuals.append(residuals_z)
                    max_iter = max(max_iter, len(residuals_z))
        elif 'residuals' in case and 'zero_init_residuals' in case['residuals']:
            # 也检查旧字段名
            residuals_z = case['residuals']['zero_init_residuals']
            if isinstance(residuals_z, list) and len(residuals_z) > 0:
                residuals_z = np.array(residuals_z, dtype=float)
                residuals_z = residuals_z[~np.isnan(residuals_z)]
                
                if len(residuals_z) > 0:
                    zero_residuals.append(residuals_z)
                    max_iter = max(max_iter, len(residuals_z))
    
    print(f"Found {len(transolver_residuals)} Transolver-initialized cases and {len(zero_residuals)} zero-initialized cases")
    print(f"Maximum iteration count: {max_iter}")
    
    # 如果没有残差数据，退出
    if len(transolver_residuals) == 0 and len(zero_residuals) == 0:
        print("No convergence data found in results!")
        return
    
    # --- 单样例曲线：全部不进 legend ---
    for residuals in transolver_residuals:
        it = range(1, len(residuals) + 1)
        ax.semilogy(it, residuals,
                    color=color_transolver, alpha=alpha_individual, linewidth=0.8,
                    label='_nolegend_')

    for residuals in zero_residuals:
        it = range(1, len(residuals) + 1)
        ax.semilogy(it, residuals,
                    color=color_zero, alpha=alpha_individual, linewidth=0.8,
                    label='_nolegend_')

    # --- 均值曲线：只画一次，只给两条 label ---
    if transolver_residuals:
        transolver_mean, transolver_std, transolver_count, Tt = mean_std_by_iteration(transolver_residuals)
        it_t = np.arange(1, Tt + 1)
        mask_t = ~np.isnan(transolver_mean)
        ax.semilogy(it_t[mask_t], transolver_mean[mask_t],
                    color=color_transolver, alpha=alpha_mean, linewidth=2,
                    label='PFEM')

    if zero_residuals:
        zero_mean, zero_std, zero_count, Tz = mean_std_by_iteration(zero_residuals)
        it_z = np.arange(1, Tz + 1)
        mask_z = ~np.isnan(zero_mean)
        ax.semilogy(it_z[mask_z], zero_mean[mask_z],
                    color=color_zero, alpha=alpha_mean, linewidth=2,
                    label='FEM')

    # --- 容差线：画出来但不进 legend ---
    if tol is not None:
        ax.axhline(y=tol, color='k', linestyle='--', alpha=0.7,
                linewidth=1.5, label='_nolegend_')
    
    # 设置图表属性
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Residual Norm', fontsize=12)
    ax.set_title('Convergence Comparison: Transolver vs Zero Initial Guess', fontsize=14, fontweight='bold')
    
    # 设置坐标轴范围
    if max_iter > 0:
        ax.set_xlim(0, max_iter + 5)
    
    # 添加网格
    ax.grid(True, which='both', alpha=0.5, linestyle='--', linewidth=0.5)
    
    # 添加图例
    ax.legend(fontsize=20, loc='upper right')
    
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    # 显示图片
    if show_plot:
        plt.show()
    
    plt.close()

def mean_std_by_iteration(seqs, max_iter=None):
    """
    seqs: list of 1D np.ndarray, 每个元素长度不同
    返回:
      mean, std: shape (T,)
      count: 每个迭代步参与统计的样本数
      T: 统计到的最大迭代步（默认取所有序列的最大长度）
    """
    if not seqs:
        return None, None, None, 0
    if max_iter is None:
        max_iter = max(len(s) for s in seqs)

    mean = np.empty(max_iter, dtype=float)
    std  = np.empty(max_iter, dtype=float)
    count = np.zeros(max_iter, dtype=int)

    for k in range(1, max_iter + 1):
        vals = [s[k-1] for s in seqs if len(s) >= k]
        count[k-1] = len(vals)
        if count[k-1] == 0:
            mean[k-1] = np.nan
            std[k-1] = np.nan
        else:
            vals = np.asarray(vals, dtype=float)
            mean[k-1] = vals.mean()
            std[k-1]  = vals.std()
    return mean, std, count, max_iter


def plot_convergence_by_case(results, save_dir=None, tol=None, max_cases=10):
    """
    按案例绘制收敛曲线对比图（每个案例单独一张图）
    
    Args:
        results: 加载的results数据
        save_dir: 图片保存目录
        tol: 容差线
        max_cases: 最多绘制多少个案例
    """
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # 设置颜色
    color_transolver = '#1f77b4'  # 蓝色
    color_zero = '#ff7f0e'       # 橙色
    
    # 统计有效案例数
    valid_cases = 0
    
    for i, case in enumerate(results):
        if i >= max_cases:
            break
            
        # 检查是否有残差数据 - 修正字段名
        has_transolver = False
        has_zero = False
        
        # 检查Transolver残差序列
        if ('residuals' in case and 
            'transolver_init_seq' in case['residuals'] and
            isinstance(case['residuals']['transolver_init_seq'], list) and
            len(case['residuals']['transolver_init_seq']) > 0):
            has_transolver = True
        elif ('residuals' in case and 
              'transolver_init_residuals' in case['residuals'] and
              isinstance(case['residuals']['transolver_init_residuals'], list) and
              len(case['residuals']['transolver_init_residuals']) > 0):
            has_transolver = True
        
        # 检查零初始解残差序列
        if ('residuals' in case and 
            'zero_init_seq' in case['residuals'] and
            isinstance(case['residuals']['zero_init_seq'], list) and
            len(case['residuals']['zero_init_seq']) > 0):
            has_zero = True
        elif ('residuals' in case and 
              'zero_init_residuals' in case['residuals'] and
              isinstance(case['residuals']['zero_init_residuals'], list) and
              len(case['residuals']['zero_init_residuals']) > 0):
            has_zero = True
        
        if not (has_transolver or has_zero):
            continue
            
        valid_cases += 1
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制Transolver初始解的收敛曲线
        if has_transolver:
            # 优先使用新字段名
            if 'transolver_init_seq' in case['residuals']:
                residuals_t = np.array(case['residuals']['transolver_init_seq'], dtype=float)
            else:
                residuals_t = np.array(case['residuals']['transolver_init_residuals'], dtype=float)
            
            residuals_t = residuals_t[~np.isnan(residuals_t)]
            
            if len(residuals_t) > 0:
                iterations_t = range(1, len(residuals_t) + 1)
                ax.semilogy(iterations_t, residuals_t, 
                           color=color_transolver, 
                           linewidth=2,
                           marker='o',
                           markersize=4,
                           label=f'Transolver Initial ({len(residuals_t)} iters)')
        
        # 绘制零初始解的收敛曲线
        if has_zero:
            # 优先使用新字段名
            if 'zero_init_seq' in case['residuals']:
                residuals_z = np.array(case['residuals']['zero_init_seq'], dtype=float)
            else:
                residuals_z = np.array(case['residuals']['zero_init_residuals'], dtype=float)
            
            residuals_z = residuals_z[~np.isnan(residuals_z)]
            
            if len(residuals_z) > 0:
                iterations_z = range(1, len(residuals_z) + 1)
                ax.semilogy(iterations_z, residuals_z, 
                           color=color_zero, 
                           linewidth=2,
                           marker='s',
                           markersize=4,
                           label=f'Zero Initial ({len(residuals_z)} iters)')
        
        # 添加容差线
        if tol is not None:
            ax.axhline(y=tol, color='k', linestyle='--', alpha=0.7, 
                      label=f'Tolerance ({tol})', linewidth=1.5)
        
        # 设置图表属性
        case_id = case.get('case_id', i)
        n_nodes = case.get('n_nodes', 'N/A')
        n_elements = case.get('n_elements', 'N/A')
        
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Residual Norm', fontsize=12)
        ax.set_title(f'Convergence Comparison - Case {case_id}\n'
                    f'(Nodes: {n_nodes}, Elements: {n_elements})', 
                    fontsize=12, fontweight='bold')
        
        ax.grid(True, which='both', alpha=0.3, linestyle='--')
        ax.legend(fontsize=10)
        
        plt.tight_layout()
        
        # 保存图片
        if save_dir:
            save_path = os.path.join(save_dir, f'convergence_case_{case_id}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    print(f"Plotted {valid_cases} individual case convergence curves")

def plot_convergence_statistics(results, save_path=None):
    """
    只绘制迭代次数箱线图（Zero init vs Transolver init），单张图
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # 收集迭代次数
    iter_transolver = []
    iter_zero = []

    for case in results:
        if 'iterations' in case:
            it = case['iterations'].get('transolver_init', None)
            iz = case['iterations'].get('zero_init', None)

            if isinstance(it, (int, float)):
                iter_transolver.append(it)
            if isinstance(iz, (int, float)):
                iter_zero.append(iz)

    if not (iter_transolver and iter_zero):
        print("Not enough iteration data for statistics plot")
        return

    data = [iter_zero, iter_transolver]
    labels = ['FEM', 'PFEM']

    # 单张图
    plt.figure(figsize=(6.5, 5))

    bp = plt.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showfliers=True
    )

    # 颜色
    colors = ['#ff7f0e', '#1f77b4']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    plt.ylabel('Iterations', fontsize=12)
    plt.title('Iteration Count Distribution', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # 均值虚线 + 数值
    for i, data_i in enumerate(data):
        mean_val = np.mean(data_i)
        plt.plot([i + 0.8, i + 1.2], [mean_val, mean_val], 'k--', linewidth=1.5)


    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Statistics plot saved to {save_path}")

    plt.show()
    plt.close()

def plot_convergence_statistics_with_tol(results, save_path=None, tol=1e-3):
    """
    基于残差数据重新计算迭代次数（根据指定tol），绘制箱线图
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    # 从残差数据重新计算迭代次数
    iter_transolver = []
    iter_zero = []
    
    for case in results:
        # 计算Transolver初始解的迭代次数
        if 'residuals' in case:
            residuals_t = None
            
            # 优先使用新字段名
            if 'transolver_init_seq' in case['residuals']:
                residuals_t = case['residuals']['transolver_init_seq']
            elif 'transolver_init_residuals' in case['residuals']:
                residuals_t = case['residuals']['transolver_init_residuals']
            
            if residuals_t and isinstance(residuals_t, list) and len(residuals_t) > 0:
                residuals_t = np.array(residuals_t, dtype=float)
                residuals_t = residuals_t[~np.isnan(residuals_t)]
                
                # 找到第一个低于tol的迭代（从0开始）
                converged_idx = np.where(residuals_t <= tol)[0]
                if len(converged_idx) > 0:
                    # 迭代次数通常从1开始计数，所以加1
                    iterations_t = converged_idx[0] + 1
                else:
                    # 如果未收敛，用最大迭代次数
                    iterations_t = len(residuals_t)
                iter_transolver.append(iterations_t)
        
        # 计算零初始解的迭代次数
        if 'residuals' in case:
            residuals_z = None
            
            # 优先使用新字段名
            if 'zero_init_seq' in case['residuals']:
                residuals_z = case['residuals']['zero_init_seq']
            elif 'zero_init_residuals' in case['residuals']:
                residuals_z = case['residuals']['zero_init_residuals']
            
            if residuals_z and isinstance(residuals_z, list) and len(residuals_z) > 0:
                residuals_z = np.array(residuals_z, dtype=float)
                residuals_z = residuals_z[~np.isnan(residuals_z)]
                
                converged_idx = np.where(residuals_z <= tol)[0]
                if len(converged_idx) > 0:
                    iterations_z = converged_idx[0] + 1
                else:
                    iterations_z = len(residuals_z)
                iter_zero.append(iterations_z)
    
    if not (iter_transolver and iter_zero):
        print("Not enough convergence data for statistics plot")
        return
    
    # 确保两个列表长度相同（只保留两者都有的案例）
    min_len = min(len(iter_transolver), len(iter_zero))
    iter_transolver_common = iter_transolver[:min_len]
    iter_zero_common = iter_zero[:min_len]
    
    data = [iter_zero_common, iter_transolver_common]
    labels = ['FEM', 'PFEM']
    
    # 创建图形
    plt.figure(figsize=(8, 6))
    
    # 绘制箱线图
    bp = plt.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showfliers=True,
        widths=0.6
    )
    
    # 设置颜色
    colors = ['#ff7f0e', '#1f77b4']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # 设置中位数线颜色
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(2)
    
    plt.ylabel(f'Iterations to converge (tol={tol})', fontsize=12)
    plt.title(f'Iteration Count Distribution (tol={tol})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # 计算并显示统计信息
    stats_text = []
    for i, (label, data_i) in enumerate(zip(labels, data)):
        mean_val = np.mean(data_i)
        median_val = np.median(data_i)
        std_val = np.std(data_i)
        min_val = np.min(data_i)
        max_val = np.max(data_i)
        
        stats_text.append(
            f'{label}:\n'
            f'  Mean: {mean_val:.1f}\n'
            f'  Median: {median_val:.1f}\n'
            f'  Std: {std_val:.1f}\n'
            f'  Range: [{min_val}, {max_val}]'
        )
        
        # 在图上标记均值
        plt.plot([i+0.8, i+1.2], [mean_val, mean_val], 'k--', linewidth=1.5)


    # 计算加速比
    mean_zero = np.mean(iter_zero_common)
    mean_transolver = np.mean(iter_transolver_common)
    speedup = mean_zero / mean_transolver if mean_transolver > 0 else 0
    
    # 添加加速比信息
    speedup_text = f'Average Speedup: {speedup:.2f}x\n'
    speedup_text += f'(FEM: {mean_zero:.1f} iters → PFEM: {mean_transolver:.1f} iters)'
    
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Statistics plot saved to {save_path}")
    
    plt.show()
    plt.close()
    
    # 打印详细统计信息
    print(f"\n{'='*50}")
    print(f"CONVERGENCE STATISTICS (tol={tol})")
    print(f"{'='*50}")
    print(f"Number of common cases: {min_len}")
    print(f"\nZero Initialization (FEM):")
    print(f"  Mean iterations: {np.mean(iter_zero_common):.2f}")
    print(f"  Median iterations: {np.median(iter_zero_common):.2f}")
    print(f"  Std: {np.std(iter_zero_common):.2f}")
    print(f"  Min/Max: {np.min(iter_zero_common)}/{np.max(iter_zero_common)}")
    
    print(f"\nTransolver Initialization (PFEM):")
    print(f"  Mean iterations: {np.mean(iter_transolver_common):.2f}")
    print(f"  Median iterations: {np.median(iter_transolver_common):.2f}")
    print(f"  Std: {np.std(iter_transolver_common):.2f}")
    print(f"  Min/Max: {np.min(iter_transolver_common)}/{np.max(iter_transolver_common)}")
    
    print(f"\nPerformance Improvement:")
    print(f"  Speedup (FEM/PFEM): {speedup:.2f}x")
    print(f"  Iteration reduction: {100*(1-1/speedup):.1f}%" if speedup > 0 else "  Iteration reduction: N/A")
    print(f"{'='*50}")

def plot_error_statistics(results, save_path=None):
    """
    绘制误差统计箱线图
    """
    # 收集误差数据
    error_transolver_raw = []
    error_fem_transolver = []
    error_fem_zero = []
    
    for case in results:
        if 'errors' in case:
            # Transolver原始误差
            err_t = case['errors']['transolver_raw'].get('rel_l2_norm', None)
            if err_t is not None:
                error_transolver_raw.append(err_t)
            
            # FEM+Transolver误差
            err_ft = case['errors']['fem_transolver_init'].get('rel_l2_norm', None)
            if err_ft is not None:
                error_fem_transolver.append(err_ft)
            
            # FEM+Zero误差
            err_fz = case['errors']['fem_zero_init'].get('rel_l2_norm', None)
            if err_fz is not None:
                error_fem_zero.append(err_fz)
    
    if not (error_transolver_raw and error_fem_transolver and error_fem_zero):
        print("Not enough error data for statistics plot")
        return
    
    data = [error_transolver_raw, error_fem_transolver, error_fem_zero]
    labels = ['Transolver Raw', 'FEM+Transolver', 'FEM+Zero']
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制箱线图
    bp = ax.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showfliers=True,
        widths=0.6
    )
    
    # 设置颜色
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # 设置中位数线颜色
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(2)
    
    ax.set_ylabel('Relative L2 Error', fontsize=12)
    ax.set_title('Error Distribution Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_yscale('log')
    
    # 添加均值标记
    for i, data_i in enumerate(data):
        mean_val = np.mean(data_i)
        ax.plot([i+0.8, i+1.2], [mean_val, mean_val], 'k--', linewidth=1.5)
        ax.text(i+1, mean_val*1.1, f'{mean_val:.2e}', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error statistics plot saved to {save_path}")
    
    plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Plot convergence curves from results.json')
    parser.add_argument('--results_path', type=str, default='./results_transolver_init_all_variations/detailed_results.json',
                       help='Path to results.json file')
    parser.add_argument('--output_dir', type=str, default='./results_transolver_init_all_variations',
                       help='Directory to save plots')
    parser.add_argument('--tol', type=float, default=1e-3,
                       help='Tolerance line to plot (default: 1e-3)')
    parser.add_argument('--plot_type', type=str, default='all',
                       choices=['all', 'combined', 'individual', 'stats', 'stats_tol', 'error_stats'],
                       help='Type of plot to generate: all, combined, individual, stats, stats_tol, or error_stats')
    parser.add_argument('--max_individual_cases', type=int, default=10,
                       help='Maximum number of individual case plots to generate')
    parser.add_argument('--no_show', action='store_true',
                       help='Do not display plots (just save)')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载结果
    print(f"Loading results from {args.results_path}...")
    try:
        results = load_results(args.results_path)
        print(f"Loaded {len(results)} cases")
    except FileNotFoundError:
        print(f"Error: File {args.results_path} not found!")
        return
    except json.JSONDecodeError:
        print(f"Error: File {args.results_path} is not a valid JSON file!")
        return
    
    # 根据选择的绘图类型生成图表
    if args.plot_type in ['all', 'combined']:
        print("\nGenerating combined convergence plot...")
        save_path = os.path.join(args.output_dir, 'convergence_combined.png')
        plot_convergence_curves(
            results, 
            save_path=save_path, 
            tol=args.tol,
            show_plot=not args.no_show
        )
    
    if args.plot_type in ['all', 'individual']:
        print("\nGenerating individual case convergence plots...")
        plot_convergence_by_case(
            results,
            save_dir=os.path.join(args.output_dir, 'individual_cases'),
            tol=args.tol,
            max_cases=args.max_individual_cases
        )
    
    if args.plot_type in ['all', 'stats']:
        print("\nGenerating iteration statistics plot...")
        save_path = os.path.join(args.output_dir, 'iteration_statistics.png')
        plot_convergence_statistics(
            results,
            save_path=save_path
        )
    
    if args.plot_type in ['all', 'stats_tol']:
        print(f"\nGenerating convergence statistics plot (tol={args.tol})...")
        save_path = os.path.join(args.output_dir, f'convergence_statistics_tol_{args.tol}.png')
        plot_convergence_statistics_with_tol(
            results,
            save_path=save_path,
            tol=args.tol
        )
    
    if args.plot_type in ['all', 'error_stats']:
        print(f"\nGenerating error statistics plot...")
        save_path = os.path.join(args.output_dir, 'error_statistics.png')
        plot_error_statistics(
            results,
            save_path=save_path
        )
    
    print(f"\nAll plots saved to {args.output_dir}")

if __name__ == "__main__":
    main()