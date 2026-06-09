import json
import numpy as np
import os
import glob
from pathlib import Path

def analyze_layer_slice_results(base_dir="layer_slice"):
    """
    分析 layer_slice 文件夹中所有实验的结果，提取每个配置的最佳 u 相对误差和对应的 std
    
    Args:
        base_dir: layer_slice 文件夹路径
    """
    # 获取所有子文件夹
    base_path = Path(base_dir)
    subdirs = [d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("results_pino_transolver")]
    
    # 按 L 和 S 排序
    subdirs.sort(key=lambda x: (int(x.name.split("L")[1].split("_")[0]), int(x.name.split("S")[1].split("\\")[0])))
    
    results = []
    
    print(f"Found {len(subdirs)} experiment folders:\n")
    
    for subdir in subdirs:
        json_path = subdir / "metrics_history.json"
        
        if not json_path.exists():
            print(f"Warning: {json_path} not found, skipping {subdir.name}")
            continue
        
        # 解析文件夹名称获取 L 和 S
        folder_name = subdir.name
        try:
            # 例如: results_pino_transolver_L3_S32
            L_part = folder_name.split("L")[1]
            L = int(L_part.split("_")[0])
            S_part = folder_name.split("S")[1]
            # 移除可能的路径分隔符或尾随字符
            S = int(S_part.split("\\")[0].split("/")[0].split("_")[0])
        except Exception as e:
            print(f"Warning: Could not parse L and S from {folder_name}: {e}")
            L = None
            S = None
        
        # 读取 JSON 文件
        with open(json_path, 'r') as f:
            metrics_list = json.load(f)
        
        if not metrics_list:
            print(f"Warning: {json_path} is empty, skipping")
            continue
        
        # 提取 mean_rel_L2_u 和 std_rel_L2_u
        mean_rel_L2_u = [record['mean_rel_L2_u'] for record in metrics_list]
        std_rel_L2_u = [record['std_rel_L2_u'] for record in metrics_list]
        epochs = [record['epoch'] for record in metrics_list]
        
        mean_rel_L2_u = np.array(mean_rel_L2_u)
        std_rel_L2_u = np.array(std_rel_L2_u)
        epochs = np.array(epochs)
        
        # 找到最佳（最小）的 mean_rel_L2_u
        best_idx = np.argmin(mean_rel_L2_u)
        best_mean = mean_rel_L2_u[best_idx]
        best_std = std_rel_L2_u[best_idx]
        best_epoch = epochs[best_idx]
        
        results.append({
            'folder': folder_name,
            'L': L,
            'S': S,
            'best_mean_rel_L2_u': best_mean,
            'corresponding_std_rel_L2_u': best_std,
            'best_epoch': int(best_epoch),
            'total_epochs': len(metrics_list)
        })
        
        print(f"{folder_name:40s} | L={L:2d} | S={S:4d} | Best Mean: {best_mean:.6e} | Std: {best_std:.6e} | Epoch: {best_epoch}")
    
    # 按 L 和 S 排序结果
    results.sort(key=lambda x: (x['L'] if x['L'] is not None else 999, x['S'] if x['S'] is not None else 999))
    
    # 打印汇总表格
    print("\n" + "="*100)
    print("Summary Table:")
    print("="*100)
    print(f"{'Configuration':<30s} | {'L':<4s} | {'S':<6s} | {'Best Mean Rel L2(u)':<20s} | {'Corresponding Std':<20s} | {'Epoch':<6s}")
    print("-"*100)
    
    for r in results:
        config = f"L{r['L']}_S{r['S']}" if r['L'] is not None and r['S'] is not None else r['folder']
        L_str = str(r['L']) if r['L'] is not None else 'N/A'
        S_str = str(r['S']) if r['S'] is not None else 'N/A'
        print(f"{config:<30s} | {L_str:<4s} | {S_str:<6s} | "
              f"{r['best_mean_rel_L2_u']:<20.6e} | {r['corresponding_std_rel_L2_u']:<20.6e} | {r['best_epoch']:<6d}")
    
    # 找出全局最佳配置
    if results:
        global_best = min(results, key=lambda x: x['best_mean_rel_L2_u'])
        print("\n" + "="*100)
        print(f"Best Configuration: {global_best['folder']}")
        print(f"  L={global_best['L']}, S={global_best['S']}")
        print(f"  Best Mean Rel L2(u): {global_best['best_mean_rel_L2_u']:.6e}")
        print(f"  Corresponding Std: {global_best['corresponding_std_rel_L2_u']:.6e}")
        print(f"  At Epoch: {global_best['best_epoch']}")
        print("="*100)
    
    # 保存结果到 CSV 文件
    import csv
    csv_path = os.path.join(base_dir, "best_results_summary.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Configuration', 'L', 'S', 'Best_Mean_Rel_L2_u', 'Corresponding_Std', 'Best_Epoch', 'Total_Epochs'])
        for r in results:
            config = f"L{r['L']}_S{r['S']}" if r['L'] is not None and r['S'] is not None else r['folder']
            writer.writerow([
                config,
                r['L'] if r['L'] is not None else 'N/A',
                r['S'] if r['S'] is not None else 'N/A',
                r['best_mean_rel_L2_u'],
                r['corresponding_std_rel_L2_u'],
                r['best_epoch'],
                r['total_epochs']
            ])
    
    print(f"\nResults saved to: {csv_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze layer_slice experiment results")
    parser.add_argument("--base_dir", type=str, default="layer_slice",
                       help="Base directory containing experiment folders")
    
    args = parser.parse_args()
    
    results = analyze_layer_slice_results(args.base_dir)

