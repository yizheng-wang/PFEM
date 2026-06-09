import json
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

def moving_average(x, window=7):
    """
    对 1D array 做对称滑动平均
    """
    if window <= 1:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode='same')


def plot_metrics_from_json(json_path, output_path=None):
    """
    从 metrics_history.json 读取数据并绘制 L2_u 和 L2_umag 误差的 mean 和 std 随 epoch 的变化
    
    Args:
        json_path: metrics_history.json 文件路径
        output_path: 输出图片路径（如果为 None，则自动生成）
    """
    # 读取 JSON 文件
    with open(json_path, 'r') as f:
        metrics_list = json.load(f)
    
    # 提取数据
    epochs = []
    mean_rel_L2_u = []
    std_rel_L2_u = []
    mean_rel_L2_v = []
    std_rel_L2_v = []
    
    for record in metrics_list:
        epochs.append(record['epoch'])
        mean_rel_L2_u.append(record['mean_rel_L2_u'])
        std_rel_L2_u.append(record['std_rel_L2_u'])
    
    epochs = np.array(epochs)[10:]
    mean_rel_L2_u = np.array(mean_rel_L2_u)[10:]
    std_rel_L2_u  = np.array(std_rel_L2_u)[10:]

    # ---------- 平滑 ----------
    window = 1
    mean_smooth = moving_average(mean_rel_L2_u, window)
    std_smooth  = moving_average(std_rel_L2_u, window)

    # ---------- 裁剪误差带 ----------
    lower = np.maximum(mean_smooth - std_smooth, 0.0)
    upper = mean_smooth + std_smooth
    
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    
    # 绘制 u 的 Mean 和 Std 曲线
    ax.plot(
        epochs, mean_smooth,
        linewidth=2.0,
        label='Mean Rel L2(u) (smoothed)'
    )

    ax.fill_between(
        epochs,
        lower,
        upper,
        alpha=0.2,
        label='Mean ± Std (smoothed)'
    )
    

    ax.set_xlabel('Epoch', fontsize=15)
    ax.set_ylabel('Relative L2 Error', fontsize=15)
    ax.set_title('Mean and Standard Deviation of Relative L2 Error (u)', fontsize=15)
    ax.legend(loc='best', fontsize=20)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    if output_path is None:
        json_dir = os.path.dirname(json_path)
        output_path = os.path.join(json_dir, 'l2_u_error_plot.png')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    # 显示一些统计信息
    print(f"\nStatistics for u:")
    print(f"Total epochs: {len(epochs)}")
    print(f"Final epoch: {epochs[-1]}")
    print(f"Final Mean Rel L2(u): {mean_rel_L2_u[-1]:.6e}")
    print(f"Final Std Rel L2(u): {std_rel_L2_u[-1]:.6e}")
    print(f"Best Mean Rel L2(u): {mean_rel_L2_u.min():.6e} (at epoch {epochs[np.argmin(mean_rel_L2_u)]})")
    print(f"Best Std Rel L2(u): {std_rel_L2_u.min():.6e} (at epoch {epochs[np.argmin(std_rel_L2_u)]})")
    
    # 可选：显示图表（如果在有 GUI 的环境中运行）
    try:
        plt.show()
    except:
        print("Note: plt.show() skipped (running in headless mode)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot metrics from metrics_history.json")
    parser.add_argument("--json_path", type=str, 
                       default="./results_pino_transolver/metrics_history.json",
                       help="Path to metrics_history.json file")
    parser.add_argument("--output", type=str, default=None,
                       help="Output image path (default: same directory as JSON file)")
    
    args = parser.parse_args()
    
    plot_metrics_from_json(args.json_path, args.output)

