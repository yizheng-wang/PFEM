# plot_mean_std_separate_transolver_vs_fno.py
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

def ema_smooth(y, alpha=0.08):
    """Exponential moving average smoothing"""
    y = np.asarray(y, dtype=float)
    ys = np.zeros_like(y)
    ys[0] = y[0]
    for i in range(1, len(y)):
        if np.isfinite(y[i]):
            ys[i] = alpha * y[i] + (1 - alpha) * ys[i-1]
        else:
            ys[i] = ys[i-1]
    return ys


def median_then_ema(y, k=11, alpha=0.08):
    """
    k: median window size (odd)
    """
    from scipy.signal import medfilt
    y_med = medfilt(y, kernel_size=k)
    return ema_smooth(y_med, alpha=alpha)


def load_metrics(path):
    with open(path, "r") as f:
        hist = json.load(f)

    hist = sorted(hist, key=lambda d: int(d.get("epoch", 0)))

    def get_arr(key, default=np.nan):
        arr = []
        for d in hist:
            v = d.get(key, default)
            arr.append(float(v) if v is not None else np.nan)
        return np.asarray(arr, dtype=float)

    epochs = get_arr("epoch")
    mean_u = get_arr("mean_rel_L2_u")
    std_u  = get_arr("std_rel_L2_u")
    mean_v = get_arr("mean_rel_L2_v")
    std_v  = get_arr("std_rel_L2_v")

    # if std missing -> 0
    if np.all(~np.isfinite(std_u)):
        std_u = np.zeros_like(mean_u)
    if np.all(~np.isfinite(std_v)):
        std_v = np.zeros_like(mean_v)

    m = np.isfinite(epochs)
    return epochs[m], mean_u[m], std_u[m], mean_v[m], std_v[m]


def plot_two_panel(epochs_a, y1a, y2a, label_a,
                   epochs_b, y1b, y2b, label_b,
                   ylabel_top, ylabel_bottom,
                   title, out_path, logy=1):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    fig = plt.figure(figsize=(10.5, 7.0))

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(epochs_a, y1a, label=f"{label_a}", linewidth=2.0)
    ax1.plot(epochs_b, y1b, label=f"{label_b}", linewidth=2.0)
    ax1.set_ylabel(ylabel_top)
    ax1.grid(True, linewidth=0.3, alpha=0.6)
    ax1.legend(loc="best")
    if logy:
        ax1.set_yscale("log")

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.plot(epochs_a, y2a, label=f"{label_a}", linewidth=2.0)
    ax2.plot(epochs_b, y2b, label=f"{label_b}", linewidth=2.0)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(ylabel_bottom)
    ax2.grid(True, linewidth=0.3, alpha=0.6)
    ax2.legend(loc="best")
    if logy:
        ax2.set_yscale("log")

    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] {out_path}")


def main():
    parser = argparse.ArgumentParser("Plot mean and std separately (Transolver vs FNO)")
    parser.add_argument("--trans_metrics", type=str, default="./results_hyperelastic_transolver_materials_random_force_beam_quad/metrics_history.json",
                        help="Path to Transolver metrics_history.json")
    parser.add_argument("--fno_metrics", type=str, default="./results_hyperelastic_fno_materials_random_force_beam_quad/metrics_history.json",
                        help="Path to FNO metrics_history.json")
    parser.add_argument("--out_dir", type=str, default="./results_compare_transolver_fno",
                        help="Output directory")
    parser.add_argument("--prefix", type=str, default="error_trend",
                        help="Output file prefix")
    parser.add_argument("--logy", type=int, default=1, help="Use log-scale on y-axis (1/0)")
    args = parser.parse_args()

    assert os.path.exists(args.trans_metrics), f"Not found: {args.trans_metrics}"
    assert os.path.exists(args.fno_metrics), f"Not found: {args.fno_metrics}"
    os.makedirs(args.out_dir, exist_ok=True)

    e_t, mu_u_t, sd_u_t, mu_v_t, sd_v_t = load_metrics(args.trans_metrics)
    e_f, mu_u_f, sd_u_f, mu_v_f, sd_v_f = load_metrics(args.fno_metrics)
    # # ---------- smoothing ----------
    # SMOOTH = True
    # ALPHA = 0.9

    # if SMOOTH:
    #     mu_u_t = median_then_ema(mu_u_t, k=11, alpha=ALPHA)
    #     mu_v_t = median_then_ema(mu_v_t, k=11, alpha=ALPHA)
    #     sd_u_t = median_then_ema(sd_u_t, k=11, alpha=ALPHA)
    #     sd_v_t = median_then_ema(sd_v_t, k=11, alpha=ALPHA)

    #     mu_u_f = median_then_ema(mu_u_f, k=11, alpha=ALPHA)
    #     mu_v_f = median_then_ema(mu_v_f, k=11, alpha=ALPHA)
    #     sd_u_f = median_then_ema(sd_u_f, k=11, alpha=ALPHA)
    #     sd_v_f = median_then_ema(sd_v_f, k=11, alpha=ALPHA)
    # --- Figure 1: MEAN
    out_mean = os.path.join(args.out_dir, f"{args.prefix}_MEAN.png")
    plot_two_panel(
        e_t, mu_u_t, mu_v_t, "Transolver",
        e_f, mu_u_f, mu_v_f, "FNO",
        ylabel_top="Mean Rel L2(u)",
        ylabel_bottom="Mean Rel L2(v)",
        title="Mean Rel L2 Error vs Epoch (Transolver vs FNO)",
        out_path=out_mean,
        logy=args.logy
    )

    # --- Figure 2: STD
    out_std = os.path.join(args.out_dir, f"{args.prefix}_STD.png")
    plot_two_panel(
        e_t, sd_u_t, sd_v_t, "Transolver",
        e_f, sd_u_f, sd_v_f, "FNO",
        ylabel_top="Std Rel L2(u)",
        ylabel_bottom="Std Rel L2(v)",
        title="Std of Rel L2 Error vs Epoch (Transolver vs FNO)",
        out_path=out_std,
        logy=args.logy
    )


if __name__ == "__main__":
    main()
