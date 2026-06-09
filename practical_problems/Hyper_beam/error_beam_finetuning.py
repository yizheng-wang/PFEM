# plot_all_convergence_from_json.py
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt


def _as_array(x):
    if x is None:
        return None
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return None
    return a


def load_cases(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("cases", [])
    if not cases:
        raise ValueError(f"No cases found in json: {json_path}")
    return cases


def plot_all_residuals(cases, save_path, logy=True, alpha=0.25, lw=1.5, max_cases=None):
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Two colors only (one for each method)
    color_zero = "tab:blue"
    color_trans = "tab:orange"

    n_plotted = 0
    for c in cases:
        sid = c.get("sid", None)

        conv = c.get("convergence", {})
        z = conv.get("zero_init", {})
        t = conv.get("transolver_init", {})

        r0 = _as_array(z.get("res_hist", None))
        rT = _as_array(t.get("res_hist", None))

        if max_cases is not None and n_plotted >= max_cases:
            break

        # plot zero
        if r0 is not None:
            x0 = np.arange(1, len(r0) + 1)
            if logy:
                ax.semilogy(x0, r0, color=color_zero, alpha=alpha, lw=lw)
            else:
                ax.plot(x0, r0, color=color_zero, alpha=alpha, lw=lw)

        # plot transolver
        if rT is not None:
            xT = np.arange(1, len(rT) + 1)
            if logy:
                ax.semilogy(xT, rT, color=color_trans, alpha=alpha, lw=lw)
            else:
                ax.plot(xT, rT, color=color_trans, alpha=alpha, lw=lw)

        n_plotted += 1

    # legend (dummy lines)
    ax.plot([], [], color=color_zero, lw=2.5, label="FEM")
    ax.plot([], [], color=color_trans, lw=2.5, label="PFEM")

    ax.set_title(f"All cases: Residual history (N={n_plotted})")
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel(r"$\|R_{free}\| / \|F_{ext}\|$")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=20)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {save_path}")


def plot_all_errors(cases, save_path, logy=True, alpha=0.25, lw=1.5, max_cases=None, skip_none=True):
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    color_zero = "tab:blue"
    color_trans = "tab:orange"

    n_plotted = 0
    n_skipped = 0

    for c in cases:
        sid = c.get("sid", None)

        errs = c.get("errors", {})
        z = errs.get("zero_init", {})
        t = errs.get("transolver_init", {})

        e0 = _as_array(z.get("err_hist", None))
        eT = _as_array(t.get("err_hist", None))

        if (e0 is None and eT is None) and skip_none:
            n_skipped += 1
            continue

        if max_cases is not None and n_plotted >= max_cases:
            break

        if e0 is not None:
            x0 = np.arange(0, len(e0))
            if logy:
                ax.semilogy(x0, e0, color=color_zero, alpha=alpha, lw=lw)
            else:
                ax.plot(x0, e0, color=color_zero, alpha=alpha, lw=lw)

        if eT is not None:
            xT = np.arange(0, len(eT))
            if logy:
                ax.semilogy(xT, eT, color=color_trans, alpha=alpha, lw=lw)
            else:
                ax.plot(xT, eT, color=color_trans, alpha=alpha, lw=lw)

        n_plotted += 1

    ax.plot([], [], color=color_zero, lw=2.5, label="FEM")
    ax.plot([], [], color=color_trans, lw=2.5, label="PFEM")

    ax.set_title(f"All cases: Relative error history (N={n_plotted}, skipped={n_skipped})")
    ax.set_xlabel("Newton iteration (including iter-0 for initial guess if saved)")
    ax.set_ylabel(r"$\|u-u^*\| / \|u^*\|$")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=20)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {save_path}")

def first_iter_reach_threshold(err_hist, thr=1e-3):
    """
    返回第一次达到 err<=thr 的索引 i（int），没达到返回 None。
    约定：err_hist[0] 是 iter-0（初始解），err_hist[1] 是第1次Newton更新后，依此类推。
    """
    e = _as_array(err_hist)
    if e is None:
        return None
    idx = np.where(e <= thr)[0]
    if idx.size == 0:
        return None
    return int(idx[0])


def collect_iters(cases, method_key, thr=1e-3):
    """
    method_key: "zero_init" (FEM) or "transolver_init" (PFEM)
    返回：
      iters: 达标迭代数列表（int）
      n_total: 有err_hist的case数
      n_success: 达标case数
      n_fail: 没达标case数
    """
    iters = []
    n_total = 0
    n_success = 0
    n_fail = 0

    for c in cases:
        errs = c.get("errors", {})
        m = errs.get(method_key, {})
        e = m.get("err_hist", None)
        if e is None:
            continue
        n_total += 1

        k = first_iter_reach_threshold(e, thr=thr)
        if k is None:
            n_fail += 1
        else:
            n_success += 1
            iters.append(k)

    return iters, n_total, n_success, n_fail


def summarize(iters, n_total, n_success, n_fail, name):
    if n_total == 0:
        print(f"[{name}] 没有任何包含 err_hist 的case，无法统计。")
        return

    success_rate = n_success / n_total
    print(f"\n===== {name} =====")
    print(f"cases with err_hist: {n_total}")
    print(f"success (reach thr): {n_success}  |  fail: {n_fail}  |  success_rate: {success_rate:.3f}")

    if n_success == 0:
        print("没有case达到阈值，均值/中位数无法计算。")
        return

    a = np.asarray(iters, dtype=float)
    print(f"mean iters @ thr: {a.mean():.3f}")
    print(f"median iters @ thr: {np.median(a):.3f}")
    print(f"min/max iters: {a.min():.0f} / {a.max():.0f}")

def main():
    parser = argparse.ArgumentParser("Plot all convergence curves from cases_convergence.json")
    parser.add_argument("--json", type=str, default="./compare_out/cases_convergence.json", help="Path to cases_convergence.json")
    parser.add_argument("--out_dir", type=str, default="compare_out", help="Output directory for plots")
    parser.add_argument("--logy", type=int, default=1, help="Use log-scale y-axis (1/0)")
    parser.add_argument("--alpha", type=float, default=0.65, help="Line transparency for each case")
    parser.add_argument("--lw", type=float, default=2.0, help="Line width")
    parser.add_argument("--max_cases", type=int, default=-1, help="Max number of cases to plot (-1 means all)")
    parser.add_argument("--skip_none_err", type=int, default=1, help="Skip cases with no err_hist (1/0)")
    parser.add_argument("--thr", type=float, default=1e-4, help="Threshold for convergence")
    args = parser.parse_args()

    cases = load_cases(args.json)
    logy = bool(args.logy)
    max_cases = None if args.max_cases < 0 else int(args.max_cases)
    skip_none = bool(args.skip_none_err)

    os.makedirs(args.out_dir, exist_ok=True)

    res_path = os.path.join(args.out_dir, "all_cases_residual.png")
    err_path = os.path.join(args.out_dir, "all_cases_error.png")

    plot_all_residuals(
        cases, res_path,
        logy=logy, alpha=args.alpha, lw=args.lw, max_cases=max_cases
    )
    plot_all_errors(
        cases, err_path,
        logy=logy, alpha=args.alpha, lw=args.lw, max_cases=max_cases, skip_none=skip_none
    )

    # FEM = zero_init
    it_fem, n_fem, s_fem, f_fem = collect_iters(cases, "zero_init", thr=args.thr)
    summarize(it_fem, n_fem, s_fem, f_fem, name="FEM (zero_init)")

    # PFEM = transolver_init
    it_pfem, n_pfem, s_pfem, f_pfem = collect_iters(cases, "transolver_init", thr=args.thr)
    summarize(it_pfem, n_pfem, s_pfem, f_pfem, name="PFEM (transolver_init)")

if __name__ == "__main__":
    main()
