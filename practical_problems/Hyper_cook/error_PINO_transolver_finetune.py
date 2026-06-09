# plot_error_and_residual_from_json_and_npz_q8.py
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt


def _as_dict(obj):
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj

def plot_6rowN_cases_from_arrays(
    samples_pack,
    u0_trans_pack,
    uN_trans_pack,
    out_png,
    N_plot=15,
    s_point=6,
    cmap_E="viridis",
    cmap_nu="plasma",
    cmap_ref="viridis",
    cmap_err="hot",
    # ---- colorbar layout controls (tweak these) ----
    cbar_w=0.012,      # colorbar width (in figure fraction)
    cbar_pad=0.008,    # gap between last column axes and colorbar
    right_margin=0.04  # reserve space on the right for colorbars
):
    """
    6xN figure:
      row1: traction profile ty vs y
      row2: E scatter (+ colorbar aligned)
      row3: nu scatter (+ colorbar aligned)
      row4: |u| ref scatter (+ colorbar aligned)
      row5: |e| init scatter (shared scale, NO per-axes cbar)
      row6: |e| refined scatter (shared scale, NO per-axes cbar)
      shared colorbar for row5&6 spanning two rows, aligned with row2-4 cbars.

    Key: row2-4 colorbars are placed manually, aligned in one vertical strip.
    """

    assert len(samples_pack) == len(u0_trans_pack) == len(uN_trans_pack)
    N_total = len(samples_pack)
    N = min(int(N_plot), N_total)
    if N <= 0:
        raise ValueError("N_plot must be > 0")

    out_dir = os.path.dirname(out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # ---- global error range (shared for row5 & row6 across plotted cases) ----
    all_err = []
    for k in range(N):
        sample = _as_dict(samples_pack[k])
        u0 = np.asarray(u0_trans_pack[k], dtype=float)
        uN = np.asarray(uN_trans_pack[k], dtype=float)
        uref = np.asarray(sample["uv_exact"], dtype=float)

        e0 = u0 - uref
        eN = uN - uref
        emag0 = np.sqrt(e0[:, 0] ** 2 + e0[:, 1] ** 2)
        emagN = np.sqrt(eN[:, 0] ** 2 + eN[:, 1] ** 2)
        all_err.append(emag0)
        all_err.append(emagN)

    all_err = np.concatenate(all_err, axis=0) if len(all_err) else np.array([0.0])
    vmin_err = float(np.nanmin(all_err))
    vmax_err = float(np.nanmax(all_err))
    if not np.isfinite(vmin_err): vmin_err = 0.0
    if not np.isfinite(vmax_err): vmax_err = 1.0
    if vmax_err <= vmin_err + 1e-14:
        vmax_err = vmin_err + 1.0

    # ---- build figure ----
    fig, axes = plt.subplots(6, N, figsize=(3.2 * N, 22.0), squeeze=False)

    last_sc_E = None
    last_sc_nu = None
    last_sc_ref = None
    last_sc_err = None

    def _scatter(ax_, x, y, val, cmap, vmin=None, vmax=None):
        sc = ax_.scatter(
            x, y, c=val, s=s_point,
            cmap=cmap, vmin=vmin, vmax=vmax,
            edgecolors="none"
        )
        ax_.set_aspect("equal", adjustable="box")
        ax_.set_axis_off()
        return sc

    for j in range(N):
        sample = _as_dict(samples_pack[j])
        u0 = np.asarray(u0_trans_pack[j], dtype=float)
        uN = np.asarray(uN_trans_pack[j], dtype=float)

        xy = np.asarray(sample["xy"], dtype=float)
        x = xy[:, 0]
        y = xy[:, 1]
        E = np.asarray(sample["E_node"], dtype=float)
        nu = np.asarray(sample["nu_node"], dtype=float)
        uref = np.asarray(sample["uv_exact"], dtype=float)

        # ---- row1 traction profile ty vs y ----
        binfo = _as_dict(sample["boundary_info"])
        node_idx = np.asarray(binfo.get("node_indices", []), dtype=np.int64)
        fvec = np.asarray(binfo.get("force_vectors", []), dtype=float)

        ax = axes[0, j]
        if node_idx.size > 0 and fvec.size > 0:
            y_right = y[node_idx]
            ty_right = fvec[:, 1]
            order = np.argsort(y_right)
            ax.plot(y_right[order], ty_right[order], "-k", lw=1.6)
        else:
            ax.text(0.5, 0.5, "no boundary_info", ha="center", va="center", transform=ax.transAxes)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("y", size=20)
        ax.set_ylabel("ty", size=20)

        # ---- row2 E ----
        scE = _scatter(axes[1, j], x, y, E, cmap_E)
        # ---- row3 nu ----
        scNu = _scatter(axes[2, j], x, y, nu, cmap_nu)
        # ---- row4 |u| ref ----
        umag_ref = np.sqrt(uref[:, 0] ** 2 + uref[:, 1] ** 2)
        scRef = _scatter(axes[3, j], x, y, umag_ref, cmap_ref)

        # ---- row5/6 errors (shared range) ----
        e0 = u0 - uref
        eN = uN - uref
        emag0 = np.sqrt(e0[:, 0] ** 2 + e0[:, 1] ** 2)
        emagN = np.sqrt(eN[:, 0] ** 2 + eN[:, 1] ** 2)

        _ = _scatter(axes[4, j], x, y, emag0, cmap_err, vmin=vmin_err, vmax=vmax_err)
        scErr = _scatter(axes[5, j], x, y, emagN, cmap_err, vmin=vmin_err, vmax=vmax_err)

        # remember last-column mappables for colorbars
        if j == N - 1:
            last_sc_E = scE
            last_sc_nu = scNu
            last_sc_ref = scRef
            last_sc_err = scErr

    # ---- layout: reserve right margin for manual colorbars ----
    fig.tight_layout(rect=[0.0, 0.0, 1.0 - right_margin, 1.0])

    # ---- compute aligned colorbar strip x position from last column axes ----
    posE  = axes[1, -1].get_position()
    posNu = axes[2, -1].get_position()
    posRf = axes[3, -1].get_position()
    pos5  = axes[4, -1].get_position()
    pos6  = axes[5, -1].get_position()

    cax_left = posE.x1 + cbar_pad  # same x for all cbars

    # ---- row2 E colorbar (aligned) ----
    caxE = fig.add_axes([cax_left, posE.y0, cbar_w, posE.height])
    fig.colorbar(last_sc_E, cax=caxE)

    # ---- row3 nu colorbar (aligned) ----
    caxNu = fig.add_axes([cax_left, posNu.y0, cbar_w, posNu.height])
    fig.colorbar(last_sc_nu, cax=caxNu)

    # ---- row4 |u|ref colorbar (aligned) ----
    caxRf = fig.add_axes([cax_left, posRf.y0, cbar_w, posRf.height])
    fig.colorbar(last_sc_ref, cax=caxRf)

    # ---- shared error colorbar spanning row5+row6 (aligned) ----
    caxErr_bottom = pos6.y0
    caxErr_top = pos5.y1
    caxErr = fig.add_axes([cax_left, caxErr_bottom, cbar_w, caxErr_top - caxErr_bottom])
    fig.colorbar(last_sc_err, cax=caxErr)

    fig.savefig(out_png, dpi=80)
    plt.close(fig)
    print(f"[saved] {out_png}")
# =========================
# 6xN plot from saved NPZ
# =========================


# =========================
# trend plots from JSON
# =========================
def _to_float_array(x):
    if x is None:
        return None
    arr = []
    for v in x:
        if v is None:
            arr.append(np.nan)
        else:
            arr.append(float(v))
    return np.asarray(arr, dtype=float)


def _pad_to_length(arr, L, fill=np.nan):
    if arr is None:
        return None
    if len(arr) >= L:
        return arr[:L]
    out = np.full(L, fill, dtype=float)
    out[:len(arr)] = arr
    return out


def load_results(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("cases", [])
    if not cases:
        raise ValueError(f"No cases found in: {json_path}")
    return data, cases


def collect_histories(cases):
    out = {"zero": [], "transolver": []}
    for c in cases:
        gid = c.get("gid", None)
        conv = c.get("convergence", {})
        for m in ["zero", "transolver"]:
            h = conv.get(m, None)
            if not h:
                continue
            it = _to_float_array(h.get("it", None))
            res = _to_float_array(h.get("res_norm", None))
            rel = _to_float_array(h.get("rel_err", None))
            out[m].append((gid, it, res, rel))
    return out


def mean_curve(curves, use="res_norm"):
    L = 0
    for _, it, res, rel in curves:
        y = res if use == "res_norm" else rel
        if y is None:
            continue
        L = max(L, len(y))
    if L == 0:
        return None, None

    Y = []
    for _, it, res, rel in curves:
        y = res if use == "res_norm" else rel
        if y is None:
            continue
        Y.append(_pad_to_length(y, L, fill=np.nan))
    if not Y:
        return None, None

    Y = np.stack(Y, axis=0)
    y_mean = np.nanmean(Y, axis=0)
    it_mean = np.arange(1, L + 1, dtype=float)
    return it_mean, y_mean


def plot_residual(histories, out_png, logy=True, alpha=0.25, lw=1.2, show_mean=False):
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(1, 1, figsize=(9.5, 6.0))

    color_zero = "tab:blue"
    color_trans = "tab:orange"

    # per-case curves (use integer step index starting from 0)
    for gid, it, res, _ in histories["zero"]:
        if res is None:
            continue
        x = np.arange(len(res), dtype=int)  # 0,1,2,...
        ax.plot(x, res, lw=lw, alpha=alpha, color=color_zero)

    for gid, it, res, _ in histories["transolver"]:
        if res is None:
            continue
        x = np.arange(len(res), dtype=int)
        ax.plot(x, res, lw=lw, alpha=alpha, color=color_trans)

    # mean curves disabled by default (keep switch if you ever want it)
    if show_mean:
        it0, r0 = mean_curve(histories["zero"], use="res_norm")
        it1, r1 = mean_curve(histories["transolver"], use="res_norm")
        if r0 is not None:
            x0 = np.arange(len(r0), dtype=int)
            ax.plot(x0, r0, lw=2.8, color=color_zero, label="FEM (mean)")
        if r1 is not None:
            x1 = np.arange(len(r1), dtype=int)
            ax.plot(x1, r1, lw=2.8, color=color_trans, label="PFEM (mean)")
        ax.legend()
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], color="tab:blue", lw=2.0, label="FEM"),
        Line2D([0], [0], color="tab:orange", lw=2.0, label="PFEM"),
    ]
    ax.legend(handles=legend_elements, loc="best", frameon=False, fontsize=20)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel(r"$\|R\|$ (after BC)")
    ax.set_title("Newton convergence trend: residual norm")
    ax.grid(True, alpha=0.25)
    if logy:
        ax.set_yscale("log")

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(left=0)

    out_dir = os.path.dirname(out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    print(f"[saved] {out_png}")


def plot_rel_error(histories, out_png, logy=True, alpha=0.25, lw=1.2, show_mean=False):
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(1, 1, figsize=(9.5, 6.0))

    color_zero = "tab:blue"
    color_trans = "tab:orange"

    n_valid = 0
    for gid, it, _, rel in histories["zero"]:
        if rel is None:
            continue
        if np.all(~np.isfinite(rel)):
            continue
        n_valid += 1
        x = np.arange(len(rel), dtype=int)  # epoch0 start
        ax.plot(x, rel, lw=lw, alpha=alpha, color=color_zero)

    for gid, it, _, rel in histories["transolver"]:
        if rel is None:
            continue
        if np.all(~np.isfinite(rel)):
            continue
        n_valid += 1
        x = np.arange(len(rel), dtype=int)
        ax.plot(x, rel, lw=lw, alpha=alpha, color=color_trans)

    if show_mean:
        it0, e0 = mean_curve(histories["zero"], use="rel_err")
        it1, e1 = mean_curve(histories["transolver"], use="rel_err")
        if e0 is not None and np.any(np.isfinite(e0)):
            x0 = np.arange(len(e0), dtype=int)
            ax.plot(x0, e0, lw=2.8, color=color_zero, label="FEM (mean)")
        if e1 is not None and np.any(np.isfinite(e1)):
            x1 = np.arange(len(e1), dtype=int)
            ax.plot(x1, e1, lw=2.8, color=color_trans, label="PFEM (mean)")
        ax.legend()
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], color="tab:blue", lw=2.0, label="FEM"),
        Line2D([0], [0], color="tab:orange", lw=2.0, label="PFEM"),
    ]
    ax.legend(handles=legend_elements, loc="best", frameon=False, fontsize=20)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("relative L2 error (vs u_ref)")
    ax.set_title("Newton trend: relative error per iteration")
    ax.grid(True, alpha=0.25)
    if logy:
        ax.set_yscale("log")

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(left=0)

    out_dir = os.path.dirname(out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    print(f"[saved] {out_png}")

    if n_valid == 0:
        print("[warn] rel_err seems all None/NaN. Check your JSON history['rel_err'].")

def first_below_threshold(rel, thr=1e-3):
    """
    rel: np.ndarray shape (T,)
    return: first integer k such that rel[k] < thr, else None
    """
    if rel is None:
        return None
    rel = np.asarray(rel, dtype=float)
    if rel.size == 0:
        return None
    mask = np.isfinite(rel) & (rel < thr)
    if not np.any(mask):
        return None
    return int(np.argmax(mask))  # first True index

def stats_iters_to_threshold(histories, thr=1e-3):
    """
    histories: output of collect_histories(cases)
    returns summary dict for FEM(zero) and PFEM(transolver)
    """
    out = {}
    mapping = {
        "FEM": "zero",
        "PFEM": "transolver",
    }
    for name, key in mapping.items():
        ks = []
        total = 0
        for gid, it, res, rel in histories.get(key, []):
            total += 1
            k = first_below_threshold(rel, thr=thr)
            if k is not None:
                ks.append(k)

        ks = np.asarray(ks, dtype=float) if len(ks) else np.asarray([], dtype=float)
        out[name] = {
            "thr": thr,
            "n_total": total,
            "n_hit": int(ks.size),
            "hit_rate": (float(ks.size) / total) if total > 0 else np.nan,
            "mean_iter": float(np.mean(ks)) if ks.size > 0 else np.nan,
            "median_iter": float(np.median(ks)) if ks.size > 0 else np.nan,
            "min_iter": float(np.min(ks)) if ks.size > 0 else np.nan,
            "max_iter": float(np.max(ks)) if ks.size > 0 else np.nan,
        }
    return out

def main():
    ap = argparse.ArgumentParser("Plot trends from JSON + 6xN from saved NPZ (no rerun)")
    ap.add_argument("--json", type=str, default="./compare_newton_q8_out/results_newton_compare_q8.json",
                    help="path to results_newton_compare_q8.json")
    ap.add_argument("--npz", type=str, default="./compare_newton_q8_out/cases_6rowN_data.npz",
                    help="path to cases_6rowN_data.npz saved by np.savez_compressed")
    ap.add_argument("--out_dir", type=str, default="./compare_newton_q8_out")
    ap.add_argument("--N", type=int, default=15, help="how many cases to plot for 6xN")
    ap.add_argument("--logy_res", type=int, default=1)
    ap.add_argument("--logy_err", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.20)
    ap.add_argument("--no_mean", action="store_true", help="disable mean curves")
    ap.add_argument("--skip_trend", action="store_true", help="skip trend plots from JSON")
    ap.add_argument("--skip_6xn", action="store_true", help="skip 6xN plot from NPZ")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- trend plots from JSON ----
    if not args.skip_trend:
        _, cases = load_results(args.json)
        histories = collect_histories(cases)

        out_res = os.path.join(args.out_dir, "trend_residual_norm.png")
        out_err = os.path.join(args.out_dir, "trend_rel_error.png")

        plot_residual(histories, out_res, logy=bool(args.logy_res),
                      alpha=args.alpha, show_mean=False)
        plot_rel_error(histories, out_err, logy=bool(args.logy_err),
                       alpha=args.alpha, show_mean=False)

    # ---- 6xN plot from NPZ ----
    if not args.skip_6xn:
        data = np.load(args.npz, allow_pickle=True)
        samples_pack = data["samples_pack"]
        u0_trans_pack = data["u0_trans_pack"]
        uN_trans_pack = data["uN_trans_pack"]

        out_png = os.path.join(args.out_dir, "cases_6rowN_from_npz.png")
        plot_6rowN_cases_from_arrays(
            samples_pack=samples_pack,
            u0_trans_pack=u0_trans_pack,
            uN_trans_pack=uN_trans_pack,
            out_png=out_png,
            N_plot=args.N,
        )
        print(f"[saved] {out_png}")

    stats = stats_iters_to_threshold(histories, thr=1e-3)
    print("\n=== Iterations to reach rel_err < 1e-3 (first hit, step index starts at 0) ===")
    for name in ["FEM", "PFEM"]:
        s = stats[name]
        print(
            f"{name}: mean={s['mean_iter']:.3f}, median={s['median_iter']:.3f}, "
            f"min={s['min_iter']:.0f}, max={s['max_iter']:.0f}, "
            f"hit={s['n_hit']}/{s['n_total']} (rate={s['hit_rate']:.1%})"
        )
    print("")
    
if __name__ == "__main__":
    main()
