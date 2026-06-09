# visualize_hyperelastic_Q4_training_data_3x3.py
# ------------------------------------------------------------
# 3x3 可视化（3行 × 3列）
# 行(从上到下)：ty边界力场(只显示有力的节点) / E场 / nu场
# 列(从左到右)：3个不同样本（可自选 sample_ids；默认均匀抽取3个）
# ------------------------------------------------------------
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def quad_to_tri(quad: np.ndarray) -> np.ndarray:
    """
    quad: (Q,4) -> tri: (2Q,3) with (n1,n2,n3) and (n1,n3,n4)
    """
    q = quad
    t1 = np.stack([q[:, 0], q[:, 1], q[:, 2]], axis=1)
    t2 = np.stack([q[:, 0], q[:, 2], q[:, 3]], axis=1)
    tri = np.concatenate([t1, t2], axis=0)
    return tri


def _as_dict(obj):
    # boundary_info may already be dict, or numpy object array holding dict
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def build_node_forces_from_boundary_info(boundary_info, n_nodes: int) -> np.ndarray:
    """
    boundary_info: dict with keys: node_indices, force_vectors, coordinates
    return node_forces: (n_nodes,2)
    """
    node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
    if boundary_info is None:
        return node_forces
    b = _as_dict(boundary_info)
    if not isinstance(b, dict):
        return node_forces
    if "node_indices" not in b or "force_vectors" not in b:
        return node_forces

    idx = np.array(b["node_indices"], dtype=np.int64)
    fv = np.array(b["force_vectors"], dtype=np.float32)
    if idx.size > 0:
        node_forces[idx] = fv
    return node_forces


def robust_vmin_vmax(vals, q_low=2.0, q_high=98.0):
    """稳健色标：分位数裁剪，避免极端值把色条拉爆。"""
    vmin = np.nanpercentile(vals, q_low)
    vmax = np.nanpercentile(vals, q_high)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin = np.nanmin(vals)
        vmax = np.nanmax(vals)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = 0.0, 1.0
    return float(vmin), float(vmax)


def plot_one_cell(ax, x, y, tri, val, cmap, vmin=None, vmax=None, draw_mesh=True, mask=None, s=8):
    if draw_mesh:
        ax.triplot(x, y, tri, linewidth=0.3, color="gray", alpha=0.35)
    if mask is None:
        sc = ax.scatter(x, y, c=val, s=s, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        # 只画 mask=True 的点
        sc = ax.scatter(x[mask], y[mask], c=val[mask], s=max(s, 18), cmap=cmap, vmin=vmin, vmax=vmax)
        # 背景点（不带色值）
        ax.scatter(x[~mask], y[~mask], s=2, c="k", alpha=0.15)
    return sc


def main():
    parser = argparse.ArgumentParser("Visualize Q4 hyperelastic training data (3x3 fields)")
#    parser.add_argument("--path", type=str,  default="./data/hyper/training_data_beam_q4/hyperelastic_training_data_q4.npz", help="Path to Q4 NPZ (hyperelastic_training_data_q4.npz)")
    parser.add_argument("--path", type=str,  default="./data/hyper/training_data_cook_q8/hyperelastic_training_data_q8.npz", help="Path to Q8 NPZ (hyperelastic_training_data_q8.npz)")
    parser.add_argument("--out", type=str, default="./viz_q4_3x3.png", help="Output image path")
    parser.add_argument("--sample_ids", type=int, nargs="*", default=[0, 10, 100],
                        help="3 sample indices (e.g. --sample_ids 0 1 2). If omitted, auto pick 3.")
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--no_mesh", action="store_true", help="Do not draw mesh wireframe")
    parser.add_argument("--force_scale", type=float, default=1.0,
                        help="Optional scaling for ty display (purely visualization)")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        raise FileNotFoundError(f"Dataset file not found: {args.path}")

    data = np.load(args.path, allow_pickle=True)

    # 必需字段（按你的训练脚本约定）
    coords = data["coord"]          # (Nsamples,) object -> each (N,2)
    quads = data["quad"]            # (Nsamples,) object -> each (Q,4)
    E_nodes_list = data["E_node"]   # (Nsamples,) object -> each (N,)
    nu_nodes_list = data["nu_node"] # (Nsamples,) object -> each (N,)
    boundary_info_list = data["boundary_info"] if "boundary_info" in data else None

    ns = len(coords)
    if ns == 0:
        raise ValueError("Empty dataset.")

    # 选择3个样本
    if args.sample_ids is None or len(args.sample_ids) == 0:
        # 均匀抽3个
        if ns >= 3:
            sample_ids = np.linspace(0, ns - 1, 3, dtype=int).tolist()
        else:
            sample_ids = list(range(ns))
            while len(sample_ids) < 3:
                sample_ids.append(sample_ids[-1])
    else:
        sample_ids = list(args.sample_ids)
        if len(sample_ids) != 3:
            raise ValueError("Please provide exactly 3 sample ids, e.g. --sample_ids 0 5 10")

    # 预计算每个样本的字段 + tri
    samples = []
    all_ty = []
    all_E = []
    all_nu = []

    for sid in sample_ids:
        sid = int(sid)
        if sid < 0 or sid >= ns:
            raise IndexError(f"sample id {sid} out of range [0, {ns-1}]")

        xy = coords[sid].astype(np.float32)
        quad = quads[sid].astype(np.int64)
        tri = quad_to_tri(quad)

        E = E_nodes_list[sid].astype(np.float32)
        nu = nu_nodes_list[sid].astype(np.float32)

        n_nodes = xy.shape[0]
        if boundary_info_list is not None:
            node_forces = build_node_forces_from_boundary_info(boundary_info_list[sid], n_nodes)
        else:
            # 若没有 boundary_info，就尝试从 node_forces 字段读取（如果你NPZ里也存了）
            if "node_forces" in data:
                node_forces = data["node_forces"][sid].astype(np.float32)
            else:
                node_forces = np.zeros((n_nodes, 2), dtype=np.float32)

        ty = node_forces[:, 1] * float(args.force_scale)
        has_force = np.abs(ty) > 0  # 只显示非零ty节点

        samples.append(
            dict(sid=sid, xy=xy, tri=tri, E=E, nu=nu, ty=ty, has_force=has_force)
        )

        # 汇总用于统一色条范围
        if np.any(has_force):
            all_ty.append(ty[has_force])
        all_E.append(E)
        all_nu.append(nu)

    # 统一 colorbar 范围（每一行统一）
    if len(all_ty) > 0:
        ty_concat = np.concatenate(all_ty, axis=0)
        ty_vmin, ty_vmax = robust_vmin_vmax(ty_concat, 2, 98)
    else:
        ty_vmin, ty_vmax = -1.0, 1.0

    E_concat = np.concatenate(all_E, axis=0)
    E_vmin, E_vmax = robust_vmin_vmax(E_concat, 2, 98)

    nu_concat = np.concatenate(all_nu, axis=0)
    nu_vmin, nu_vmax = robust_vmin_vmax(nu_concat, 2, 98)

    # 画 3x3
    fig, axes = plt.subplots(3, 3, figsize=(15, 8))
    draw_mesh = (not args.no_mesh)

    # 用于统一 colorbar：每行一个 mappable
    row_mappables = [None, None, None]

    for c, s in enumerate(samples):
        x = s["xy"][:, 0]
        y = s["xy"][:, 1]
        tri = s["tri"]

        # Row 1: ty (只画有力节点)
        ax = axes[0, c]
        if np.any(s["has_force"]):
            sc = plot_one_cell(
                ax, x, y, tri,
                s["ty"],
                cmap="coolwarm",
                vmin=ty_vmin, vmax=ty_vmax,
                draw_mesh=draw_mesh,
                mask=s["has_force"],
                s=20
            )
        else:
            # 没力：也画网格+文字
            if draw_mesh:
                ax.triplot(x, y, tri, linewidth=0.3, color="gray", alpha=0.35)
            ax.scatter(x, y, s=3, c="k", alpha=0.2)
            ax.set_aspect("equal")
            # 创建一个假的 mappable 以便 colorbar 不报错（但通常这一行至少会有一个样本有力）
            sc = ax.scatter([x.mean()], [y.mean()], c=[0.0], cmap="coolwarm", vmin=ty_vmin, vmax=ty_vmax, s=1, alpha=0.0)

        row_mappables[0] = sc if row_mappables[0] is None else row_mappables[0]

        # Row 2: E
        ax = axes[1, c]
        sc = plot_one_cell(
            ax, x, y, tri,
            s["E"],
            cmap="viridis",
            vmin=E_vmin, vmax=E_vmax,
            draw_mesh=draw_mesh,
            mask=None,
            s=8
        )
        row_mappables[1] = sc if row_mappables[1] is None else row_mappables[1]

        # Row 3: nu
        ax = axes[2, c]
        sc = plot_one_cell(
            ax, x, y, tri,
            s["nu"],
            cmap="plasma",
            vmin=nu_vmin, vmax=nu_vmax,
            draw_mesh=draw_mesh,
            mask=None,
            s=8
        )
        row_mappables[2] = sc if row_mappables[2] is None else row_mappables[2]

    # ----------------------------------------
    # Colorbars: attach to the LAST column only
    # ----------------------------------------
    cb0 = fig.colorbar(
        row_mappables[0],
        ax=axes[0, -1],   # 只绑定最后一列
        fraction=0.046,
        pad=0.04
    )

    cb1 = fig.colorbar(
        row_mappables[1],
        ax=axes[1, -1],
        fraction=0.046,
        pad=0.04
    )

    cb2 = fig.colorbar(
        row_mappables[2],
        ax=axes[2, -1],
        fraction=0.046,
        pad=0.04
    )


    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and (not os.path.exists(out_dir)):
        os.makedirs(out_dir, exist_ok=True)

    plt.savefig(args.out, dpi=args.dpi)
    plt.close()
    print(f"[Saved] {args.out}")
    print(f"Sample ids: {sample_ids}")
    print(f"ty range: [{ty_vmin:.3e}, {ty_vmax:.3e}] | E range: [{E_vmin:.3e}, {E_vmax:.3e}] | nu range: [{nu_vmin:.3e}, {nu_vmax:.3e}]")


if __name__ == "__main__":
    main()
