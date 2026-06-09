# convert_cook_q8_h5_to_operator_npz.py
import os
import json
import numpy as np
import h5py
import matplotlib.pyplot as plt


# -------------------------
# 从Q8连通表里提取右边界edges：每个右边界单元两条边 (1-5) & (5-2)
# -------------------------
def build_right_edges_q8(nodes0, elements, right_nodes, Lx, tol=1e-8):
    """
    返回 right_edges: (Nr,2) int64
    Q8节点序:
      [0,1,2,3,4,5,6,7]
    右边界: 1(右下角), 2(右上角), 5(右边中点)
    edge = (1,5) + (5,2)
    """
    right_set = set(right_nodes.tolist())

    edges = set()
    for e in elements:
        n1, n2, n5 = int(e[1]), int(e[2]), int(e[5])

        # 两种判定方式都做一下（更稳）：
        # A) 这三个节点都属于 right_nodes
        condA = (n1 in right_set) and (n2 in right_set) and (n5 in right_set)

        # B) 参考节点坐标在 x=Lx（避免 right_nodes 来自别处时出错）
        condB = (abs(nodes0[n1, 0] - Lx) < tol) and (abs(nodes0[n2, 0] - Lx) < tol) and (abs(nodes0[n5, 0] - Lx) < tol)

        if condA or condB:
            a, b = sorted((n1, n5))
            c, d = sorted((n5, n2))
            edges.add((a, b))
            edges.add((c, d))

    edges = np.array(sorted(list(edges)), dtype=np.int64)
    return edges


# -------------------------
# 转换：Cook Q8 HDF5 -> operator NPZ
# -------------------------
def convert_h5_to_training_format_cook_q8(
    h5_path,
    mesh_info_path,
    boundary_info_path,
    output_npz_path,
    num_samples=None,
    visualize=False,
):
    """
    输入:
      - cook_hyperelastic_random.h5
      - mesh_info.npz (elements, st, Lx, ...)
      - boundary_info.npz (left_nodes, right_nodes, ...)
    输出:
      - NPZ with fields:
        coord, quad, disp2D, right_edges, left_nodes, E_node, nu_node, boundary_info
    """
    print(f"Converting:\n  h5: {h5_path}\n  mesh: {mesh_info_path}\n  bnd: {boundary_info_path}\n=> npz: {output_npz_path}")

    # --- load mesh topology
    mesh_info = np.load(mesh_info_path, allow_pickle=True)
    elements = mesh_info["elements"].astype(np.int64)  # (Ne,8)
    st0 = mesh_info["st"].astype(np.float64)           # (Nn,2) logical coords
    Lx = float(mesh_info["Lx"])

    # baseline nodes0 需要用来做 right_edges 判定（x=Lx）
    # 你的 mesh_info.npz 没存 baseline nodes（只存 elements/st），那就从 h5 的第一个样本取 nodes 当 baseline
    # （因为拓扑一致，任何样本都可以当 baseline）
    # 这里先占位，下面打开h5后再填 nodes0

    bnd = np.load(boundary_info_path, allow_pickle=True)
    left_nodes = bnd["left_nodes"].astype(np.int64)
    right_nodes = bnd["right_nodes"].astype(np.int64)

    print(f"Topology: elements={elements.shape}  | st={st0.shape}")
    print(f"Boundary: left_nodes={len(left_nodes)} right_nodes={len(right_nodes)}  | Lx={Lx}")

    # --- read HDF5
    with h5py.File(h5_path, "r") as f:
        num_total = int(f.attrs.get("num_samples", f["displacements"].shape[0]))
        n_nodes = f["displacements"].shape[1]

        # baseline nodes0 (use sample 0)
        nodes0 = f["nodes"][0].astype(np.float64)  # (Nn,2)

        # build right_edges once (topology-fixed)
        right_edges = build_right_edges_q8(nodes0, elements, right_nodes, Lx=Lx)

        # choose valid samples
        disp_all = f["displacements"]  # (Ns,Nn,2)
        valid_mask = ~np.isnan(disp_all[:, 0, 0])
        valid_indices = np.where(valid_mask)[0]
        num_valid = len(valid_indices)

        if num_samples is None:
            num_samples = num_valid
        num_samples = min(num_samples, num_valid)

        sample_indices = valid_indices[:num_samples]

        print(f"Total samples in h5: {num_total}")
        print(f"Valid samples: {num_valid}")
        print(f"Using samples: {num_samples}")
        print(f"Nodes per sample: {n_nodes}")
        print(f"Right boundary edges (unique): {len(right_edges)}")

        # storage lists (object arrays like your beam converter)
        coords_list = []
        quads_list = []
        disp2Ds_list = []
        right_edges_list = []
        left_nodes_list = []
        E_node_list = []
        nu_node_list = []
        boundary_info_list = []

        for k, sid in enumerate(sample_indices):
            if k % 10 == 0:
                print(f"Processing {k+1}/{num_samples} (h5 idx={sid})")

            nodes = f["nodes"][sid].astype(np.float32)            # (Nn,2)
            disp = f["displacements"][sid].astype(np.float32)     # (Nn,2)
            E_node = f["E_nodes"][sid].astype(np.float32)         # (Nn,)
            nu_node = f["nu_nodes"][sid].astype(np.float32)       # (Nn,)
            ty_right = f["right_traction"][sid].astype(np.float32)  # (Nr,)

            # boundary forces at right nodes: [0, ty]
            boundary_forces = np.zeros((len(right_nodes), 2), dtype=np.float32)
            boundary_forces[:, 1] = ty_right

            boundary_info = {
                "node_indices": right_nodes.astype(np.int64),
                "force_vectors": boundary_forces.astype(np.float32),
                "coordinates": nodes[right_nodes].astype(np.float32),
            }

            coords_list.append(nodes)
            quads_list.append(elements.copy())  # topology fixed
            disp2Ds_list.append(disp)
            right_edges_list.append(right_edges.copy())
            left_nodes_list.append(left_nodes.copy())
            E_node_list.append(E_node)
            nu_node_list.append(nu_node)
            boundary_info_list.append(boundary_info)

        # pack as object arrays
        coord_arr = np.array(coords_list, dtype=object)
        quad_arr = np.array(quads_list, dtype=object)
        disp_arr = np.array(disp2Ds_list, dtype=object)
        right_edges_arr = np.array(right_edges_list, dtype=object)
        left_nodes_arr = np.array(left_nodes_list, dtype=object)
        E_node_arr = np.array(E_node_list, dtype=object)
        nu_node_arr = np.array(nu_node_list, dtype=object)
        boundary_info_arr = np.array(boundary_info_list, dtype=object)

        os.makedirs(os.path.dirname(output_npz_path), exist_ok=True)

        print(f"\nSaving NPZ -> {output_npz_path}")
        np.savez(
            output_npz_path,
            coord=coord_arr,
            quad=quad_arr,          # Q8 也放在 quad 字段里 (Ne,8)
            disp2D=disp_arr,
            right_edges=right_edges_arr,
            left_nodes=left_nodes_arr,
            E_node=E_node_arr,
            nu_node=nu_node_arr,
            boundary_info=boundary_info_arr,
        )

        print("Saved.")
        print("Shapes:")
        print(f"  coord: {len(coord_arr)} samples")
        print(f"  quad:  {len(quad_arr)} samples, each {elements.shape}")
        print(f"  disp2D:{len(disp_arr)} samples")
        print(f"  right_edges: {len(right_edges_arr)} samples, each (Nr,2)")
        print(f"  boundary_info: {len(boundary_info_arr)} samples")

        if visualize and num_samples > 0:
            visualize_converted_sample_cook_q8(
                coord_arr[0],
                elements,
                left_nodes,
                right_edges,
                E_node_arr[0],
                nu_node_arr[0],
                disp_arr[0],
                boundary_info_arr[0].item() if hasattr(boundary_info_arr[0], "item") else boundary_info_arr[0],
                save_png=output_npz_path.replace(".npz", "_viz.png"),
            )

    return output_npz_path


# -------------------------
# 可视化（Cook Q8）
# -------------------------
def visualize_converted_sample_cook_q8(nodes, elements, left_nodes, right_edges,
                                       E_node, nu_node, displacement, boundary_info,
                                       save_png=None):
    x = nodes[:, 0]
    y = nodes[:, 1]
    umag = np.sqrt(displacement[:, 0]**2 + displacement[:, 1]**2)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # 1) mesh + boundaries
    ax = axes[0, 0]
    # 画Q8外边界（用 0-4-1-5-2-6-3-7-0）
    order = [0, 4, 1, 5, 2, 6, 3, 7, 0]
    for e in elements:
        pts = np.array([[x[e[i]], y[e[i]]] for i in order])
        ax.plot(pts[:, 0], pts[:, 1], color="gray", linewidth=0.3, alpha=0.6)

    ax.scatter(x, y, s=3, c="k", alpha=0.6)
    ax.scatter(x[left_nodes], y[left_nodes], s=10, c="lime", label="Fixed (left)")
    # right edges
    for (i, j) in right_edges:
        ax.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=1.5, alpha=0.8)
    ax.plot([], [], "r-", linewidth=1.5, label="Traction edges (right)")
    ax.set_aspect("equal", "box")
    ax.set_title("Cook Q8 mesh + BC")
    ax.legend(loc="best")

    # 2) E
    ax = axes[0, 1]
    sc = ax.scatter(x, y, c=E_node, s=6, cmap="viridis")
    ax.set_aspect("equal", "box")
    ax.set_title(f"E (nodes)\nmean={np.mean(E_node):.2e}, std={np.std(E_node):.2e}")
    plt.colorbar(sc, ax=ax)

    # 3) nu
    ax = axes[0, 2]
    sc = ax.scatter(x, y, c=nu_node, s=6, cmap="plasma")
    ax.set_aspect("equal", "box")
    ax.set_title(f"nu (nodes)\nmean={np.mean(nu_node):.3f}, std={np.std(nu_node):.3f}")
    plt.colorbar(sc, ax=ax)

    # 4) |u|
    ax = axes[0, 3]
    sc = ax.scatter(x, y, c=umag, s=6, cmap="hot")
    ax.set_aspect("equal", "box")
    ax.set_title(f"|u|\nmax={np.max(umag):.3e}")
    plt.colorbar(sc, ax=ax)

    # 5) ux
    ax = axes[1, 0]
    sc = ax.scatter(x, y, c=displacement[:, 0], s=6, cmap="RdBu")
    ax.set_aspect("equal", "box")
    ax.set_title("u_x")
    plt.colorbar(sc, ax=ax)

    # 6) uy
    ax = axes[1, 1]
    sc = ax.scatter(x, y, c=displacement[:, 1], s=6, cmap="RdBu")
    ax.set_aspect("equal", "box")
    ax.set_title("u_y")
    plt.colorbar(sc, ax=ax)

    # 7) traction magnitude on right nodes
    ax = axes[1, 2]
    node_idx = boundary_info["node_indices"]
    fvec = boundary_info["force_vectors"]
    fmag = np.sqrt((fvec**2).sum(axis=1))
    sc = ax.scatter(nodes[node_idx, 0], nodes[node_idx, 1], c=fmag, s=18, cmap="coolwarm", alpha=0.9)
    ax.set_aspect("equal", "box")
    ax.set_title("Right traction |t|")
    plt.colorbar(sc, ax=ax)

    # 8) text stats
    ax = axes[1, 3]
    ax.axis("off")
    txt = (
        f"Nodes: {len(nodes)}\n"
        f"Elements(Q8): {len(elements)}\n"
        f"Left fixed nodes: {len(left_nodes)}\n"
        f"Right traction nodes: {len(node_idx)}\n"
        f"Right edges: {len(right_edges)}\n"
        f"E: {np.mean(E_node):.3e} ± {np.std(E_node):.3e}\n"
        f"nu: {np.mean(nu_node):.3f} ± {np.std(nu_node):.3f}\n"
        f"max|u|: {np.max(umag):.3e}\n"
    )
    ax.text(0.05, 0.5, txt, va="center", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    if save_png is not None:
        plt.savefig(save_png, dpi=150, bbox_inches="tight")
        print(f"Saved viz: {save_png}")
    plt.show()

    # traction profile vs y
    y_right = nodes[node_idx, 1]
    order = np.argsort(y_right)
    plt.figure(figsize=(4, 4))
    plt.plot(y_right[order], fvec[order, 1], "-k")
    plt.xlabel("y on right boundary")
    plt.ylabel("ty")
    plt.title("Right traction profile")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# -------------------------
# Main (CLI)
# -------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser("Convert Cook(Q8) random dataset H5 -> operator NPZ")
    parser.add_argument("--data_dir", type=str, default="cook_random_dataset_finetune",
                        help="directory that contains cook_hyperelastic_random.h5 / mesh_info.npz / boundary_info.npz")
    parser.add_argument("--h5", type=str, default="cook_hyperelastic_random.h5")
    parser.add_argument("--out", type=str, default="training_data_cook_q8/hyperelastic_training_data_q8_finetune.npz")
    parser.add_argument("--num", type=int, default=None, help="how many valid samples to export")
    parser.add_argument("--viz", action="store_true")
    args = parser.parse_args()

    h5_path = os.path.join(args.data_dir, args.h5)
    mesh_info_path = os.path.join(args.data_dir, "mesh_info.npz")
    boundary_info_path = os.path.join(args.data_dir, "boundary_info.npz")

    if not os.path.exists(h5_path):
        raise FileNotFoundError(h5_path)
    if not os.path.exists(mesh_info_path):
        raise FileNotFoundError(mesh_info_path)
    if not os.path.exists(boundary_info_path):
        raise FileNotFoundError(boundary_info_path)

    convert_h5_to_training_format_cook_q8(
        h5_path=h5_path,
        mesh_info_path=mesh_info_path,
        boundary_info_path=boundary_info_path,
        output_npz_path=args.out,
        num_samples=args.num,
        visualize=args.viz,
    )


if __name__ == "__main__":
    main()
