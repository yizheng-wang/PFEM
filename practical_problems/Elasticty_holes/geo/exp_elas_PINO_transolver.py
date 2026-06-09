# train_pino_platehole_T3_transolver.py
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import json
import random
from model_dict import get_model


# -----------------------------
# Material matrix C
# -----------------------------
def elasticity_matrix(E, nu, mode="plane_stress", device="cpu", dtype=torch.float32):
    if mode == "plane_stress":
        fac = E / (1.0 - nu**2)
        C = fac * torch.tensor([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ], device=device, dtype=dtype)
    elif mode == "plane_strain":
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        C = fac * torch.tensor([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]
        ], device=device, dtype=dtype)
    else:
        raise ValueError("mode must be plane_stress or plane_strain")
    return C


# -----------------------------
# Simple point-wise model (optional)
# -----------------------------
class FourierMLP(nn.Module):
    def __init__(self, in_dim=2, out_dim=2, width=256, depth=5, n_fourier=64, sigma=3.0):
        super().__init__()
        B = torch.randn(in_dim, n_fourier) * sigma
        self.register_buffer("B", B)
        feat_dim = in_dim + 2 * n_fourier

        layers = [nn.Linear(feat_dim, width), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.GELU()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        # x: (N,2)
        xb = 2.0 * np.pi * (x @ self.B)          # (N, n_fourier)
        feat = torch.cat([x, torch.sin(xb), torch.cos(xb)], dim=-1)
        return self.net(feat)                    # (N,2)


# -----------------------------
# T3 element energy (constant strain)
# -----------------------------
def total_potential_energy_T3(
    xy, tri, right_edges, left_nodes,
    model, C,
    traction=(1.0, 0.0),
    Lx=5.0,
    use_soft_dirichlet=True,
    dtype=torch.float32
):
    """
    xy: (N,2) torch
    tri: (T,3) torch long
    right_edges: (Eb,2) torch long
    left_nodes: (L,) torch long   # indices on x=0
    model(xy)->(N,2) displacement (u,v)

    Dirichlet:
      - soft: uv = uv_raw * (x/Lx)
      - exact-index mask: uv = uv_raw * free, free[left_nodes]=0
    """
    device = xy.device
    tx, ty = traction

    # ---- predicted displacement (Transolver interface: model(xy[None], None) -> (1,N,2) or (1,N,out))
    xy_b = xy.unsqueeze(0)  # (1,N,2)
    uv_raw = model(xy_b, None)

    # robust: accept (1,N,2) or (N,2)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)

    # ---- enforce u=v=0 at x=0
    if use_soft_dirichlet:
        # continuous mask: free = x/Lx
        free = (xy[:, 0] / Lx).clamp(0.0, 1.0)  # (N,)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        if left_nodes.numel() > 0:
            free[left_nodes] = 0.0
    uv = uv_raw * free[:, None]  # (N,2)

    # ---- internal energy: sum_e 0.5 * e^T C e * A
    nodes = tri                          # (T,3)
    x1 = xy[nodes[:, 0]]                 # (T,2)
    x2 = xy[nodes[:, 1]]
    x3 = xy[nodes[:, 2]]

    u1 = uv[nodes[:, 0]]                 # (T,2)
    u2 = uv[nodes[:, 1]]
    u3 = uv[nodes[:, 2]]

    x1x, x1y = x1[:, 0], x1[:, 1]
    x2x, x2y = x2[:, 0], x2[:, 1]
    x3x, x3y = x3[:, 0], x3[:, 1]

    det = (x2x - x1x) * (x3y - x1y) - (x2y - x1y) * (x3x - x1x)
    A = 0.5 * torch.abs(det)                      # (T,)
    A = torch.clamp(A, min=1e-12)

    b1 = x2y - x3y
    b2 = x3y - x1y
    b3 = x1y - x2y
    c1 = x3x - x2x
    c2 = x1x - x3x
    c3 = x2x - x1x

    inv2A = 1.0 / (2.0 * A)

    u1xv, u1yv = u1[:, 0], u1[:, 1]
    u2xv, u2yv = u2[:, 0], u2[:, 1]
    u3xv, u3yv = u3[:, 0], u3[:, 1]

    exx = inv2A * (b1 * u1xv + b2 * u2xv + b3 * u3xv)
    eyy = inv2A * (c1 * u1yv + c2 * u2yv + c3 * u3yv)
    gxy = inv2A * (c1 * u1xv + c2 * u2xv + c3 * u3xv + b1 * u1yv + b2 * u2yv + b3 * u3yv)

    strain = torch.stack([exx, eyy, gxy], dim=1)     # (T,3)
    Ce = strain @ C.T                                # (T,3)
    w_int = 0.5 * torch.sum(strain * Ce, dim=1)      # (T,)
    U = torch.sum(w_int * A)

    # ---- external work on right boundary edges
    W = torch.zeros((), device=device, dtype=dtype)
    if right_edges.numel() > 0:
        n1 = right_edges[:, 0]
        n2 = right_edges[:, 1]
        p1 = xy[n1]                # (Eb,2)
        p2 = xy[n2]
        u1e = uv[n1]               # (Eb,2)
        u2e = uv[n2]

        edge_len = torch.linalg.norm(p2 - p1, dim=1)  # (Eb,)

        a = 1.0 / np.sqrt(3.0)
        s_pts = torch.tensor([-a, a], device=device, dtype=dtype)
        w_pts = torch.tensor([1.0, 1.0], device=device, dtype=dtype)

        for s, ws in zip(s_pts, w_pts):
            N1 = 0.5 * (1.0 - s)
            N2 = 0.5 * (1.0 + s)
            ugp = N1 * u1e + N2 * u2e            # (Eb,2)
            t_dot_u = tx * ugp[:, 0] + ty * ugp[:, 1]
            W = W + torch.sum(t_dot_u * (edge_len * 0.5) * ws)

    Pi = U - W
    return Pi, U.detach(), W.detach(), uv


# -----------------------------
# Visualization helpers
# -----------------------------
def plot_pointcloud_and_trimesh(samples, args, sid=0, tag="mesh_check"):
    """
    输出两幅图：
      1) 点云散点（几何形状）
      2) 三角网格 triplot（看是否跨孔、跨空腔）
    并标注：
      - 左边固支点：绿色
      - 右边界牵引边：红色线段
    """
    os.makedirs(args.out_dir, exist_ok=True)

    s = samples[sid]
    xy = s["xy"]           # (N,2) np
    tri = s["tri"]         # (T,3) np
    left_nodes = s["left_nodes"]     # (L,) int
    right_edges = s["right_edges"]   # (Eb,2) np

    x = xy[:, 0]
    y = xy[:, 1]

    left_mask = np.zeros(x.shape[0], dtype=bool)
    if left_nodes is not None and len(left_nodes) > 0:
        left_mask[left_nodes] = True

    # ---------- Fig 1: point cloud ----------
    plt.figure(figsize=(7, 6))
    plt.scatter(x, y, s=8, c="k", alpha=0.8, label="points")

    if left_mask.any():
        plt.scatter(x[left_mask], y[left_mask], s=18, c="lime", label="left fixed (x=0)")

    if right_edges is not None and right_edges.shape[0] > 0:
        for (i, j) in right_edges:
            plt.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=1.5)
        plt.plot([], [], "r-", linewidth=1.5, label="right traction edges")

    plt.gca().set_aspect("equal")
    plt.title(f"Point Cloud Geometry  sid={sid}")
    plt.xlabel("x"); plt.ylabel("y")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"pointcloud_{tag}_sid{sid}.png"), dpi=300)
    plt.close()

    # ---------- Fig 2: triangulation ----------
    plt.figure(figsize=(7, 6))
    plt.triplot(x, y, tri, linewidth=0.3)
    plt.scatter(x, y, s=6, c="k", alpha=0.7)

    if left_mask.any():
        plt.scatter(x[left_mask], y[left_mask], s=18, c="lime")

    if right_edges is not None and right_edges.shape[0] > 0:
        for (i, j) in right_edges:
            plt.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=1.8)

    plt.gca().set_aspect("equal")
    plt.title(f"Triangulation  sid={sid}\nT={tri.shape[0]}, Eb={right_edges.shape[0]}")
    plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"trimesh_{tag}_sid{sid}.png"), dpi=300)
    plt.close()

    print(f"[Saved] pointcloud_{tag}_sid{sid}.png and trimesh_{tag}_sid{sid}.png in {args.out_dir}")


def evaluate_dataset(samples, model, C, args, device, dtype):
    model.eval()
    rel_l2_u_list = []
    rel_l2_v_list = []

    with torch.no_grad():
        for sid in range(len(samples)):
            s = samples[sid]
            xy = torch.tensor(s["xy"], device=device, dtype=dtype)
            tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
            right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
            left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
            uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)

            _, _, _, uv_pred = total_potential_energy_T3(
                xy, tri, right_edges, left_nodes,
                model, C,
                traction=(args.tx, args.ty),
                Lx=args.Lx,
                use_soft_dirichlet=args.use_soft_dirichlet,
                dtype=dtype
            )

            err = uv_pred - uv_exact

            l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2))
            l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2))

            ref_u = torch.sqrt(torch.mean(uv_exact[:, 0] ** 2)) + 1e-12
            ref_v = torch.sqrt(torch.mean(uv_exact[:, 1] ** 2)) + 1e-12

            rel_l2_u_list.append((l2_u / ref_u).item())
            rel_l2_v_list.append((l2_v / ref_v).item())

    return {
        "mean_rel_L2_u": float(np.mean(rel_l2_u_list)),
        "mean_rel_L2_v": float(np.mean(rel_l2_v_list)),
        "std_rel_L2_u":  float(np.std(rel_l2_u_list)),
        "std_rel_L2_v":  float(np.std(rel_l2_v_list)),
    }


def visualize_one(samples, model, C, args, device, dtype, sid=0, tag="final"):
    model.eval()
    s = samples[sid]
    xy = torch.tensor(s["xy"], device=device, dtype=dtype)
    tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
    right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
    left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
    uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)

    with torch.no_grad():
        Pi, U, W, uv_pred = total_potential_energy_T3(
            xy, tri, right_edges, left_nodes,
            model, C,
            traction=(args.tx, args.ty),
            Lx=args.Lx,
            use_soft_dirichlet=args.use_soft_dirichlet,
            dtype=dtype
        )

    err = uv_pred - uv_exact
    l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2)).item()
    l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2)).item()
    ref_u = torch.sqrt(torch.mean(uv_exact[:, 0] ** 2)).item() + 1e-12
    ref_v = torch.sqrt(torch.mean(uv_exact[:, 1] ** 2)).item() + 1e-12
    rel_l2_u = l2_u / ref_u
    rel_l2_v = l2_v / ref_v
    linf = torch.max(torch.linalg.norm(err, dim=1)).item()

    print(f"[viz sid={sid} tag={tag}] Pi={Pi.item():.3e}  U={U.item():.3e}  W={W.item():.3e}  "
          f"L2(u)={rel_l2_u:.3e}  L2(v)={rel_l2_v:.3e}  Linf(|e|)={linf:.3e}")

    x = s["xy"][:, 0]
    y = s["xy"][:, 1]
    uvp = uv_pred.detach().cpu().numpy()
    uve = uv_exact.detach().cpu().numpy()
    ep = uvp - uve

    u_pred, v_pred = uvp[:, 0], uvp[:, 1]
    u_exact, v_exact = uve[:, 0], uve[:, 1]
    u_err,  v_err  = ep[:, 0], ep[:, 1]

    umag_pred = np.sqrt(u_pred*u_pred + v_pred*v_pred)
    umag_exact = np.sqrt(u_exact*u_exact + v_exact*v_exact)
    umag_err = np.sqrt(u_err*u_err + v_err*v_err)

    def save_scatter(val, name):
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(x, y, c=val, s=6, cmap="coolwarm")
        plt.gca().set_aspect("equal")
        plt.colorbar(sc)
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    def save_combined_scatter(pred, exact, err, name, err_label):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        vmin = min(pred.min(), exact.min())
        vmax = max(pred.max(), exact.max())

        sc1 = axes[0].scatter(x, y, c=pred, s=6, cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[0].set_aspect("equal"); axes[0].set_title("Prediction")
        plt.colorbar(sc1, ax=axes[0])

        sc2 = axes[1].scatter(x, y, c=exact, s=6, cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[1].set_aspect("equal"); axes[1].set_title("Exact")
        plt.colorbar(sc2, ax=axes[1])

        sc3 = axes[2].scatter(x, y, c=err, s=6, cmap="coolwarm")
        axes[2].set_aspect("equal"); axes[2].set_title(f"Error ({err_label})")
        plt.colorbar(sc3, ax=axes[2])

        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_combined_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    save_scatter(u_pred, "ux_pred")
    save_scatter(u_exact, "ux_exact")
    save_scatter(u_err, "ux_error")

    save_scatter(v_pred, "uy_pred")
    save_scatter(v_exact, "uy_exact")
    save_scatter(v_err, "uy_error")

    save_scatter(umag_pred, "umag_pred")
    save_scatter(umag_exact, "umag_exact")
    save_scatter(umag_err, "umag_error")

    save_combined_scatter(u_pred, u_exact, u_err, "ux", f"L2={rel_l2_u:.3e}")
    save_combined_scatter(v_pred, v_exact, v_err, "uy", f"L2={rel_l2_v:.3e}")
    save_combined_scatter(umag_pred, umag_exact, umag_err, "umag", f"Linf={linf:.3e}")


# -----------------------------
# Load new FEM dataset (coord/tri/disp2D/right_edges/left_nodes)
# -----------------------------
def load_fem_dataset_npz(path, ntrain, ntest):
    data = np.load(path, allow_pickle=True)

    coords = data["coord"]
    tris = data["tri"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]

    N = len(coords)
    assert ntrain + ntest <= N, f"ntrain+ntest={ntrain+ntest} exceeds dataset size N={N}"

    Train_samples = []
    for i in range(ntrain):
        Train_samples.append({
            "gid": int(i),  # <-- 关键：原始npz的全局编号
            "xy": coords[i].astype(np.float32),
            "tri": tris[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
        })

    Test_samples = []
    for i in range(ntest):
        gid = ntrain + i
        Test_samples.append({
            "gid": int(gid),
            "xy": coords[gid].astype(np.float32),
            "tri": tris[gid].astype(np.int64),
            "uv_exact": disp2Ds[gid].astype(np.float32),
            "right_edges": right_edges_list[gid].astype(np.int64),
            "left_nodes": left_nodes_list[gid].astype(np.int64),
        })

    return Train_samples, Test_samples

def _is_finite_tensor(x: torch.Tensor) -> bool:
    return torch.isfinite(x).all().item()

def dump_bad_case(samples, sid, epoch, it, args, reason="nonfinite"):
    """
    保存坏样本 + 输出几何图（点云+三角网格）
    """
    os.makedirs(args.out_dir, exist_ok=True)
    s = samples[sid]
    gid = s.get("gid", sid)

    # 1) 保存成单独npz，方便你之后复现/单独检查
    save_path = os.path.join(args.out_dir, f"bad_case_{reason}_epoch{epoch}_it{it}_sid{sid}_gid{gid}.npz")
    np.savez(
        save_path,
        gid=gid,
        xy=s["xy"],
        tri=s["tri"],
        uv_exact=s.get("uv_exact", None),
        right_edges=s.get("right_edges", None),
        left_nodes=s.get("left_nodes", None),
    )

    # 2) 保存几何图（你已有的函数）
    tag = f"bad_{reason}_epoch{epoch}_it{it}_sid{sid}_gid{gid}"
    plot_pointcloud_and_trimesh(samples, args, sid=sid, tag=tag)

    print("\n" + "="*80)
    print(f"[NaN/Inf DETECTED] reason={reason}")
    print(f"  epoch={epoch}, it={it}, sid(in split)={sid}, gid(in original npz)={gid}")
    print(f"  saved bad sample: {save_path}")
    print(f"  saved geometry imgs under: {args.out_dir}  (tag={tag})")
    print("="*80 + "\n")
    
# -----------------------------
# Training (NO batch, sequential, variable-size meshes)
# -----------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- seed
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    Train_samples, Test_samples = load_fem_dataset_npz(args.path, args.ntrain, args.ntest)
    print(f"Loaded dataset: ntrain={len(Train_samples)}, ntest={len(Test_samples)}")
    print(f"Example: Npoints={Train_samples[0]['xy'].shape[0]}, T={Train_samples[0]['tri'].shape[0]}, "
          f"Eb={Train_samples[0]['right_edges'].shape[0]}, L={Train_samples[0]['left_nodes'].shape[0]}")

    plot_pointcloud_and_trimesh(Train_samples, args, sid=0, tag="check0_train")
    plot_pointcloud_and_trimesh(Test_samples, args, sid=0, tag="check0_test")

    # ---- model (Transolver)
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

    C = elasticity_matrix(args.E, args.nu, mode=args.mode, device=device, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ntrain = len(Train_samples)
    assert ntrain > 0, "Empty training set."
    bs = max(int(args.batch_size), 1)

    metrics_history = []

    for epoch in range(1, args.epochs + 1):
        # ---- shuffle order each epoch
        if getattr(args, "shuffle", 1):
            order = np.random.permutation(ntrain)
        else:
            order = np.arange(ntrain)

        model.train()
        opt.zero_grad(set_to_none=True)

        accum = 0
        skipped = 0

        for it, sid in enumerate(order):
            s = Train_samples[sid]

            xy = torch.tensor(s["xy"], device=device, dtype=dtype)
            tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
            right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
            left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)

            Pi, U, W, uv_pred = total_potential_energy_T3(
                xy, tri, right_edges, left_nodes,
                model, C,
                traction=(args.tx, args.ty),
                Lx=args.Lx,
                use_soft_dirichlet=args.use_soft_dirichlet,
                dtype=dtype
            )

            # ---- silent skip if non-finite (no定位/不报错)
            if (not torch.isfinite(Pi)) or (not torch.isfinite(uv_pred).all()):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                accum = 0
                continue

            # ---- normalize to stabilize across different mesh sizes (optional but helpful)
            T = max(int(tri.shape[0]), 1)
            loss = (Pi) / float(bs)

            loss.backward()
            accum += 1

            # ---- do one optimizer step every bs samples (or at end)
            do_step = (accum == bs) or (it == ntrain - 1)
            if do_step:
                # if any grad non-finite -> skip this step silently
                bad_grad = False
                for p in model.parameters():
                    if p.grad is not None and (not torch.isfinite(p.grad).all()):
                        bad_grad = True
                        break
                if bad_grad:
                    skipped += accum
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    continue

                if args.grad_clip is not None and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0

            if it % args.print_every == 0:
                print(f"[{it:6d}] (epoch={epoch}) Pi={Pi.item():.6e}  U={U.item():.6e}  W={W.item():.6e}")

        # ---- epoch end summary
        if skipped > 0:
            print(f"[epoch {epoch}] skipped={skipped}")

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.out_dir, "model.pt"))

            visualize_one(
                Train_samples, model, C, args, device, dtype,
                sid=random.randint(0, ntrain - 1),
                tag=f"epoch{epoch}"
            )

            metrics = evaluate_dataset(Test_samples, model, C, args, device, dtype)
            print("===== Test-set Error =====")
            print(f"Mean Rel L2(u): {metrics['mean_rel_L2_u']:.3e}")
            print(f"Mean Rel L2(v): {metrics['mean_rel_L2_v']:.3e}")
            print(f"Std  Rel L2(u): {metrics['std_rel_L2_u']:.3e}")
            print(f"Std  Rel L2(v): {metrics['std_rel_L2_v']:.3e}")

            metrics_record = {
                "epoch": int(epoch),
                "mean_rel_L2_u": float(metrics["mean_rel_L2_u"]),
                "mean_rel_L2_v": float(metrics["mean_rel_L2_v"]),
                "std_rel_L2_u": float(metrics["std_rel_L2_u"]),
                "std_rel_L2_v": float(metrics["std_rel_L2_v"]),
            }
            metrics_history.append(metrics_record)

            metrics_history_path = os.path.join(args.out_dir, "metrics_history.json")
            with open(metrics_history_path, "w") as f:
                json.dump(metrics_history, f, indent=2)

    print("Done. Saved to:", args.out_dir)
    print(f"Metrics history saved to: {os.path.join(args.out_dir, 'metrics_history.json')}")

def main():
    parser = argparse.ArgumentParser("PINO/Transolver on FEM unstructured T3 meshes (Plate with random holes)")

    parser.add_argument("--path", type=str, default="./data/elasticity/dataset.npz")
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)

    parser.add_argument("--E", type=float, default=100.0)
    parser.add_argument("--nu", type=float, default=0.25)
    parser.add_argument("--mode", type=str, default="plane_stress", choices=["plane_stress", "plane_strain"])

    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)

    # train
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out_dir", type=str, default="./results_pino_transolver")
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--shuffle", type=int, default=0)
    # dataset split
    parser.add_argument("--ntrain", type=int, default=1000)
    parser.add_argument("--ntest", type=int, default=300)

    # Dirichlet
    parser.add_argument("--use_soft_dirichlet", type=int, default=1, help="1: uv*=x/Lx, 0: exact index mask")

    # ---- Transolver args (保持你的接口字段名)
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=8)
    parser.add_argument("--slice_num", type=int, default=64)

    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    train(args)


if __name__ == "__main__":
    main()
