import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import json
from model_dict import get_model
from utils.normalizer import UnitTransformer
from scipy.spatial import Delaunay, cKDTree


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
# Simple point-wise model (you can swap to Transolver)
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
# Build triangulation from point cloud and filter "bridging triangles"
# -----------------------------
def build_tri_mesh_from_pointcloud(xy_np, Lx=5.0, tol=1e-6, alpha_factor=4.0, area_eps=1e-12):
    """
    xy_np: (N,2) float
    Returns:
      tri: (T,3) int
      left_mask: (N,) bool  nodes on x=0 (Dirichlet)
      right_boundary_edges: (Eb,2) int  boundary edges on x=Lx (Neumann traction)
    """
    # --- Delaunay triangulation
    dela = Delaunay(xy_np)
    tri = dela.simplices.copy()  # (T,3)

    # --- Estimate typical spacing h from nearest neighbor distance
    tree = cKDTree(xy_np)
    dists, _ = tree.query(xy_np, k=2)   # k=2: self + nearest neighbor
    nn_dist = dists[:, 1]
    h = np.median(nn_dist)

    # --- Filter triangles with too-long edges (often bridges holes/void)
    p = xy_np
    a = p[tri[:, 0]]
    b = p[tri[:, 1]]
    c = p[tri[:, 2]]
    lab = np.linalg.norm(a - b, axis=1)
    lbc = np.linalg.norm(b - c, axis=1)
    lca = np.linalg.norm(c - a, axis=1)
    lmax = np.maximum(lab, np.maximum(lbc, lca))

    # threshold: alpha_factor * h
    keep = lmax < (alpha_factor * h)

    # --- Filter degenerate small-area triangles
    # area = 0.5 * |(b-a)x(c-a)|
    area2 = np.abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1]) - (b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
    keep = keep & (area2 > area_eps)

    tri = tri[keep]

    # --- boundary edges: edges that belong to only one triangle
    # collect all edges (i,j) with i<j
    edges = np.concatenate([
        tri[:, [0, 1]],
        tri[:, [1, 2]],
        tri[:, [2, 0]],
    ], axis=0)

    # 统一排序，保证(i,j)与(j,i)等价
    edges = np.sort(edges, axis=1)

    # 确保 contiguous（可选，但建议）
    edges = np.ascontiguousarray(edges)

    # 直接按行 unique（numpy>=1.13 支持 axis=0）
    uniq_edges, counts = np.unique(edges, axis=0, return_counts=True)

    # 只出现一次的是边界边
    boundary_edges = uniq_edges[counts == 1]

    # --- left fixed nodes
    left_mask = np.abs(xy_np[:, 0] - 0.0) < tol

    # --- right traction boundary edges: both nodes on x=Lx
    right_edges = boundary_edges[
        (np.abs(xy_np[boundary_edges[:, 0], 0] - Lx) < tol) &
        (np.abs(xy_np[boundary_edges[:, 1], 0] - Lx) < tol)
    ]

    return tri.astype(np.int64), left_mask, right_edges.astype(np.int64), h


# -----------------------------
# T3 element energy (constant strain)
# -----------------------------
def total_potential_energy_T3(
    xy, tri, right_edges, left_mask,
    model, C,
    traction=(1.0, 0.0),
    dtype=torch.float32
):
    """
    xy: (N,2) torch
    tri: (T,3) torch long
    right_edges: (Eb,2) torch long
    left_mask: (N,) torch bool
    model(xy)->(N,2) displacement (u,v)
    """
    device = xy.device
    tx, ty = traction

    xy = xy.unsqueeze(0)
    # ---- predicted displacement
    uv_raw = model(xy, None)                  # (N,2)
    free = xy[0, :, 0].unsqueeze(0)/5.0
    xy = xy.squeeze(0)
    uv = (uv_raw * free[:, :, None]).squeeze(0)         # enforce u=v=0 at x=0 nodes (hard, differentiable)

    # ---- internal energy: sum_e 0.5 * e^T C e * A
    nodes = tri                          # (T,3)
    x1 = xy[nodes[:, 0]]                # (T,2)
    x2 = xy[nodes[:, 1]]
    x3 = xy[nodes[:, 2]]

    u1 = uv[nodes[:, 0]]                 # (T,2)
    u2 = uv[nodes[:, 1]]
    u3 = uv[nodes[:, 2]]

    x1x, x1y = x1[:, 0], x1[:, 1]
    x2x, x2y = x2[:, 0], x2[:, 1]
    x3x, x3y = x3[:, 0], x3[:, 1]

    # area = 0.5 * det
    det = (x2x - x1x) * (x3y - x1y) - (x2y - x1y) * (x3x - x1x)
    A = 0.5 * torch.abs(det)                      # (T,)
    A = torch.clamp(A, min=1e-12)

    # b_i, c_i for T3
    b1 = x2y - x3y
    b2 = x3y - x1y
    b3 = x1y - x2y
    c1 = x3x - x2x
    c2 = x1x - x3x
    c3 = x2x - x1x

    # B matrix (T,3,6) with factor 1/(2A)
    inv2A = 1.0 / (2.0 * A)

    # build strains directly without forming full B (more efficient)
    # u_e = [u1x,u1y,u2x,u2y,u3x,u3y]
    u1xv, u1yv = u1[:, 0], u1[:, 1]
    u2xv, u2yv = u2[:, 0], u2[:, 1]
    u3xv, u3yv = u3[:, 0], u3[:, 1]

    # eps_xx = du/dx = sum_i (dNi/dx * ui_x) = inv2A * (b1*u1x + b2*u2x + b3*u3x)
    exx = inv2A * (b1 * u1xv + b2 * u2xv + b3 * u3xv)
    # eps_yy = dv/dy = sum_i (dNi/dy * ui_y) = inv2A * (c1*u1y + c2*u2y + c3*u3y)
    eyy = inv2A * (c1 * u1yv + c2 * u2yv + c3 * u3yv)
    # gamma_xy = du/dy + dv/dx
    # du/dy = inv2A * (c1*u1x + c2*u2x + c3*u3x)
    # dv/dx = inv2A * (b1*u1y + b2*u2y + b3*u3y)
    gxy = inv2A * (c1 * u1xv + c2 * u2xv + c3 * u3xv + b1 * u1yv + b2 * u2yv + b3 * u3yv)

    strain = torch.stack([exx, eyy, gxy], dim=1)     # (T,3)
    Ce = strain @ C.T                                # (T,3)
    w_int = 0.5 * torch.sum(strain * Ce, dim=1)      # (T,)
    U = torch.sum(w_int * A)

    # ---- external work on right boundary edges: W = ∫ t·u ds
    W = torch.zeros((), device=device, dtype=dtype)
    if right_edges.numel() > 0:
        n1 = right_edges[:, 0]
        n2 = right_edges[:, 1]
        p1 = xy[n1]                # (Eb,2)
        p2 = xy[n2]
        u1e = uv[n1]               # (Eb,2)
        u2e = uv[n2]

        edge_len = torch.linalg.norm(p2 - p1, dim=1)  # (Eb,)

        # 2-pt Gauss on segment [-1,1]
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
# Training across many geometries (operator-like): sum energy over batch (variable tri per sample)
# -----------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- load your npz (we only use material to build point cloud)
    data = np.load(args.path)
    material = np.abs(data["material"] - 1.0)[:args.ntrain]  # 1 means solid
    material_test = np.abs(data["material"] - 1.0)[-args.ntest:]  # 1 means solid
    disp2D_train = data["disp2D"][:args.ntrain]
    disp2D_test = data["disp2D"][-args.ntest:]
    N_train = args.ntrain
    N_test = args.ntest

    # structured grid coords (same as you)
    x = np.linspace(0, args.Lx, material.shape[1])
    y = np.linspace(0, args.Ly, material.shape[2])
    xg, yg = np.meshgrid(x, y, indexing="xy")
    xg = xg[None, :, :]
    yg = yg[None, :, :]
    xg = np.repeat(xg, N_train, axis=0)
    yg = np.repeat(yg, N_train, axis=0)

    # choose K = min number of solid points among samples (like you did)
    num_points_each = [(material[i, :, :, 0] > 0).sum() for i in range(N_train)]
    K = int(np.min(num_points_each))
    print(f"K (same points per sample) = {K}")

    rng = np.random.default_rng(args.seed)

    # ---- precompute per-sample: xy, tri, left_mask, right_edges
    Train_samples = []
    Train_hs = []
    for i in range(N_train):
        mask = material[i, :, :, 0] > 0
        idx = np.where(mask.flatten())[0]
        chosen = idx # 分辨率不同

        d_train = disp2D_train[i]


        uv_exact = d_train.reshape(-1, 2)[chosen].astype(np.float32)

        xi = xg[i].flatten()[chosen]
        yi = yg[i].flatten()[chosen]
        xy = np.stack([xi, yi], axis=1).astype(np.float32)  # (K,2)

        tri, left_mask, right_edges, h = build_tri_mesh_from_pointcloud(
            xy, Lx=args.Lx, tol=args.tol, alpha_factor=args.alpha_factor
        )
        Train_hs.append(h)

        Train_samples.append({
            "xy": xy,
            "tri": tri,
            "left_mask": left_mask.astype(np.bool_),
            "right_edges": right_edges,
            "uv_exact": uv_exact,          # <<< 存进去
        })

    # 测试集
    # ---- precompute per-sample: xy, tri, left_mask, right_edges
    Test_samples = []
    test_hs  = []
    for i in range(N_test):
        mask = material_test[i, :, :, 0] > 0
        idx = np.where(mask.flatten())[0]
        chosen = idx # 分辨率不同

        d_test = disp2D_test[i]


        uv_exact = d_test.reshape(-1, 2)[chosen].astype(np.float32)

        xi = xg[i].flatten()[chosen]
        yi = yg[i].flatten()[chosen]
        xy = np.stack([xi, yi], axis=1).astype(np.float32)  # (K,2)

        tri, left_mask, right_edges, h = build_tri_mesh_from_pointcloud(
            xy, Lx=args.Lx, tol=args.tol, alpha_factor=args.alpha_factor
        )
        test_hs.append(h)

        Test_samples.append({
            "xy": xy,
            "tri": tri,
            "left_mask": left_mask.astype(np.bool_),
            "right_edges": right_edges,
            "uv_exact": uv_exact,          # <<< 存进去
        })

    print(f"median h over dataset = {np.median(Train_hs):.6f}")
    print(f"median h over test dataset = {np.median(test_hs):.6f}")
    print(f"avg triangles per sample = {np.mean([s['tri'].shape[0] for s in Train_samples]):.1f}")
    print(f"avg triangles per test sample = {np.mean([s['tri'].shape[0] for s in Test_samples]):.1f}")
    print(f"avg right edges per sample = {np.mean([s['right_edges'].shape[0] for s in Train_samples]):.1f}")
    print(f"avg right edges per test sample = {np.mean([s['right_edges'].shape[0] for s in Test_samples]):.1f}")
    plot_pointcloud_and_trimesh(Train_samples, args, sid=0, tag="check0")
    plot_pointcloud_and_trimesh(Test_samples, args, sid=0, tag="check0_test")
    # ---- model (replace with your Transolver if you want)
    model = get_model(args).Model(space_dim=2,
                                  n_layers=args.n_layers,
                                  n_hidden=args.n_hidden,
                                  dropout=args.dropout,
                                  n_head=args.n_heads,
                                  Time_Input=False,
                                  mlp_ratio=args.mlp_ratio,
                                  fun_dim=0,
                                  out_dim=disp2D_train.shape[-1],
                                  slice_num=args.slice_num,
                                  ref=args.ref,
                                  unified_pos=args.unified_pos).cuda()

    C = elasticity_matrix(args.E, args.nu, mode=args.mode, device=device, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ---- training
    idx_train = np.arange(min(args.ntrain, N_train))
    
    # 用于记录 metrics 历史
    metrics_history = []
    
    for it in range(1, args.iters + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # mini-batch over geometries (variable topology): just loop accumulate
        batch_ids = rng.choice(idx_train, size=args.batch_size, replace=False) if args.batch_size <= len(idx_train) else idx_train

        Pi_sum = torch.zeros((), device=device, dtype=dtype)
        U_sum = torch.zeros((), device=device, dtype=dtype)
        W_sum = torch.zeros((), device=device, dtype=dtype)

        for sid in batch_ids:
            s = Train_samples[int(sid)]
            xy = torch.tensor(s["xy"], device=device, dtype=dtype)
            tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
            left_mask = torch.tensor(s["left_mask"], device=device, dtype=torch.bool)
            right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)

            Pi, U, W, _ = total_potential_energy_T3(
                xy, tri, right_edges, left_mask,
                model, C, traction=(args.tx, args.ty), dtype=dtype
            )
            Pi_sum = Pi_sum + Pi
            U_sum = U_sum + U
            W_sum = W_sum + W

        # average over batch geometries
        Pi_mean = Pi_sum / len(batch_ids)
        Pi_mean.backward()

        if args.grad_clip is not None and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if it % args.print_every == 0 or it == 1:
            print(f"[{it:6d}] Pi={Pi_mean.item():.6e}  U={float(U_sum/len(batch_ids)):.6e}  W={float(W_sum/len(batch_ids)):.6e}")

        # save & visualize one sample
        if it % args.save_every == 0 or it == args.iters:
            torch.save(model.state_dict(), os.path.join(args.out_dir, "model.pt"))
            visualize_one(Train_samples, model, C, args, device, dtype, sid=int(batch_ids[0]), tag=f"it{it}")
            metrics = evaluate_dataset(
                                        Test_samples,
                                        model,
                                        C,
                                        args,
                                        device,
                                        dtype
                                    )
            print("===== Test-set Error =====")
            print(f"Mean Rel L2(u): {metrics['mean_rel_L2_u']:.3e}")
            print(f"Mean Rel L2(v): {metrics['mean_rel_L2_v']:.3e}")
            print(f"Std  Rel L2(u): {metrics['std_rel_L2_u']:.3e}")
            print(f"Std  Rel L2(v): {metrics['std_rel_L2_v']:.3e}")
            
            # 记录 metrics 历史
            metrics_record = {
                "iteration": it,
                "mean_rel_L2_u": float(metrics['mean_rel_L2_u']),
                "mean_rel_L2_v": float(metrics['mean_rel_L2_v']),
                "std_rel_L2_u": float(metrics['std_rel_L2_u']),
                "std_rel_L2_v": float(metrics['std_rel_L2_v']),
            }
            metrics_history.append(metrics_record)
            
            # 每次评估后立即保存（防止训练中断丢失数据）
            metrics_history_path = os.path.join(args.out_dir, "metrics_history.json")
            with open(metrics_history_path, 'w') as f:
                json.dump(metrics_history, f, indent=2)
    
    print("Done. Saved to:", args.out_dir)
    print(f"Metrics history saved to: {os.path.join(args.out_dir, 'metrics_history.json')}")

def plot_pointcloud_and_trimesh(samples, args, sid=0, tag="mesh_check"):
    """
    输出两幅图：
      1) 点云散点（几何形状）
      2) 三角网格 triplot（看是否跨孔、跨空腔）
    并标注：
      - 左边固支点（x=0）：绿色
      - 右边界牵引边：红色线段
    """
    os.makedirs(args.out_dir, exist_ok=True)

    s = samples[sid]
    xy = s["xy"]           # (K,2) np
    tri = s["tri"]         # (T,3) np
    left_mask = s["left_mask"]     # (K,) bool
    right_edges = s["right_edges"] # (Eb,2) np

    x = xy[:, 0]
    y = xy[:, 1]

    # ---------- Fig 1: point cloud ----------
    plt.figure(figsize=(7, 6))
    plt.scatter(x, y, s=8, c="k", alpha=0.8, label="points")

    # left fixed nodes
    if left_mask.any():
        plt.scatter(x[left_mask], y[left_mask], s=18, c="lime", label="left fixed (x=0)")

    # right traction edges
    if right_edges.shape[0] > 0:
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
    # 画三角网格线
    plt.triplot(x, y, tri, color="steelblue", linewidth=0.6)

    # 叠一层点，便于看网格和点的对应关系
    plt.scatter(x, y, s=6, c="k", alpha=0.7)

    # left fixed nodes
    if left_mask.any():
        plt.scatter(x[left_mask], y[left_mask], s=18, c="lime")

    # right traction edges
    if right_edges.shape[0] > 0:
        for (i, j) in right_edges:
            plt.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=1.8)

    plt.gca().set_aspect("equal")
    plt.title(f"Triangulation (Filtered)  sid={sid}\nT={tri.shape[0]}, Eb={right_edges.shape[0]}")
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
            left_mask = torch.tensor(s["left_mask"], device=device, dtype=torch.bool)
            right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
            uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)

            Pi, U, W, uv_pred = total_potential_energy_T3(
                xy, tri, right_edges, left_mask,
                model, C, traction=(args.tx, args.ty), dtype=dtype
            )

            err = uv_pred - uv_exact

            l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2))
            l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2))

            ref_u = torch.sqrt(torch.mean(uv_exact[:, 0] ** 2))
            ref_v = torch.sqrt(torch.mean(uv_exact[:, 1] ** 2))

            rel_l2_u_list.append((l2_u / ref_u).item())
            rel_l2_v_list.append((l2_v / ref_v).item())

    return {
        "mean_rel_L2_u": np.mean(rel_l2_u_list),
        "mean_rel_L2_v": np.mean(rel_l2_v_list),
        "std_rel_L2_u":  np.std(rel_l2_u_list),
        "std_rel_L2_v":  np.std(rel_l2_v_list),
    }

def visualize_one(samples, model, C, args, device, dtype, sid=0, tag="final"):
    model.eval()
    s = samples[sid]
    xy = torch.tensor(s["xy"], device=device, dtype=dtype)
    tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
    left_mask = torch.tensor(s["left_mask"], device=device, dtype=torch.bool)
    right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)

    # 精确解
    uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)

    with torch.no_grad():
        Pi, U, W, uv_pred = total_potential_energy_T3(
            xy, tri, right_edges, left_mask,
            model, C, traction=(args.tx, args.ty), dtype=dtype
        )

    # 误差统计（打印）
    err = uv_pred - uv_exact
    l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2)).item()
    l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2)).item()

    # 精确解的 L2 (RMS) 作为归一化尺度
    ref_u = torch.sqrt(torch.mean(uv_exact[:, 0]**2)) 
    ref_v = torch.sqrt(torch.mean(uv_exact[:, 1]**2)) 

    # 相对 L2
    rel_l2_u = (l2_u / ref_u).item()
    rel_l2_v = (l2_v / ref_v).item()

    linf = torch.max(torch.linalg.norm(err, dim=1)).item()
    print(f"[viz sid={sid} tag={tag}] Pi={Pi.item():.3e}  U={U.item():.3e}  W={W.item():.3e}  "
          f"L2(u)={rel_l2_u:.3e}  L2(v)={rel_l2_v:.3e}  Linf(|e|)={linf:.3e}")

    # 转 numpy 画图
    x = s["xy"][:, 0]
    y = s["xy"][:, 1]
    uvp = uv_pred.detach().cpu().numpy()
    uve = uv_exact.detach().cpu().numpy()
    ep = (uvp - uve)

    u_pred, v_pred = uvp[:, 0], uvp[:, 1]
    u_exact, v_exact = uve[:, 0], uve[:, 1]
    u_err,  v_err  = ep[:, 0], ep[:, 1]

    umag_pred = np.sqrt(u_pred*u_pred + v_pred*v_pred)
    umag_exact = np.sqrt(u_exact*u_exact + v_exact*v_exact)
    umag_err = np.sqrt(u_err*u_err + v_err*v_err)

    def save_scatter(val, name, title_extra=""):
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(x, y, c=val, s=6, cmap="coolwarm")
        plt.gca().set_aspect("equal")
        plt.colorbar(sc)
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    def save_combined_scatter(pred, exact, err, name, err_label, title_extra=""):
        """在一张图中显示预测、精确解和误差三个子图"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 统一颜色范围（用于pred和exact）
        vmin = min(pred.min(), exact.min())
        vmax = max(pred.max(), exact.max())
        
        # 预测值
        sc1 = axes[0].scatter(x, y, c=pred, s=6, cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[0].set_aspect("equal")
        axes[0].set_title(f"Prediction")
        axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
        plt.colorbar(sc1, ax=axes[0])
        
        # 精确解
        sc2 = axes[1].scatter(x, y, c=exact, s=6, cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[1].set_aspect("equal")
        axes[1].set_title(f"Exact")
        axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
        plt.colorbar(sc2, ax=axes[1])
        
        # 误差
        sc3 = axes[2].scatter(x, y, c=err, s=6, cmap="coolwarm")
        axes[2].set_aspect("equal")
        axes[2].set_title(f"Error ({err_label})")
        axes[2].set_xlabel("x"); axes[2].set_ylabel("y")
        plt.colorbar(sc3, ax=axes[2])

        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_combined_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    # --- 单独保存（保留原有功能）
    save_scatter(u_pred,   "ux_pred",   f"Pi={Pi.item():.2e}")
    save_scatter(u_exact,  "ux_exact",  f"Pi={Pi.item():.2e}")
    save_scatter(u_err,    "ux_error",  f"L2={l2_u:.2e}")

    save_scatter(v_pred,   "uy_pred",   f"Pi={Pi.item():.2e}")
    save_scatter(v_exact,  "uy_exact",  f"Pi={Pi.item():.2e}")
    save_scatter(v_err,    "uy_error",  f"L2={l2_v:.2e}")

    save_scatter(umag_pred,  "umag_pred",  f"Pi={Pi.item():.2e}")
    save_scatter(umag_exact, "umag_exact", f"Pi={Pi.item():.2e}")
    save_scatter(umag_err,   "umag_error", f"Linf={linf:.2e}")
    
    # --- 组合图（预测、精确解、误差在一张图中）
    save_combined_scatter(u_pred, u_exact, u_err, "ux", f"L2={rel_l2_u:.3e}", f"Pi={Pi.item():.2e}")
    save_combined_scatter(v_pred, v_exact, v_err, "uy", f"L2={rel_l2_v:.3e}", f"Pi={Pi.item():.2e}")
    save_combined_scatter(umag_pred, umag_exact, umag_err, "umag", f"Linf={linf:.3e}", f"Pi={Pi.item():.2e}")



def main():
    parser = argparse.ArgumentParser("Data-free PI Neural Operator on point cloud via T3 FE energy")

    parser.add_argument("--path", type=str, default="./data/elasticity/dataset_mesh_grid.npz")
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)

    parser.add_argument("--E", type=float, default=100.0)
    parser.add_argument("--nu", type=float, default=0.25)
    parser.add_argument("--mode", type=str, default="plane_stress", choices=["plane_stress", "plane_strain"])

    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)

    # triangulation / boundary
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--alpha_factor", type=float, default=4.0, help="filter long-edge triangles: lmax < alpha_factor * h")

    # model
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--n_fourier", type=int, default=64)
    parser.add_argument("--fourier_sigma", type=float, default=3.0)

    # train
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--iters", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=8, help="batch over geometries (variable mesh, loop accumulate)")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")


    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--model', type=str, default='Transolver_Irregular_Mesh')
    parser.add_argument('--n-hidden', type=int, default=128, help='hidden dim')
    parser.add_argument('--n-layers', type=int, default=3, help='layers')
    parser.add_argument('--n-heads', type=int, default=8)
    # parser.add_argument("--gpu", type=str, default='1', help="GPU index to use")
    parser.add_argument('--max_grad_norm', type=float, default=0.1)
    parser.add_argument('--downsample', type=int, default=5)
    parser.add_argument('--mlp_ratio', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--ntrain', type=int, default=1000)
    parser.add_argument('--ntest', type=int, default=300)
    parser.add_argument('--unified_pos', type=int, default=0)
    parser.add_argument('--ref', type=int, default=8)
    parser.add_argument('--slice_num', type=int, default=32)
    parser.add_argument('--eval', type=int, default=1)
    parser.add_argument('--save_name', type=str, default='elas_Transolver_pino')
    parser.add_argument('--data_path', type=str, default='./data')


    parser.add_argument("--out_dir", type=str, default="./results_pino_pointcloud_tri_transolver")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
