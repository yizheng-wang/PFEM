# 把边界条件作为域内的一个维度处理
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
# Neo-Hookean 材料模型 (向量化版本)
# -----------------------------
def neo_hookean_energy_density_vectorized(F, mu, lam, device="cpu", dtype=torch.float32):
    """
    计算Neo-Hookean超弹性模型的应变能密度（批量处理）
    F: (N, 2, 2) 变形梯度张量
    mu: (N,) 剪切模量
    lam: (N,) 拉梅第一参数
    返回: (N,) 应变能密度
    """
    # 确保F至少有3维
    if F.dim() == 2:
        F = F.unsqueeze(0)
    
    # 计算J = det(F)
    J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]  # (N,)
    
    # 避免J为负值
    J = torch.clamp(J, min=1e-8)
    
    # 计算右柯西-格林张量的第一不变量 I1 = tr(C) = tr(F^T F)
    I1 = torch.sum(F**2, dim=[1, 2])  # (N,)
    
    # Neo-Hookean应变能密度 (2D平面应变)
    # ψ = (mu/2) * (I1 - 2 - 2*log(J)) + (lam/2) * (log(J))**2
    lnJ = torch.log(J)
    energy_density = (mu/2) * (I1 - 2 - 2*lnJ) + (lam/2) * (lnJ**2)
    
    return energy_density


def compute_hyperelastic_energy_T3(
    xy, tri, uv, mu_nodes, lam_nodes, mode="plane_strain", device="cpu", dtype=torch.float32
):
    """
    计算三角形单元的Neo-Hookean超弹性应变能
    xy: (N,2) 参考坐标
    tri: (T,3) 单元连接关系
    uv: (N,2) 位移场
    mu_nodes: (N,) 节点剪切模量
    lam_nodes: (N,) 节点拉梅第一参数
    返回: 总应变能 (标量)
    """
    device = xy.device
    
    # 获取单元节点索引
    nodes = tri  # (T,3)
    
    # 参考坐标
    X1 = xy[nodes[:, 0]]  # (T,2)
    X2 = xy[nodes[:, 1]]
    X3 = xy[nodes[:, 2]]
    
    # 位移
    u1 = uv[nodes[:, 0]]  # (T,2)
    u2 = uv[nodes[:, 1]]
    u3 = uv[nodes[:, 2]]
    
    # 当前坐标
    x1 = X1 + u1
    x2 = X2 + u2
    x3 = X3 + u3
    
    # 计算参考配置的面积和形函数导数
    X1x, X1y = X1[:, 0], X1[:, 1]
    X2x, X2y = X2[:, 0], X2[:, 1]
    X3x, X3y = X3[:, 0], X3[:, 1]
    
    # 参考面积
    detJ0 = (X2x - X1x) * (X3y - X1y) - (X2y - X1y) * (X3x - X1x)
    A0 = 0.5 * torch.abs(detJ0)  # (T,)
    A0 = torch.clamp(A0, min=1e-12)
    
    # 形函数对参考坐标的导数 (常数应变三角形)
    inv2A0 = 1.0 / (2.0 * A0)
    
    b1 = X2y - X3y
    b2 = X3y - X1y
    b3 = X1y - X2y
    c1 = X3x - X2x
    c2 = X1x - X3x
    c3 = X2x - X1x
    
    # 计算变形梯度 F = I + ∂u/∂X
    # ∂u/∂X 在单元内是常数
    du_dX = torch.zeros((len(tri), 2, 2), device=device, dtype=dtype)
    
    for i in range(2):  # u分量和v分量
        if i == 0:  # u分量
            u1i = u1[:, 0]
            u2i = u2[:, 0]
            u3i = u3[:, 0]
        else:  # v分量
            u1i = u1[:, 1]
            u2i = u2[:, 1]
            u3i = u3[:, 1]
        
        du_dX[:, i, 0] = inv2A0 * (b1 * u1i + b2 * u2i + b3 * u3i)  # ∂u_i/∂X
        du_dX[:, i, 1] = inv2A0 * (c1 * u1i + c2 * u2i + c3 * u3i)  # ∂u_i/∂Y
    
    # 变形梯度 F = I + ∂u/∂X
    I = torch.eye(2, device=device, dtype=dtype).unsqueeze(0).expand(len(tri), 2, 2)
    F = I + du_dX  # (T, 2, 2)
    
    # 获取单元的材料参数 (使用节点平均值)
    mu1 = mu_nodes[nodes[:, 0]]
    mu2 = mu_nodes[nodes[:, 1]]
    mu3 = mu_nodes[nodes[:, 2]]
    mu_avg = (mu1 + mu2 + mu3) / 3.0
    
    lam1 = lam_nodes[nodes[:, 0]]
    lam2 = lam_nodes[nodes[:, 1]]
    lam3 = lam_nodes[nodes[:, 2]]
    lam_avg = (lam1 + lam2 + lam3) / 3.0
    
    # 计算应变能密度
    psi = neo_hookean_energy_density_vectorized(F, mu_avg, lam_avg, device=device, dtype=dtype)  # (T,)
    
    # 总应变能 (在参考配置上积分)
    U = torch.sum(psi * A0)
    
    return U, F.detach()


# -----------------------------
# 弹性模量和泊松比转换为剪切模量和拉梅参数
# -----------------------------
def E_nu_to_mu_lam(E, nu, mode="plane_strain"):
    """
    将弹性模量和泊松比转换为剪切模量和拉梅第一参数
    E: 弹性模量
    nu: 泊松比
    mode: "plane_stress" 或 "plane_strain"
    """
    if mode == "plane_strain":
        # 平面应变
        mu = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    else:  # plane_stress
        # 平面应力
        mu = E / (2.0 * (1.0 + nu))
        # 对于平面应力，需要使用转换的泊松比
        nu_star = nu / (1.0 + nu)
        lam = E * nu_star / ((1.0 + nu_star) * (1.0 - 2.0 * nu_star))
    
    return mu, lam


# -----------------------------
# T3 element energy with material variation and random force (超弹性版本)
# -----------------------------
def total_potential_energy_T3_hyperelastic(
    xy, tri, right_edges, left_nodes,
    model, E_nodes, nu_nodes, node_forces, boundary_coords, boundary_forces,
    use_soft_dirichlet=True,
    Lx=5.0,
    mode="plane_strain",  # 超弹性通常使用平面应变假设
    dtype=torch.float32
):
    """
    考虑材料变化和随机力的超弹性总势能计算
    xy: (N,2) torch
    tri: (T,3) torch long
    right_edges: (Eb,2) torch long
    left_nodes: (L,) torch long
    E_nodes: (N,) 节点弹性模量
    nu_nodes: (N,) 节点泊松比
    node_forces: (N,2) 节点力向量（从数据集加载）
    model(xy[None], None) -> (1,N,2) or (1,N,out)
    """
    device = xy.device

    # ---- predicted displacement
    xy_domain = xy.unsqueeze(0)  # (1,N,2)

    # 将材料属性作为函数输入传递给模型
    # 这里我们包含E, nu和节点力的x分量作为模型输入
    fun_material = torch.cat([E_nodes.unsqueeze(1), nu_nodes.unsqueeze(1), 
                              node_forces[:, 0].unsqueeze(1)], dim=1).unsqueeze(0)  # (1,N,3)
    uv_raw = model(xy_domain, fun_material)

    # robust: accept (1,N,2) or (N,2)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)

    # ---- enforce u=v=0 at x=0 (Dirichlet边界条件)
    if use_soft_dirichlet:
        # continuous mask: free = x/Lx
        free = (xy[:, 0] / Lx).clamp(0.0, 1.0)  # (N,)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        if left_nodes.numel() > 0:
            free[left_nodes] = 0.0
    uv = uv_raw * free[:, None]  # (N,2)

    # ---- 将E, nu转换为mu, lam
    mu_nodes, lam_nodes = E_nu_to_mu_lam(E_nodes, nu_nodes, mode=mode)

    # ---- 超弹性应变能计算
    U, F = compute_hyperelastic_energy_T3(
        xy, tri, uv, mu_nodes, lam_nodes, mode=mode, device=device, dtype=dtype
    )

    # ---- 外力功 (随机力边界条件)
    # 节点力点乘位移
    W = torch.sum(node_forces * uv)/ len(right_edges)  # 标量，所有节点的力做功之和

    # ---- 总势能 Π = U - W
    Pi = U - W
    
    return Pi, U.detach(), W.detach(), uv, F


# -----------------------------
# Visualization helpers (增强版，显示材料分布和力分布)
# -----------------------------
def plot_mesh_with_materials_and_forces(samples, args, sid=0, tag="mesh_material_force_check"):
    """
    绘制带材料分布和力分布的网格
    """
    os.makedirs(args.out_dir, exist_ok=True)

    s = samples[sid]
    xy = s["xy"]           # (N,2) np
    tri = s["tri"]         # (T,3) np
    left_nodes = s["left_nodes"]
    right_edges = s["right_edges"]
    E_node = s.get("E_node", None)
    nu_node = s.get("nu_node", None)
    node_forces = s.get("node_forces", None)  # 新增：节点力

    x = xy[:, 0]
    y = xy[:, 1]

    left_mask = np.zeros(x.shape[0], dtype=bool)
    if left_nodes is not None and len(left_nodes) > 0:
        left_mask[left_nodes] = True

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 网格图
    ax = axes[0, 0]
    ax.triplot(x, y, tri, linewidth=0.3, color='gray', alpha=0.5)
    ax.scatter(x, y, s=6, c="k", alpha=0.7)
    
    if left_mask.any():
        ax.scatter(x[left_mask], y[left_mask], s=18, c="lime", label="Fixed (x=0)")
    
    if right_edges is not None and right_edges.shape[0] > 0:
        for (i, j) in right_edges:
            ax.plot([x[i], x[j]], [y[i], y[j]], "r-", linewidth=1.5)
        ax.plot([], [], "r-", linewidth=1.5, label="Traction edges")
    
    ax.set_aspect("equal")
    ax.set_title(f"Mesh - sid={sid}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="best")
    
    # 2. E分布
    if E_node is not None:
        ax = axes[0, 1]
        sc = ax.scatter(x, y, c=E_node, s=10, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title(f"E Distribution - sid={sid}\nMean={E_node.mean():.1f}, Std={E_node.std():.1f}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        plt.colorbar(sc, ax=ax)
    
    # 3. 力分布
    if node_forces is not None:
        ax = axes[0, 2]
        # 计算力的大小
        force_magnitudes = np.sqrt(node_forces[:, 0]**2 + node_forces[:, 1]**2)
        # 只显示非零力
        force_mask = force_magnitudes > 0
        if np.any(force_mask):
            sc = ax.scatter(x[force_mask], y[force_mask], c=force_magnitudes[force_mask], 
                           s=30, cmap="hot", alpha=0.8)
            ax.set_aspect("equal")
            ax.set_title(f"Force Distribution - sid={sid}\nMean={force_magnitudes[force_mask].mean():.3f}")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            plt.colorbar(sc, ax=ax)
        else:
            ax.set_title("No force applied")
            ax.set_aspect("equal")
    
    # 4. 材料统计直方图
    if E_node is not None:
        ax = axes[1, 0]
        ax.hist(E_node, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax.set_title("E Distribution Histogram")
        ax.set_xlabel("E"); ax.set_ylabel("Frequency")
    
    # 5. nu统计直方图
    if nu_node is not None:
        ax = axes[1, 1]
        ax.hist(nu_node, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
        ax.set_title("ν Distribution Histogram")
        ax.set_xlabel("ν"); ax.set_ylabel("Frequency")
    
    # 6. 力统计直方图
    if node_forces is not None:
        ax = axes[1, 2]
        force_magnitudes = np.sqrt(node_forces[:, 0]**2 + node_forces[:, 1]**2)
        # 过滤零力
        force_nonzero = force_magnitudes[force_magnitudes > 0]
        if len(force_nonzero) > 0:
            ax.hist(force_nonzero, bins=30, alpha=0.7, color='gold', edgecolor='black')
            ax.set_title(f"Force Magnitude Histogram\nMean={force_nonzero.mean():.3f}")
            ax.set_xlabel("Force Magnitude"); ax.set_ylabel("Frequency")
        else:
            ax.set_title("No force applied")
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"mesh_materials_forces_{tag}_sid{sid}.png"), dpi=300)
    plt.close()
    
    print(f"[Saved] mesh_materials_forces_{tag}_sid{sid}.png in {args.out_dir}")


def evaluate_dataset_hyperelastic(samples, model, args, device, dtype):
    """
    评估函数，考虑材料变化和随机力的超弹性版本
    """
    model.eval()
    rel_l2_u_list = []
    rel_l2_v_list = []
    rel_l2_E_list = []
    rel_l2_nu_list = []
    force_mean_list = []

    with torch.no_grad():
        for sid in range(len(samples)):
            s = samples[sid]
            xy = torch.tensor(s["xy"], device=device, dtype=dtype)
            tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
            right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
            left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
            uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)
            E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
            nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
            node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)
            boundary_coords = torch.tensor(s["boundary_coords"], device=device, dtype=dtype)
            boundary_forces = torch.tensor(s["boundary_forces"], device=device, dtype=dtype)

            _, _, _, uv_pred, _ = total_potential_energy_T3_hyperelastic(
                xy, tri, right_edges, left_nodes,
                model, E_node, nu_node, node_forces, boundary_coords, boundary_forces,
                use_soft_dirichlet=args.use_soft_dirichlet,
                Lx=args.Lx,
                mode=args.mode,
                dtype=dtype
            )

            err = uv_pred - uv_exact

            l2_u = torch.sqrt(torch.mean(err[:, 0] ** 2))
            l2_v = torch.sqrt(torch.mean(err[:, 1] ** 2))

            ref_u = torch.sqrt(torch.mean(uv_exact[:, 0] ** 2)) + 1e-12
            ref_v = torch.sqrt(torch.mean(uv_exact[:, 1] ** 2)) + 1e-12

            rel_l2_u_list.append((l2_u / ref_u).item())
            rel_l2_v_list.append((l2_v / ref_v).item())
            
            # 材料统计
            rel_l2_E_list.append(E_node.mean().item())
            rel_l2_nu_list.append(nu_node.mean().item())
            
            # 力统计
            force_magnitudes = torch.sqrt(torch.sum(node_forces**2, dim=1))
            force_nonzero = force_magnitudes[force_magnitudes > 0]
            if len(force_nonzero) > 0:
                force_mean_list.append(force_nonzero.mean().item())

    return {
        "mean_rel_L2_u": float(np.mean(rel_l2_u_list)),
        "mean_rel_L2_v": float(np.mean(rel_l2_v_list)),
        "std_rel_L2_u":  float(np.std(rel_l2_u_list)),
        "std_rel_L2_v":  float(np.std(rel_l2_v_list)),
        "mean_E": float(np.mean(rel_l2_E_list)),
        "mean_nu": float(np.mean(rel_l2_nu_list)),
        "mean_force": float(np.mean(force_mean_list)) if force_mean_list else 0.0,
    }


def visualize_one_hyperelastic(samples, model, args, device, dtype, sid=0, tag="final"):
    """
    可视化单个样本，包含材料和力信息的超弹性版本
    """
    model.eval()
    s = samples[sid]
    xy = torch.tensor(s["xy"], device=device, dtype=dtype)
    tri = torch.tensor(s["tri"], device=device, dtype=torch.long)
    right_edges = torch.tensor(s["right_edges"], device=device, dtype=torch.long)
    left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)
    uv_exact = torch.tensor(s["uv_exact"], device=device, dtype=dtype)
    E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
    nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
    node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)
    boundary_coords = torch.tensor(s["boundary_coords"], device=device, dtype=dtype)
    boundary_forces = torch.tensor(s["boundary_forces"], device=device, dtype=dtype)

    with torch.no_grad():
        Pi, U, W, uv_pred, F = total_potential_energy_T3_hyperelastic(
            xy, tri, right_edges, left_nodes,
            model, E_node, nu_node, node_forces, boundary_coords, boundary_forces,
            use_soft_dirichlet=args.use_soft_dirichlet,
            Lx=args.Lx,
            mode=args.mode,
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
    
    # 计算力统计
    force_magnitudes = torch.sqrt(torch.sum(node_forces**2, dim=1))
    force_nonzero = force_magnitudes[force_magnitudes > 0]
    force_mean = force_nonzero.mean().item() if len(force_nonzero) > 0 else 0.0
    
    # 计算变形梯度统计
    J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
    J_mean = J.mean().item()
    J_min = J.min().item()
    J_max = J.max().item()

    print(f"[viz sid={sid} tag={tag}] Pi={Pi.item():.3e}  U={U.item():.3e}  W={W.item():.3e}")
    print(f"                L2(u)={rel_l2_u:.3e}  L2(v)={rel_l2_v:.3e}  Linf(|e|)={linf:.3e}")
    print(f"                E_mean={E_node.mean():.1f}  nu_mean={nu_node.mean():.3f}  Force_mean={force_mean:.3f}")
    print(f"                J: mean={J_mean:.3f}, min={J_min:.3f}, max={J_max:.3f}")

    x_np = s["xy"][:, 0]
    y_np = s["xy"][:, 1]
    uvp = uv_pred.detach().cpu().numpy()
    uve = uv_exact.detach().cpu().numpy()
    ep = uvp - uve

    u_pred, v_pred = uvp[:, 0], uvp[:, 1]
    u_exact, v_exact = uve[:, 0], uve[:, 1]
    u_err,  v_err  = ep[:, 0], ep[:, 1]

    umag_pred = np.sqrt(u_pred*u_pred + v_pred*v_pred)
    umag_exact = np.sqrt(u_exact*u_exact + v_exact*v_exact)
    umag_err = np.sqrt(u_err*u_err + v_err*v_err)
    
    # 材料和力数据
    E_np = s["E_node"]
    nu_np = s["nu_node"]
    forces_np = s["node_forces"]
    force_mag_np = np.sqrt(forces_np[:, 0]**2 + forces_np[:, 1]**2)

    def save_scatter(val, name, cmap="coolwarm"):
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(x_np, y_np, c=val, s=8, cmap=cmap)
        plt.gca().set_aspect("equal")
        plt.colorbar(sc)
        plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    def save_combined_scatter(pred, exact, err, name, err_label, cmap="coolwarm"):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        vmin = min(pred.min(), exact.min())
        vmax = max(pred.max(), exact.max())

        sc1 = axes[0].scatter(x_np, y_np, c=pred, s=8, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[0].set_aspect("equal"); axes[0].set_title("Prediction")
        plt.colorbar(sc1, ax=axes[0])

        sc2 = axes[1].scatter(x_np, y_np, c=exact, s=8, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[1].set_aspect("equal"); axes[1].set_title("Exact")
        plt.colorbar(sc2, ax=axes[1])

        sc3 = axes[2].scatter(x_np, y_np, c=err, s=8, cmap=cmap)
        axes[2].set_aspect("equal"); axes[2].set_title(f"Error ({err_label})")
        plt.colorbar(sc3, ax=axes[2])

        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{name}_combined_{tag}_sid{sid}.png"), dpi=300)
        plt.close()

    # 保存位移结果
    save_scatter(u_pred, "ux_pred")
    save_scatter(u_exact, "ux_exact")
    save_scatter(u_err, "ux_error")
    
    save_scatter(v_pred, "uy_pred")
    save_scatter(v_exact, "uy_exact")
    save_scatter(v_err, "uy_error")
    
    save_scatter(umag_pred, "umag_pred")
    save_scatter(umag_exact, "umag_exact")
    save_scatter(umag_err, "umag_error")
    
    # 保存材料分布
    save_scatter(E_np, "E_distribution", cmap="viridis")
    save_scatter(nu_np, "nu_distribution", cmap="plasma")
    
    # 保存力分布
    save_scatter(force_mag_np, "force_magnitude", cmap="hot")
    
    # 组合可视化
    save_combined_scatter(u_pred, u_exact, u_err, "ux", f"L2={rel_l2_u:.3e}")
    save_combined_scatter(v_pred, v_exact, v_err, "uy", f"L2={rel_l2_v:.3e}")
    save_combined_scatter(umag_pred, umag_exact, umag_err, "umag", f"Linf={linf:.3e}")


# -----------------------------
# Load dataset with materials and random forces
# -----------------------------
def load_fem_dataset_with_materials_and_random_force(path, ntrain, ntest):
    """
    加载包含材料属性和随机力边界条件的数据集
    """
    data = np.load(path, allow_pickle=True)

    coords = data["coord"]
    tris = data["tri"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    E_nodes_list = data["E_node"]    # 节点E值
    nu_nodes_list = data["nu_node"]  # 节点nu值
    boundary_info_list = data["boundary_info"]  # 边界信息
    
    N = len(coords)
    assert ntrain + ntest <= N, f"ntrain+ntest={ntrain+ntest} exceeds dataset size N={N}"

    Train_samples = []
    for i in range(ntrain):
        # 获取边界信息
        boundary_info = boundary_info_list[i] # .item()  # 从numpy数组转换为字典
        boundary_nodes = boundary_info['node_indices']
        boundary_forces = boundary_info['force_vectors']  # (nb, 2)
        boundary_coords = boundary_info['coordinates']
        
        # 创建完整的节点力向量
        n_nodes = len(coords[i])
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        if len(boundary_nodes) > 0:
            node_forces[boundary_nodes] = boundary_forces
        
        Train_samples.append({
            "gid": int(i),
            "xy": coords[i].astype(np.float32),
            "tri": tris[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
            "E_node": E_nodes_list[i].astype(np.float32),
            "nu_node": nu_nodes_list[i].astype(np.float32),
            "node_forces": node_forces,  # 新增：节点力向量
            "boundary_nodes": boundary_nodes,  # 边界节点索引
            "boundary_forces": boundary_forces,  # 边界节点力
            "boundary_coords": boundary_coords,  # 边界节点坐标
        })

    Test_samples = []
    for i in range(ntest):
        gid = ntrain + i
        # 获取边界信息
        boundary_info = boundary_info_list[gid] # .item()
        boundary_nodes = boundary_info['node_indices']
        boundary_forces = boundary_info['force_vectors']
        boundary_coords = boundary_info['coordinates']

        # 创建完整的节点力向量
        n_nodes = len(coords[gid])
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        if len(boundary_nodes) > 0:
            node_forces[boundary_nodes] = boundary_forces
        
        Test_samples.append({
            "gid": int(gid),
            "xy": coords[gid].astype(np.float32),
            "tri": tris[gid].astype(np.int64),
            "uv_exact": disp2Ds[gid].astype(np.float32),
            "right_edges": right_edges_list[gid].astype(np.int64),
            "left_nodes": left_nodes_list[gid].astype(np.int64),
            "E_node": E_nodes_list[gid].astype(np.float32),
            "nu_node": nu_nodes_list[gid].astype(np.float32),
            "node_forces": node_forces,  # 新增：节点力向量
            "boundary_nodes": boundary_nodes,  # 边界节点索引
            "boundary_forces": boundary_forces,  # 边界节点力
            "boundary_coords": boundary_coords,  # 边界节点坐标
        })

    # 打印统计信息
    print("\nMaterial statistics in training set:")
    all_E = np.concatenate([sample["E_node"] for sample in Train_samples])
    all_nu = np.concatenate([sample["nu_node"] for sample in Train_samples])
    print(f"  E: mean={all_E.mean():.2f}, std={all_E.std():.2f}, min={all_E.min():.2f}, max={all_E.max():.2f}")
    print(f"  ν: mean={all_nu.mean():.4f}, std={all_nu.std():.4f}, min={all_nu.min():.4f}, max={all_nu.max():.4f}")
    
    print("\nForce statistics in training set:")
    all_forces = np.concatenate([sample["node_forces"] for sample in Train_samples])
    force_magnitudes = np.sqrt(all_forces[:, 0]**2 + all_forces[:, 1]**2)
    force_nonzero = force_magnitudes[force_magnitudes > 0]
    if len(force_nonzero) > 0:
        print(f"  Force: mean={force_nonzero.mean():.3f}, std={force_nonzero.std():.3f}, "
              f"min={force_nonzero.min():.3f}, max={force_nonzero.max():.3f}")
        print(f"  Number of nodes with force: {len(force_nonzero)} / {len(all_forces)}")
    
    return Train_samples, Test_samples


def dump_bad_case(samples, sid, epoch, it, args, reason="nonfinite"):
    """
    保存坏样本
    """
    os.makedirs(args.out_dir, exist_ok=True)
    s = samples[sid]
    gid = s.get("gid", sid)

    save_path = os.path.join(args.out_dir, f"bad_case_{reason}_epoch{epoch}_it{it}_sid{sid}_gid{gid}.npz")
    np.savez(
        save_path,
        gid=gid,
        xy=s["xy"],
        tri=s["tri"],
        uv_exact=s.get("uv_exact", None),
        right_edges=s.get("right_edges", None),
        left_nodes=s.get("left_nodes", None),
        E_node=s.get("E_node", None),
        nu_node=s.get("nu_node", None),
        node_forces=s.get("node_forces", None),  # 新增
    )
    
    # 绘制带材料和力的网格图
    plot_mesh_with_materials_and_forces(samples, args, sid=sid, tag=f"bad_{reason}_epoch{epoch}_it{it}")

    print("\n" + "="*80)
    print(f"[NaN/Inf DETECTED] reason={reason}")
    print(f"  epoch={epoch}, it={it}, sid(in split)={sid}, gid(in original npz)={gid}")
    print(f"  saved bad sample: {save_path}")
    print("="*80 + "\n")


# -----------------------------
# Training with material variations and random forces (超弹性版本)
# -----------------------------
def train_hyperelastic(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- seed
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 加载带材料和随机力的数据集
    Train_samples, Test_samples = load_fem_dataset_with_materials_and_random_force(args.path, args.ntrain, args.ntest)
    print(f"Loaded dataset with materials and random forces: ntrain={len(Train_samples)}, ntest={len(Test_samples)}")
    
    # 检查样本材料和力
    for i in range(min(3, len(Train_samples))):
        s = Train_samples[i]
        force_magnitudes = np.sqrt(np.sum(s['node_forces']**2, axis=1))
        force_nonzero = force_magnitudes[force_magnitudes > 0]
        force_mean = force_nonzero.mean() if len(force_nonzero) > 0 else 0.0
        print(f"Sample {i}: nodes={s['xy'].shape[0]}, "
              f"E_mean={s['E_node'].mean():.1f}, nu_mean={s['nu_node'].mean():.3f}, "
              f"Force_mean={force_mean:.3f}, Force_nodes={len(force_nonzero)}")

    # 可视化第一个训练样本的材料和力分布
    plot_mesh_with_materials_and_forces(Train_samples, args, sid=0, tag="train_sample0")
    if len(Test_samples) > 0:
        plot_mesh_with_materials_and_forces(Test_samples, args, sid=0, tag="test_sample0")

    # ---- model (Transolver)
    # 注意：模型输入是坐标和材料属性，力边界条件在能量计算中单独处理
    model = get_model(args).Model(
        space_dim=2,
        n_layers=args.n_layers,
        n_hidden=args.n_hidden,
        dropout=args.dropout,
        n_head=args.n_heads,
        Time_Input=False,
        mlp_ratio=args.mlp_ratio,
        fun_dim=args.fun_dim,
        out_dim=2,
        slice_num=args.slice_num,
        ref=args.ref,
        unified_pos=args.unified_pos
    ).to(device)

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
            E_node = torch.tensor(s["E_node"], device=device, dtype=dtype)
            nu_node = torch.tensor(s["nu_node"], device=device, dtype=dtype)
            node_forces = torch.tensor(s["node_forces"], device=device, dtype=dtype)
            boundary_coords = torch.tensor(s["boundary_coords"], device=device, dtype=dtype)
            boundary_forces = torch.tensor(s["boundary_forces"], device=device, dtype=dtype)
            
            # 使用超弹性总势能计算
            Pi, U, W, uv_pred, F = total_potential_energy_T3_hyperelastic(
                xy, tri, right_edges, left_nodes,
                model, E_node, nu_node, node_forces, boundary_coords, boundary_forces,
                use_soft_dirichlet=args.use_soft_dirichlet,
                Lx=args.Lx,
                mode=args.mode,
                dtype=dtype
            )

            # ---- 检查非有限值
            if (not torch.isfinite(Pi)) or (not torch.isfinite(uv_pred).all()):
                skipped += 1
                dump_bad_case(Train_samples, sid, epoch, it, args, reason="nonfinite")
                opt.zero_grad(set_to_none=True)
                accum = 0
                continue

            # ---- normalize loss
            T = max(int(tri.shape[0]), 1)
            loss = (Pi) / float(bs)

            loss.backward()
            accum += 1

            # ---- 优化步骤
            do_step = (accum == bs) or (it == ntrain - 1)
            if do_step:
                # 检查梯度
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
                force_magnitudes = torch.sqrt(torch.sum(node_forces**2, dim=1))
                force_nonzero = force_magnitudes[force_magnitudes > 0]
                force_mean = force_nonzero.mean().item() if len(force_nonzero) > 0 else 0.0
                
                # 计算变形梯度统计
                J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
                J_mean = J.mean().item()
                
                print(f"[{it:6d}] (epoch={epoch}) Pi={Pi.item():.6e}  U={U.item():.6e}  W={W.item():.6e}  "
                      f"E={E_node.mean().item():.1f}  nu={nu_node.mean().item():.3f}  "
                      f"Force={force_mean:.3f}  J={J_mean:.3f}")

        # ---- epoch end summary
        if skipped > 0:
            print(f"[epoch {epoch}] skipped={skipped} bad samples")

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.out_dir, f"model_epoch{epoch}.pt"))

            # 可视化随机样本
            viz_sid = random.randint(0, ntrain - 1)
            visualize_one_hyperelastic(
                Train_samples, model, args, device, dtype,
                sid=viz_sid,
                tag=f"epoch{epoch}"
            )

            # 在测试集上评估
            metrics = evaluate_dataset_hyperelastic(Test_samples, model, args, device, dtype)
            print("===== Test-set Evaluation =====")
            print(f"Mean Rel L2(u): {metrics['mean_rel_L2_u']:.3e}")
            print(f"Mean Rel L2(v): {metrics['mean_rel_L2_v']:.3e}")
            print(f"Std  Rel L2(u): {metrics['std_rel_L2_u']:.3e}")
            print(f"Std  Rel L2(v): {metrics['std_rel_L2_v']:.3e}")
            print(f"Avg E: {metrics['mean_E']:.1f}")
            print(f"Avg ν: {metrics['mean_nu']:.3f}")
            print(f"Avg Force: {metrics['mean_force']:.3f}")

            metrics_record = {
                "epoch": int(epoch),
                "mean_rel_L2_u": float(metrics["mean_rel_L2_u"]),
                "mean_rel_L2_v": float(metrics["mean_rel_L2_v"]),
                "std_rel_L2_u": float(metrics["std_rel_L2_u"]),
                "std_rel_L2_v": float(metrics["std_rel_L2_v"]),
                "mean_E": float(metrics["mean_E"]),
                "mean_nu": float(metrics["mean_nu"]),
                "mean_force": float(metrics["mean_force"]),
            }
            metrics_history.append(metrics_record)

            metrics_history_path = os.path.join(args.out_dir, "metrics_history.json")
            with open(metrics_history_path, "w") as f:
                json.dump(metrics_history, f, indent=2)
                
        # 学习率衰减
        if epoch % 1000 == 0 and epoch < args.epochs:
            for param_group in opt.param_groups:
                param_group['lr'] *= 0.9
            print(f"[epoch {epoch}] Learning rate decayed to {opt.param_groups[0]['lr']:.2e}")

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(args.out_dir, "model_final.pt"))
    
    # 最终评估
    final_metrics = evaluate_dataset_hyperelastic(Test_samples, model, args, device, dtype)
    print("\n" + "="*80)
    print("FINAL RESULTS:")
    print(f"Mean Rel L2(u): {final_metrics['mean_rel_L2_u']:.3e}")
    print(f"Mean Rel L2(v): {final_metrics['mean_rel_L2_v']:.3e}")
    print(f"Avg E: {final_metrics['mean_E']:.1f}")
    print(f"Avg ν: {final_metrics['mean_nu']:.3f}")
    print(f"Avg Force: {final_metrics['mean_force']:.3f}")
    print("="*80)
    
    print("\nTraining completed!")
    print(f"Results saved to: {args.out_dir}")
    print(f"Metrics history saved to: {os.path.join(args.out_dir, 'metrics_history.json')}")


def main():
    parser = argparse.ArgumentParser("PINO/Transolver on FEM unstructured T3 meshes with material variations and random forces (Hyperelastic)")

    parser.add_argument("--path", type=str, default="./data/hyper/training_data_tri/hyperelastic_training_data.npz")
    parser.add_argument("--Lx", type=float, default=4.0)  # 与生成数据的Lx保持一致
    parser.add_argument("--Ly", type=float, default=1.0)  # 与生成数据的Ly保持一致

    parser.add_argument("--mode", type=str, default="plane_strain", choices=["plane_stress", "plane_strain"])

    # train
    parser.add_argument("--lr", type=float, default=1e-3)  # 超弹性问题通常需要更小的学习率
    parser.add_argument("--epochs", type=int, default=10000)  # 超弹性可能需要更多epoch
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=1000)  # 减少保存频率
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out_dir", type=str, default="./results_hyperelastic_transolver_materials_random_force_tri")
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--shuffle", type=int, default=0)
    # dataset split
    parser.add_argument("--ntrain", type=int, default=800)
    parser.add_argument("--ntest", type=int, default=200)

    # Dirichlet
    parser.add_argument("--use_soft_dirichlet", type=int, default=1, help="1: uv*=x/Lx, 0: exact index mask")

    # ---- Transolver args
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=256)  # 增加隐藏层维度，因为问题更复杂
    parser.add_argument("--n_layers", type=int, default=4)    # 增加层数
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)   # 增加MLP比例
    parser.add_argument("--dropout", type=float, default=0.1) # 添加dropout防止过拟合
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)        # 增加ref
    parser.add_argument("--slice_num", type=int, default=128) # 增加slice_num
    parser.add_argument("--fun_dim", type=int, default=3)    # fun_dim: E + nu + boundary conditions
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    # 检查输入文件
    if not os.path.exists(args.path):
        raise FileNotFoundError(f"Dataset file not found: {args.path}")
    
    print(f"Using dataset: {args.path}")
    print(f"Output directory: {args.out_dir}")
    
    train_hyperelastic(args)


if __name__ == "__main__":
    main()