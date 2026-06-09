# fem_transolver_init_compare_all_variations.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve, cg, gmres
from scipy.sparse import coo_matrix, csr_matrix
import os
import argparse
import json
from model_dict import get_model
from scipy.sparse.linalg import norm as spnorm
from scipy.sparse import csc_matrix, identity
from scipy.sparse.linalg import spilu, LinearOperator
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import pandas as pd
import time  # 添加时间模块

# ============================================================
# 云图绘制函数
# ============================================================
def plot_6rowN_cloudmaps(
    cases_pack, save_path,
    levels=64,
    cmap_force="hot",           # 边界力场颜色图
    cmap_E="viridis",           # 弹性模量颜色图
    cmap_nu="plasma",           # 泊松比颜色图
    cmap_ref="coolwarm",        # 参考解颜色图
    cmap_err="rainbow",         # 误差颜色图
    ref_field="umag",           # "umag"/"u"/"v"
    err_field="norm",           # "norm"/"u"/"v"
    add_ref_colorbar=True,      # 是否给参考解加colorbar
    add_material_colorbar=True, # 是否给材料行加colorbar
    cbar_width=0.012,           # colorbar 宽度（figure坐标）
    cbar_pad=0.006,             # 与主图的间隔
    Lx=5.0                      # 区域长度
):
    """
    6行N列云图：
      row1: 边界力场分布
      row2: 弹性模量E分布
      row3: 泊松比ν分布
      row4: FEM精确解位移场
      row5: Transolver预测误差云图
      row6: Transolver预测后FEM微调误差云图

    - 不加任何 title/xlabel/ylabel/text
    - row5/row6 共用同一个 colorbar & 同一个 vmin/vmax
    - row1, row2, row3, row4 各自独立的 colorbar（row4可选）
    - 所有 colorbar 都在最右侧（手动 cax）
    """

    N = len(cases_pack)
    if N == 0:
        print("[plot_6rowN_cloudmaps] empty cases_pack")
        return

    # ---------- 1) 统计全局范围 ----------
    # 统计力场的范围
    all_force = []
    # 统计E的范围
    all_E = []
    # 统计nu的范围
    all_nu = []
    # 统计参考解的范围
    all_ref = []
    # 统计误差全局范围（row5+row6一致）
    all_err = []
    
    for d in cases_pack:
        xy = d["xy"]
        U_ref = d["U_ref"]
        U_t   = d["U_trans"]
        U_fem = d["U_fem"]
        
        # 收集力场数据
        if "force_node_magnitudes" in d:
            all_force.append(d["force_node_magnitudes"])
        elif "node_forces" in d:
            force_mag = np.sqrt(d["node_forces"][:, 0]**2 + d["node_forces"][:, 1]**2)
            all_force.append(force_mag)
        
        # 收集E和nu数据
        if "E_node" in d:
            all_E.append(d["E_node"])
        if "nu_node" in d:
            all_nu.append(d["nu_node"])
        
        # 收集参考解数据
        if ref_field == "u":
            val_ref = U_ref[:, 0]
        elif ref_field == "v":
            val_ref = U_ref[:, 1]
        else:
            val_ref = np.linalg.norm(U_ref, axis=1)
        all_ref.append(val_ref)
        
        # 收集误差数据
        if err_field == "u":
            e_t = np.abs(U_t[:, 0] - U_ref[:, 0])
            e_f = np.abs(U_fem[:, 0] - U_ref[:, 0])
        elif err_field == "v":
            e_t = np.abs(U_t[:, 1] - U_ref[:, 1])
            e_f = np.abs(U_fem[:, 1] - U_ref[:, 1])
        else:
            e_t = np.linalg.norm(U_t - U_ref, axis=1)
            e_f = np.linalg.norm(U_fem - U_ref, axis=1)

        all_err.append(e_t)
        all_err.append(e_f)

    # 计算力场的范围
    if all_force:
        all_force = np.concatenate(all_force, axis=0)
        # 只考虑非零的力
        force_nonzero = all_force[all_force > 0]
        if len(force_nonzero) > 0:
            vmin_force = float(np.min(force_nonzero))
            vmax_force = float(np.max(force_nonzero))
        else:
            vmin_force, vmax_force = 0.0, 1.0
    else:
        vmin_force, vmax_force = 0.0, 1.0
    norm_force = Normalize(vmin=vmin_force, vmax=vmax_force)
    
    # 计算E的范围
    if all_E:
        all_E = np.concatenate(all_E, axis=0)
        vmin_E = float(np.min(all_E)) if all_E.size > 0 else 0.0
        vmax_E = float(np.max(all_E)) if all_E.size > 0 else 1.0
    else:
        vmin_E, vmax_E = 0.0, 1.0
    norm_E = Normalize(vmin=vmin_E, vmax=vmax_E)
    
    # 计算nu的范围
    if all_nu:
        all_nu = np.concatenate(all_nu, axis=0)
        vmin_nu = float(np.min(all_nu)) if all_nu.size > 0 else 0.0
        vmax_nu = float(np.max(all_nu)) if all_nu.size > 0 else 1.0
    else:
        vmin_nu, vmax_nu = 0.0, 1.0
    norm_nu = Normalize(vmin=vmin_nu, vmax=vmax_nu)
    
    # 计算参考解的范围
    if all_ref:
        all_ref = np.concatenate(all_ref, axis=0)
        vmin_ref = float(np.min(all_ref)) if all_ref.size > 0 else 0.0
        vmax_ref = float(np.max(all_ref)) if all_ref.size > 0 else 1.0
    else:
        vmin_ref, vmax_ref = 0.0, 1.0
    norm_ref = Normalize(vmin=vmin_ref, vmax=vmax_ref)
    
    # 计算误差的范围
    if all_err:
        all_err = np.concatenate(all_err, axis=0)
        vmin_err = 0.0
        vmax_err = float(np.max(all_err)) if all_err.size > 0 else 1.0
        if vmax_err <= 0:
            vmax_err = 1.0
    else:
        vmin_err, vmax_err = 0.0, 1.0
    norm_err = Normalize(vmin=vmin_err, vmax=vmax_err)

    # ---------- 2) 创建 6xN 子图，并在右侧预留位置放 colorbar ----------
    col_w = 2.4
    fig_w = max(6.0, col_w * N)
    fig_h = 13.0  # 增加高度以容纳6行
    fig, axes = plt.subplots(6, N, figsize=(fig_w, fig_h), squeeze=False)

    # 给右侧留空：需要为多个colorbar预留空间
    # 力场、E、nu、参考解（可选）、误差
    n_cbars = 4  # 力场、E、nu、误差（必选）
    if add_ref_colorbar:
        n_cbars += 1
    
    right_margin = 1.0 - (n_cbars * cbar_width + (n_cbars - 1) * cbar_pad + 0.01)
    plt.subplots_adjust(left=0.0, right=right_margin, top=1.0, bottom=0.0,
                        wspace=0.02, hspace=0.02)

    last_im_force = None
    last_im_E = None
    last_im_nu = None
    last_im_ref = None

    # ---------- 3) 逐列绘制 ----------
    for j, d in enumerate(cases_pack):
        xy   = d["xy"]
        tri  = d["tri"]
        U_ref = d["U_ref"]
        U_t   = d["U_trans"]
        U_fem = d["U_fem"]
        
        # 获取力场数据
        force_node_magnitudes = None
        if "force_node_magnitudes" in d:
            force_node_magnitudes = d["force_node_magnitudes"]
        elif "node_forces" in d:
            node_forces = d["node_forces"]
            force_node_magnitudes = np.sqrt(node_forces[:, 0]**2 + node_forces[:, 1]**2)
        
        # 获取材料属性
        E_node = d.get("E_node", None)
        nu_node = d.get("nu_node", None)

        # row1: 边界力场分布
        if force_node_magnitudes is not None:
            ax0 = axes[0, j]
            # 应用软边界条件：只显示x方向的自由部分
            x_coords = xy[:, 0]
            free_mask = (x_coords / Lx).clip(0.0, 1.0)
            force_display = force_node_magnitudes * free_mask
            
            last_im_force = ax0.scatter(
                                        xy[:, 0], xy[:, 1],
                                        c=force_display,
                                        s=8,                 # 点大小，可调
                                        cmap=cmap_force,
                                        norm=norm_force,
                                        edgecolors='none'    # 去掉黑边，干净一点
                                    )
            ax0.set_axis_off()
            ax0.set_aspect("equal", adjustable="box")
        else:
            axes[0, j].set_axis_off()
            axes[0, j].text(0.5, 0.5, "No force data", ha='center', va='center', 
                          transform=axes[0, j].transAxes, fontsize=8)

        # row2: 弹性模量E分布
        if E_node is not None:
            ax1 = axes[1, j]
            last_im_E = ax1.tricontourf(xy[:, 0], xy[:, 1], tri, E_node,
                                       levels=levels, cmap=cmap_E, norm=norm_E)
            ax1.set_axis_off()
            ax1.set_aspect("equal", adjustable="box")
        else:
            axes[1, j].set_axis_off()
            axes[1, j].text(0.5, 0.5, "No E data", ha='center', va='center', 
                          transform=axes[1, j].transAxes, fontsize=8)

        # row3: 泊松比ν分布
        if nu_node is not None:
            ax2 = axes[2, j]
            last_im_nu = ax2.tricontourf(xy[:, 0], xy[:, 1], tri, nu_node,
                                        levels=levels, cmap=cmap_nu, norm=norm_nu)
            ax2.set_axis_off()
            ax2.set_aspect("equal", adjustable="box")
        else:
            axes[2, j].set_axis_off()
            axes[2, j].text(0.5, 0.5, "No ν data", ha='center', va='center', 
                          transform=axes[2, j].transAxes, fontsize=8)

        # row4: FEM精确解位移场
        if ref_field == "u":
            val_ref = U_ref[:, 0]
        elif ref_field == "v":
            val_ref = U_ref[:, 1]
        else:
            val_ref = np.linalg.norm(U_ref, axis=1)

        ax3 = axes[3, j]
        last_im_ref = ax3.tricontourf(xy[:, 0], xy[:, 1], tri, val_ref,
                                     levels=levels, cmap=cmap_ref, norm=norm_ref)
        ax3.set_axis_off()
        ax3.set_aspect("equal", adjustable="box")

        # row5: Transolver预测误差云图
        if err_field == "u":
            val_et = np.abs(U_t[:, 0] - U_ref[:, 0])
        elif err_field == "v":
            val_et = np.abs(U_t[:, 1] - U_ref[:, 1])
        else:
            val_et = np.linalg.norm(U_t - U_ref, axis=1)

        ax4 = axes[4, j]
        ax4.tricontourf(xy[:, 0], xy[:, 1], tri, val_et,
                       levels=levels, cmap=cmap_err, norm=norm_err)
        ax4.set_axis_off()
        ax4.set_aspect("equal", adjustable="box")

        # row6: Transolver预测后FEM微调误差云图
        if err_field == "u":
            val_ef = np.abs(U_fem[:, 0] - U_ref[:, 0])
        elif err_field == "v":
            val_ef = np.abs(U_fem[:, 1] - U_ref[:, 1])
        else:
            val_ef = np.linalg.norm(U_fem - U_ref, axis=1)

        ax5 = axes[5, j]
        ax5.tricontourf(xy[:, 0], xy[:, 1], tri, val_ef,
                       levels=levels, cmap=cmap_err, norm=norm_err)
        ax5.set_axis_off()
        ax5.set_aspect("equal", adjustable="box")

    # ---------- 4) 在最右侧手动放 colorbar ----------
    # 确定每个colorbar的x位置
    x_positions = []
    current_x = right_margin + cbar_pad
    for i in range(n_cbars):
        x_positions.append(current_x)
        current_x += cbar_width + cbar_pad
    
    # 为每个需要colorbar的行确定y位置和高度
    cbar_index = 0
    
    # row1: 力场 colorbar
    if last_im_force is not None:
        bbox_row1 = axes[0, 0].get_position()
        y0 = bbox_row1.y0
        y1 = bbox_row1.y1
        h = y1 - y0
        cax_force = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_force = ScalarMappable(norm=norm_force, cmap=plt.get_cmap(cmap_force))
        sm_force.set_array([])
        cb_force = fig.colorbar(sm_force, cax=cax_force)
        cb_force.ax.tick_params(length=0)
        
    
    # row2: E colorbar
    if add_material_colorbar and last_im_E is not None:
        bbox_row2 = axes[1, 0].get_position()
        y0 = bbox_row2.y0
        y1 = bbox_row2.y1
        h = y1 - y0
        cax_E = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_E = ScalarMappable(norm=norm_E, cmap=plt.get_cmap(cmap_E))
        sm_E.set_array([])
        cb_E = fig.colorbar(sm_E, cax=cax_E)
        cb_E.ax.tick_params(length=0)
        
    
    # row3: nu colorbar
    if add_material_colorbar and last_im_nu is not None:
        bbox_row3 = axes[2, 0].get_position()
        y0 = bbox_row3.y0
        y1 = bbox_row3.y1
        h = y1 - y0
        cax_nu = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_nu = ScalarMappable(norm=norm_nu, cmap=plt.get_cmap(cmap_nu))
        sm_nu.set_array([])
        cb_nu = fig.colorbar(sm_nu, cax=cax_nu)
        cb_nu.ax.tick_params(length=0)
        
    
    # row4: 参考解 colorbar（可选）
    if add_ref_colorbar and last_im_ref is not None:
        bbox_row4 = axes[3, 0].get_position()
        y0 = bbox_row4.y0
        y1 = bbox_row4.y1
        h = y1 - y0
        cax_ref = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_ref = ScalarMappable(norm=norm_ref, cmap=plt.get_cmap(cmap_ref))
        sm_ref.set_array([])
        cb_ref = fig.colorbar(sm_ref, cax=cax_ref)
        cb_ref.ax.tick_params(length=0)
        
    
    # row5+row6: 误差 colorbar（共用）
    bbox_row5 = axes[4, 0].get_position()
    bbox_row6 = axes[5, 0].get_position()
    y0_err = bbox_row6.y0
    y1_err = bbox_row5.y1
    h_err  = y1_err - y0_err
    cax_err = fig.add_axes([x_positions[cbar_index], y0_err, cbar_width, h_err])

    sm_err = ScalarMappable(norm=norm_err, cmap=plt.get_cmap(cmap_err))
    sm_err.set_array([])
    cb_err = fig.colorbar(sm_err, cax=cax_err)
    cb_err.ax.tick_params(length=0)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[plot_6rowN_cloudmaps] saved: {save_path}")

# ============================================================
# 修正的边界力施加函数
# ============================================================
def apply_random_force_on_boundary(f, xy, tri, boundary_nodes, force_magnitudes, 
                                  thickness=1.0, edge_length_weight=True, lx=5.0):
    """
    在边界节点上施加随机力（正确的边界力施加方式）
    f: 全局力向量
    xy: 节点坐标
    tri: 三角形单元
    boundary_nodes: 边界节点索引
    force_magnitudes: 每个边界节点的力大小
    thickness: 厚度
    edge_length_weight: 是否根据相邻边长度分配力
    """
    if edge_length_weight:
        # 计算每个边界节点的相邻边长度
        edge_lengths = np.zeros(len(boundary_nodes))
        
        for idx, node in enumerate(boundary_nodes):
            # 找到包含该节点的边界边
            x = xy[:, 0]
            # 获取x坐标接近Lx的节点（假设右边界在x=Lx）
            right_nodes = np.where(np.abs(x - x.max()) < 1e-12)[0]
            
            # 对于右边界节点，计算相邻边长度
            if node in right_nodes:
                # 找到与该节点相邻的边界节点
                connected_nodes = []
                for other_node in right_nodes:
                    if other_node != node:
                        # 检查是否在同一个三角形中
                        if np.any(np.any(tri == node, axis=1) & np.any(tri == other_node, axis=1)):
                            connected_nodes.append(other_node)
                
                if len(connected_nodes) > 0:
                    # 计算到相邻节点的平均距离
                    distances = [np.linalg.norm(xy[node] - xy[other]) for other in connected_nodes]
                    edge_lengths[idx] = np.mean(distances)
                else:
                    edge_lengths[idx] = 1.0
            else:
                edge_lengths[idx] = 1.0
        
        # 根据边长度分配力
        total_length = np.sum(edge_lengths)
        for i, node in enumerate(boundary_nodes):
            weight = edge_lengths[i] / total_length if total_length > 0 else 1.0 / len(boundary_nodes)
            force_x = force_magnitudes[i] * weight * thickness * lx
            f[2*node] += force_x
    else:
        # 均匀分配力
        for i, node in enumerate(boundary_nodes):
            force_x = force_magnitudes[i] * thickness / len(boundary_nodes)
            f[2*node] += force_x
    
    return f

# ============================================================
# 1. 数据加载函数（支持随机力边界条件）
# ============================================================
def load_dataset_with_materials_and_random_force(data_path, n_samples=None):
    """
    加载包含材料属性和随机力边界条件的数据集
    """
    print(f"Loading dataset from {data_path}...")
    data = np.load(data_path, allow_pickle=True)
    
    # 检查所需字段
    required_fields = ['coord', 'tri', 'disp2D', 'right_edges', 'left_nodes', 
                      'E_node', 'nu_node', 'boundary_info']
    
    for field in required_fields:
        if field not in data:
            raise ValueError(f"Required field '{field}' not found in dataset")
    
    # 提取数据
    coords = data['coord']
    tris = data['tri']
    disp2Ds = data['disp2D']
    right_edges_list = data['right_edges']
    left_nodes_list = data['left_nodes']
    E_node_list = data['E_node']
    nu_node_list = data['nu_node']
    boundary_info_list = data['boundary_info']
    
    # 限制样本数量
    if n_samples is not None:
        n_samples = min(n_samples, len(coords))
        indices = range(n_samples)
    else:
        indices = range(len(coords))
        n_samples = len(coords)
    
    # 构建测试案例列表
    test_cases = []
    
    for idx in indices:
        # 获取边界信息
        boundary_info = boundary_info_list[idx]
        
        # 获取边界节点和力大小
        n_nodes = coords[idx].shape[0]
        if 'node_indices' in boundary_info and 'force_vectors' in boundary_info:
            boundary_nodes = boundary_info['node_indices']
            force_vectors = boundary_info['force_vectors']
            # 提取力的大小（x方向分量）
            force_magnitudes = force_vectors[:, 0] if len(force_vectors.shape) > 1 else force_vectors
        else:
            boundary_nodes = np.array([], dtype=int)
            force_magnitudes = np.array([])
        
        # 创建节点力向量用于Transolver输入和可视化
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        force_node_magnitudes = np.zeros(n_nodes, dtype=np.float32)
        for i, node in enumerate(boundary_nodes):
            if i < len(force_magnitudes):
                node_forces[node, 0] = force_magnitudes[i]
                force_node_magnitudes[node] = force_magnitudes[i]
        
        # 存储边界力信息
        boundary_force_info = {
            'boundary_nodes': boundary_nodes,
            'force_magnitudes': force_magnitudes,
            'node_forces': node_forces,
            'force_node_magnitudes': force_node_magnitudes,
            'boundary_info': boundary_info
        }
        
        test_cases.append({
            'case_id': idx,
            'xy': coords[idx],
            'tri': tris[idx],
            'left_nodes': left_nodes_list[idx],
            'right_edges': right_edges_list[idx],
            'n_nodes': coords[idx].shape[0],
            'n_elements': tris[idx].shape[0],
            'U_ref': disp2Ds[idx],  # 参考解（FEM直接求解）
            'E_node': E_node_list[idx],
            'nu_node': nu_node_list[idx],
            'boundary_force_info': boundary_force_info  # 存储边界力信息
        })
    
    # 打印统计信息
    print(f"Loaded {n_samples} samples from dataset")
    
    # 材料统计
    all_E = np.concatenate([case['E_node'] for case in test_cases])
    all_nu = np.concatenate([case['nu_node'] for case in test_cases])
    
    # 力统计
    all_force_magnitudes = np.concatenate([case['boundary_force_info']['force_magnitudes'] 
                                          for case in test_cases])
    force_nonzero = all_force_magnitudes[all_force_magnitudes > 0]
    
    print(f"\nMaterial statistics:")
    print(f"  E: mean={all_E.mean():.2f}, std={all_E.std():.2f}, "
          f"min={all_E.min():.2f}, max={all_E.max():.2f}")
    print(f"  ν: mean={all_nu.mean():.4f}, std={all_nu.std():.4f}, "
          f"min={all_nu.min():.4f}, max={all_nu.max():.4f}")
    
    print(f"\nForce statistics:")
    if len(force_nonzero) > 0:
        print(f"  Force magnitude: mean={force_nonzero.mean():.4f}, std={force_nonzero.std():.4f}")
        print(f"  Nodes with force: {len(force_nonzero)} / {len(all_force_magnitudes)}")
    else:
        print("  No forces applied")
    
    return test_cases

# ============================================================
# 2. Transolver预测函数（支持材料和力输入）
# ============================================================
def transolver_predict_with_materials_and_forces(xy, E_node, nu_node, node_forces, 
                                                model, device, Lx=5.0, 
                                                use_soft_dirichlet=True):
    """
    使用Transolver模型预测位移场，考虑材料和力边界条件
    """
    with torch.no_grad():
        # 准备坐标输入 (1, N, 2)
        xy_tensor = torch.tensor(xy, device=device, dtype=torch.float32).unsqueeze(0)
        
        # 准备函数输入：材料属性 + 力边界条件
        force_magnitudes = torch.sqrt(torch.tensor(node_forces[:, 0]**2 + node_forces[:, 1]**2, 
                                                  device=device, dtype=torch.float32))
        
        fun_tensor = torch.stack([
            torch.tensor(E_node, device=device, dtype=torch.float32),
            torch.tensor(nu_node, device=device, dtype=torch.float32),
            force_magnitudes
        ], dim=1).unsqueeze(0)  # (1, N, 3)
        
        uv_raw = model(xy_tensor, fun_tensor)
        
        if uv_raw.dim() == 3:
            uv_raw = uv_raw[0]  # (N, 2)
        
        # 施加软Dirichlet边界条件
        if use_soft_dirichlet:
            x_coords = xy[:, 0]
            free = (x_coords / Lx).clip(0.0, 1.0)
            free_tensor = torch.tensor(free, device=device, dtype=torch.float32)
            uv = uv_raw * free_tensor[:, None]
        else:
            uv = uv_raw
            
    return uv.cpu().numpy()

# ============================================================
# 3. FEM求解函数（支持材料变化和随机力）
# ============================================================
def element_stiffness_T3(xe, E, nu, thickness=1.0, plane_stress=True):
    """
    计算T3单元的刚度矩阵
    """
    # 计算单元面积
    x1, y1 = xe[0, 0], xe[0, 1]
    x2, y2 = xe[1, 0], xe[1, 1]
    x3, y3 = xe[2, 0], xe[2, 1]
    
    A = 0.5 * abs((x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1))
    
    # 计算形状函数导数
    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    
    # B矩阵 (3x6)
    B = np.zeros((3, 6))
    for i in range(3):
        B[0, 2*i] = b[i] / (2*A)
        B[1, 2*i+1] = c[i] / (2*A)
        B[2, 2*i] = c[i] / (2*A)
        B[2, 2*i+1] = b[i] / (2*A)
    
    # 材料矩阵D
    if plane_stress:
        D = E / (1 - nu**2) * np.array([
            [1, nu, 0],
            [nu, 1, 0],
            [0, 0, (1 - nu)/2]
        ])
    else:
        D = E / ((1 + nu) * (1 - 2*nu)) * np.array([
            [1 - nu, nu, 0],
            [nu, 1 - nu, 0],
            [0, 0, (1 - 2*nu)/2]
        ])
    
    # 单元刚度矩阵
    Ke = thickness * A * B.T @ D @ B
    
    return Ke

def assemble_K_T3_with_materials(xy, tri, E_nodes, nu_nodes, thickness=1.0, plane_stress=True):
    """
    装配刚度矩阵，支持每个节点不同的材料属性
    """
    nnode = xy.shape[0]
    nelem = tri.shape[0]
    ndof = 2 * nnode
    
    # 准备存储刚度矩阵的三元组数据
    I = []
    J = []
    V = []
    
    for e in range(nelem):
        # 获取单元节点
        nodes = tri[e, :]
        xe = xy[nodes, :]  # (3, 2)
        
        # 单元材料属性（节点平均）
        E_elem = np.mean([E_nodes[n] for n in nodes])
        nu_elem = np.mean([nu_nodes[n] for n in nodes])
        
        # 计算单元刚度矩阵
        Ke = element_stiffness_T3(xe, E_elem, nu_elem, thickness, plane_stress)
        
        # 全局自由度索引
        dofs = np.zeros(6, dtype=int)
        for i in range(3):
            dofs[2*i] = 2 * nodes[i]
            dofs[2*i+1] = 2 * nodes[i] + 1
        
        # 组装到全局矩阵
        for i in range(6):
            for j in range(6):
                I.append(dofs[i])
                J.append(dofs[j])
                V.append(Ke[i, j])
    
    # 创建稀疏矩阵
    K = coo_matrix((V, (I, J)), shape=(ndof, ndof)).tocsr()
    
    return K

def apply_boundary_forces(f, xy, tri, boundary_nodes, force_magnitudes, 
                         thickness=1.0, edge_length_weight=True, Lx=5.0):
    """
    使用正确的边界力施加方式
    """
    return apply_random_force_on_boundary(f, xy, tri, boundary_nodes, force_magnitudes,
                                         thickness, edge_length_weight, Lx)

def apply_dirichlet_bc(K, f, fixed_dofs):
    """
    施加Dirichlet边界条件
    """
    K = K.tolil()
    
    for dof in fixed_dofs:
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0
        f[dof] = 0.0
    
    return K.tocsr(), f

def fem_solve_with_materials_and_forces(xy, tri, left_nodes, right_edges,
                                        E_nodes, nu_nodes, 
                                        boundary_nodes, force_magnitudes,
                                        method='direct', 
                                        initial_u=None, tol=1e-8, maxiter=1000,
                                        Lx=5.0, return_time=False):
    """
    有限元求解，支持材料变化和随机节点力
    添加return_time参数以返回求解时间
    """
    # 4. 选择求解方法并计时
    start_time = time.time()
    
    nnode = xy.shape[0]
    ndof = 2 * nnode
    
    # 1. 装配刚度矩阵
    K = assemble_K_T3_with_materials(xy, tri, E_nodes, nu_nodes, 
                                     thickness=1.0, plane_stress=True)
    
    # 2. 装配载荷向量
    f = np.zeros(ndof)
    
    if len(boundary_nodes) > 0 and len(force_magnitudes) > 0:
        f = apply_boundary_forces(f, xy, tri, boundary_nodes, force_magnitudes,
                                 thickness=1.0, edge_length_weight=True, Lx=Lx)
    
    # 3. 施加Dirichlet边界条件（左边界固定）
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs.extend([2*n, 2*n+1])
    fixed_dofs = np.array(fixed_dofs, dtype=int)
    
    Kbc, fbc = apply_dirichlet_bc(K, f, fixed_dofs)
    

    
    if method == 'direct':
        # 直接求解
        u = spsolve(Kbc, fbc)
        iterations = 0
        residual = 0.0
        residuals = []
        
    elif method in ['cg', 'gmres', 'pcg']:
        # 迭代求解
        if initial_u is None:
            initial_u = np.zeros(ndof)
        
        for dof in fixed_dofs:
            initial_u[dof] = 0.0
            
        # 回调函数记录迭代信息
        info = {'iterations': 0, 'residuals': []}
        
        def callback(xk):
            info['iterations'] += 1
            r = fbc - Kbc.dot(xk)
            info['residuals'].append(np.max(np.abs(r)))
        
        if method == 'cg':
            u, info_code = cg(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter, 
                             callback=callback)
        elif method == 'pcg':
            # 预条件共轭梯度法
            A = Kbc.tocsc()
            shift = 1e-10
            A = A + shift * identity(A.shape[0], format="csc", dtype=A.dtype)
            
            # ILU预条件
            ilu = spilu(A, drop_tol=1e-4, fill_factor=10)
            M = LinearOperator(A.shape, matvec=ilu.solve, dtype=A.dtype)
            
            u, info_code = cg(Kbc, fbc, x0=initial_u,
                             atol=tol, maxiter=maxiter,
                            M=M, callback=callback)
        elif method == 'gmres':
            u, info_code = gmres(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter,
                               callback=callback, restart=min(100, maxiter))
        
        iterations = info['iterations']
        residuals = info['residuals']
        if residuals:
            residual = residuals[-1]
        else:
            residual = 0.0
            
        if info_code != 0:
            print(f"Warning: {method} did not converge, info={info_code}")
            
    else:
        raise ValueError(f"Unknown method: {method}")
    
    solve_time = time.time() - start_time
    
    # 提取位移场
    U = u.reshape(-1, 2)
    
    if return_time:
        return U, iterations, residual, residuals, solve_time
    else:
        return U, iterations, residual, residuals

# ============================================================
# 4. 误差计算函数
# ============================================================
def compute_errors(U_pred, U_ref):
    """计算预测解和参考解之间的误差"""
    # 相对L2误差
    diff = U_pred - U_ref
    l2_u = np.sqrt(np.mean(diff[:, 0]**2))
    l2_v = np.sqrt(np.mean(diff[:, 1]**2))
    
    ref_l2_u = np.sqrt(np.mean(U_ref[:, 0]**2)) 
    ref_l2_v = np.sqrt(np.mean(U_ref[:, 1]**2))
    
    rel_l2_u = l2_u / (ref_l2_u + 1e-12)
    rel_l2_v = l2_v / (ref_l2_v + 1e-12)
    
    # L∞误差
    diff_norm = np.linalg.norm(diff, axis=1)
    linf = np.max(diff_norm)
    
    # 相对整体误差
    ref_norm = np.sqrt(np.mean(np.linalg.norm(U_ref, axis=1)**2))
    rel_l2_norm = np.sqrt(np.mean(diff_norm**2)) / (ref_norm + 1e-12)
    
    return {
        'rel_l2_u': rel_l2_u,
        'rel_l2_v': rel_l2_v,
        'rel_l2_norm': rel_l2_norm,
        'linf': linf,
        'l2_norm': np.sqrt(np.mean(diff_norm**2))
    }

# ============================================================
# 5. 可视化函数
# ============================================================
def plot_comparison_results(xy, tri, U_ref, U_transolver, U_fem_transolver, U_fem_zero,
                           E_node, nu_node, boundary_nodes, force_magnitudes,
                           residuals_transolver, residuals_zero,
                           case_id, save_dir, args):
    """
    绘制综合比较结果
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建节点力向量用于可视化
    node_forces = np.zeros((xy.shape[0], 2))
    for i, node in enumerate(boundary_nodes):
        if i < len(force_magnitudes):
            node_forces[node, 0] = force_magnitudes[i]
    
    # 计算误差
    error_transolver = np.linalg.norm(U_transolver - U_ref, axis=1)
    error_fem_transolver = np.linalg.norm(U_fem_transolver - U_ref, axis=1)
    error_fem_zero = np.linalg.norm(U_fem_zero - U_ref, axis=1)
    
    # 创建综合图表
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'Case {case_id}: Comparison of Methods', fontsize=16, y=0.98)
    
    # 第1行: 材料属性
    # 弹性模量E
    im1 = axes[0, 0].tricontourf(xy[:, 0], xy[:, 1], tri, E_node, levels=30, cmap='viridis')
    axes[0, 0].set_title('Elastic Modulus (E) Distribution')
    axes[0, 0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 泊松比ν
    im2 = axes[0, 1].tricontourf(xy[:, 0], xy[:, 1], tri, nu_node, levels=30, cmap='plasma')
    axes[0, 1].set_title('Poisson Ratio (ν) Distribution')
    axes[0, 1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 力分布
    force_mask = force_magnitudes > 0 if len(force_magnitudes) > 0 else np.zeros(0, dtype=bool)
    if np.any(force_mask):
        # 获取力节点的坐标
        force_nodes = boundary_nodes[force_mask]
        force_values = force_magnitudes[force_mask]
        scatter = axes[0, 2].scatter(xy[force_nodes, 0], xy[force_nodes, 1], 
                                    c=force_values, s=30, cmap='hot')
        axes[0, 2].set_title(f'Force Distribution\nMean={force_values.mean():.3f}')
        plt.colorbar(scatter, ax=axes[0, 2])
    else:
        axes[0, 2].text(0.5, 0.5, 'No Force Applied', ha='center', va='center')
    axes[0, 2].set_aspect('equal')
    
    # 网格
    axes[0, 3].triplot(xy[:, 0], xy[:, 1], tri, linewidth=0.3, color='gray')
    axes[0, 3].scatter(xy[:, 0], xy[:, 1], s=1, color='black')
    axes[0, 3].set_title('Mesh Structure')
    axes[0, 3].set_aspect('equal')
    
    # 第2行: 位移场
    umag_ref = np.linalg.norm(U_ref, axis=1)
    umag_transolver = np.linalg.norm(U_transolver, axis=1)
    umag_fem_transolver = np.linalg.norm(U_fem_transolver, axis=1)
    umag_fem_zero = np.linalg.norm(U_fem_zero, axis=1)
    
    vmin = min(umag_ref.min(), umag_transolver.min(), umag_fem_transolver.min(), umag_fem_zero.min())
    vmax = max(umag_ref.max(), umag_transolver.max(), umag_fem_transolver.max(), umag_fem_zero.max())
    
    # 参考解
    im3 = axes[1, 0].tricontourf(xy[:, 0], xy[:, 1], tri, umag_ref, 
                                 levels=30, vmin=vmin, vmax=vmax, cmap='coolwarm')
    axes[1, 0].set_title('Reference FEM Solution')
    axes[1, 0].set_aspect('equal')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # Transolver解
    im4 = axes[1, 1].tricontourf(xy[:, 0], xy[:, 1], tri, umag_transolver,
                                 levels=30, vmin=vmin, vmax=vmax, cmap='coolwarm')
    axes[1, 1].set_title('Transolver Prediction')
    axes[1, 1].set_aspect('equal')
    plt.colorbar(im4, ax=axes[1, 1])
    
    # FEM + Transolver初始解
    im5 = axes[1, 2].tricontourf(xy[:, 0], xy[:, 1], tri, umag_fem_transolver,
                                 levels=30, vmin=vmin, vmax=vmax, cmap='coolwarm')
    axes[1, 2].set_title('FEM with Transolver Initial')
    axes[1, 2].set_aspect('equal')
    plt.colorbar(im5, ax=axes[1, 2])
    
    # FEM + 零初始解
    im6 = axes[1, 3].tricontourf(xy[:, 0], xy[:, 1], tri, umag_fem_zero,
                                 levels=30, vmin=vmin, vmax=vmax, cmap='coolwarm')
    axes[1, 3].set_title('FEM with Zero Initial')
    axes[1, 3].set_aspect('equal')
    plt.colorbar(im6, ax=axes[1, 3])
    
    # 第3行: 误差和收敛
    error_max = max(error_transolver.max(), error_fem_transolver.max(), error_fem_zero.max())
    
    # Transolver误差
    im7 = axes[2, 0].tricontourf(xy[:, 0], xy[:, 1], tri, error_transolver,
                                 levels=30, vmin=0, vmax=error_max, cmap='hot')
    axes[2, 0].set_title(f'Transolver Error\nMax={error_transolver.max():.2e}')
    axes[2, 0].set_aspect('equal')
    plt.colorbar(im7, ax=axes[2, 0])
    
    # FEM + Transolver误差
    im8 = axes[2, 1].tricontourf(xy[:, 0], xy[:, 1], tri, error_fem_transolver,
                                 levels=30, vmin=0, vmax=error_max, cmap='hot')
    axes[2, 1].set_title(f'FEM+Transolver Error\nMax={error_fem_transolver.max():.2e}')
    axes[2, 1].set_aspect('equal')
    plt.colorbar(im8, ax=axes[2, 1])
    
    # 收敛曲线
    if residuals_transolver and residuals_zero:
        axes[2, 2].semilogy(range(1, len(residuals_transolver)+1), residuals_transolver, 
                           'b-', linewidth=2, label='Transolver Initial')
        axes[2, 2].semilogy(range(1, len(residuals_zero)+1), residuals_zero, 
                           'r-', linewidth=2, label='Zero Initial')
        axes[2, 2].axhline(y=args.tol, color='k', linestyle='--', alpha=0.5)
        axes[2, 2].set_xlabel('Iteration')
        axes[2, 2].set_ylabel('Relative Residual')
        axes[2, 2].set_title(f'Convergence History\nTransolver: {len(residuals_transolver)} iters\nZero: {len(residuals_zero)} iters')
        axes[2, 2].legend()
        axes[2, 2].grid(True, alpha=0.3)
    else:
        axes[2, 2].text(0.5, 0.5, 'No iteration data\n(Direct solver)', 
                       ha='center', va='center')
    
    # 误差统计
    axes[2, 3].bar(['Transolver', 'FEM+Trans', 'FEM+Zero'], 
                  [error_transolver.mean(), error_fem_transolver.mean(), error_fem_zero.mean()])
    axes[2, 3].set_ylabel('Mean Error Norm')
    axes[2, 3].set_title('Average Error Comparison')
    axes[2, 3].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'comparison_case_{case_id}.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # 单独保存收敛曲线
    if residuals_transolver and residuals_zero:
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        ax2.semilogy(range(1, len(residuals_transolver)+1), residuals_transolver, 
                    'b-', linewidth=2, label='Transolver Initial')
        ax2.semilogy(range(1, len(residuals_zero)+1), residuals_zero, 
                    'r-', linewidth=2, label='Zero Initial')
        ax2.axhline(y=args.tol, color='k', linestyle='--', alpha=0.5, label=f'Tolerance ({args.tol})')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Relative Residual')
        ax2.set_title(f'Case {case_id}: Convergence Comparison')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 添加收敛信息
        if len(residuals_transolver) > 1 and len(residuals_zero) > 1:
            # 计算收敛率
            def convergence_rate(residuals):
                if len(residuals) < 2:
                    return 0.0
                rates = []
                for i in range(1, min(5, len(residuals))):
                    if residuals[-i-1] > 0:
                        rate = residuals[-i] / residuals[-i-1]
                        rates.append(rate)
                return np.mean(rates) if rates else 0.0
            
            rate_transolver = convergence_rate(residuals_transolver)
            rate_zero = convergence_rate(residuals_zero)
            
            info_text = f'Transolver init: {rate_transolver:.3f}\nZero init: {rate_zero:.3f}\nSpeedup: {len(residuals_zero)/len(residuals_transolver):.1f}x'
            ax2.text(0.02, 0.98, info_text, transform=ax2.transAxes,
                    verticalalignment='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'convergence_case_{case_id}.png'), 
                    dpi=150, bbox_inches='tight')
        plt.close()

def plot_time_comparison(results, args):
    """绘制时间对比图"""
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 提取时间数据
    n_nodes = [r['n_nodes'] for r in results]
    n_elements = [r['n_elements'] for r in results]
    
    # Transolver预测时间
    time_transolver_pred = [r['timing']['transolver_pred'] for r in results]
    
    # FEM直接求解时间
    time_fem_direct = [r['timing']['fem_direct'] for r in results]
    
    # FEM迭代求解时间
    time_fem_iter_transolver = [r['timing']['fem_iter_transolver'] for r in results]
    time_fem_iter_zero = [r['timing']['fem_iter_zero'] for r in results]
    
    # 总时间（预测+迭代）
    time_total_transolver = [r['timing']['transolver_pred'] + r['timing']['fem_iter_transolver'] for r in results]
    
    # 创建时间对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Time Comparison: Transolver vs FEM Solvers', fontsize=16)
    
    # 1. 绝对时间对比（散点图）
    x = np.arange(len(results))
    width = 0.2
    
    axes[0, 0].bar(x - 1.5*width, time_fem_direct, width, label='FEM Direct', alpha=0.7)
    axes[0, 0].bar(x - 0.5*width, time_total_transolver, width, label='Transolver+Iter', alpha=0.7)
    axes[0, 0].bar(x + 0.5*width, time_fem_iter_transolver, width, label='FEM Iter (Transolver init)', alpha=0.7)
    axes[0, 0].bar(x + 1.5*width, time_fem_iter_zero, width, label='FEM Iter (Zero init)', alpha=0.7)
    axes[0, 0].set_xlabel('Case ID')
    axes[0, 0].set_ylabel('Time (seconds)')
    axes[0, 0].set_title('Absolute Time Comparison')
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xticks(x[::max(1, len(x)//10)])
    
    # 2. 相对时间（与FEM直接求解对比）
    speedup_vs_direct = []
    speedup_vs_iter_zero = []
    
    for r in results:
        if r['timing']['fem_direct'] > 0:
            speedup_direct = r['timing']['fem_direct'] / (r['timing']['transolver_pred'] + r['timing']['fem_iter_transolver'])
            speedup_vs_direct.append(speedup_direct)
        
        if r['timing']['fem_iter_zero'] > 0:
            speedup_iter = r['timing']['fem_iter_zero'] / r['timing']['fem_iter_transolver']
            speedup_vs_iter_zero.append(speedup_iter)
    
    axes[0, 1].hist(speedup_vs_direct, bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 1].axvline(np.mean(speedup_vs_direct), color='r', linestyle='--', 
                      label=f'Mean: {np.mean(speedup_vs_direct):.2f}x')
    axes[0, 1].set_xlabel('Speedup vs FEM Direct')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Speedup: (Transolver+Iter) vs FEM Direct')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[0, 2].hist(speedup_vs_iter_zero, bins=20, alpha=0.7, color='green', edgecolor='black')
    axes[0, 2].axvline(np.mean(speedup_vs_iter_zero), color='r', linestyle='--', 
                      label=f'Mean: {np.mean(speedup_vs_iter_zero):.2f}x')
    axes[0, 2].set_xlabel('Speedup vs Zero Initial')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Speedup: Transolver init vs Zero init')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 3. 时间与节点数的关系
    axes[1, 0].scatter(n_nodes, time_fem_direct, alpha=0.6, s=50, label='FEM Direct')
    axes[1, 0].scatter(n_nodes, time_transolver_pred, alpha=0.6, s=50, label='Transolver Pred')
    axes[1, 0].scatter(n_nodes, time_total_transolver, alpha=0.6, s=50, label='Transolver+Iter')
    axes[1, 0].set_xlabel('Number of Nodes')
    axes[1, 0].set_ylabel('Time (seconds)')
    axes[1, 0].set_title('Time vs Problem Size (Nodes)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 时间与单元数的关系
    axes[1, 1].scatter(n_elements, time_fem_direct, alpha=0.6, s=50, label='FEM Direct')
    axes[1, 1].scatter(n_elements, time_transolver_pred, alpha=0.6, s=50, label='Transolver Pred')
    axes[1, 1].scatter(n_elements, time_total_transolver, alpha=0.6, s=50, label='Transolver+Iter')
    axes[1, 1].set_xlabel('Number of Elements')
    axes[1, 1].set_ylabel('Time (seconds)')
    axes[1, 1].set_title('Time vs Problem Size (Elements)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 5. 时间分解（饼图）
    avg_times = {
        'Transolver Pred': np.mean(time_transolver_pred),
        'FEM Iter (Transolver init)': np.mean(time_fem_iter_transolver),
        'FEM Direct': np.mean(time_fem_direct),
        'FEM Iter (Zero init)': np.mean(time_fem_iter_zero)
    }
    
    # 按值排序
    sorted_times = sorted(avg_times.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_times]
    sizes = [item[1] for item in sorted_times]
    
    wedges, texts, autotexts = axes[1, 2].pie(sizes, labels=labels, autopct='%1.1f%%',
                                              startangle=90, textprops={'fontsize': 9})
    axes[1, 2].set_title('Average Time Distribution')
    
    # 调整布局
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'time_comparison.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # 额外的时间统计表
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.axis('tight')
    ax2.axis('off')
    
    # 创建时间统计表
    time_stats = [
        ['Method', 'Mean Time (s)', 'Std Time (s)', 'Min Time (s)', 'Max Time (s)'],
        ['Transolver Prediction', 
         f"{np.mean(time_transolver_pred):.4f}",
         f"{np.std(time_transolver_pred):.4f}",
         f"{np.min(time_transolver_pred):.4f}",
         f"{np.max(time_transolver_pred):.4f}"],
        ['FEM Direct', 
         f"{np.mean(time_fem_direct):.4f}",
         f"{np.std(time_fem_direct):.4f}",
         f"{np.min(time_fem_direct):.4f}",
         f"{np.max(time_fem_direct):.4f}"],
        ['FEM Iter (Transolver init)', 
         f"{np.mean(time_fem_iter_transolver):.4f}",
         f"{np.std(time_fem_iter_transolver):.4f}",
         f"{np.min(time_fem_iter_transolver):.4f}",
         f"{np.max(time_fem_iter_transolver):.4f}"],
        ['FEM Iter (Zero init)', 
         f"{np.mean(time_fem_iter_zero):.4f}",
         f"{np.std(time_fem_iter_zero):.4f}",
         f"{np.min(time_fem_iter_zero):.4f}",
         f"{np.max(time_fem_iter_zero):.4f}"],
        ['Transolver+Iter Total', 
         f"{np.mean(time_total_transolver):.4f}",
         f"{np.std(time_total_transolver):.4f}",
         f"{np.min(time_total_transolver):.4f}",
         f"{np.max(time_total_transolver):.4f}"]
    ]
    
    table = ax2.table(cellText=time_stats, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # 添加颜色
    for i in range(1, len(time_stats)):
        if i == 1:  # Transolver Prediction行
            table[(i, 0)].set_facecolor('#ffcccc')
        elif i == 2:  # FEM Direct行
            table[(i, 0)].set_facecolor('#ccffcc')
    
    ax2.set_title('Detailed Time Statistics', fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'time_statistics_table.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Time comparison plots saved to {args.out_dir}/")

# ============================================================
# 6. 主测试函数
# ============================================================
def test_transolver_as_initial_all_variations(args):
    """
    主测试函数：测试Transolver作为有限元初始解在不同几何、材料和边界条件下的效果
    添加时间对比功能
    """
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")
    
    # 1. 加载训练好的Transolver模型
    print("\n" + "="*80)
    print("Loading Transolver model...")
    print("="*80)
    
    model = get_model(args).Model(
        space_dim=2,
        n_layers=args.n_layers,
        n_hidden=args.n_hidden,
        dropout=args.dropout,
        n_head=args.n_heads,
        Time_Input=False,
        mlp_ratio=args.mlp_ratio,
        fun_dim=3,  # E, nu, force magnitude
        out_dim=2,
        slice_num=args.slice_num,
        ref=args.ref,
        unified_pos=args.unified_pos
    ).to(device)
    
    # 加载模型权重
    if os.path.exists(args.model_path):
        try:
            sd = torch.load(args.model_path, map_location=device)
            
            # 处理不同的权重格式
            if isinstance(sd, dict):
                if "state_dict" in sd:
                    sd = sd["state_dict"]
                elif "model" in sd:
                    sd = sd["model"]
                
                # 移除DDP前缀
                if any(k.startswith("module.") for k in sd.keys()):
                    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            
            model.load_state_dict(sd, strict=False)
            print(f"✓ Model loaded from {args.model_path}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("Using random initialization")
    else:
        print(f"✗ Model file not found: {args.model_path}")
        return
    
    model.eval()
    
    # 2. 加载测试数据集
    print("\n" + "="*80)
    print("Loading dataset with all variations...")
    print("="*80)
    
    test_cases = load_dataset_with_materials_and_random_force(args.data_path, args.n_test_cases)
    
    # 3. 对每个测试案例进行求解
    print("\n" + "="*80)
    print("Running tests on each case (with timing)...")
    print("="*80)
    
    results = []
    cloudmap_cases = []
    
    for i, case in enumerate(test_cases):
        print(f"\nCase {i+1}/{len(test_cases)} (ID: {case['case_id']})")
        print(f"  Nodes: {case['n_nodes']}, Elements: {case['n_elements']}")
        print(f"  Materials: E_mean={case['E_node'].mean():.2f}, ν_mean={case['nu_node'].mean():.4f}")
        
        # 提取力信息
        boundary_force_info = case['boundary_force_info']
        boundary_nodes = boundary_force_info['boundary_nodes']
        force_magnitudes = boundary_force_info['force_magnitudes']
        node_forces = boundary_force_info.get('node_forces', np.zeros((case['n_nodes'], 2)))
        force_node_magnitudes = boundary_force_info.get('force_node_magnitudes', 
                                                       np.zeros(case['n_nodes']))
        
        force_nodes = len(boundary_nodes[force_magnitudes > 0]) if len(force_magnitudes) > 0 else 0
        if force_nodes > 0:
            force_mean = force_magnitudes[force_magnitudes > 0].mean()
        else:
            force_mean = 0.0
            
        print(f"  Forces: {force_nodes} nodes with force, mean magnitude={force_mean:.4f}")
        
        # 为Transolver创建节点力向量
        node_forces_for_transolver = node_forces.copy()
        
        # 3.1 使用Transolver预测位移场（计时）
        print("  - Transolver prediction (timing)...")
        start_time = time.time()
        U_transolver = transolver_predict_with_materials_and_forces(
            case['xy'], case['E_node'], case['nu_node'], node_forces_for_transolver,
            model, device, Lx=args.Lx, use_soft_dirichlet=args.use_soft_dirichlet
        )
        time_transolver = time.time() - start_time
        print(f"    Time: {time_transolver:.4f} seconds")
        
        # 3.2 FEM直接求解（计时）
        print("  - FEM direct solve (timing)...")
        start_time = time.time()
        U_fem_direct, _, _, _, time_fem_direct = fem_solve_with_materials_and_forces(
            case['xy'], case['tri'], case['left_nodes'], case['right_edges'],
            case['E_node'], case['nu_node'], 
            boundary_nodes, force_magnitudes,
            method='direct',
            Lx=args.Lx,
            return_time=True
        )
        print(f"    Time: {time_fem_direct:.4f} seconds")
        
        # 3.3 准备Transolver预测作为初始解
        initial_u = U_transolver.reshape(-1).copy()
        for n in case['left_nodes']:
            initial_u[2*n] = 0.0
            initial_u[2*n+1] = 0.0
        
        # 3.4 使用Transolver预测作为初始解进行FEM迭代求解（计时）
        print("  - FEM with Transolver initial guess (timing)...")
        start_time = time.time()
        U_fem_transolver, iter_transolver, resid_transolver, residuals_transolver, time_fem_iter_transolver = fem_solve_with_materials_and_forces(
            case['xy'], case['tri'], case['left_nodes'], case['right_edges'],
            case['E_node'], case['nu_node'], 
            boundary_nodes, force_magnitudes,
            method=args.iter_method,
            initial_u=initial_u,
            tol=args.tol,
            maxiter=args.maxiter,
            Lx=args.Lx,
            return_time=True
        )
        print(f"    Time: {time_fem_iter_transolver:.4f} seconds, Iterations: {iter_transolver}")
        
        # 3.5 使用零初始解进行FEM迭代求解（计时）
        print("  - FEM with zero initial guess (timing)...")
        start_time = time.time()
        U_fem_zero, iter_zero, resid_zero, residuals_zero, time_fem_iter_zero = fem_solve_with_materials_and_forces(
            case['xy'], case['tri'], case['left_nodes'], case['right_edges'],
            case['E_node'], case['nu_node'],
            boundary_nodes, force_magnitudes,
            method=args.iter_method,
            initial_u=None,
            tol=args.tol,
            maxiter=args.maxiter,
            Lx=args.Lx,
            return_time=True
        )
        print(f"    Time: {time_fem_iter_zero:.4f} seconds, Iterations: {iter_zero}")
        
        # 3.6 计算误差
        errors_transolver = compute_errors(U_transolver, case['U_ref'])
        errors_fem_transolver = compute_errors(U_fem_transolver, case['U_ref'])
        errors_fem_zero = compute_errors(U_fem_zero, case['U_ref'])
        errors_fem_direct = compute_errors(U_fem_direct, case['U_ref'])
        
        # 3.7 记录结果（包含时间信息）
        result = {
            'case_id': case['case_id'],
            'n_nodes': case['n_nodes'],
            'n_elements': case['n_elements'],
            'E_mean': float(case['E_node'].mean()),
            'nu_mean': float(case['nu_node'].mean()),
            'force_nodes': int(force_nodes),
            'force_mean': float(force_mean),
            'iterations': {
                'transolver_init': int(iter_transolver),
                'zero_init': int(iter_zero)
            },
            'residuals': {
                'transolver_init': float(resid_transolver),
                'zero_init': float(resid_zero)
            },
            'timing': {
                'transolver_pred': float(time_transolver),
                'fem_direct': float(time_fem_direct),
                'fem_iter_transolver': float(time_fem_iter_transolver),
                'fem_iter_zero': float(time_fem_iter_zero)
            },
            'errors': {
                'transolver_raw': errors_transolver,
                'fem_direct': errors_fem_direct,
                'fem_transolver_init': errors_fem_transolver,
                'fem_zero_init': errors_fem_zero
            }
        }
        
        # 保存残差序列
        if residuals_transolver:
            result['residuals']['transolver_init_seq'] = residuals_transolver
        if residuals_zero:
            result['residuals']['zero_init_seq'] = residuals_zero
        
        results.append(result)
        
        # 打印时间对比
        print(f"  Timing Summary:")
        print(f"    Transolver prediction: {time_transolver:.4f}s")
        print(f"    FEM direct: {time_fem_direct:.4f}s")
        print(f"    FEM iter (Transolver init): {time_fem_iter_transolver:.4f}s")
        print(f"    FEM iter (Zero init): {time_fem_iter_zero:.4f}s")
        print(f"    Total (Transolver+Iter): {time_transolver + time_fem_iter_transolver:.4f}s")
        
        # 计算加速比
        if time_fem_direct > 0:
            speedup_vs_direct = time_fem_direct / (time_transolver + time_fem_iter_transolver)
            print(f"    Speedup vs FEM direct: {speedup_vs_direct:.2f}x")
        
        if time_fem_iter_zero > 0:
            speedup_vs_iter = time_fem_iter_zero / time_fem_iter_transolver
            print(f"    Speedup vs zero init: {speedup_vs_iter:.2f}x")
        
        print(f"  Error Summary (relative L2):")
        print(f"    Transolver raw: {errors_transolver['rel_l2_norm']:.2e}")
        print(f"    FEM direct: {errors_fem_direct['rel_l2_norm']:.2e}")
        print(f"    FEM+Transolver: {errors_fem_transolver['rel_l2_norm']:.2e}")
        print(f"    FEM+Zero: {errors_fem_zero['rel_l2_norm']:.2e}")
        
        # 收集云图数据
        if i < min(15, args.n_test_cases):
            cloudmap_data = {
                'xy': case['xy'],
                'tri': case['tri'],
                'U_ref': case['U_ref'],
                'U_trans': U_transolver,
                'U_fem': U_fem_transolver,
                'E_node': case['E_node'],
                'nu_node': case['nu_node'],
                'node_forces': node_forces,
                'force_node_magnitudes': force_node_magnitudes
            }
            cloudmap_cases.append(cloudmap_data)
        
        # 可视化
        if args.visualize and i < args.max_visualize:
            print("  - Generating visualizations...")
            plot_comparison_results(
                case['xy'], case['tri'], case['U_ref'], 
                U_transolver, U_fem_transolver, U_fem_zero,
                case['E_node'], case['nu_node'], 
                boundary_nodes, force_magnitudes,
                residuals_transolver, residuals_zero,
                case['case_id'], args.out_dir, args
            )
    
    # 4. 生成云图
    if cloudmap_cases:
        print("\n" + "="*80)
        print("Generating 6-row cloud maps...")
        print("="*80)
        
        save_path = os.path.join(args.out_dir, '6row_cloudmaps_comparison.png')
        plot_6rowN_cloudmaps(
            cases_pack=cloudmap_cases,
            save_path=save_path,
            levels=64,
            cmap_force="hot",
            cmap_E="viridis",
            cmap_nu="plasma",
            cmap_ref="coolwarm",
            cmap_err="rainbow",
            ref_field="umag",
            err_field="norm",
            add_ref_colorbar=True,
            add_material_colorbar=True,
            cbar_width=0.012,
            cbar_pad=0.006,
            Lx=args.Lx
        )
    
    # 5. 汇总统计结果
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    save_summary_statistics(results, args)
    
    # 6. 绘制综合统计图表
    print("\n" + "="*80)
    print("Generating summary plots...")
    print("="*80)
    
    plot_summary_statistics(results, args)
    
    # 7. 绘制时间对比图
    print("\n" + "="*80)
    print("Generating time comparison plots...")
    print("="*80)
    
    plot_time_comparison(results, args)
    
    print(f"\nAll results saved to: {args.out_dir}")

# ============================================================
# 7. 统计和保存函数（更新以包含时间信息）
# ============================================================
def save_summary_statistics(results, args):
    """保存汇总统计结果，包含时间信息"""
    os.makedirs(args.out_dir, exist_ok=True)
    
    n_cases = len(results)
    
    # 时间统计
    time_transolver_pred = [r['timing']['transolver_pred'] for r in results]
    time_fem_direct = [r['timing']['fem_direct'] for r in results]
    time_fem_iter_transolver = [r['timing']['fem_iter_transolver'] for r in results]
    time_fem_iter_zero = [r['timing']['fem_iter_zero'] for r in results]
    
    # 总时间
    time_total_transolver = [r['timing']['transolver_pred'] + r['timing']['fem_iter_transolver'] for r in results]
    
    # 迭代次数统计
    iter_transolver = [r['iterations']['transolver_init'] for r in results]
    iter_zero = [r['iterations']['zero_init'] for r in results]
    
    # 误差统计
    error_transolver = [r['errors']['transolver_raw']['rel_l2_norm'] for r in results]
    error_fem_direct = [r['errors']['fem_direct']['rel_l2_norm'] for r in results]
    error_fem_transolver = [r['errors']['fem_transolver_init']['rel_l2_norm'] for r in results]
    error_fem_zero = [r['errors']['fem_zero_init']['rel_l2_norm'] for r in results]
    
    # 计算速度提升
    speedups_vs_direct = []
    speedups_vs_iter_zero = []
    
    for r in results:
        if r['timing']['fem_direct'] > 0:
            speedup = r['timing']['fem_direct'] / (r['timing']['transolver_pred'] + r['timing']['fem_iter_transolver'])
            speedups_vs_direct.append(speedup)
        
        if r['timing']['fem_iter_zero'] > 0:
            speedup = r['timing']['fem_iter_zero'] / r['timing']['fem_iter_transolver']
            speedups_vs_iter_zero.append(speedup)
    
    # 打印时间汇总
    print(f"\nTotal cases: {n_cases}")
    
    print(f"\nTiming statistics (seconds):")
    print(f"  Transolver prediction: avg={np.mean(time_transolver_pred):.4f}, "
          f"min={np.min(time_transolver_pred):.4f}, max={np.max(time_transolver_pred):.4f}")
    print(f"  FEM direct: avg={np.mean(time_fem_direct):.4f}, "
          f"min={np.min(time_fem_direct):.4f}, max={np.max(time_fem_direct):.4f}")
    print(f"  FEM iter (Transolver init): avg={np.mean(time_fem_iter_transolver):.4f}, "
          f"min={np.min(time_fem_iter_transolver):.4f}, max={np.max(time_fem_iter_transolver):.4f}")
    print(f"  FEM iter (Zero init): avg={np.mean(time_fem_iter_zero):.4f}, "
          f"min={np.min(time_fem_iter_zero):.4f}, max={np.max(time_fem_iter_zero):.4f}")
    print(f"  Total (Transolver+Iter): avg={np.mean(time_total_transolver):.4f}, "
          f"min={np.min(time_total_transolver):.4f}, max={np.max(time_total_transolver):.4f}")
    
    if speedups_vs_direct:
        print(f"\nSpeedup statistics:")
        print(f"  vs FEM direct: avg={np.mean(speedups_vs_direct):.2f}x, "
              f"min={np.min(speedups_vs_direct):.2f}x, max={np.max(speedups_vs_direct):.2f}x")
    
    if speedups_vs_iter_zero:
        print(f"  vs Zero init: avg={np.mean(speedups_vs_iter_zero):.2f}x, "
              f"min={np.min(speedups_vs_iter_zero):.2f}x, max={np.max(speedups_vs_iter_zero):.2f}x")
    
    print(f"\nError statistics (relative L2 norm):")
    print(f"  Transolver raw: avg={np.mean(error_transolver):.2e}, std={np.std(error_transolver):.2e}")
    print(f"  FEM direct: avg={np.mean(error_fem_direct):.2e}, std={np.std(error_fem_direct):.2e}")
    print(f"  FEM+Transolver: avg={np.mean(error_fem_transolver):.2e}, std={np.std(error_fem_transolver):.2e}")
    print(f"  FEM+Zero: avg={np.mean(error_fem_zero):.2e}, std={np.std(error_fem_zero):.2e}")
    
    # 保存详细结果到JSON
    with open(os.path.join(args.out_dir, 'detailed_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # 保存汇总结果到CSV（包含时间）
    csv_data = []
    for r in results:
        row = {
            'case_id': r['case_id'],
            'n_nodes': r['n_nodes'],
            'n_elements': r['n_elements'],
            'E_mean': r['E_mean'],
            'nu_mean': r['nu_mean'],
            'force_nodes': r['force_nodes'],
            'force_mean': r['force_mean'],
            'iter_transolver_init': r['iterations']['transolver_init'],
            'iter_zero_init': r['iterations']['zero_init'],
            'time_transolver_pred': r['timing']['transolver_pred'],
            'time_fem_direct': r['timing']['fem_direct'],
            'time_fem_iter_transolver': r['timing']['fem_iter_transolver'],
            'time_fem_iter_zero': r['timing']['fem_iter_zero'],
            'error_transolver_raw': r['errors']['transolver_raw']['rel_l2_norm'],
            'error_fem_direct': r['errors']['fem_direct']['rel_l2_norm'],
            'error_fem_transolver': r['errors']['fem_transolver_init']['rel_l2_norm'],
            'error_fem_zero': r['errors']['fem_zero_init']['rel_l2_norm']
        }
        csv_data.append(row)
    
    df = pd.DataFrame(csv_data)
    df.to_csv(os.path.join(args.out_dir, 'summary_results.csv'), index=False)
    
    # 保存汇总统计
    summary_stats = {
        'n_cases': n_cases,
        'timing': {
            'transolver_pred_mean': float(np.mean(time_transolver_pred)),
            'transolver_pred_std': float(np.std(time_transolver_pred)),
            'fem_direct_mean': float(np.mean(time_fem_direct)),
            'fem_direct_std': float(np.std(time_fem_direct)),
            'fem_iter_transolver_mean': float(np.mean(time_fem_iter_transolver)),
            'fem_iter_transolver_std': float(np.std(time_fem_iter_transolver)),
            'fem_iter_zero_mean': float(np.mean(time_fem_iter_zero)),
            'fem_iter_zero_std': float(np.std(time_fem_iter_zero)),
            'total_transolver_mean': float(np.mean(time_total_transolver)),
            'total_transolver_std': float(np.std(time_total_transolver))
        },
        'speedup': {
            'vs_direct_mean': float(np.mean(speedups_vs_direct)) if speedups_vs_direct else 0.0,
            'vs_direct_std': float(np.std(speedups_vs_direct)) if speedups_vs_direct else 0.0,
            'vs_iter_zero_mean': float(np.mean(speedups_vs_iter_zero)) if speedups_vs_iter_zero else 0.0,
            'vs_iter_zero_std': float(np.std(speedups_vs_iter_zero)) if speedups_vs_iter_zero else 0.0
        },
        'errors': {
            'transolver_raw_mean': float(np.mean(error_transolver)),
            'transolver_raw_std': float(np.std(error_transolver)),
            'fem_direct_mean': float(np.mean(error_fem_direct)),
            'fem_direct_std': float(np.std(error_fem_direct)),
            'fem_transolver_mean': float(np.mean(error_fem_transolver)),
            'fem_transolver_std': float(np.std(error_fem_transolver)),
            'fem_zero_mean': float(np.mean(error_fem_zero)),
            'fem_zero_std': float(np.std(error_fem_zero))
        }
    }
    
    with open(os.path.join(args.out_dir, 'summary_statistics.json'), 'w') as f:
        json.dump(summary_stats, f, indent=2)
    
    print(f"\nResults saved to {args.out_dir}/")

def plot_summary_statistics(results, args):
    """绘制综合统计图表（更新以包含时间信息）"""
    # ... [原有函数代码，但可以添加时间相关的图表] ...
    pass

# ============================================================
# 8. 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Test Transolver as FEM initial guess with time comparison"
    )
    
    # 数据集参数
    parser.add_argument("--data_path", type=str, 
                       default="./data/elasticity/dataset_with_node_materials_and_random_force.npz",
                       help="Path to dataset with materials and random forces")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, 
                       default="./results_pino_transolver_materials_random_force/model_final.pt",
                       help="Path to trained Transolver model")
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh",
                       help="Model type")
    
    # 求解参数
    parser.add_argument("--iter_method", type=str, default="cg",
                       choices=["direct", "cg", "gmres", "pcg"],
                       help="FEM iterative solver method")
    parser.add_argument("--tol", type=float, default=1e-6,
                       help="Tolerance for iterative solver")
    parser.add_argument("--maxiter", type=int, default=10000,
                       help="Maximum iterations for iterative solver")
    
    # 测试参数
    parser.add_argument("--n_test_cases", type=int, default=200,
                       help="Number of test cases to use")
    parser.add_argument("--max_visualize", type=int, default=5,
                       help="Maximum number of cases to visualize")
    
    # 输出参数
    parser.add_argument("--out_dir", type=str,
                       default="./results_transolver_init_time_comparison",
                       help="Output directory for results")
    parser.add_argument("--visualize", type=int, default=1,
                       help="Whether to generate visualizations (0/1)")
    parser.add_argument("--cpu", action="store_true",
                       help="Force CPU usage")
    
    # Transolver模型参数
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1,
                       help="Use soft Dirichlet BC in Transolver prediction")
    
    # 几何参数
    parser.add_argument("--Lx", type=float, default=5.0,
                       help="Domain length in x-direction")
    parser.add_argument("--Ly", type=float, default=5.0,
                       help="Domain length in y-direction")
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    args.visualize = bool(args.visualize)
    
    # 创建输出目录
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 保存配置
    with open(os.path.join(args.out_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # 运行测试
    test_transolver_as_initial_all_variations(args)

if __name__ == "__main__":
    main()