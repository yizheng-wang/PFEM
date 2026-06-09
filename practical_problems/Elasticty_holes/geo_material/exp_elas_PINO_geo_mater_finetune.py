# fem_transolver_init_compare_materials.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve, cg, gmres
from scipy.sparse import coo_matrix, csr_matrix
import os
import argparse
from model_dict import get_model
from scipy.sparse.linalg import norm as spnorm
from scipy.sparse import csc_matrix, identity
from scipy.sparse.linalg import spilu, LinearOperator
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# 导入FEM相关函数
from data.elasticity.data_generate import (
    GRF, hole_mask_grf_blob, build_tri_mesh_from_grid_mask,
    boundary_edges_from_tri, D_matrix, assemble_K_T3,
    add_traction_on_edges, apply_dirichlet
)



def plot_5rowN_cloudmaps(
    cases_pack, save_path,
    levels=64,
    cmap_E="viridis",          # 弹性模量颜色图
    cmap_nu="plasma",          # 泊松比颜色图
    cmap_ref=None,             # None -> matplotlib default
    cmap_err="rainbow",
    ref_field="umag",          # "umag"/"u"/"v"
    err_field="norm",          # "norm"/"u"/"v"
    add_ref_colorbar=False,    # 是否给第三行加colorbar
    add_material_colorbar=True, # 是否给材料行加colorbar
    cbar_width=0.012,          # colorbar 宽度（figure坐标）
    cbar_pad=0.006             # 与主图的间隔
):
    """
    5行N列云图：
      row1: 弹性模量E分布
      row2: 泊松比ν分布
      row3: reference位移场
      row4: Transolver error
      row5: FEM(transolver init) error

    - 不加任何 title/xlabel/ylabel/text
    - row4/row5 共用同一个 colorbar & 同一个 vmin/vmax
    - row1, row2 各自独立的 colorbar
    - 所有 colorbar 都在最右侧（手动 cax）
    """

    N = len(cases_pack)
    if N == 0:
        print("[plot_5rowN_cloudmaps] empty cases_pack")
        return

    # ---------- 1) 统计全局范围 ----------
    # 统计E的范围
    all_E = []
    # 统计nu的范围
    all_nu = []
    # 统计误差全局范围（row4+row5一致）
    all_err = []
    
    for d in cases_pack:
        U_ref = d["U_ref"]
        U_t   = d["U_trans"]
        U_fem = d["U_fem"]
        
        # 收集E和nu数据
        if "E_node" in d:
            all_E.append(d["E_node"])
        if "nu_node" in d:
            all_nu.append(d["nu_node"])
        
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
    
    # 计算误差的范围
    all_err = np.concatenate(all_err, axis=0)
    vmin_err = 0.0
    vmax_err = float(np.max(all_err)) if all_err.size > 0 else 1.0
    if vmax_err <= 0:
        vmax_err = 1.0
    norm_err = Normalize(vmin=vmin_err, vmax=vmax_err)

    # ---------- 2) 创建 5xN 子图，并在右侧预留位置放 colorbar ----------
    col_w = 2.4
    fig_w = max(6.0, col_w * N)
    fig_h = 11.0  # 增加高度以容纳5行
    fig, axes = plt.subplots(5, N, figsize=(fig_w, fig_h), squeeze=False)

    # 给右侧留空：right 小一点
    # 我们需要为4个colorbar预留空间（E, nu, 参考位移场（可选）, 误差）
    n_cbars = 3  # E, nu, 误差
    if add_ref_colorbar:
        n_cbars += 1
    
    right_margin = 1.0 - (n_cbars * cbar_width + (n_cbars - 1) * cbar_pad + 0.01)
    plt.subplots_adjust(left=0.0, right=right_margin, top=1.0, bottom=0.0,
                        wspace=0.02, hspace=0.02)

    last_im_ref = None
    last_im_E = None
    last_im_nu = None

    # ---------- 3) 逐列绘制 ----------
    for j, d in enumerate(cases_pack):
        xy   = d["xy"]
        tri  = d["tri"]
        U_ref = d["U_ref"]
        U_t   = d["U_trans"]
        U_fem = d["U_fem"]
        
        # 获取材料属性
        E_node = d.get("E_node", None)
        nu_node = d.get("nu_node", None)

        # row1: 弹性模量E分布
        if E_node is not None:
            ax0 = axes[0, j]
            last_im_E = ax0.tricontourf(xy[:, 0], xy[:, 1], tri, E_node,
                                        levels=levels, cmap=cmap_E, norm=norm_E)
            ax0.set_axis_off()
            ax0.set_aspect("equal", adjustable="box")
        else:
            axes[0, j].set_axis_off()
            axes[0, j].text(0.5, 0.5, "No E data", ha='center', va='center', transform=axes[0, j].transAxes)

        # row2: 泊松比ν分布
        if nu_node is not None:
            ax1 = axes[1, j]
            last_im_nu = ax1.tricontourf(xy[:, 0], xy[:, 1], tri, nu_node,
                                        levels=levels, cmap=cmap_nu, norm=norm_nu)
            ax1.set_axis_off()
            ax1.set_aspect("equal", adjustable="box")
        else:
            axes[1, j].set_axis_off()
            axes[1, j].text(0.5, 0.5, "No ν data", ha='center', va='center', transform=axes[1, j].transAxes)

        # row3: reference位移场
        if ref_field == "u":
            val_ref = U_ref[:, 0]
        elif ref_field == "v":
            val_ref = U_ref[:, 1]
        else:
            val_ref = np.linalg.norm(U_ref, axis=1)

        ax2 = axes[2, j]
        last_im_ref = ax2.tricontourf(xy[:, 0], xy[:, 1], tri, val_ref,
                                      levels=levels, cmap=cmap_ref)
        ax2.set_axis_off()
        ax2.set_aspect("equal", adjustable="box")

        # row4: transolver error
        if err_field == "u":
            val_et = np.abs(U_t[:, 0] - U_ref[:, 0])
        elif err_field == "v":
            val_et = np.abs(U_t[:, 1] - U_ref[:, 1])
        else:
            val_et = np.linalg.norm(U_t - U_ref, axis=1)

        ax3 = axes[3, j]
        ax3.tricontourf(xy[:, 0], xy[:, 1], tri, val_et,
                        levels=levels, cmap=cmap_err, norm=norm_err)
        ax3.set_axis_off()
        ax3.set_aspect("equal", adjustable="box")

        # row5: fem(init) error
        if err_field == "u":
            val_ef = np.abs(U_fem[:, 0] - U_ref[:, 0])
        elif err_field == "v":
            val_ef = np.abs(U_fem[:, 1] - U_ref[:, 1])
        else:
            val_ef = np.linalg.norm(U_fem - U_ref, axis=1)

        ax4 = axes[4, j]
        ax4.tricontourf(xy[:, 0], xy[:, 1], tri, val_ef,
                        levels=levels, cmap=cmap_err, norm=norm_err)
        ax4.set_axis_off()
        ax4.set_aspect("equal", adjustable="box")

    # ---------- 4) 在最右侧手动放 colorbar（严格在右边） ----------
    # 确定每个colorbar的x位置
    x_positions = []
    current_x = right_margin + cbar_pad
    for i in range(n_cbars):
        x_positions.append(current_x)
        current_x += cbar_width + cbar_pad
    
    # 为每个需要colorbar的行确定y位置和高度
    cbar_index = 0
    
    # row1: E colorbar
    if add_material_colorbar and last_im_E is not None:
        bbox_row1 = axes[0, 0].get_position()
        y0 = bbox_row1.y0
        y1 = bbox_row1.y1
        h = y1 - y0
        cax_E = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_E = ScalarMappable(norm=norm_E, cmap=plt.get_cmap(cmap_E))
        sm_E.set_array([])
        cb_E = fig.colorbar(sm_E, cax=cax_E)
        cb_E.ax.tick_params(length=0)
        # cbar_index += 1
    
    # row2: nu colorbar
    if add_material_colorbar and last_im_nu is not None:
        bbox_row2 = axes[1, 0].get_position()
        y0 = bbox_row2.y0
        y1 = bbox_row2.y1
        h = y1 - y0
        cax_nu = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_nu = ScalarMappable(norm=norm_nu, cmap=plt.get_cmap(cmap_nu))
        sm_nu.set_array([])
        cb_nu = fig.colorbar(sm_nu, cax=cax_nu)
        cb_nu.ax.tick_params(length=0)
        # cbar_index += 1
    
    # row3: reference位移场 colorbar（可选）
    if add_ref_colorbar and last_im_ref is not None:
        bbox_row3 = axes[2, 0].get_position()
        y0 = bbox_row3.y0
        y1 = bbox_row3.y1
        h = y1 - y0
        cax_ref = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        cb_ref = fig.colorbar(last_im_ref, cax=cax_ref)
        cb_ref.ax.tick_params(length=0)
        # cbar_index += 1
    
    # row4+row5: 误差 colorbar（共用）
    bbox_row4 = axes[3, 0].get_position()
    bbox_row5 = axes[4, 0].get_position()
    y0_err = bbox_row5.y0
    y1_err = bbox_row4.y1
    h_err  = y1_err - y0_err
    cax_err = fig.add_axes([x_positions[cbar_index], y0_err, cbar_width, h_err])

    sm_err = ScalarMappable(norm=norm_err, cmap=plt.get_cmap(cmap_err))
    sm_err.set_array([])
    cb_err = fig.colorbar(sm_err, cax=cax_err)
    cb_err.ax.tick_params(length=0)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[plot_5rowN_cloudmaps] saved: {save_path}")

# 弹性矩阵计算函数（支持批量）
def elasticity_matrix_vectorized(E_vec, nu_vec, mode="plane_stress", device="cpu", dtype=torch.float32):
    """
    批量计算材料矩阵 C
    E_vec: (N,) 弹性模量向量
    nu_vec: (N,) 泊松比向量
    返回: (N, 3, 3) 材料矩阵
    """
    if mode == "plane_stress":
        fac = E_vec / (1.0 - nu_vec**2)  # (N,)
        # 构造 C 矩阵
        C = torch.zeros((len(E_vec), 3, 3), device=device, dtype=dtype)
        C[:, 0, 0] = 1.0
        C[:, 1, 1] = 1.0
        C[:, 0, 1] = nu_vec
        C[:, 1, 0] = nu_vec
        C[:, 2, 2] = (1.0 - nu_vec) / 2.0
        C = fac[:, None, None] * C  # 广播乘法
    elif mode == "plane_strain":
        fac = E_vec / ((1.0 + nu_vec) * (1.0 - 2.0 * nu_vec))
        C = torch.zeros((len(E_vec), 3, 3), device=device, dtype=dtype)
        C[:, 0, 0] = 1.0 - nu_vec
        C[:, 1, 1] = 1.0 - nu_vec
        C[:, 0, 1] = nu_vec
        C[:, 1, 0] = nu_vec
        C[:, 2, 2] = (1.0 - 2.0 * nu_vec) / 2.0
        C = fac[:, None, None] * C
    else:
        raise ValueError("mode must be plane_stress or plane_strain")
    return C

# 用于Transolver预测的函数（带材料输入）
def transolver_predict_with_materials(xy, E_node, nu_node, model, device, Lx=5.0, use_soft_dirichlet=True):
    """使用Transolver模型预测位移场（考虑材料变化）"""
    with torch.no_grad():
        xy_tensor = torch.tensor(xy, device=device, dtype=torch.float32).unsqueeze(0)  # (1, N, 2)
        
        # 将材料属性作为函数输入
        fun_tensor = torch.stack([
            torch.tensor(E_node, device=device, dtype=torch.float32),
            torch.tensor(nu_node, device=device, dtype=torch.float32)
        ], dim=1).unsqueeze(0)  # (1, N, 2)
        
        uv_raw = model(xy_tensor, fun_tensor)
        
        if uv_raw.dim() == 3:
            uv_raw = uv_raw[0]  # (N, 2)
        
        # 施加边界条件
        if use_soft_dirichlet:
            x_coords = xy[:, 0]
            free = (x_coords / Lx).clip(0.0, 1.0)
            free_tensor = torch.tensor(free, device=device, dtype=torch.float32)
            uv = uv_raw * free_tensor[:, None]
        else:
            uv = uv_raw
            
    return uv.cpu().numpy()

# 有限元求解（支持材料变化）
def fem_solve_with_materials(xy, tri, right_edges, left_nodes, 
                             E_nodes, nu_nodes,
                             traction=(1.0, 0.0), thickness=1.0,
                             method='direct', initial_u=None, tol=1e-8, maxiter=1000):
    """
    有限元求解，支持材料变化
    
    Parameters:
    -----------
    E_nodes: (n_nodes,) 每个节点的弹性模量
    nu_nodes: (n_nodes,) 每个节点的泊松比
    method: 'direct', 'cg', 'gmres', 'pcg'
    initial_u: 初始解向量 (2*nnode,) 或 None
    """
    nnode = xy.shape[0]
    ndof = 2 * nnode
    nelem = tri.shape[0]
    
    # 计算单元的平均材料属性
    E_elem = np.zeros(nelem)
    nu_elem = np.zeros(nelem)
    for i, elem in enumerate(tri):
        E_elem[i] = np.mean([E_nodes[n] for n in elem])
        nu_elem[i] = np.mean([nu_nodes[n] for n in elem])
    
    # 装配刚度矩阵（考虑材料变化）
    K = assemble_K_T3_with_materials(xy, tri, E_elem, nu_elem, thickness=thickness, plane_stress=True)
    
    # 装配载荷向量
    f = np.zeros(ndof)
    f = add_traction_on_edges(f, xy, right_edges, traction=traction, thickness=thickness)
    
    # 处理Dirichlet边界条件
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs.extend([2*n, 2*n+1])
    fixed_dofs = np.array(fixed_dofs, dtype=int)
    
    Kbc, fbc = apply_dirichlet(K, f, fixed_dofs)
    
    # 选择求解方法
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
        
        # 确保初始解满足边界条件
        for dof in fixed_dofs:
            initial_u[dof] = 0.0
            
        # 回调函数记录迭代信息
        info = {'iterations': 0, 'residuals': []}
        
        def callback(xk):
            info['iterations'] += 1
            r = fbc - Kbc.dot(xk)   # 稀疏矩阵用 dot
            info['residuals'].append(np.max(np.abs(r)))  # 使用2范数记录残差
        
        if method == 'cg':
            u, info_code = cg(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter, 
                             callback=callback)
        elif method == 'pcg':
            A = Kbc.tocsc()

            # 可选：加一点对角 shift，避免 spilu 数值崩（尤其接近奇异/病态时）
            shift = 1e-10
            A = A + shift * identity(A.shape[0], format="csc", dtype=A.dtype)

            # ILU 预条件：drop_tol 越大越"粗糙"(更快更省内存但效果弱)，fill_factor 越大越"精细"
            ilu = spilu(A, drop_tol=1e-4, fill_factor=10)

            M = LinearOperator(A.shape, matvec=ilu.solve, dtype=A.dtype)

            u, info_code = cg(Kbc, fbc, x0=initial_u,
                             atol=tol, maxiter=maxiter,
                            M=M, callback=callback)
        elif method == 'gmres': # gmres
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
    
    U = u.reshape(-1, 2)
    return U, iterations, residual, residuals

# 支持材料变化的刚度矩阵组装函数
def assemble_K_T3_with_materials(xy, tri, E_elem, nu_elem, thickness=1.0, plane_stress=True):
    """
    装配刚度矩阵，支持每个单元不同的材料属性
    
    Parameters:
    -----------
    xy: (nnode, 2) 节点坐标
    tri: (nelem, 3) 单元连接
    E_elem: (nelem,) 每个单元的弹性模量
    nu_elem: (nelem,) 每个单元的泊松比
    thickness: 厚度
    plane_stress: 是否平面应力
    
    Returns:
    --------
    K: 全局刚度矩阵 (2*nnode, 2*nnode) sparse csr_matrix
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
        
        # 单元材料属性
        E = E_elem[e]
        nu = nu_elem[e]
        
        # 计算单元刚度矩阵
        Ke = element_stiffness_T3(xe, E, nu, thickness, plane_stress)
        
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

def element_stiffness_T3(xe, E, nu, thickness=1.0, plane_stress=True):
    """
    计算T3单元的刚度矩阵
    
    Parameters:
    -----------
    xe: (3, 2) 单元节点坐标
    E: 弹性模量
    nu: 泊松比
    thickness: 厚度
    plane_stress: 是否平面应力
    
    Returns:
    --------
    Ke: (6, 6) 单元刚度矩阵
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

# 计算误差指标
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
    
    return {
        'rel_l2_u': rel_l2_u,
        'rel_l2_v': rel_l2_v,
        'linf': linf,
        'l2_norm': np.sqrt(np.mean(diff_norm**2))
    }

# 可视化比较 - 添加收敛曲线对比
def visualize_convergence_comparison(xy, tri, U_transolver, U_fem_transolver_init, U_fem_zero_init, U_ref,
                                    residuals_transolver, residuals_zero,
                                    case_id=0, save_dir="./results", args=None):
    """可视化收敛曲线对比图"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建收敛曲线对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'Convergence Comparison - Case {case_id}', fontsize=16)
    
    # 左图：残差收敛曲线（线性坐标）
    if residuals_transolver and residuals_zero:
        max_iter = max(len(residuals_transolver), len(residuals_zero))
        iterations_transolver = range(1, len(residuals_transolver) + 1)
        iterations_zero = range(1, len(residuals_zero) + 1)
        
        axes[0].plot(iterations_transolver, residuals_transolver, 'b-', linewidth=2, 
                    label=f'Transolver Initial ({len(residuals_transolver)} iters)')
        axes[0].plot(iterations_zero, residuals_zero, 'r-', linewidth=2, 
                    label=f'Zero Initial ({len(residuals_zero)} iters)')
        axes[0].axhline(y=args.tol, color='k', linestyle='--', alpha=0.5, label=f'Tolerance ({args.tol})')
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Residual Norm')
        axes[0].set_title('Residual Convergence (Linear Scale)')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 右图：残差收敛曲线（对数坐标）
        axes[1].semilogy(iterations_transolver, residuals_transolver, 'b-', linewidth=2)
        axes[1].semilogy(iterations_zero, residuals_zero, 'r-', linewidth=2)
        axes[1].axhline(y=args.tol, color='k', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Residual Norm (log scale)')
        axes[1].set_title('Residual Convergence (Log Scale)')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend([f'Transolver Initial ({len(residuals_transolver)} iters)', 
                       f'Zero Initial ({len(residuals_zero)} iters)', 
                       f'Tolerance ({args.tol})'])
        
        # 添加收敛速度信息
        if len(residuals_transolver) > 1 and len(residuals_zero) > 1:
            # 计算最后10次迭代的平均收敛率
            def avg_convergence_rate(residuals):
                if len(residuals) < 2:
                    return 0.0
                rates = []
                for i in range(1, min(10, len(residuals))):
                    if residuals[-i-1] > 0:
                        rate = residuals[-i] / residuals[-i-1]
                        rates.append(rate)
                return np.mean(rates) if rates else 0.0
            
            rate_transolver = avg_convergence_rate(residuals_transolver)
            rate_zero = avg_convergence_rate(residuals_zero)
            
            info_text = f'Transolver init convergence rate: {rate_transolver:.4f}\n'
            info_text += f'Zero init convergence rate: {rate_zero:.4f}\n'
            info_text += f'Speedup: {len(residuals_zero)/len(residuals_transolver):.2f}x'
            
            axes[0].text(0.02, 0.98, info_text, transform=axes[0].transAxes,
                        verticalalignment='top', fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    else:
        axes[0].text(0.5, 0.5, 'No iteration data available\n(Direct solver used?)',
                    ha='center', va='center', fontsize=12)
        axes[1].text(0.5, 0.5, 'No iteration data available\n(Direct solver used?)',
                    ha='center', va='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'convergence_comparison_case_{case_id}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 创建位移场对比图
    visualize_comparison_original(xy, tri, U_transolver, U_fem_transolver_init, U_ref, 
                                 case_id=case_id, save_dir=save_dir)

def visualize_comparison_original(xy, tri, U_transolver, U_fem, U_ref, 
                                 case_id=0, save_dir="./results"):
    """原始的可视化比较函数"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 计算误差
    error_transolver = U_transolver - U_ref
    error_fem = U_fem - U_ref
    
    # 位移大小
    umag_transolver = np.linalg.norm(U_transolver, axis=1)
    umag_fem = np.linalg.norm(U_fem, axis=1)
    umag_ref = np.linalg.norm(U_ref, axis=1)
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Solution Comparison - Case {case_id}', fontsize=16)
    
    # 第1行: 位移场
    vmin = min(umag_ref.min(), umag_transolver.min(), umag_fem.min())
    vmax = max(umag_ref.max(), umag_transolver.max(), umag_fem.max())
    
    # 参考解
    im0 = axes[0, 0].tricontourf(xy[:, 0], xy[:, 1], tri, umag_ref, 
                                 levels=50, vmin=vmin, vmax=vmax)
    axes[0, 0].set_title('Reference FEM (Direct)')
    axes[0, 0].set_aspect('equal')
    plt.colorbar(im0, ax=axes[0, 0])
    
    # Transolver解
    im1 = axes[0, 1].tricontourf(xy[:, 0], xy[:, 1], tri, umag_transolver,
                                 levels=50, vmin=vmin, vmax=vmax)
    axes[0, 1].set_title('Transolver Prediction')
    axes[0, 1].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # FEM with Transolver初始解
    im2 = axes[0, 2].tricontourf(xy[:, 0], xy[:, 1], tri, umag_fem,
                                 levels=50, vmin=vmin, vmax=vmax)
    axes[0, 2].set_title('FEM (Transolver Initial)')
    axes[0, 2].set_aspect('equal')
    plt.colorbar(im2, ax=axes[0, 2])
    
    # 第2行: 误差
    error_max = max(np.abs(error_transolver).max(), np.abs(error_fem).max())
    
    # Transolver误差
    im3 = axes[1, 0].tricontourf(xy[:, 0], xy[:, 1], tri, 
                                 np.linalg.norm(error_transolver, axis=1),
                                 levels=50, vmin=0, vmax=error_max, cmap='hot_r')
    axes[1, 0].set_title('Error: Transolver - Reference')
    axes[1, 0].set_aspect('equal')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # FEM误差
    im4 = axes[1, 1].tricontourf(xy[:, 0], xy[:, 1], tri,
                                 np.linalg.norm(error_fem, axis=1),
                                 levels=50, vmin=0, vmax=error_max, cmap='hot_r')
    axes[1, 1].set_title('Error: FEM (Transolver Init) - Reference')
    axes[1, 1].set_aspect('equal')
    plt.colorbar(im4, ax=axes[1, 1])
    
    # 误差对比散点图
    error_norm_transolver = np.linalg.norm(error_transolver, axis=1)
    error_norm_fem = np.linalg.norm(error_fem, axis=1)
    
    axes[1, 2].scatter(error_norm_transolver, error_norm_fem, alpha=0.6, s=10)
    max_error = max(error_norm_transolver.max(), error_norm_fem.max())
    axes[1, 2].plot([0, max_error], [0, max_error], 'r--', label='y=x')
    axes[1, 2].set_xlabel('Transolver Error Norm')
    axes[1, 2].set_ylabel('FEM (Transolver Init) Error Norm')
    axes[1, 2].set_title('Error Norm Comparison')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'solution_comparison_case_{case_id}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

# 加载带材料属性的数据集
def load_dataset_with_materials(data_path="dataset_with_materials.npz", n_samples=None):
    """加载已生成的数据集（包含材料属性）"""
    print(f"Loading dataset from {data_path}...")
    data = np.load(data_path, allow_pickle=True)
    
    # 提取数据
    coords = data['coord']
    tris = data['tri']
    disp2Ds = data['disp2D']
    right_edges_list = data['right_edges']
    left_nodes_list = data['left_nodes']
    
    # 检查是否有材料属性
    if 'E_node' in data:
        E_node_list = data['E_node']
        nu_node_list = data['nu_node']
        print("Found material properties in dataset")
    else:
        # 如果没有材料属性，使用默认值
        print("Warning: No material properties found in dataset, using default values")
        E_node_list = [np.ones(coord.shape[0]) * 100.0 for coord in coords]
        nu_node_list = [np.ones(coord.shape[0]) * 0.25 for coord in coords]
    
    # 限制样本数量
    if n_samples is not None:
        n_samples = min(n_samples, len(coords))
        coords = coords[:n_samples]
        tris = tris[:n_samples]
        disp2Ds = disp2Ds[:n_samples]
        right_edges_list = right_edges_list[:n_samples]
        left_nodes_list = left_nodes_list[:n_samples]
        if 'E_node' in data:
            E_node_list = E_node_list[:n_samples]
            nu_node_list = nu_node_list[:n_samples]
    else:
        n_samples = len(coords)
    
    print(f"Loaded {n_samples} samples from dataset")
    
    # 构建测试案例列表
    test_cases = []
    for i in range(n_samples):
        test_cases.append({
            'case_id': i,
            'xy': coords[i],
            'tri': tris[i],
            'left_nodes': left_nodes_list[i],
            'right_edges': right_edges_list[i],
            'n_nodes': coords[i].shape[0],
            'n_elements': tris[i].shape[0],
            'U_ref': disp2Ds[i],  # 参考解
            'E_node': E_node_list[i] if isinstance(E_node_list, list) else E_node_list[i],
            'nu_node': nu_node_list[i] if isinstance(nu_node_list, list) else nu_node_list[i]
        })
    
    # 打印材料统计信息
    all_E = np.concatenate([case['E_node'] for case in test_cases])
    all_nu = np.concatenate([case['nu_node'] for case in test_cases])
    print(f"Material statistics - E: mean={all_E.mean():.2f}, std={all_E.std():.2f}, "
          f"min={all_E.min():.2f}, max={all_E.max():.2f}")
    print(f"Material statistics - nu: mean={all_nu.mean():.4f}, std={all_nu.std():.4f}, "
          f"min={all_nu.min():.4f}, max={all_nu.max():.4f}")
    
    return test_cases

# 使用带材料数据集的主测试函数
def test_transolver_as_initial_with_materials(args):
    """从数据集加载测试案例，测试Transolver作为有限元初始解的效果（支持材料变化）"""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    
    # 1. 加载训练好的Transolver模型（支持材料输入）
    print("Loading Transolver model...")
    model = get_model(args).Model(
        space_dim=2,
        n_layers=args.n_layers,
        n_hidden=args.n_hidden,
        dropout=args.dropout,
        n_head=args.n_heads,
        Time_Input=False,
        mlp_ratio=args.mlp_ratio,
        fun_dim=2,  # 材料属性维度：E和nu
        out_dim=2,
        slice_num=args.slice_num,
        ref=args.ref,
        unified_pos=args.unified_pos
    ).to(device)
    
    # 加载模型权重
    if os.path.exists(args.model_path):
        sd = torch.load(args.model_path, map_location=device)
        
        # 支持不同的模型权重格式
        if isinstance(sd, dict):
            if "state_dict" in sd:
                sd = sd["state_dict"]
            elif "model" in sd:
                sd = sd["model"]
        
        # 移除DDP前缀"module."
        if isinstance(sd, dict) and any(k.startswith("module.") for k in sd.keys()):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        
        model.load_state_dict(sd, strict=False)
        print(f"Model loaded from {args.model_path}")
    else:
        print(f"Warning: Model file {args.model_path} not found. Using random initialization.")
    
    model.eval()
    
    # 2. 加载带材料的数据集
    test_cases = load_dataset_with_materials(args.data_path, args.n_test_cases)
    
    # 3. 对每个测试案例进行求解
    results = []
    packs_for_plot = []

    for case in test_cases:
        print(f"\nProcessing case {case['case_id']} "
              f"(nodes={case['n_nodes']}, elements={case['n_elements']})")
        
        xy = case['xy']
        tri = case['tri']
        left_nodes = case['left_nodes']
        right_edges = case['right_edges']
        U_ref = case['U_ref']  # 从数据集加载的参考解
        E_node = case['E_node']
        nu_node = case['nu_node']
        
        # 打印材料信息
        print(f"  Material: E_mean={E_node.mean():.2f}, nu_mean={nu_node.mean():.4f}")
        
        # 3.1 使用Transolver预测位移场（传入材料属性）
        print("  - Predicting with Transolver (with materials)...")
        U_transolver = transolver_predict_with_materials(
            xy, E_node, nu_node, model, device, 
            Lx=args.Lx, 
            use_soft_dirichlet=args.use_soft_dirichlet
        )
        
        # 3.2 使用Transolver预测作为初始解进行FEM迭代求解（考虑材料变化）
        print("  - Solving with FEM using Transolver as initial guess (with materials)...")
        # 将Transolver预测转换为初始向量
        initial_u = U_transolver.reshape(-1)
        
        U_fem_transolver_init, iterations_transolver, residual_transolver, residuals_transolver = fem_solve_with_materials(
            xy, tri, right_edges, left_nodes,
            E_nodes=E_node,
            nu_nodes=nu_node,
            traction=(args.tx, args.ty),
            method=args.iter_method,
            initial_u=initial_u,
            tol=args.tol,
            maxiter=args.maxiter
        )
        
        # 3.3 使用零初始解进行FEM迭代求解（对比）
        print("  - Solving with FEM using zero initial guess (baseline)...")
        U_fem_zero_init, iterations_zero, residual_zero, residuals_zero = fem_solve_with_materials(
            xy, tri, right_edges, left_nodes,
            E_nodes=E_node,
            nu_nodes=nu_node,
            traction=(args.tx, args.ty),
            method=args.iter_method,
            initial_u=None,
            tol=args.tol,
            maxiter=args.maxiter
        )
        
        # 3.4 计算误差（与数据集中的参考解比较）
        errors_transolver = compute_errors(U_transolver, U_ref)
        errors_fem_transolver = compute_errors(U_fem_transolver_init, U_ref)
        errors_fem_zero = compute_errors(U_fem_zero_init, U_ref)
        
        # 3.5 记录结果
        case_result = {
            'case_id': case['case_id'],
            'n_nodes': case['n_nodes'],
            'n_elements': case['n_elements'],
            'E_mean': float(E_node.mean()),
            'nu_mean': float(nu_node.mean()),
            'iterations': {
                'transolver_init': iterations_transolver,
                'zero_init': iterations_zero
            },
            'residuals': {
                'transolver_init': residual_transolver,
                'transolver_init_residuals': residuals_transolver,
                'zero_init': residual_zero,
                'zero_init_residuals': residuals_zero
            },
            'errors': {
                'transolver_raw': errors_transolver,
                'fem_transolver_init': errors_fem_transolver,
                'fem_zero_init': errors_fem_zero
            }
        }
        
        results.append(case_result)
        
        print(f"    Iterations: Transolver init={iterations_transolver}, "
              f"Zero init={iterations_zero}")
        print(f"    Transolver raw error L2: {errors_transolver['rel_l2_u']:.2e}")
        print(f"    FEM (Transolver init) error L2: {errors_fem_transolver['rel_l2_u']:.2e}")
        print(f"    FEM (Zero init) error L2: {errors_fem_zero['rel_l2_u']:.2e}")
        
        # 3.6 可视化（可选）
        if args.visualize and case['case_id'] < args.max_visualize:
            visualize_convergence_comparison(
                xy, tri, U_transolver, U_fem_transolver_init, U_fem_zero_init, U_ref,
                residuals_transolver, residuals_zero,
                case_id=case['case_id'],
                save_dir=args.out_dir, args=args
            )

        packs_for_plot.append({
            "xy": xy,
            "tri": tri,
            "U_ref": U_ref,
            "U_trans": U_transolver,
            "U_fem": U_fem_transolver_init,
            "E_node": E_node,    # 添加弹性模量
            "nu_node": nu_node,  # 添加泊松比
        })
    # 循环结束后一次性画 5行N列
    plot_5rowN_cloudmaps(
        packs_for_plot[:12],  # 只画前10个案例
        save_path=os.path.join(args.out_dir, "5rowN_cloudmaps_materials.png"),
        levels=64,
        cmap_E="viridis",      # 弹性模量颜色图
        cmap_nu="plasma",      # 泊松比颜色图
        ref_field="umag",      # 参考位移场显示位移大小
        err_field="norm",      # 误差显示整体误差
        add_ref_colorbar=True, # 给参考位移场加colorbar
        add_material_colorbar=True, # 给材料行加colorbar
    )

    # 4. 汇总统计结果
    print("\n" + "="*80)
    print("SUMMARY STATISTICS (WITH MATERIAL VARIATIONS)")
    print("="*80)
    
    # 计算平均值
    avg_iter_transolver = np.mean([r['iterations']['transolver_init'] for r in results])
    avg_iter_zero = np.mean([r['iterations']['zero_init'] for r in results])
    
    avg_error_transolver = np.mean([r['errors']['transolver_raw']['l2_norm'] for r in results])
    avg_error_fem_transolver = np.mean([r['errors']['fem_transolver_init']['l2_norm'] for r in results])
    avg_error_fem_zero = np.mean([r['errors']['fem_zero_init']['l2_norm'] for r in results])
    
    avg_E = np.mean([r['E_mean'] for r in results])
    avg_nu = np.mean([r['nu_mean'] for r in results])
    
    print(f"\nMaterial statistics:")
    print(f"  Average E: {avg_E:.2f}")
    print(f"  Average ν: {avg_nu:.4f}")
    
    print(f"\nAverage iterations:")
    print(f"  With Transolver initial guess: {avg_iter_transolver:.1f}")
    print(f"  With zero initial guess: {avg_iter_zero:.1f}")
    if avg_iter_transolver > 0:
        print(f"  Speedup: {avg_iter_zero/avg_iter_transolver:.2f}x")
    else:
        print(f"  Speedup: N/A (transolver init converged in 0 iterations)")
    
    print(f"\nAverage L2 errors:")
    print(f"  Transolver raw prediction: {avg_error_transolver:.2e}")
    print(f"  FEM with Transolver initial: {avg_error_fem_transolver:.2e}")
    print(f"  FEM with zero initial: {avg_error_fem_zero:.2e}")
    
    if avg_iter_zero > 0:
        print(f"\nIteration reduction: {((avg_iter_zero - avg_iter_transolver) / avg_iter_zero * 100):.1f}%")
    
    # 5. 保存结果
    save_results(results, args)
    
    # 6. 绘制统计图表
    plot_statistics(results, args)

def save_results(results, args):
    """保存结果到文件"""
    import json
    import pandas as pd
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 保存为JSON
    with open(os.path.join(args.out_dir, 'results_with_materials.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # 保存为CSV
    data_for_csv = []
    for r in results:
        data_for_csv.append({
            'case_id': r['case_id'],
            'n_nodes': r['n_nodes'],
            'n_elements': r['n_elements'],
            'E_mean': r['E_mean'],
            'nu_mean': r['nu_mean'],
            'iter_transolver_init': r['iterations']['transolver_init'],
            'iter_zero_init': r['iterations']['zero_init'],
            'residual_transolver_init': r['residuals']['transolver_init'],
            'residual_zero_init': r['residuals']['zero_init'],
            'error_transolver_raw_l2': r['errors']['transolver_raw']['l2_norm'],
            'error_fem_transolver_l2': r['errors']['fem_transolver_init']['l2_norm'],
            'error_fem_zero_l2': r['errors']['fem_zero_init']['l2_norm'],
            'error_transolver_raw_rel_u': r['errors']['transolver_raw']['rel_l2_u'],
            'error_transolver_raw_rel_v': r['errors']['transolver_raw']['rel_l2_v'],
        })
    
    df = pd.DataFrame(data_for_csv)
    df.to_csv(os.path.join(args.out_dir, 'results_with_materials.csv'), index=False)
    
    print(f"\nResults saved to {args.out_dir}/")

def plot_statistics(results, args):
    """绘制统计图表，包括收敛曲线汇总"""
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 提取数据
    case_ids = [r['case_id'] for r in results]
    iter_transolver = [r['iterations']['transolver_init'] for r in results]
    iter_zero = [r['iterations']['zero_init'] for r in results]
    
    error_transolver = [r['errors']['transolver_raw']['l2_norm'] for r in results]
    error_fem_transolver = [r['errors']['fem_transolver_init']['l2_norm'] for r in results]
    
    E_means = [r['E_mean'] for r in results]
    nu_means = [r['nu_mean'] for r in results]
    
    # 1. 迭代次数对比图
    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    
    # 迭代次数柱状图
    x = np.arange(len(case_ids))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, iter_zero, width, label='Zero Initial', alpha=0.8)
    axes[0, 0].bar(x + width/2, iter_transolver, width, label='Transolver Initial', alpha=0.8)
    axes[0, 0].set_xlabel('Case ID')
    axes[0, 0].set_ylabel('Iterations')
    axes[0, 0].set_title('Iteration Count Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([f'{i}' for i in case_ids])
    
    # 迭代次数散点图
    axes[0, 1].scatter(iter_zero, iter_transolver, alpha=0.6, s=50)
    max_iter = max(max(iter_zero), max(iter_transolver))
    axes[0, 1].plot([0, max_iter], [0, max_iter], 'r--', label='y=x')
    axes[0, 1].set_xlabel('Iterations (Zero Initial)')
    axes[0, 1].set_ylabel('Iterations (Transolver Initial)')
    axes[0, 1].set_title('Iteration Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_aspect('equal')
    
    # 2. 材料属性分布
    # E分布
    axes[1, 0].hist(E_means, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[1, 0].axvline(np.mean(E_means), color='r', linestyle='--', 
                      label=f'Mean: {np.mean(E_means):.2f}')
    axes[1, 0].set_xlabel('Elastic Modulus (E)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of E (Case Means)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # nu分布
    axes[1, 1].hist(nu_means, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
    axes[1, 1].axvline(np.mean(nu_means), color='r', linestyle='--', 
                      label=f'Mean: {np.mean(nu_means):.4f}')
    axes[1, 1].set_xlabel('Poisson Ratio (ν)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of ν (Case Means)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 3. 收敛曲线汇总图（所有案例）
    # 收集所有残差序列
    all_residuals_transolver = []
    all_residuals_zero = []
    
    for r in results:
        if 'residuals' in r:
            residuals_transolver = r['residuals'].get('transolver_init_residuals', [])
            residuals_zero = r['residuals'].get('zero_init_residuals', [])
            
            if residuals_transolver and residuals_zero:
                all_residuals_transolver.append(residuals_transolver)
                all_residuals_zero.append(residuals_zero)
    
    # 绘制收敛曲线汇总
    if all_residuals_transolver and all_residuals_zero:
        # 找到最大迭代次数
        max_len_transolver = max(len(res) for res in all_residuals_transolver)
        max_len_zero = max(len(res) for res in all_residuals_zero)
        max_len = max(max_len_transolver, max_len_zero)
        
        # 创建横坐标
        x_transolver = []
        x_zero = []
        residuals_avg_transolver = []
        residuals_avg_zero = []
        residuals_std_transolver = []
        residuals_std_zero = []
        
        # 对于每个迭代步，计算平均残差
        for i in range(1, max_len + 1):
            # 收集所有案例在第i次迭代时的残差（如果存在）
            res_transolver = []
            res_zero = []
            
            for res_t, res_z in zip(all_residuals_transolver, all_residuals_zero):
                if i <= len(res_t):
                    res_transolver.append(res_t[i-1])
                if i <= len(res_z):
                    res_zero.append(res_z[i-1])
            
            if res_transolver:
                residuals_avg_transolver.append(np.mean(res_transolver))
                residuals_std_transolver.append(np.std(res_transolver))
                x_transolver.append(i)
            
            if res_zero:
                residuals_avg_zero.append(np.mean(res_zero))
                residuals_std_zero.append(np.std(res_zero))
                x_zero.append(i)
        
        # 绘制平均收敛曲线
        axes[2, 0].plot(x_transolver, residuals_avg_transolver, 'b-', linewidth=2, 
                       label='Transolver Initial (Avg)')
        axes[2, 0].fill_between(x_transolver, 
                               np.array(residuals_avg_transolver) - np.array(residuals_std_transolver),
                               np.array(residuals_avg_transolver) + np.array(residuals_std_transolver),
                               alpha=0.2, color='blue')
        
        axes[2, 0].plot(x_zero, residuals_avg_zero, 'r-', linewidth=2,
                       label='Zero Initial (Avg)')
        axes[2, 0].fill_between(x_zero,
                               np.array(residuals_avg_zero) - np.array(residuals_std_zero),
                               np.array(residuals_avg_zero) + np.array(residuals_std_zero),
                               alpha=0.2, color='red')
        
        axes[2, 0].axhline(y=args.tol, color='k', linestyle='--', alpha=0.5, 
                          label=f'Tolerance ({args.tol})')
        axes[2, 0].set_xlabel('Iteration')
        axes[2, 0].set_ylabel('Residual Norm')
        axes[2, 0].set_title('Average Convergence Curves (All Cases)')
        axes[2, 0].set_yscale('log')
        axes[2, 0].grid(True, alpha=0.3)
        axes[2, 0].legend()
        
        # 绘制单个案例的收敛曲线（前几个）
        axes[2, 1].set_title('Individual Convergence Curves (First 3 Cases)')
        
        for i, r in enumerate(results[:3]):  # 只绘制前3个案例
            if 'residuals' in r:
                residuals_transolver = r['residuals'].get('transolver_init_residuals', [])
                residuals_zero = r['residuals'].get('zero_init_residuals', [])
                
                if residuals_transolver and residuals_zero:
                    iterations_t = range(1, len(residuals_transolver) + 1)
                    iterations_z = range(1, len(residuals_zero) + 1)
                    
                    axes[2, 1].semilogy(iterations_t, residuals_transolver, 
                                       color=plt.cm.tab10(i), linestyle='-', 
                                       alpha=0.7, label=f'Case {r["case_id"]} Transolver')
                    axes[2, 1].semilogy(iterations_z, residuals_zero,
                                       color=plt.cm.tab10(i), linestyle='--',
                                       alpha=0.7, label=f'Case {r["case_id"]} Zero')
        
        axes[2, 1].axhline(y=args.tol, color='k', linestyle='--', alpha=0.5)
        axes[2, 1].set_xlabel('Iteration')
        axes[2, 1].set_ylabel('Residual Norm (log scale)')
        axes[2, 1].grid(True, alpha=0.3)
        axes[2, 1].legend(loc='upper right', fontsize=8)
    else:
        axes[2, 0].text(0.5, 0.5, 'No convergence data available', 
                       ha='center', va='center', fontsize=12)
        axes[2, 0].set_title('Average Convergence Curves')
        
        axes[2, 1].text(0.5, 0.5, 'No convergence data available', 
                       ha='center', va='center', fontsize=12)
        axes[2, 1].set_title('Individual Convergence Curves')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'statistics_summary_with_materials.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 误差对比图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 误差对比散点图
    axes[0].scatter(error_transolver, error_fem_transolver, alpha=0.6, s=50)
    max_error = max(max(error_transolver), max(error_fem_transolver))
    axes[0].plot([0, max_error], [0, max_error], 'r--', label='y=x')
    axes[0].set_xlabel('Transolver Raw Error (L2)')
    axes[0].set_ylabel('FEM with Transolver Init Error (L2)')
    axes[0].set_title('Error Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_aspect('equal')
    
    # 材料属性与迭代次数的关系
    axes[1].scatter(E_means, iter_transolver, alpha=0.6, s=50, label='Transolver Init')
    axes[1].scatter(E_means, iter_zero, alpha=0.6, s=50, label='Zero Init')
    axes[1].set_xlabel('Elastic Modulus (E)')
    axes[1].set_ylabel('Iterations')
    axes[1].set_title('E vs Iterations')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].scatter(nu_means, iter_transolver, alpha=0.6, s=50, label='Transolver Init')
    axes[2].scatter(nu_means, iter_zero, alpha=0.6, s=50, label='Zero Init')
    axes[2].set_xlabel('Poisson Ratio (ν)')
    axes[2].set_ylabel('Iterations')
    axes[2].set_title('ν vs Iterations')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'error_and_material_analysis.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser("Compare Transolver as FEM initial solution with material variations")
    
    # 数据集参数
    parser.add_argument("--data_path", type=str, default="./data/elasticity/dataset_geometry_materials.npz", 
                       help="Path to dataset with materials (.npz)")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, default="./results_pino_transolver_materials/model_epoch223.pt", 
                       help="Path to trained Transolver model (with materials)") 
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh", 
                       help="Model type")
    
    # 材料参数（如果数据集不包含材料，使用这些默认值）
    parser.add_argument("--default_E", type=float, default=100.0,
                       help="Default elastic modulus if not in dataset")
    parser.add_argument("--default_nu", type=float, default=0.25,
                       help="Default Poisson ratio if not in dataset")
    parser.add_argument("--mode", type=str, default="plane_stress", 
                       choices=["plane_stress", "plane_strain"])
    
    # 载荷参数
    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)
    
    # 求解参数
    parser.add_argument("--iter_method", type=str, default="cg", 
                       choices=["direct", "cg", "gmres", "pcg"])
    parser.add_argument("--tol", type=float, default=1e-6,
                       help="Tolerance for iterative solver")
    parser.add_argument("--maxiter", type=int, default=5000)
    
    # 测试参数
    parser.add_argument("--n_test_cases", type=int, default=100,
                       help="Number of test cases to use from dataset")
    parser.add_argument("--max_visualize", type=int, default=3,
                       help="Maximum number of cases to visualize")
    
    # 输出参数
    parser.add_argument("--out_dir", type=str, default="./results_transolver_init_materials")
    parser.add_argument("--visualize", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    
    # Transolver参数（需要与训练时一致）
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)
    
    # 几何参数（用于Transolver的软边界条件，应与数据集一致）
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    args.visualize = bool(args.visualize)
    
    test_transolver_as_initial_with_materials(args)

if __name__ == "__main__":
    main()