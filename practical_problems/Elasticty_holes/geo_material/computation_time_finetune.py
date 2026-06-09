# fem_transolver_init_compare_materials_time.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve, cg, gmres
from scipy.sparse import coo_matrix, csr_matrix
import os
import argparse
import time
import pandas as pd
from tqdm import tqdm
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
    """
    N = len(cases_pack)
    if N == 0:
        print("[plot_5rowN_cloudmaps] empty cases_pack")
        return

    # 1) 统计全局范围
    all_E, all_nu, all_err = [], [], []
    
    for d in cases_pack:
        U_ref = d["U_ref"]
        U_t   = d["U_trans"]
        U_fem = d["U_fem"]
        
        if "E_node" in d:
            all_E.append(d["E_node"])
        if "nu_node" in d:
            all_nu.append(d["nu_node"])
        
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

    # 计算范围
    if all_E:
        all_E = np.concatenate(all_E, axis=0)
        vmin_E, vmax_E = float(np.min(all_E)), float(np.max(all_E))
    else:
        vmin_E, vmax_E = 0.0, 1.0
    norm_E = Normalize(vmin=vmin_E, vmax=vmax_E)
    
    if all_nu:
        all_nu = np.concatenate(all_nu, axis=0)
        vmin_nu, vmax_nu = float(np.min(all_nu)), float(np.max(all_nu))
    else:
        vmin_nu, vmax_nu = 0.0, 1.0
    norm_nu = Normalize(vmin=vmin_nu, vmax=vmax_nu)
    
    all_err = np.concatenate(all_err, axis=0)
    vmin_err, vmax_err = 0.0, float(np.max(all_err)) if all_err.size > 0 else 1.0
    if vmax_err <= 0:
        vmax_err = 1.0
    norm_err = Normalize(vmin=vmin_err, vmax=vmax_err)

    # 2) 创建子图
    col_w = 2.4
    fig_w = max(6.0, col_w * N)
    fig_h = 11.0
    fig, axes = plt.subplots(5, N, figsize=(fig_w, fig_h), squeeze=False)

    n_cbars = 3
    if add_ref_colorbar:
        n_cbars += 1
    
    right_margin = 1.0 - (n_cbars * cbar_width + (n_cbars - 1) * cbar_pad + 0.01)
    plt.subplots_adjust(left=0.0, right=right_margin, top=1.0, bottom=0.0,
                        wspace=0.02, hspace=0.02)

    last_im_ref = last_im_E = last_im_nu = None

    # 3) 逐列绘制
    for j, d in enumerate(cases_pack):
        xy, tri = d["xy"], d["tri"]
        U_ref, U_t, U_fem = d["U_ref"], d["U_trans"], d["U_fem"]
        E_node, nu_node = d.get("E_node"), d.get("nu_node")

        # row1: 弹性模量E
        if E_node is not None:
            ax0 = axes[0, j]
            last_im_E = ax0.tricontourf(xy[:, 0], xy[:, 1], tri, E_node,
                                        levels=levels, cmap=cmap_E, norm=norm_E)
            ax0.set_axis_off()
            ax0.set_aspect("equal", adjustable="box")
        else:
            axes[0, j].set_axis_off()

        # row2: 泊松比ν
        if nu_node is not None:
            ax1 = axes[1, j]
            last_im_nu = ax1.tricontourf(xy[:, 0], xy[:, 1], tri, nu_node,
                                        levels=levels, cmap=cmap_nu, norm=norm_nu)
            ax1.set_axis_off()
            ax1.set_aspect("equal", adjustable="box")
        else:
            axes[1, j].set_axis_off()

        # row3: reference位移场
        val_ref = U_ref[:, 0] if ref_field == "u" else U_ref[:, 1] if ref_field == "v" else np.linalg.norm(U_ref, axis=1)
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

    # 4) colorbar
    x_positions = []
    current_x = right_margin + cbar_pad
    for i in range(n_cbars):
        x_positions.append(current_x)
        current_x += cbar_width + cbar_pad
    
    cbar_index = 0
    
    if add_material_colorbar and last_im_E is not None:
        bbox_row1 = axes[0, 0].get_position()
        y0, y1, h = bbox_row1.y0, bbox_row1.y1, y1 - y0
        cax_E = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_E = ScalarMappable(norm=norm_E, cmap=plt.get_cmap(cmap_E))
        sm_E.set_array([])
        fig.colorbar(sm_E, cax=cax_E).ax.tick_params(length=0)
        cbar_index += 1
    
    if add_material_colorbar and last_im_nu is not None:
        bbox_row2 = axes[1, 0].get_position()
        y0, y1, h = bbox_row2.y0, bbox_row2.y1, y1 - y0
        cax_nu = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        sm_nu = ScalarMappable(norm=norm_nu, cmap=plt.get_cmap(cmap_nu))
        sm_nu.set_array([])
        fig.colorbar(sm_nu, cax=cax_nu).ax.tick_params(length=0)
        cbar_index += 1
    
    if add_ref_colorbar and last_im_ref is not None:
        bbox_row3 = axes[2, 0].get_position()
        y0, y1, h = bbox_row3.y0, bbox_row3.y1, y1 - y0
        cax_ref = fig.add_axes([x_positions[cbar_index], y0, cbar_width, h])
        fig.colorbar(last_im_ref, cax=cax_ref).ax.tick_params(length=0)
        cbar_index += 1
    
    bbox_row4, bbox_row5 = axes[3, 0].get_position(), axes[4, 0].get_position()
    y0_err, y1_err, h_err = bbox_row5.y0, bbox_row4.y1, y1_err - y0_err
    cax_err = fig.add_axes([x_positions[cbar_index], y0_err, cbar_width, h_err])

    sm_err = ScalarMappable(norm=norm_err, cmap=plt.get_cmap(cmap_err))
    sm_err.set_array([])
    fig.colorbar(sm_err, cax=cax_err).ax.tick_params(length=0)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[plot_5rowN_cloudmaps] saved: {save_path}")

# 时间测量装饰器
def time_measurement(func):
    """测量函数执行时间的装饰器"""
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        return result, execution_time
    return wrapper

# 用于Transolver预测的函数（带材料输入）
@time_measurement
def transolver_predict_with_materials(xy, E_node, nu_node, model, device, Lx=5.0, use_soft_dirichlet=True):
    """使用Transolver模型预测位移场（考虑材料变化）"""
    with torch.no_grad():
        xy_tensor = torch.tensor(xy, device=device, dtype=torch.float32).unsqueeze(0)
        
        # 将材料属性作为函数输入
        fun_tensor = torch.stack([
            torch.tensor(E_node, device=device, dtype=torch.float32),
            torch.tensor(nu_node, device=device, dtype=torch.float32)
        ], dim=1).unsqueeze(0)
        
        uv_raw = model(xy_tensor, fun_tensor)
        
        if uv_raw.dim() == 3:
            uv_raw = uv_raw[0]
        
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
@time_measurement
def fem_solve_with_materials(xy, tri, right_edges, left_nodes, 
                             E_nodes, nu_nodes,
                             traction=(1.0, 0.0), thickness=1.0,
                             method='direct', initial_u=None, tol=1e-8, maxiter=1000):
    """
    有限元求解，支持材料变化
    """
    nnode, ndof, nelem = xy.shape[0], 2 * xy.shape[0], tri.shape[0]
    
    # 计算单元的平均材料属性
    E_elem = np.array([np.mean([E_nodes[n] for n in elem]) for elem in tri])
    nu_elem = np.array([np.mean([nu_nodes[n] for n in elem]) for elem in tri])
    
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
        u = spsolve(Kbc, fbc)
        iterations, residual, residuals = 0, 0.0, []
        
    elif method in ['cg', 'gmres', 'pcg']:
        initial_u = np.zeros(ndof) if initial_u is None else initial_u.copy()
        
        for dof in fixed_dofs:
            initial_u[dof] = 0.0
            
        info = {'iterations': 0, 'residuals': []}
        
        def callback(xk):
            info['iterations'] += 1
            r = fbc - Kbc.dot(xk)
            info['residuals'].append(np.max(np.abs(r)))
        
        if method == 'cg':
            u, info_code = cg(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter, callback=callback)
        elif method == 'pcg':
            A = Kbc.tocsc()
            shift = 1e-10
            A = A + shift * identity(A.shape[0], format="csc", dtype=A.dtype)
            ilu = spilu(A, drop_tol=1e-4, fill_factor=10)
            M = LinearOperator(A.shape, matvec=ilu.solve, dtype=A.dtype)
            u, info_code = cg(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter, M=M, callback=callback)
        elif method == 'gmres':
            u, info_code = gmres(Kbc, fbc, x0=initial_u, atol=tol, maxiter=maxiter,
                               callback=callback, restart=min(100, maxiter))
        
        iterations, residuals = info['iterations'], info['residuals']
        residual = residuals[-1] if residuals else 0.0
            
        if info_code != 0:
            print(f"Warning: {method} did not converge, info={info_code}")
            
    else:
        raise ValueError(f"Unknown method: {method}")
    
    U = u.reshape(-1, 2)
    return U, iterations, residual, residuals

# 支持材料变化的刚度矩阵组装函数
def assemble_K_T3_with_materials(xy, tri, E_elem, nu_elem, thickness=1.0, plane_stress=True):
    nnode, ndof = xy.shape[0], 2 * xy.shape[0]
    I, J, V = [], [], []
    
    for e, nodes in enumerate(tri):
        xe = xy[nodes, :]
        E, nu = E_elem[e], nu_elem[e]
        
        Ke = element_stiffness_T3(xe, E, nu, thickness, plane_stress)
        
        dofs = np.zeros(6, dtype=int)
        for i in range(3):
            dofs[2*i], dofs[2*i+1] = 2 * nodes[i], 2 * nodes[i] + 1
        
        for i in range(6):
            for j in range(6):
                I.append(dofs[i])
                J.append(dofs[j])
                V.append(Ke[i, j])
    
    return coo_matrix((V, (I, J)), shape=(ndof, ndof)).tocsr()

def element_stiffness_T3(xe, E, nu, thickness=1.0, plane_stress=True):
    x1, y1, x2, y2, x3, y3 = xe[0, 0], xe[0, 1], xe[1, 0], xe[1, 1], xe[2, 0], xe[2, 1]
    A = 0.5 * abs((x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1))
    
    b, c = np.array([y2 - y3, y3 - y1, y1 - y2]), np.array([x3 - x2, x1 - x3, x2 - x1])
    
    B = np.zeros((3, 6))
    for i in range(3):
        B[0, 2*i], B[1, 2*i+1], B[2, 2*i], B[2, 2*i+1] = b[i]/(2*A), c[i]/(2*A), c[i]/(2*A), b[i]/(2*A)
    
    if plane_stress:
        D = E/(1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu)/2]])
    else:
        D = E/((1 + nu)*(1 - 2*nu)) * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2*nu)/2]])
    
    return thickness * A * B.T @ D @ B

# 计算误差指标
def compute_errors(U_pred, U_ref):
    diff = U_pred - U_ref
    l2_u = np.sqrt(np.mean(diff[:, 0]**2))
    l2_v = np.sqrt(np.mean(diff[:, 1]**2))
    
    ref_l2_u = np.sqrt(np.mean(U_ref[:, 0]**2)) 
    ref_l2_v = np.sqrt(np.mean(U_ref[:, 1]**2))
    
    rel_l2_u = l2_u / (ref_l2_u + 1e-12)
    rel_l2_v = l2_v / (ref_l2_v + 1e-12)
    
    diff_norm = np.linalg.norm(diff, axis=1)
    linf = np.max(diff_norm)
    
    return {
        'rel_l2_u': rel_l2_u,
        'rel_l2_v': rel_l2_v,
        'linf': linf,
        'l2_norm': np.sqrt(np.mean(diff_norm**2))
    }

# 加载带材料属性的数据集
def load_dataset_with_materials(data_path="dataset_with_materials.npz", n_samples=None):
    print(f"Loading dataset from {data_path}...")
    data = np.load(data_path, allow_pickle=True)
    
    coords, tris, disp2Ds = data['coord'], data['tri'], data['disp2D']
    right_edges_list, left_nodes_list = data['right_edges'], data['left_nodes']
    
    if 'E_node' in data:
        E_node_list, nu_node_list = data['E_node'], data['nu_node']
        print("Found material properties in dataset")
    else:
        print("Warning: No material properties found in dataset, using default values")
        E_node_list = [np.ones(coord.shape[0]) * 100.0 for coord in coords]
        nu_node_list = [np.ones(coord.shape[0]) * 0.25 for coord in coords]
    
    if n_samples is not None:
        n_samples = min(n_samples, len(coords))
        indices = slice(n_samples)
        coords, tris, disp2Ds = coords[indices], tris[indices], disp2Ds[indices]
        right_edges_list, left_nodes_list = right_edges_list[indices], left_nodes_list[indices]
        if 'E_node' in data:
            E_node_list, nu_node_list = E_node_list[indices], nu_node_list[indices]
    else:
        n_samples = len(coords)
    
    print(f"Loaded {n_samples} samples from dataset")
    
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
            'U_ref': disp2Ds[i],
            'E_node': E_node_list[i] if isinstance(E_node_list, list) else E_node_list[i],
            'nu_node': nu_node_list[i] if isinstance(nu_node_list, list) else nu_node_list[i]
        })
    
    # 打印材料统计信息
    all_E = np.concatenate([case['E_node'] for case in test_cases])
    all_nu = np.concatenate([case['nu_node'] for case in test_cases])
    print(f"Material statistics - E: mean={all_E.mean():.2f}, std={all_E.std():.2f}, min={all_E.min():.2f}, max={all_E.max():.2f}")
    print(f"Material statistics - nu: mean={all_nu.mean():.4f}, std={all_nu.std():.4f}, min={all_nu.min():.4f}, max={all_nu.max():.4f}")
    
    return test_cases

# 时间对比主函数
def compare_solution_times_with_materials(args):
    """对比不同求解方法的时间（带材料变化）"""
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
    
    if os.path.exists(args.model_path):
        sd = torch.load(args.model_path, map_location=device)
        
        if isinstance(sd, dict):
            if "state_dict" in sd:
                sd = sd["state_dict"]
            elif "model" in sd:
                sd = sd["model"]
        
        if isinstance(sd, dict) and any(k.startswith("module.") for k in sd.keys()):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        
        model.load_state_dict(sd, strict=False)
        print(f"Model loaded from {args.model_path}")
    else:
        print(f"Warning: Model file {args.model_path} not found. Using random initialization.")
    
    model.eval()
    
    # 2. 加载带材料的数据集
    test_cases = load_dataset_with_materials(args.data_path, args.n_test_cases)
    
    # 3. 对每个测试案例进行时间测量
    results = []
    
    for case in tqdm(test_cases, desc="Processing cases"):
        xy, tri = case['xy'], case['tri']
        left_nodes, right_edges = case['left_nodes'], case['right_edges']
        U_ref, E_node, nu_node = case['U_ref'], case['E_node'], case['nu_node']
        n_nodes = case['n_nodes']
        
        case_result = {
            'case_id': case['case_id'],
            'n_nodes': n_nodes,
            'n_elements': case['n_elements'],
            'E_mean': float(E_node.mean()),
            'nu_mean': float(nu_node.mean())
        }
        
        # 预热GPU
        if not args.cpu and torch.cuda.is_available():
            with torch.no_grad():
                xy_tensor = torch.tensor(xy, device=device, dtype=torch.float32).unsqueeze(0)
                fun_tensor = torch.stack([
                    torch.tensor(E_node, device=device, dtype=torch.float32),
                    torch.tensor(nu_node, device=device, dtype=torch.float32)
                ], dim=1).unsqueeze(0)
                _ = model(xy_tensor, fun_tensor)
        
        # 3.1 Transolver预测时间
        print(f"\nCase {case['case_id']}: Measuring Transolver prediction time...")
        transolver_times = []
        
        for _ in range(args.num_runs):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            U_transolver, exec_time = transolver_predict_with_materials(
                xy, E_node, nu_node, model, device, 
                Lx=args.Lx, 
                use_soft_dirichlet=args.use_soft_dirichlet
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            transolver_times.append(exec_time)
        
        case_result['transolver_time_mean'] = np.mean(transolver_times)
        case_result['transolver_time_std'] = np.std(transolver_times)
        case_result['transolver_time_min'] = np.min(transolver_times)
        case_result['transolver_time_max'] = np.max(transolver_times)
        
        # 计算Transolver误差
        errors_transolver = compute_errors(U_transolver, U_ref)
        case_result['transolver_error_l2'] = errors_transolver['l2_norm']
        
        # 3.2 FEM直接求解时间
        if 'direct' in args.fem_methods:
            print(f"Case {case['case_id']}: Measuring FEM direct solver time...")
            direct_times = []
            
            for _ in range(args.num_runs):
                start_time = time.perf_counter()
                
                (U_fem_direct, _, _, _), exec_time = fem_solve_with_materials(
                    xy, tri, right_edges, left_nodes,
                    E_nodes=E_node,
                    nu_nodes=nu_node,
                    traction=(args.tx, args.ty),
                    method='direct'
                )
                
                end_time = time.perf_counter()
                direct_times.append(end_time - start_time)
            
            case_result['fem_direct_time_mean'] = np.mean(direct_times)
            case_result['fem_direct_time_std'] = np.std(direct_times)
            case_result['fem_direct_time_min'] = np.min(direct_times)
            case_result['fem_direct_time_max'] = np.max(direct_times)
            
            # 计算FEM直接求解误差
            errors_fem_direct = compute_errors(U_fem_direct, U_ref)
            case_result['fem_direct_error_l2'] = errors_fem_direct['l2_norm']
        
        # 3.3 FEM迭代求解时间（零初始解）
        if any(method in args.fem_methods for method in ['cg', 'gmres', 'pcg']):
            for method in ['cg', 'gmres', 'pcg']:
                if method in args.fem_methods:
                    print(f"Case {case['case_id']}: Measuring FEM {method} (zero init) time...")
                    zero_times = []
                    zero_iterations = []
                    
                    for _ in range(args.num_runs):
                        start_time = time.perf_counter()
                        
                        (U_fem_zero, iterations, _, _), exec_time = fem_solve_with_materials(
                            xy, tri, right_edges, left_nodes,
                            E_nodes=E_node,
                            nu_nodes=nu_node,
                            traction=(args.tx, args.ty),
                            method=method,
                            initial_u=None,
                            tol=args.tol,
                            maxiter=args.maxiter
                        )
                        
                        end_time = time.perf_counter()
                        zero_times.append(end_time - start_time)
                        zero_iterations.append(iterations)
                    
                    case_result[f'fem_{method}_zero_time_mean'] = np.mean(zero_times)
                    case_result[f'fem_{method}_zero_time_std'] = np.std(zero_times)
                    case_result[f'fem_{method}_zero_time_min'] = np.min(zero_times)
                    case_result[f'fem_{method}_zero_time_max'] = np.max(zero_times)
                    case_result[f'fem_{method}_zero_iter_mean'] = np.mean(zero_iterations)
                    
                    # 计算误差
                    errors_fem_zero = compute_errors(U_fem_zero, U_ref)
                    case_result[f'fem_{method}_zero_error_l2'] = errors_fem_zero['l2_norm']
        
        # 3.4 FEM迭代求解时间（Transolver初始解）
        if any(method in args.fem_methods for method in ['cg', 'gmres', 'pcg']):
            for method in ['cg', 'gmres', 'pcg']:
                if method in args.fem_methods:
                    print(f"Case {case['case_id']}: Measuring FEM {method} (transolver init) time...")
                    
                    # 获取Transolver预测作为初始解
                    U_transolver, _ = transolver_predict_with_materials(
                        xy, E_node, nu_node, model, device, 
                        Lx=args.Lx, 
                        use_soft_dirichlet=args.use_soft_dirichlet
                    )
                    initial_u = U_transolver.reshape(-1)
                    
                    transolver_init_times = []
                    transolver_init_iterations = []
                    
                    for _ in range(args.num_runs):
                        start_time = time.perf_counter()
                        
                        (U_fem_transolver, iterations, _, _), exec_time = fem_solve_with_materials(
                            xy, tri, right_edges, left_nodes,
                            E_nodes=E_node,
                            nu_nodes=nu_node,
                            traction=(args.tx, args.ty),
                            method=method,
                            initial_u=initial_u.copy(),
                            tol=args.tol,
                            maxiter=args.maxiter
                        )
                        
                        end_time = time.perf_counter()
                        transolver_init_times.append(end_time - start_time)
                        transolver_init_iterations.append(iterations)
                    
                    case_result[f'fem_{method}_transolver_time_mean'] = np.mean(transolver_init_times)
                    case_result[f'fem_{method}_transolver_time_std'] = np.std(transolver_init_times)
                    case_result[f'fem_{method}_transolver_time_min'] = np.min(transolver_init_times)
                    case_result[f'fem_{method}_transolver_time_max'] = np.max(transolver_init_times)
                    case_result[f'fem_{method}_transolver_iter_mean'] = np.mean(transolver_init_iterations)
                    
                    # 计算误差
                    errors_fem_transolver = compute_errors(U_fem_transolver, U_ref)
                    case_result[f'fem_{method}_transolver_error_l2'] = errors_fem_transolver['l2_norm']
        
        results.append(case_result)
        
        # 打印当前案例的结果
        print(f"\nCase {case['case_id']} (n_nodes={n_nodes}):")
        print(f"  Transolver: {case_result['transolver_time_mean']*1000:.2f} ± {case_result['transolver_time_std']*1000:.2f} ms")
        
        if 'direct' in args.fem_methods:
            print(f"  FEM Direct: {case_result.get('fem_direct_time_mean', 0)*1000:.2f} ± {case_result.get('fem_direct_time_std', 0)*1000:.2f} ms")
        
        if 'cg' in args.fem_methods:
            print(f"  FEM CG (Zero): {case_result.get('fem_cg_zero_time_mean', 0)*1000:.2f} ms, {case_result.get('fem_cg_zero_iter_mean', 0):.0f} iters")
            print(f"  FEM CG (Transolver): {case_result.get('fem_cg_transolver_time_mean', 0)*1000:.2f} ms, {case_result.get('fem_cg_transolver_iter_mean', 0):.0f} iters")
    
    # 4. 保存结果并生成图表
    save_and_plot_time_results(results, args)

def save_and_plot_time_results(results, args):
    """保存时间对比结果并生成图表"""
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 保存为CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.out_dir, 'time_comparison_results_with_materials.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # 1. 总体时间对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Solution Time Comparison (With Material Variations)', fontsize=16)
    
    # 提取数据
    case_ids = [r['case_id'] for r in results]
    n_nodes = [r['n_nodes'] for r in results]
    
    # 1.1 Transolver时间 vs 节点数
    transolver_times = [r['transolver_time_mean'] * 1000 for r in results]
    
    axes[0, 0].scatter(n_nodes, transolver_times, alpha=0.7, s=50)
    axes[0, 0].set_xlabel('Number of Nodes')
    axes[0, 0].set_ylabel('Time (ms)')
    axes[0, 0].set_title('Transolver Prediction Time')
    axes[0, 0].grid(True, alpha=0.3)
    
    if len(n_nodes) > 1:
        z = np.polyfit(n_nodes, transolver_times, 1)
        p = np.poly1d(z)
        axes[0, 0].plot(n_nodes, p(n_nodes), "r--", alpha=0.8, 
                       label=f"Trend: {z[0]:.2e}*n + {z[1]:.2f}")
        axes[0, 0].legend()
    
    # 1.2 FEM直接求解时间 vs 节点数
    if 'direct' in args.fem_methods:
        fem_direct_times = [r.get('fem_direct_time_mean', 0) * 1000 for r in results]
        
        axes[0, 1].scatter(n_nodes, fem_direct_times, alpha=0.7, s=50, color='orange')
        axes[0, 1].set_xlabel('Number of Nodes')
        axes[0, 1].set_ylabel('Time (ms)')
        axes[0, 1].set_title('FEM Direct Solver Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        if len(n_nodes) > 1 and any(t > 0 for t in fem_direct_times):
            z = np.polyfit(n_nodes, fem_direct_times, 1)
            p = np.poly1d(z)
            axes[0, 1].plot(n_nodes, p(n_nodes), "r--", alpha=0.8,
                           label=f"Trend: {z[0]:.2e}*n + {z[1]:.2f}")
            axes[0, 1].legend()
    
    # 1.3 CG求解时间对比（零初始 vs Transolver初始）
    if 'cg' in args.fem_methods:
        cg_zero_times = [r.get('fem_cg_zero_time_mean', 0) * 1000 for r in results]
        cg_transolver_times = [r.get('fem_cg_transolver_time_mean', 0) * 1000 for r in results]
        
        width = 0.35
        x = np.arange(len(case_ids))
        
        axes[0, 2].bar(x - width/2, cg_zero_times, width, label='CG (Zero Init)', alpha=0.8)
        axes[0, 2].bar(x + width/2, cg_transolver_times, width, label='CG (Transolver Init)', alpha=0.8)
        axes[0, 2].set_xlabel('Case ID')
        axes[0, 2].set_ylabel('Time (ms)')
        axes[0, 2].set_title('CG Solver Time Comparison')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3, axis='y')
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels([f'{i}' for i in case_ids], rotation=45)
    
    # 1.4 时间对比散点图（Transolver vs FEM）
    axes[1, 0].scatter(transolver_times, fem_direct_times if 'direct' in args.fem_methods else [0]*len(results), 
                      alpha=0.7, s=50, label='FEM Direct')
    
    if 'cg' in args.fem_methods:
        axes[1, 0].scatter(transolver_times, cg_zero_times, 
                          alpha=0.7, s=50, label='CG (Zero)', marker='s')
        axes[1, 0].scatter(transolver_times, cg_transolver_times, 
                          alpha=0.7, s=50, label='CG (Transolver)', marker='^')
    
    max_time = max(max(transolver_times), 
                   max(fem_direct_times if 'direct' in args.fem_methods else [0]),
                   max(cg_zero_times if 'cg' in args.fem_methods else [0]),
                   max(cg_transolver_times if 'cg' in args.fem_methods else [0]))
    
    axes[1, 0].plot([0, max_time], [0, max_time], 'k--', alpha=0.5, label='y=x')
    axes[1, 0].set_xlabel('Transolver Time (ms)')
    axes[1, 0].set_ylabel('FEM Time (ms)')
    axes[1, 0].set_title('Time Comparison: Transolver vs FEM')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_aspect('equal')
    
    # 1.5 加速比（FEM Direct / Transolver）
    if 'direct' in args.fem_methods:
        speedup_direct = [fd/tt if tt > 0 else 0 
                         for fd, tt in zip(fem_direct_times, transolver_times)]
        
        axes[1, 1].bar(case_ids, speedup_direct, alpha=0.7)
        axes[1, 1].axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Speedup = 1')
        axes[1, 1].set_xlabel('Case ID')
        axes[1, 1].set_ylabel('Speedup Ratio')
        axes[1, 1].set_title('Speedup: FEM Direct / Transolver')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].set_xticks(case_ids)
        axes[1, 1].set_xticklabels([f'{i}' for i in case_ids], rotation=45)
        
        avg_speedup = np.mean([s for s in speedup_direct if s > 0])
        axes[1, 1].text(0.02, 0.98, f'Average: {avg_speedup:.2f}x', 
                       transform=axes[1, 1].transAxes,
                       verticalalignment='top', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 1.6 迭代次数减少比例（CG）
    if 'cg' in args.fem_methods:
        iter_reduction = []
        for r in results:
            zero_iter = r.get('fem_cg_zero_iter_mean', 0)
            transolver_iter = r.get('fem_cg_transolver_iter_mean', 0)
            if zero_iter > 0:
                reduction = (zero_iter - transolver_iter) / zero_iter * 100
                iter_reduction.append(reduction)
            else:
                iter_reduction.append(0)
        
        axes[1, 2].bar(case_ids, iter_reduction, alpha=0.7, color='green')
        axes[1, 2].axhline(y=0, color='k', linestyle='-', alpha=0.5)
        axes[1, 2].set_xlabel('Case ID')
        axes[1, 2].set_ylabel('Iteration Reduction (%)')
        axes[1, 2].set_title('CG Iteration Reduction with Transolver Init')
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        axes[1, 2].set_xticks(case_ids)
        axes[1, 2].set_xticklabels([f'{i}' for i in case_ids], rotation=45)
        
        avg_reduction = np.mean([r for r in iter_reduction if r > 0])
        axes[1, 2].text(0.02, 0.98, f'Average: {avg_reduction:.1f}%', 
                       transform=axes[1, 2].transAxes,
                       verticalalignment='top', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'time_comparison_summary_with_materials.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 材料属性与时间关系图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 2.1 E与Transolver时间的关系
    E_means = [r['E_mean'] for r in results]
    axes[0, 0].scatter(E_means, transolver_times, alpha=0.7, s=50)
    axes[0, 0].set_xlabel('Elastic Modulus (E)')
    axes[0, 0].set_ylabel('Transolver Time (ms)')
    axes[0, 0].set_title('E vs Transolver Time')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2.2 ν与Transolver时间的关系
    nu_means = [r['nu_mean'] for r in results]
    axes[0, 1].scatter(nu_means, transolver_times, alpha=0.7, s=50)
    axes[0, 1].set_xlabel('Poisson Ratio (ν)')
    axes[0, 1].set_ylabel('Transolver Time (ms)')
    axes[0, 1].set_title('ν vs Transolver Time')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 2.3 E与FEM Direct时间的关系
    if 'direct' in args.fem_methods:
        axes[1, 0].scatter(E_means, fem_direct_times, alpha=0.7, s=50, color='orange')
        axes[1, 0].set_xlabel('Elastic Modulus (E)')
        axes[1, 0].set_ylabel('FEM Direct Time (ms)')
        axes[1, 0].set_title('E vs FEM Direct Time')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 2.4 材料复杂度指标
    # 计算材料变化程度：E和nu的标准差
    material_complexity = []
    for r in results:
        # 这里需要原始数据，但我们只有均值
        # 使用E_mean作为代理指标
        complexity = r['E_mean']  # 简单起见，使用E均值
        material_complexity.append(complexity)
    
    axes[1, 1].scatter(material_complexity, transolver_times, alpha=0.7, s=50, label='Transolver')
    if 'direct' in args.fem_methods:
        axes[1, 1].scatter(material_complexity, fem_direct_times, alpha=0.7, s=50, label='FEM Direct', color='orange')
    
    if 'cg' in args.fem_methods:
        axes[1, 1].scatter(material_complexity, cg_zero_times, alpha=0.7, s=50, label='CG (Zero)', marker='s')
        axes[1, 1].scatter(material_complexity, cg_transolver_times, alpha=0.7, s=50, label='CG (Transolver)', marker='^')
    
    axes[1, 1].set_xlabel('Material Complexity (E mean)')
    axes[1, 1].set_ylabel('Time (ms)')
    axes[1, 1].set_title('Material Complexity vs Solution Time')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'material_vs_time.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 详细的时间分解图（针对第一个案例）
    if results:
        first_case = results[0]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods, times, errors = [], [], []
        
        # Transolver
        methods.append('Transolver')
        times.append(first_case['transolver_time_mean'] * 1000)
        errors.append(first_case['transolver_time_std'] * 1000)
        
        # FEM方法
        if 'direct' in args.fem_methods:
            methods.append('FEM Direct')
            times.append(first_case.get('fem_direct_time_mean', 0) * 1000)
            errors.append(first_case.get('fem_direct_time_std', 0) * 1000)
        
        if 'cg' in args.fem_methods:
            methods.append('CG (Zero)')
            times.append(first_case.get('fem_cg_zero_time_mean', 0) * 1000)
            errors.append(first_case.get('fem_cg_zero_time_std', 0) * 1000)
            
            methods.append('CG (Transolver)')
            times.append(first_case.get('fem_cg_transolver_time_mean', 0) * 1000)
            errors.append(first_case.get('fem_cg_transolver_time_std', 0) * 1000)
        
        x_pos = np.arange(len(methods))
        
        bars = ax.bar(x_pos, times, yerr=errors, capsize=5, alpha=0.8, 
                     color=['blue', 'orange', 'green', 'red'][:len(methods)])
        
        for i, (bar, time_val) in enumerate(zip(bars, times)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + errors[i] + 0.1,
                   f'{time_val:.2f} ms', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Solution Method')
        ax.set_ylabel('Time (ms)')
        ax.set_title(f'Detailed Time Comparison - Case {first_case["case_id"]} (n_nodes={first_case["n_nodes"]})')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, 'detailed_time_comparison_case0.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. 输出统计摘要
    print("\n" + "="*80)
    print("TIME COMPARISON SUMMARY (WITH MATERIAL VARIATIONS)")
    print("="*80)
    
    # 计算平均时间
    avg_transolver = np.mean(transolver_times)
    print(f"\nAverage Transolver time: {avg_transolver:.2f} ms")
    
    if 'direct' in args.fem_methods:
        avg_direct = np.mean([t for t in fem_direct_times if t > 0])
        print(f"Average FEM Direct time: {avg_direct:.2f} ms")
        if avg_transolver > 0:
            print(f"Speedup (FEM Direct / Transolver): {avg_direct/avg_transolver:.2f}x")
    
    if 'cg' in args.fem_methods:
        avg_cg_zero = np.mean([t for t in cg_zero_times if t > 0])
        avg_cg_transolver = np.mean([t for t in cg_transolver_times if t > 0])
        
        print(f"\nAverage CG (Zero init) time: {avg_cg_zero:.2f} ms")
        print(f"Average CG (Transolver init) time: {avg_cg_transolver:.2f} ms")
        if avg_cg_transolver > 0:
            print(f"Speedup (CG Zero / CG Transolver): {avg_cg_zero/avg_cg_transolver:.2f}x")
            print(f"Time reduction with Transolver init: {(avg_cg_zero - avg_cg_transolver)/avg_cg_zero*100:.1f}%")
    
    print(f"\nMaterial statistics:")
    print(f"  Average E: {np.mean(E_means):.2f}")
    print(f"  Average ν: {np.mean(nu_means):.4f}")
    
    print(f"\nAll results saved to: {args.out_dir}")

def main():
    parser = argparse.ArgumentParser("Compare Transolver and FEM solution times with material variations")
    
    # 数据集参数
    parser.add_argument("--data_path", type=str, default="./data/elasticity/dataset_geometry_materials.npz", 
                       help="Path to dataset with materials (.npz)")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, default="./results_pino_transolver_materials/model_epoch223.pt", 
                       help="Path to trained Transolver model (with materials)") 
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh", 
                       help="Model type")
    
    # 材料参数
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
    parser.add_argument("--fem_methods", type=str, nargs='+', default=['direct', 'cg'],
                       help="FEM methods to test: direct, cg, gmres, pcg")
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--maxiter", type=int, default=5000)
    
    # 测试参数
    parser.add_argument("--n_test_cases", type=int, default=10,
                       help="Number of test cases to use from dataset")
    parser.add_argument("--num_runs", type=int, default=3,
                       help="Number of runs for each method (for averaging)")
    
    # 输出参数
    parser.add_argument("--out_dir", type=str, default="./results_time_comparison_materials")
    parser.add_argument("--cpu", action="store_true")
    
    # Transolver参数
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)
    
    # 几何参数
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)
    
    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)
    
    # 运行时间对比
    compare_solution_times_with_materials(args)

if __name__ == "__main__":
    main()