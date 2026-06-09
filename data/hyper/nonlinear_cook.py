import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, lil_matrix
from scipy.sparse.linalg import spsolve
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

# ============================================================================
# Q8 (8-node serendipity quadrilateral) shape functions
# Natural coordinates: ξ, η ∈ [-1, 1]
# Node ordering: 4 corners (0-3) then 4 midsides (4-7)
# ============================================================================
def shape_Q8(xi, eta):
    """
    8节点四边形单元的形函数及其导数
    节点顺序：四个角点（逆时针），然后四个边中点
    0: (-1,-1), 1: (1,-1), 2: (1,1), 3: (-1,1)
    4: (0,-1),  5: (1,0),  6: (0,1),  7: (-1,0)
    """
    # 形函数
    N = np.zeros(8)
    
    # 角点形函数
    N[0] = 0.25 * (1 - xi) * (1 - eta) * (-xi - eta - 1)
    N[1] = 0.25 * (1 + xi) * (1 - eta) * (xi - eta - 1)
    N[2] = 0.25 * (1 + xi) * (1 + eta) * (xi + eta - 1)
    N[3] = 0.25 * (1 - xi) * (1 + eta) * (-xi + eta - 1)
    
    # 边中点形函数
    N[4] = 0.5 * (1 - xi*xi) * (1 - eta)
    N[5] = 0.5 * (1 + xi) * (1 - eta*eta)
    N[6] = 0.5 * (1 - xi*xi) * (1 + eta)
    N[7] = 0.5 * (1 - xi) * (1 - eta*eta)
    
    # 形函数导数 (dN/dxi, dN/deta)
    dN_dxi = np.zeros((8, 2))
    
    # dN/dxi for corner nodes
    dN_dxi[0, 0] = 0.25 * (2*xi + eta) * (1 - eta)
    dN_dxi[0, 1] = 0.25 * (1 - xi) * (2*eta + xi)
    
    dN_dxi[1, 0] = 0.25 * (2*xi - eta) * (1 - eta)
    dN_dxi[1, 1] = 0.25 * (1 + xi) * (2*eta - xi)
    
    dN_dxi[2, 0] = 0.25 * (2*xi + eta) * (1 + eta)
    dN_dxi[2, 1] = 0.25 * (1 + xi) * (2*eta + xi)
    
    dN_dxi[3, 0] = 0.25 * (2*xi - eta) * (1 + eta)
    dN_dxi[3, 1] = 0.25 * (1 - xi) * (2*eta - xi)
    
    # dN/dxi for midside nodes
    dN_dxi[4, 0] = -xi * (1 - eta)
    dN_dxi[4, 1] = -0.5 * (1 - xi*xi)
    
    dN_dxi[5, 0] = 0.5 * (1 - eta*eta)
    dN_dxi[5, 1] = -eta * (1 + xi)
    
    dN_dxi[6, 0] = -xi * (1 + eta)
    dN_dxi[6, 1] = 0.5 * (1 - xi*xi)
    
    dN_dxi[7, 0] = -0.5 * (1 - eta*eta)
    dN_dxi[7, 1] = -eta * (1 - xi)
    
    return N, dN_dxi

# ============================================================================
# Q8网格生成器（Cook's membrane）
# ============================================================================
def generate_grid_Q8_cook(Nx, Ny, L=48.0, H_left=44.0, H_right=60.0, y_right_bottom=44.0):
    """
    生成Cook's membrane的Q8网格
    节点顺序：角点 → 边中点
    """
    # 逻辑坐标：s ∈ [0,1], t ∈ [0,1]
    s_corner = np.linspace(0.0, 1.0, Nx)
    t_corner = np.linspace(0.0, 1.0, Ny)
    
    # 创建完整的节点数组（包括角点和边中点）
    # 总节点数 = 角点数 + 水平边中点 + 垂直边中点
    n_corner = Nx * Ny
    n_horizontal = (Nx-1) * Ny  # 水平边中点
    n_vertical = Nx * (Ny-1)    # 垂直边中点
    n_total = n_corner + n_horizontal + n_vertical
    
    nodes = np.zeros((n_total, 2))
    node_type = np.zeros(n_total, dtype=int)  # 0:角点, 1:水平边中点, 2:垂直边中点
    
    # 生成角点
    idx = 0
    for j in range(Ny):
        for i in range(Nx):
            s = s_corner[i]
            t = t_corner[j]
            
            # Cook's membrane映射
            x = L * s
            y_bottom = 0.0 + s * y_right_bottom
            y_top = H_left + s * (H_right - H_left)
            y = (1.0 - t) * y_bottom + t * y_top
            
            nodes[idx] = [x, y]
            node_type[idx] = 0  # 角点
            idx += 1
    
    # 生成水平边中点（位于上下边）
    for j in range(Ny):
        for i in range(Nx-1):
            # 计算中点参数
            s = (s_corner[i] + s_corner[i+1]) / 2.0
            t = t_corner[j]
            
            # Cook's membrane映射
            x = L * s
            y_bottom = 0.0 + s * y_right_bottom
            y_top = H_left + s * (H_right - H_left)
            y = (1.0 - t) * y_bottom + t * y_top
            
            nodes[idx] = [x, y]
            node_type[idx] = 1  # 水平边中点
            idx += 1
    
    # 生成垂直边中点（位于左右边）
    for j in range(Ny-1):
        for i in range(Nx):
            # 计算中点参数
            s = s_corner[i]
            t = (t_corner[j] + t_corner[j+1]) / 2.0
            
            # Cook's membrane映射
            x = L * s
            y_bottom = 0.0 + s * y_right_bottom
            y_top = H_left + s * (H_right - H_left)
            y = (1.0 - t) * y_bottom + t * y_top
            
            nodes[idx] = [x, y]
            node_type[idx] = 2  # 垂直边中点
            idx += 1
    
    # 创建单元连接
    elements = []
    for j in range(Ny-1):
        for i in range(Nx-1):
            # 角点索引
            n0 = j * Nx + i
            n1 = n0 + 1
            n2 = (j+1) * Nx + i + 1
            n3 = (j+1) * Nx + i
            
            # 水平边中点索引（底边和顶边）
            n4 = n_corner + j * (Nx-1) + i  # 底边中点
            n5 = n_corner + j * (Nx-1) + i + 1  # ？实际上需要右边界中点
            
            # 垂直边中点索引（左边和右边）
            n6 = n_corner + n_horizontal + (j+1) * Nx + i  # 右边中点
            n7 = n_corner + n_horizontal + j * Nx + i  # 左边中点
            
            # 对于Q8单元，需要8个节点：4个角点 + 4个边中点
            # 确定边中点索引的正确计算
            # 修正边中点索引计算：
            n4 = n_corner + j * (Nx-1) + i  # 底边中点（在n0-n1之间）
            n5 = n_corner + (j+1) * (Nx-1) + i  # 顶边中点（在n3-n2之间）
            
            # 右边中点（在n1-n2之间）
            n6 = n_corner + n_horizontal + (j * Nx) + (i+1)
            # 左边中点（在n0-n3之间）
            n7 = n_corner + n_horizontal + j * Nx + i
            
            elements.append([n0, n1, n2, n3, n4, n6, n5, n7])
    
    return nodes, np.array(elements, dtype=int)

# ============================================================================
# 简化的Q8网格生成器（更简单的实现）
# ============================================================================
def generate_grid_Q8_cook_simple(Nx, Ny, L=48.0, H_left=44.0, H_right=60.0, y_right_bottom=44.0):
    """
    简化的Q8网格生成器
    先生成密集的节点网格，然后选择适当的节点作为Q8节点
    """
    # 生成2倍密度的逻辑网格
    Nx_fine = 2*Nx - 1
    Ny_fine = 2*Ny - 1
    
    s_fine = np.linspace(0.0, 1.0, Nx_fine)
    t_fine = np.linspace(0.0, 1.0, Ny_fine)
    S_fine, T_fine = np.meshgrid(s_fine, t_fine, indexing="xy")
    
    # Cook's membrane映射
    x_fine = L * S_fine
    y_bottom_fine = 0.0 + S_fine * y_right_bottom
    y_top_fine = H_left + S_fine * (H_right - H_left)
    y_fine = (1.0 - T_fine) * y_bottom_fine + T_fine * y_top_fine
    
    # 提取节点
    nodes = []
    node_dict = {}  # 用于从(i,j)到节点索引的映射
    
    idx = 0
    for j in range(Ny_fine):
        for i in range(Nx_fine):
            # 只保留Q8所需的节点：角点和边中点
            if (i % 2 == 0 and j % 2 == 0) or (i % 2 == 1 and j % 2 == 0) or (i % 2 == 0 and j % 2 == 1):
                nodes.append([x_fine[j, i], y_fine[j, i]])
                node_dict[(i, j)] = idx
                idx += 1
    
    nodes = np.array(nodes)
    
    # 创建单元连接
    elements = []
    for j in range(0, Ny_fine-2, 2):  # 步长为2，因为每个Q8单元跨越2个网格
        for i in range(0, Nx_fine-2, 2):
            # 8个节点的逻辑坐标
            # 角点
            n0 = node_dict[(i, j)]      # 左下
            n1 = node_dict[(i+2, j)]    # 右下
            n2 = node_dict[(i+2, j+2)]  # 右上
            n3 = node_dict[(i, j+2)]    # 左上
            
            # 边中点
            n4 = node_dict[(i+1, j)]    # 底边中点
            n5 = node_dict[(i+2, j+1)]  # 右边中点
            n6 = node_dict[(i+1, j+2)]  # 顶边中点
            n7 = node_dict[(i, j+1)]    # 左边中点
            
            elements.append([n0, n1, n2, n3, n4, n5, n6, n7])
    
    return nodes, np.array(elements, dtype=int)

# ============================================================================
# 本构模型：Neo-Hookean（平面应变）
# ============================================================================
def neo_hookean_PK1_and_tangent(F, mu, lam):
    """Neo-Hookean材料的一阶P-K应力和切线模量"""
    # 变形梯度
    J = np.linalg.det(F)
    
    if J <= 0:
        raise ValueError(f"Negative Jacobian: J={J}")
    
    # 逆和转置
    Finv = np.linalg.inv(F)
    FinvT = Finv.T
    
    # 对数体积变化
    lnJ = np.log(J)
    
    # 一阶P-K应力
    P = mu * (F - FinvT) + lam * lnJ * FinvT
    
    # 切线模量 A_{iJkL}
    A = np.zeros((2, 2, 2, 2))
    delta = np.eye(2)
    
    for i in range(2):
        for J_idx in range(2):
            for k in range(2):
                for L in range(2):
                    term1 = mu * delta[i, k] * delta[J_idx, L]
                    term2 = (mu - lam * lnJ) * FinvT[i, L] * FinvT[k, J_idx]
                    term3 = lam * FinvT[k, L] * FinvT[i, J_idx]
                    A[i, J_idx, k, L] = term1 + term2 + term3
    
    return P, A

# ============================================================================
# Q8单元计算（2x2高斯积分）
# ============================================================================
def element_K_and_fint_Q8(Xe, ue, mu, lam):
    """
    Q8单元的内力和切线刚度矩阵计算
    使用2x2高斯积分（完全积分）
    """
    # 高斯积分点和权重
    g = 1.0 / np.sqrt(3.0)
    gauss_points = [(-g, -g), (g, -g), (g, g), (-g, g)]
    weights = [1.0, 1.0, 1.0, 1.0]
    
    ke = np.zeros((16, 16), dtype=float)  # 8节点 × 2自由度 = 16
    fe = np.zeros(16, dtype=float)
    
    # 当前坐标
    xe = Xe + ue.reshape(8, 2)
    
    for (xi, eta), w in zip(gauss_points, weights):
        # 形函数及其导数
        N, dN_dxi = shape_Q8(xi, eta)
        
        # 计算参考构型雅可比矩阵 dX/dξ
        J0 = np.zeros((2, 2))
        for a in range(8):
            J0[0, 0] += Xe[a, 0] * dN_dxi[a, 0]  # dX/dξ
            J0[0, 1] += Xe[a, 0] * dN_dxi[a, 1]  # dX/dη
            J0[1, 0] += Xe[a, 1] * dN_dxi[a, 0]  # dY/dξ
            J0[1, 1] += Xe[a, 1] * dN_dxi[a, 1]  # dY/dη
        
        detJ0 = np.linalg.det(J0)
        if detJ0 <= 0:
            raise ValueError(f"负的参考雅可比行列式: detJ0={detJ0}")
        
        # 形函数关于参考坐标的梯度 dN/dX
        invJ0 = np.linalg.inv(J0)
        dN_dX = np.zeros((8, 2))
        for a in range(8):
            dN_dX[a, 0] = dN_dxi[a, 0] * invJ0[0, 0] + dN_dxi[a, 1] * invJ0[1, 0]
            dN_dX[a, 1] = dN_dxi[a, 0] * invJ0[0, 1] + dN_dxi[a, 1] * invJ0[1, 1]
        
        # 计算变形梯度 F = dx/dX
        F = np.zeros((2, 2))
        for a in range(8):
            F[0, 0] += xe[a, 0] * dN_dX[a, 0]  # ∂x/∂X
            F[0, 1] += xe[a, 0] * dN_dX[a, 1]  # ∂x/∂Y
            F[1, 0] += xe[a, 1] * dN_dX[a, 0]  # ∂y/∂X
            F[1, 1] += xe[a, 1] * dN_dX[a, 1]  # ∂y/∂Y
        
        # 本构关系
        P, A = neo_hookean_PK1_and_tangent(F, mu, lam)
        
        # 内力向量
        for a in range(8):
            # P : dN_dX[a] 矩阵向量乘法
            fi = P @ dN_dX[a]
            fe[2*a:2*a+2] += fi * (w * detJ0)
        
        # 切线刚度矩阵
        for a in range(8):
            for b in range(8):
                # 2x2子矩阵 K_ab
                Kab = np.zeros((2, 2))
                
                # Kab[i,k] = dN_a/dX_J * A_{iJkL} * dN_b/dX_L
                for i in range(2):
                    for k in range(2):
                        sum_val = 0.0
                        for J_idx in range(2):
                            for L in range(2):
                                sum_val += dN_dX[a, J_idx] * A[i, J_idx, k, L] * dN_dX[b, L]
                        Kab[i, k] = sum_val
                
                # 添加到全局矩阵
                ke[2*a:2*a+2, 2*b:2*b+2] += Kab * (w * detJ0)
    
    return ke, fe

# ============================================================================
# 边界条件：右侧面力（Cook's membrane）
# ============================================================================
def assemble_traction_right_Q8(nodes, elements, Lx, tx, ty):
    """
    为Q8单元组装右侧面力
    Cook's membrane在右侧受均匀分布的面力
    """
    n_nodes = nodes.shape[0]
    Fext = np.zeros(2 * n_nodes, dtype=float)
    
    # 高斯积分点（边上的2个点）
    g = 1.0 / np.sqrt(3.0)
    gps = [-g, g]
    ws = [1.0, 1.0]
    
    tol = 1e-8
    
    for e in elements:
        Xe = nodes[e]  # 8个节点的坐标
        
        # 检查是否为右侧边界单元（节点1,2,5在右侧边界上）
        # Q8单元的右侧边界是节点1,2,5（角点和边中点）
        right_nodes = [1, 2, 5]
        is_right_edge = True
        for node_idx in right_nodes:
            if abs(Xe[node_idx, 0] - Lx) > tol:
                is_right_edge = False
                break
        
        if is_right_edge:
            # 计算边界长度（在参考构型中）
            # 右侧边界由节点1,5,2定义
            X1 = Xe[1]  # 右下角
            X5 = Xe[5]  # 右边中点
            X2 = Xe[2]  # 右上角
            
            # 两个线段：1-5 和 5-2
            segments = [(X1, X5), (X5, X2)]
            
            for seg_idx, (X_start, X_end) in enumerate(segments):
                # 线段长度和方向
                seg_length = np.linalg.norm(X_end - X_start)
                seg_dir = (X_end - X_start) / seg_length
                
                # 线段上的2点高斯积分
                for gp, w in zip(gps, ws):
                    # 自然坐标 ξ = 1（右侧边界），η ∈ [-1, 1]
                    xi = 1.0
                    
                    # 计算线段上的局部坐标 η_seg ∈ [-1, 1]
                    if seg_idx == 0:
                        # 第一段：从η=-1到η=0
                        eta_seg = gp * 0.5 - 0.5  # 映射到[-1, 0]
                        eta = eta_seg
                    else:
                        # 第二段：从η=0到η=1
                        eta_seg = gp * 0.5 + 0.5  # 映射到[0, 1]
                        eta = eta_seg
                    
                    # 计算形函数在边界上的值
                    N, _ = shape_Q8(xi, eta)
                    
                    # 面力向量
                    t_vec = np.array([tx, ty])
                    
                    # 雅可比变换（线段长度的一半）
                    J_edge = seg_length / 2.0
                    
                    # 分配到节点
                    for a in range(8):
                        fa = N[a] * t_vec * (w * J_edge)
                        Fext[2*e[a]:2*e[a]+2] += fa
    
    return Fext

# ============================================================================
# 边界条件处理
# ============================================================================
def apply_dirichlet(K, R, fixed_dofs):
    """应用Dirichlet边界条件（置大数法）"""
    K = K.tocsc()
    R = R.copy()
    
    # 置大数法（比消去法更稳定）
    big_number = 1.0e20
    
    for dof in fixed_dofs:
        K[dof, dof] = big_number
        R[dof] = 0.0
    
    return K, R

# ============================================================================
# 非线性求解器（带线搜索的牛顿法）
# ============================================================================
def solve_hyperelastic_Q8(nodes, elements, E, nu, Lx,
                          tx=0.0, ty=1.0,
                          nsteps=20, newton_max=50, tol=1e-8):
    """
    使用Q8单元求解超弹性问题
    """
    # 材料参数
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    
    n_nodes = nodes.shape[0]
    ndof = 2 * n_nodes
    u = np.zeros(ndof, dtype=float)
    
    # 固定边界：左侧边界（x=0）固定
    left_nodes = []
    for i in range(n_nodes):
        if abs(nodes[i, 0]) < 1e-10:
            left_nodes.append(i)
    
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs.extend([2*n, 2*n+1])
    
    print(f"总节点数: {n_nodes}")
    print(f"总单元数: {len(elements)}")
    print(f"固定自由度: {len(fixed_dofs)}")
    
    # 外载荷（参考构型）
    Fext_full = assemble_traction_right_Q8(nodes, elements, Lx, tx, ty)
    
    # 载荷步循环
    for step in range(1, nsteps + 1):
        alpha = step / nsteps
        Fext = alpha * Fext_full
        
        print(f"\n载荷步 {step}/{nsteps}, 载荷因子: {alpha:.3f}")
        
        # 牛顿迭代
        for it in range(1, newton_max + 1):
            # 组装全局刚度和内力
            K_global = lil_matrix((ndof, ndof))
            fint = np.zeros(ndof, dtype=float)
            
            u_nodes = u.reshape(n_nodes, 2)
            
            # 单元循环
            for e in elements:
                Xe = nodes[e]
                ue = u_nodes[e].reshape(-1)
                
                # 单元刚度和内力
                ke, fe = element_K_and_fint_Q8(Xe, ue, mu, lam)
                
                # 组装到全局系统
                edofs = []
                for a in e:
                    edofs.extend([2*a, 2*a+1])
                
                for i_local, I in enumerate(edofs):
                    fint[I] += fe[i_local]
                    for j_local, J in enumerate(edofs):
                        K_global[I, J] += ke[i_local, j_local]
            
            # 残差
            R = fint - Fext
            
            # 应用边界条件
            K_bc, R_bc = apply_dirichlet(K_global, R, fixed_dofs)
            
            # 计算残差范数
            free_dofs = [i for i in range(ndof) if i not in fixed_dofs]
            res_norm = np.linalg.norm(R_bc[free_dofs]) if free_dofs else 0.0
            
            print(f"  迭代 {it:2d}: ||R|| = {res_norm:.3e}")
            
            # 收敛检查
            if res_norm < tol:
                print(f"  收敛于 {it} 次迭代")
                break
            
            # 求解线性系统
            try:
                du = spsolve(K_bc.tocsc(), -R_bc)
            except Exception as e:
                print(f"  线性求解器失败: {e}")
                # 尝试使用更稳定的方法
                from scipy.sparse.linalg import gmres
                du, info = gmres(K_bc, -R_bc, tol=1e-10, maxiter=1000)
                if info != 0:
                    print("  GMRES求解失败，尝试减小载荷步")
                    break       
            # 线搜索
            alpha_ls = 1.0
            beta = 0.5
            max_ls = 10
            
            for ls in range(max_ls):
                u_trial = u + alpha_ls * du
                u_nodes_trial = u_trial.reshape(n_nodes, 2)
                
                # 计算试探解的内力
                fint_trial = np.zeros(ndof)
                for e in elements:
                    Xe = nodes[e]
                    ue_trial = u_nodes_trial[e].reshape(-1)
                    _, fe_trial = element_K_and_fint_Q8(Xe, ue_trial, mu, lam)
                    
                    edofs = []
                    for a in e:
                        edofs.extend([2*a, 2*a+1])
                    
                    for i_local, I in enumerate(edofs):
                        fint_trial[I] += fe_trial[i_local]
                
                R_trial = fint_trial - Fext
                res_norm_trial = np.linalg.norm(R_trial[free_dofs]) if free_dofs else 0.0
                
                if res_norm_trial < res_norm:
                    u = u_trial
                    break
                else:
                    alpha_ls *= beta
                    if ls == max_ls - 1:
                        print(f"  线搜索失败，使用最后步长: {alpha_ls}")
                        u = u + alpha_ls * du
        
        if it == newton_max:
            print(f"  警告: 未收敛于最大迭代次数")
    
    return u.reshape(n_nodes, 2)

# ============================================================================
# 可视化
# ============================================================================
def plot_deformation_Q8(nodes, u, elements=None, scale=1.0, title="Deformation (Q8)"):
    """绘制变形后的网格"""
    x = nodes[:, 0]
    y = nodes[:, 1]
    
    # 变形后坐标
    xd = x + scale * u[:, 0]
    yd = y + scale * u[:, 1]
    
    # 位移幅值
    umag = u[:, 1]  # np.sqrt(u[:, 0]**2 + u[:, 1]**2)
    
    plt.figure(figsize=(10, 6))
    
    # 绘制节点
    sc = plt.scatter(xd, yd, c=umag, s=20, cmap='viridis')
    plt.colorbar(sc, label="|u|")
    
    # 绘制单元边界
    if elements is not None:
        for e in elements:
            # Q8单元的边界（按顺序连接）
            pts_order = [0, 4, 1, 5, 2, 6, 3, 7, 0]  # 连接顺序
            pts = np.array([(xd[e[i]], yd[e[i]]) for i in pts_order])
            plt.plot(pts[:, 0], pts[:, 1], 'b-', linewidth=0.5, alpha=0.7)
    
    plt.gca().set_aspect('equal', adjustable='box')
    plt.title(title + f" (scale={scale})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 报告最大位移
    max_u = np.max(umag)
    print(f"最大位移: {max_u:.4f}")
    
    # 报告右上角节点位移（Cook's membrane的基准点）
    # 找到右上角附近的节点
    x_max = np.max(nodes[:, 0])
    y_max = np.max(nodes[:, 1])
    tol = 1e-3
    
    for i in range(len(nodes)):
        if abs(nodes[i, 0] - x_max) < tol and abs(nodes[i, 1] - y_max) < tol:
            print(f"右上角节点 {i}: u={u[i, 0]:.4f}, v={u[i, 1]:.4f}")
            break

# ============================================================================
# 主程序：Cook's membrane问题
# ============================================================================
def main():
    print("=" * 60)
    print("Cook's Membrane (Q8高阶单元)")
    print("=" * 60)
    
    # 材料参数（根据Cook's membrane基准问题）
    E = 500.0  # 杨氏模量
    nu = 0.35   # 泊松比
    
    # Cook's membrane几何尺寸
    Lx = 48.0          # 长度
    H_left = 44.0      # 左侧高度
    H_right = 60.0     # 右侧高度
    y_right_bottom = 44.0  # 右侧底部y坐标
    
    # 网格参数（Q8单元数，不是节点数）
    Nx_elem = 30   # x方向单元数
    Ny_elem = 30   # y方向单元数
    
    print(f"网格: {Nx_elem} × {Ny_elem} Q8单元")
    print(f"材料: E={E:.1e}, ν={nu}")
    
    # 生成Q8网格
    print("\n生成Q8网格...")
    nodes, elements = generate_grid_Q8_cook_simple(
        Nx_elem, Ny_elem,
        L=Lx,
        H_left=H_left,
        H_right=H_right,
        y_right_bottom=y_right_bottom
    )
    
    print(f"节点总数: {len(nodes)}")
    print(f"单元总数: {len(elements)}")
    
    # 面力参数（Cook's membrane标准载荷）
    tx = 0.0      # x方向面力
    ty = 20.0    # y方向面力（向上）
    
    # 求解
    print("\n开始非线性求解...")
    u = solve_hyperelastic_Q8(
        nodes, elements, E, nu, Lx,
        tx=tx, ty=ty,
        nsteps=1,      # 载荷步数
        newton_max=20,  # 每步最大牛顿迭代次数
        tol=2e-6        # 收敛容差
    )
    
    # 可视化
    print("\n可视化结果...")
    plot_deformation_Q8(nodes, u, elements, scale=1.0, 
                       title="Cook's Membrane (Q8单元)")
    
    # 放大显示变形
    plot_deformation_Q8(nodes, u, elements, scale=5.0,
                       title="Cook's Membrane - 变形放大5倍")
    
    # 绘制初始网格和变形后网格对比
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(nodes[:, 0], nodes[:, 1], s=5, c='b', label='初始')
    plt.title("初始网格")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    xd = nodes[:, 0] + u[:, 0]
    yd = nodes[:, 1] + u[:, 1]
    plt.scatter(xd, yd, s=5, c='r', label='变形后')
    plt.title("变形后网格")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 输出关键结果
    print("\n" + "=" * 60)
    print("结果总结:")
    print("=" * 60)
    
    # 计算总载荷和总位移
    total_load = ty * Lx  # 近似总载荷
    print(f"总载荷: {total_load:.2f}")
    
    # 右上角位移（Cook's membrane的经典输出）
    ur_max = np.max(u[:, 1])  # 最大垂直位移
    print(f"最大垂直位移: {ur_max:.4f}")
    
    # 检查单元质量
    print("\n检查单元形状质量...")
    for e_idx, e in enumerate(elements[:5]):  # 只检查前5个单元
        Xe = nodes[e]
        # 计算单元面积
        area = 0
        for gp in [(0,0)]:  # 简单估计
            _, dN_dxi = shape_Q8(gp[0], gp[1])
            J = np.zeros((2,2))
            for a in range(8):
                J[0,0] += Xe[a,0] * dN_dxi[a,0]
                J[0,1] += Xe[a,0] * dN_dxi[a,1]
                J[1,0] += Xe[a,1] * dN_dxi[a,0]
                J[1,1] += Xe[a,1] * dN_dxi[a,1]
            detJ = np.linalg.det(J)
            area = abs(detJ) * 4  # 近似面积
        print(f"  单元 {e_idx}: 参考面积 ≈ {area:.2f}")
    
    print("\n计算完成！")

# ============================================================================
# 运行主程序
# ============================================================================
if __name__ == "__main__":
    main()