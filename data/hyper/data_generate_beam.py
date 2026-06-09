import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RegularGridInterpolator
import h5py
import os
import json
import argparse
# -------------------------
# Q4 shape functions (xi,eta in [-1,1])
# -------------------------
def shape_Q4(xi, eta):
    N = 0.25 * np.array([
        (1 - xi) * (1 - eta),
        (1 + xi) * (1 - eta),
        (1 + xi) * (1 + eta),
        (1 - xi) * (1 + eta)
    ])
    dN_dxi = 0.25 * np.array([
        [-(1 - eta), -(1 - xi)],
        [ +(1 - eta), -(1 + xi)],
        [ +(1 + eta), +(1 + xi)],
        [-(1 + eta), +(1 - xi)]
    ])
    return N, dN_dxi

# -------------------------
# Grid generator: structured Q4
# -------------------------
def generate_grid_Q4(Lx, Ly, Nx, Ny):
    xs = np.linspace(0.0, Lx, Nx)
    ys = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.vstack([X.ravel(), Y.ravel()]).T  # (Nn,2)

    elements = []
    for j in range(Ny - 1):
        for i in range(Nx - 1):
            n1 = j * Nx + i
            n2 = n1 + 1
            n3 = (j + 1) * Nx + i + 1
            n4 = (j + 1) * Nx + i
            elements.append([n1, n2, n3, n4])
    return nodes, np.array(elements, dtype=int)

# -------------------------
# Neo-Hookean material model
# -------------------------
def neo_hookean_PK1_and_tangent(F, mu, lam):
    Finv = np.linalg.inv(F)
    FinvT = Finv.T
    J = np.linalg.det(F)
    if J <= 0:
        raise ValueError(f"Nonphysical J={J} (det(F) <= 0).")

    lnJ = np.log(J)
    P = mu * (F - FinvT) + lam * lnJ * FinvT

    # Tangent: A_{iJkL}
    A = np.zeros((2, 2, 2, 2), dtype=float)
    delta = np.eye(2)
    for i in range(2):
        for J_ in range(2):
            for k in range(2):
                for L in range(2):
                    term1 = mu * delta[i, k] * delta[J_, L]
                    term2 = (mu - lam * lnJ) * FinvT[i, L] * FinvT[k, J_]
                    term3 = lam * FinvT[k, L] * FinvT[i, J_]
                    A[i, J_, k, L] = term1 + term2 + term3
    return P, A

# -------------------------
# Element routine (Q4, TL formulation)
# -------------------------
def element_K_and_fint_TL(Xe, ue, mu, lam):
    # 2x2 Gauss
    g = 1.0 / np.sqrt(3.0)
    gauss = [(-g, -g), (g, -g), (g, g), (-g, g)]
    w = 1.0

    ke = np.zeros((8, 8), dtype=float)
    fe = np.zeros(8, dtype=float)

    # current positions
    xe = Xe + ue.reshape(4, 2)

    for (xi, eta) in gauss:
        N, dN_dxi = shape_Q4(xi, eta)

        # Reference mapping Jacobian J0 = dX/dxi
        J0 = np.zeros((2, 2), dtype=float)
        for a in range(4):
            J0[0, 0] += Xe[a, 0] * dN_dxi[a, 0]
            J0[1, 0] += Xe[a, 1] * dN_dxi[a, 0]
            J0[0, 1] += Xe[a, 0] * dN_dxi[a, 1]
            J0[1, 1] += Xe[a, 1] * dN_dxi[a, 1]

        detJ0 = np.linalg.det(J0)
        if detJ0 <= 0:
            raise ValueError("Reference element has non-positive det(J0).")

        invJ0 = np.linalg.inv(J0)
        dN_dX = dN_dxi @ invJ0

        # Deformation gradient
        F = np.zeros((2, 2), dtype=float)
        for a in range(4):
            F[0, 0] += xe[a, 0] * dN_dX[a, 0]
            F[0, 1] += xe[a, 0] * dN_dX[a, 1]
            F[1, 0] += xe[a, 1] * dN_dX[a, 0]
            F[1, 1] += xe[a, 1] * dN_dX[a, 1]

        P, A = neo_hookean_PK1_and_tangent(F, mu, lam)

        # Internal force
        for a in range(4):
            gNa = dN_dX[a]
            fi = P @ gNa
            fe[2*a:2*a+2] += fi * (w * detJ0)

        # Tangent matrix
        for a in range(4):
            for b in range(4):
                gNa = dN_dX[a]
                gNb = dN_dX[b]
                Kab = np.zeros((2, 2), dtype=float)
                for i in range(2):
                    for k in range(2):
                        s = 0.0
                        for J_ in range(2):
                            for L in range(2):
                                s += gNa[J_] * A[i, J_, k, L] * gNb[L]
                        Kab[i, k] = s
                ke[2*a:2*a+2, 2*b:2*b+2] += Kab * (w * detJ0)

    return ke, fe

# -------------------------
# External traction on right boundary with spatial variation
# -------------------------
def assemble_traction_right_spatial(nodes, elements, Lx, ty_field, ty_interp):
    """
    ty_field: 2D array of ty values on coarse grid
    ty_interp: interpolator for ty field
    """
    n_nodes = nodes.shape[0]
    Fext = np.zeros(2 * n_nodes, dtype=float)

    # 1D Gauss (2-pt)
    g = 1.0 / np.sqrt(3.0)
    gps = [-g, g]
    ws = [1.0, 1.0]

    # Find boundary edges at x=Lx
    tol = 1e-12
    for e in elements:
        Xe = nodes[e]  # (4,2)
        # local right edge nodes are (n2, n3) -> indices 1 and 2
        x2, x3 = Xe[1, 0], Xe[2, 0]
        if abs(x2 - Lx) < tol and abs(x3 - Lx) < tol:
            # edge endpoints in reference config 
            X2 = Xe[1]
            X3 = Xe[2]
            edge_len = np.linalg.norm(X3 - X2)

            # On right edge of Q4: xi=+1, eta in [-1,1]
            for (eta, w1d) in zip(gps, ws):
                xi = 1.0
                N, _ = shape_Q4(xi, eta)
                
                # Get the physical y-coordinate at this integration point
                # y = sum N_a * y_a
                y_pos = 0.0
                for a in range(4):
                    y_pos += N[a] * Xe[a, 1]
                
                # Get traction value at this y coordinate
                # Note: x is always Lx on right boundary
                ty_value = ty_interp(np.array([[Lx, y_pos]]))[0]
                
                # traction vector (reference)
                t = np.array([0.0, ty_value], dtype=float)

                # line Jacobian = |dX/deta| along edge = edge_len/2
                Jedge = edge_len / 2.0
                
                # distribute to all 4 nodes using N (only nodes 2&3 nonzero ideally)
                for a in range(4):
                    fa = N[a] * t * (w1d * Jedge)
                    node_idx = e[a]
                    Fext[2*node_idx:2*node_idx+2] += fa
    return Fext

# -------------------------
# Apply Dirichlet BC
# -------------------------
def apply_dirichlet(K, R, fixed_dofs):
    fixed_dofs = np.array(sorted(set(fixed_dofs)), dtype=int)
    all_dofs = np.arange(K.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed_dofs)
    Kff = K[free][:, free]
    Rf = R[free]
    return free, Kff, Rf

# -------------------------
# Nonlinear solver with spatial traction
# -------------------------
def solve_hyperelastic_TL_spatial(nodes, elements, E_grid, nu_grid, ty_grid, Lx,
                                  nsteps=10, newton_max=25, tol=1e-8):
    n_nodes = nodes.shape[0]
    ndof = 2 * n_nodes
    u = np.zeros(ndof, dtype=float)

    # Dirichlet: left edge fixed (u=v=0)
    tolx = 1e-12
    left_nodes = np.where(np.abs(nodes[:, 0]) < tolx)[0]
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs += [2*n, 2*n+1]

    # Load stepping
    Fext_full = assemble_traction_right_spatial(nodes, elements, Lx, ty_grid, ty_grid)

    for step in range(1, nsteps + 1):
        alpha = step / nsteps
        Fext = alpha * Fext_full 

        for it in range(1, newton_max + 1):
            rows, cols, vals = [], [], []
            fint = np.zeros(ndof, dtype=float)

            for e in elements:
                Xe = nodes[e]
                ue = u.reshape(n_nodes, 2)[e].reshape(-1)
                
                # Get element center for material properties
                elem_center = np.mean(Xe, axis=0)
                
                # Get material properties at element center
                E_val = E_grid(elem_center[None, :])[0]
                nu_val = nu_grid(elem_center[None, :])[0]
                
                # Lamé params
                mu = E_val / (2.0 * (1.0 + nu_val))
                lam = E_val * nu_val / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val))
                
                ke, fe_int = element_K_and_fint_TL(Xe, ue, mu, lam)

                # assemble
                edofs = []
                for a in e:
                    edofs += [2*a, 2*a+1]
                for i_local, I in enumerate(edofs):
                    fint[I] += fe_int[i_local]
                    for j_local, J in enumerate(edofs):
                        rows.append(I)
                        cols.append(J)
                        vals.append(ke[i_local, j_local])

            K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()
            R = fint - Fext

            # Convergence check
            free, Kff, Rf = apply_dirichlet(K, R, fixed_dofs)
            res_norm = np.linalg.norm(Rf)
            if res_norm < tol:
                print(f"[step {step}/{nsteps}] converged in {it-1} iters, ||R||={res_norm:.3e}")
                break

            # Newton update
            du_free = spsolve(Kff, -Rf)
            u[free] += du_free

            if it == newton_max:
                print(f"[step {step}/{nsteps}] NOT converged, last ||R||={res_norm:.3e}")

    return u.reshape(n_nodes, 2)

# -------------------------
# Generate Gaussian Random Field (2D)
# -------------------------
def generate_gaussian_random_field_2d(Lx, Ly, Nx, Ny, mean, std, correlation_length, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    # Create grid
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    # Wavenumbers
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=x[1]-x[0])
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=y[1]-y[0])
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)
    
    # Power spectrum (exponential covariance)
    L = correlation_length
    power_spectrum = (std**2 * L**2) / (np.pi * (1 + (K * L)**2)**(1.5))
    power_spectrum[0, 0] = 0
    
    # Generate random phase
    phase = np.random.uniform(0, 2*np.pi, (Nx, Ny))
    
    # Create complex amplitudes
    amplitudes = np.sqrt(power_spectrum) * np.exp(1j * phase)
    
    # Make it Hermitian symmetric for real-valued output
    amplitudes[0, 0] = 0
    if Nx > 1:
        amplitudes[Nx//2, 0] = np.real(amplitudes[Nx//2, 0])
    if Ny > 1:
        amplitudes[0, Ny//2] = np.real(amplitudes[0, Ny//2])
    if Nx > 1 and Ny > 1:
        amplitudes[Nx//2, Ny//2] = np.real(amplitudes[Nx//2, Ny//2])
    
    # Symmetrize for real output
    for i in range(1, Nx//2):
        for j in range(1, Ny//2):
            amplitudes[Nx-i, Ny-j] = np.conj(amplitudes[i, j])
    
    # Inverse FFT
    field = np.fft.ifft2(amplitudes).real
    
    # Normalize the field to match std
    field_std = np.std(field)
    field = (field / field_std) * std
    
    # Add mean
    field = mean + field
    
    return field, x, y



# -------------------------
# Generate 1D Gaussian Random Field along y-direction for traction
# -------------------------
def generate_gaussian_random_field_1d(Ly, Ny, mean, std, correlation_length, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    # Create 1D grid
    y = np.linspace(0, Ly, Ny)
    
    # For 1D field, we can use a simpler method
    # Create covariance matrix
    y_mesh = np.meshgrid(y, y)
    dist = np.abs(y_mesh[0] - y_mesh[1])
    cov = std**2 * np.exp(-dist / correlation_length)
    
    # Generate random field using Cholesky decomposition
    L = np.linalg.cholesky(cov + 1e-10 * np.eye(Ny))
    field = mean + L @ np.random.randn(Ny)
    
    return field, y

# -------------------------
# Generate random sample with spatial traction
# -------------------------
def generate_random_sample_spatial(Lx, Ly, Nx, Ny, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    # Generate random fields for E and nu (2D)
    E_field, x_fine, y_fine = generate_gaussian_random_field_2d(
        Lx, Ly, Nx, Ny, 
        mean=1000.0, std=200.0, 
        correlation_length=0.5*Lx,
        seed=seed
    )
    
    nu_field_raw, _, _ = generate_gaussian_random_field_2d(
        Lx, Ly, Nx, Ny,
        mean=0.3, std=0.05,
        correlation_length=0.5*Lx,
        seed=seed+1000 if seed is not None else None
    )
    
    # Bound Poisson's ratio
    nu_field = np.clip(nu_field_raw, 0.2, 0.4)
    
    # Generate random ty field (1D along y-direction, but stored as 2D for consistency)
    # We'll generate a 1D field and then extend it to 2D (constant in x-direction)
    ty_mean = -5.0
    ty_std = 2.0
    ty_1d, y_ty = generate_gaussian_random_field_1d(
        Ly, Ny,
        mean=ty_mean, std=ty_std,
        correlation_length=0.5*Ly,
        seed=seed+2000 if seed is not None else None
    )
    
    # Create 2D ty field: only right boundary (x = Lx) has ty(y), others 0
    ty_field_2d = np.zeros((Nx, Ny), dtype=np.float64)  # shape must match (x, y)
    ty_field_2d[-1, :] = ty_1d  # rightmost x index
    
    # Create interpolators
    E_interp = RegularGridInterpolator((x_fine, y_fine), E_field, 
                                       method='linear', bounds_error=False, fill_value=None)
    nu_interp = RegularGridInterpolator((x_fine, y_fine), nu_field, 
                                        method='linear', bounds_error=False, fill_value=None)
    ty_interp = RegularGridInterpolator((x_fine, y_fine), ty_field_2d,
                                       method='linear', bounds_error=False, fill_value=None)
    

    return E_interp, nu_interp, ty_interp, E_field, nu_field, ty_field_2d

# -------------------------
# Generate dataset for physics-informed training
# -------------------------
def generate_dataset_for_physics(num_samples=100, output_dir="physics_training_data", seed=None):
    # Fixed parameters
    Lx, Ly = 4.0, 1.0
    Nx, Ny = 51, 51
    tx = 0.0  # No traction in x-direction
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate mesh
    nodes, elements = generate_grid_Q4(Lx, Ly, Nx, Ny)
    n_nodes = nodes.shape[0]
    
    # Save mesh information
    mesh_info = {
        'nodes': nodes,
        'elements': elements,
        'Lx': Lx,
        'Ly': Ly,
        'Nx': Nx,
        'Ny': Ny
    }
    np.savez(os.path.join(output_dir, 'mesh_info.npz'), **mesh_info)
    
    # Identify boundaries for physics-informed training
    tol = 1e-12
    left_nodes = np.where(nodes[:, 0] < tol)[0]
    right_nodes = np.where(np.abs(nodes[:, 0] - Lx) < tol)[0]
    bottom_nodes = np.where(nodes[:, 1] < tol)[0]
    top_nodes = np.where(np.abs(nodes[:, 1] - Ly) < tol)[0]
    
    # Store boundary information
    boundary_info = {
        'left_nodes': left_nodes,
        'right_nodes': right_nodes,
        'bottom_nodes': bottom_nodes,
        'top_nodes': top_nodes
    }
    np.savez(os.path.join(output_dir, 'boundary_info.npz'), **boundary_info)
    
    
    # Create HDF5 file with organized structure for physics-informed training
    with h5py.File(os.path.join(output_dir, 'hyperelastic_dataset_physics.h5'), 'w') as f:
        # Create datasets with appropriate dimensions
        num_coarse_x, num_coarse_y = Nx, Ny
        
        # Input fields (for operator learning)
        E_fields = f.create_dataset("E_fields", (num_samples, num_coarse_x, num_coarse_y), 
                                    dtype=np.float32, compression="gzip")
        nu_fields = f.create_dataset("nu_fields", (num_samples, num_coarse_x, num_coarse_y), 
                                     dtype=np.float32, compression="gzip")
        ty_fields = f.create_dataset("ty_fields", (num_samples, num_coarse_x, num_coarse_y), 
                                     dtype=np.float32, compression="gzip")
        
        # Output displacements (for supervised learning or validation)
        displacements = f.create_dataset("displacements", (num_samples, n_nodes, 2), 
                                         dtype=np.float32, compression="gzip")
        
        # Material properties interpolated to nodes (for physics-informed loss)
        E_nodes = f.create_dataset("E_nodes", (num_samples, n_nodes), 
                                   dtype=np.float32, compression="gzip")
        nu_nodes = f.create_dataset("nu_nodes", (num_samples, n_nodes), 
                                    dtype=np.float32, compression="gzip")
        
        # Boundary conditions (for physics-informed training)
        left_bc = f.create_dataset("left_bc", (num_samples, len(left_nodes), 2), 
                                   dtype=np.float32, compression="gzip")
        right_traction = f.create_dataset("right_traction", (num_samples, len(right_nodes)), 
                                          dtype=np.float32, compression="gzip")
        
        # Additional physics quantities
        strain_energy = f.create_dataset("strain_energy", (num_samples,), 
                                         dtype=np.float32, compression="gzip")
        
        # Generate samples
        successful_samples = 0
        failed_samples = []
        
        for i in range(num_samples):
            print(f"Generating sample {i+1}/{num_samples}")
            
            try:
                # Generate random sample with spatial traction
                E_interp, nu_interp, ty_interp, E_field, nu_field, ty_field = generate_random_sample_spatial(
                    Lx, Ly, Nx, Ny, seed=seed*10000 + i
                )
                
                # Solve for displacement
                u = solve_hyperelastic_TL_spatial(
                    nodes, elements, E_interp, nu_interp, ty_interp, Lx,
                    nsteps=10, newton_max=30, tol=1e-7
                )
                
                # Calculate strain energy (simplified calculation)
                # For physics-informed training, we might want to compute this more accurately
                mu_nodes = E_field / (2.0 * (1.0 + nu_field))
                lam_nodes = E_field * nu_field / ((1.0 + nu_field) * (1.0 - 2.0 * nu_field))
                
                # Simple approximation of strain energy
                u_mag = np.sqrt(u[:, 0]**2 + u[:, 1]**2)
                avg_strain_energy = 0.5 * np.mean(mu_nodes.ravel()) * np.mean(u_mag**2)
                
                # Interpolate material properties to nodes
                E_node_vals = E_interp(nodes)
                nu_node_vals = nu_interp(nodes)
                
                # Get traction values at right boundary nodes
                right_node_coords = nodes[right_nodes]
                ty_right_vals = ty_interp(right_node_coords)
                
                # Store data
                E_fields[i] = E_field.astype(np.float32)
                nu_fields[i] = nu_field.astype(np.float32)
                ty_fields[i] = ty_field.astype(np.float32)
                displacements[i] = u.astype(np.float32)
                E_nodes[i] = E_node_vals.astype(np.float32)
                nu_nodes[i] = nu_node_vals.astype(np.float32)
                left_bc[i] = np.zeros((len(left_nodes), 2), dtype=np.float32)  # Fixed displacement = 0
                right_traction[i] = ty_right_vals.astype(np.float32)
                strain_energy[i] = avg_strain_energy.astype(np.float32)
                
                successful_samples += 1
                print(f"  Sample {i+1}: max displacement={np.max(np.sqrt(u[:, 0]**2 + u[:, 1]**2)):.3e}")
                
            except Exception as e:
                print(f"  Error in sample {i+1}: {e}")
                failed_samples.append(i)
                
                # Fill with NaN for failed samples
                E_fields[i] = np.nan
                nu_fields[i] = np.nan
                ty_fields[i] = np.nan
                displacements[i] = np.nan
                E_nodes[i] = np.nan
                nu_nodes[i] = np.nan
                left_bc[i] = np.nan
                right_traction[i] = np.nan
                strain_energy[i] = np.nan
        
        # Store metadata
        f.attrs['num_samples'] = num_samples
        f.attrs['successful_samples'] = successful_samples
        f.attrs['failed_samples'] = str(failed_samples)
        f.attrs['Lx'] = Lx
        f.attrs['Ly'] = Ly
        f.attrs['Nx'] = Nx
        f.attrs['Ny'] = Ny
        f.attrs['num_coarse_x'] = num_coarse_x
        f.attrs['num_coarse_y'] = num_coarse_y
        f.attrs['n_nodes'] = n_nodes
    
    print(f"\nDataset generated with {successful_samples} successful samples out of {num_samples}")
    
    # Generate train/val/test split
    train_ratio, val_ratio, test_ratio = 0.7, 0.15, 0.15
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    
    n_train = int(num_samples * train_ratio)
    n_val = int(num_samples * val_ratio)
    n_test = num_samples - n_train - n_val
    
    split_indices = {
        'train': indices[:n_train].tolist(),
        'val': indices[n_train:n_train+n_val].tolist(),
        'test': indices[n_train+n_val:].tolist()
    }
    
    with open(os.path.join(output_dir, 'split_indices.json'), 'w') as f:
        json.dump(split_indices, f, indent=2)
    
    print(f"Dataset split: Train={n_train}, Val={n_val}, Test={n_test}")
    
    return nodes, elements, split_indices

# -------------------------
# Load dataset for physics-informed training
# -------------------------
def load_dataset_for_physics(data_dir="physics_training_data"):
    # Load mesh and boundary info
    mesh_info = np.load(os.path.join(data_dir, 'mesh_info.npz'))
    boundary_info = np.load(os.path.join(data_dir, 'boundary_info.npz'))
    
    # Load split indices
    with open(os.path.join(data_dir, 'split_indices.json'), 'r') as f:
        split_indices = json.load(f)
    
    # Load HDF5 data
    data_file = h5py.File(os.path.join(data_dir, 'hyperelastic_dataset_physics.h5'), 'r')
    
    # Get metadata
    num_samples = data_file.attrs['num_samples']
    successful_samples = data_file.attrs['successful_samples']
    
    # Prepare data structure for physics-informed training
    dataset = {
        'mesh': {
            'nodes': mesh_info['nodes'],
            'elements': mesh_info['elements'],
            'Lx': mesh_info['Lx'],
            'Ly': mesh_info['Ly']
        },
        'boundaries': {
            'left_nodes': boundary_info['left_nodes'],
            'right_nodes': boundary_info['right_nodes'],
            'bottom_nodes': boundary_info['bottom_nodes'],
            'top_nodes': boundary_info['top_nodes']
        },
        'splits': split_indices,
        'data': data_file
    }
    
    print(f"Dataset loaded: {successful_samples} successful samples")
    print(f"Available data fields: {list(data_file.keys())}")
    
    return dataset

# -------------------------
# Visualize dataset
# -------------------------
def visualize_dataset_sample(dataset, sample_idx=0, split='train', data_dir="physics_training_data"):
    # Get sample index from split
    if split in dataset['splits']:
        idx = dataset['splits'][split][sample_idx]
    else:
        idx = sample_idx
    
    data = dataset['data']
    mesh = dataset['mesh']
    boundaries = dataset['boundaries']
    
    # Load sample data
    E_field = data['E_fields'][idx]
    nu_field = data['nu_fields'][idx]
    ty_field = data['ty_fields'][idx]
    displacement = data['displacements'][idx]
    E_nodes = data['E_nodes'][idx]
    nu_nodes = data['nu_nodes'][idx]
    right_traction = data['right_traction'][idx]
    
    # Create figure
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Plot E field
    im1 = axes[0, 0].imshow(E_field.T, origin='lower', extent=[0, mesh['Lx'], 0, mesh['Ly']], 
                           cmap='viridis', aspect='auto')
    axes[0, 0].set_title('E Field (coarse)')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # Plot nu field
    im2 = axes[0, 1].imshow(nu_field.T, origin='lower', extent=[0, mesh['Lx'], 0, mesh['Ly']], 
                           cmap='plasma', aspect='auto')
    axes[0, 1].set_title('ν Field (coarse)')
    axes[0, 1].set_xlabel('x')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # Plot ty field
    im3 = axes[0, 2].imshow(ty_field.T, origin='lower', extent=[0, mesh['Lx'], 0, mesh['Ly']], 
                           cmap='coolwarm', aspect='auto')
    axes[0, 2].set_title('Traction Field (coarse)')
    axes[0, 2].set_xlabel('x')
    plt.colorbar(im3, ax=axes[0, 2])
    
    # Plot right traction profile
    axes[0, 3].plot(np.linspace(0, mesh['Ly'], len(right_traction)), right_traction, 'r-', linewidth=2)
    axes[0, 3].set_title('Right Boundary Traction')
    axes[0, 3].set_xlabel('y')
    axes[0, 3].set_ylabel('ty')
    axes[0, 3].grid(True)
    
    # Plot displacement magnitude
    u_mag = np.sqrt(displacement[:, 0]**2 + displacement[:, 1]**2)
    sc1 = axes[1, 0].scatter(mesh['nodes'][:, 0], mesh['nodes'][:, 1], c=u_mag, s=10, cmap='hot')
    axes[1, 0].set_title('Displacement Magnitude')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    plt.colorbar(sc1, ax=axes[1, 0])
    
    # Plot u_x
    sc2 = axes[1, 1].scatter(mesh['nodes'][:, 0], mesh['nodes'][:, 1], c=displacement[:, 0], s=10, cmap='RdBu')
    axes[1, 1].set_title('u_x')
    axes[1, 1].set_xlabel('x')
    plt.colorbar(sc2, ax=axes[1, 1])
    
    # Plot u_y
    sc3 = axes[1, 2].scatter(mesh['nodes'][:, 0], mesh['nodes'][:, 1], c=displacement[:, 1], s=10, cmap='RdBu')
    axes[1, 2].set_title('u_y')
    axes[1, 2].set_xlabel('x')
    plt.colorbar(sc3, ax=axes[1, 2])
    
    # Plot E at nodes
    sc4 = axes[1, 3].scatter(mesh['nodes'][:, 0], mesh['nodes'][:, 1], c=E_nodes, s=10, cmap='viridis')
    axes[1, 3].set_title('E at Nodes')
    axes[1, 3].set_xlabel('x')
    plt.colorbar(sc4, ax=axes[1, 3])
    
    # Plot nu at nodes
    sc5 = axes[2, 0].scatter(mesh['nodes'][:, 0], mesh['nodes'][:, 1], c=nu_nodes, s=10, cmap='plasma')
    axes[2, 0].set_title('ν at Nodes')
    axes[2, 0].set_xlabel('x')
    axes[2, 0].set_ylabel('y')
    plt.colorbar(sc5, ax=axes[2, 0])
    
    # Plot displacement vectors
    skip = 5
    axes[2, 1].quiver(mesh['nodes'][::skip, 0], mesh['nodes'][::skip, 1], 
                      displacement[::skip, 0], displacement[::skip, 1])
    axes[2, 1].set_title('Displacement Vectors')
    axes[2, 1].set_xlabel('x')
    axes[2, 1].set_aspect('equal')
    
    # Plot boundaries
    axes[2, 2].scatter(mesh['nodes'][:, 0], mesh['nodes'][:, 1], s=1, c='gray', alpha=0.3)
    axes[2, 2].scatter(mesh['nodes'][boundaries['left_nodes'], 0], 
                      mesh['nodes'][boundaries['left_nodes'], 1], 
                      s=20, c='red', label='Left (fixed)')
    axes[2, 2].scatter(mesh['nodes'][boundaries['right_nodes'], 0], 
                      mesh['nodes'][boundaries['right_nodes'], 1], 
                      s=20, c='blue', label='Right (traction)')
    axes[2, 2].set_title('Boundary Conditions')
    axes[2, 2].set_xlabel('x')
    axes[2, 2].legend()
    
    # Statistics
    axes[2, 3].axis('off')
    stats_text = f"""
    Sample {idx} Statistics:
    E: mean={np.nanmean(E_field):.1f}, std={np.nanstd(E_field):.1f}
    ν: mean={np.nanmean(nu_field):.3f}, std={np.nanstd(nu_field):.3f}
    ty: mean={np.nanmean(ty_field):.2f}, std={np.nanstd(ty_field):.2f}
    max|u|: {np.nanmax(u_mag):.3e}
    """
    axes[2, 3].text(0.1, 0.5, stats_text, fontsize=10, 
                   verticalalignment='center', transform=axes[2, 3].transAxes)
    
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, f'sample_{idx}_visualization.png'), dpi=150)
    plt.show()
    
    return fig

# -------------------------
# Main
# -------------------------
def main():
    # Generate dataset
    parser = argparse.ArgumentParser(
        "PINO/Transolver on FEM Q4 meshes with material variations and random forces (Hyperelastic)"
    )

    parser.add_argument("--num_index", type=int, default=1)
    args = parser.parse_args()    
    
    print("Generating dataset for physics-informed training...")
    output_dir = "physics_training_data_"+str(args.num_index)
    nodes, elements, split_indices = generate_dataset_for_physics(
        num_samples=50,  # Adjust based on your needs
        output_dir=output_dir, seed = args.num_index
    )
    
    # Load and visualize dataset
    print("\nLoading dataset...")
    dataset = load_dataset_for_physics(output_dir)
    
    # Visualize a few samples
    print("\nVisualizing samples...")
    for i in range(min(3, len(dataset['splits']['train']))):
        visualize_dataset_sample(dataset, sample_idx=i, split='train')
    
    # Print dataset statistics
    print("\nDataset Statistics:")
    data = dataset['data']
    
    # Calculate statistics for successful samples
    valid_mask = ~np.isnan(data['displacements'][:, 0, 0])
    valid_indices = np.where(valid_mask)[0]
    
    if len(valid_indices) > 0:
        print(f"Valid samples: {len(valid_indices)}")
        
        # Material statistics
        E_all = data['E_fields'][valid_indices].flatten()
        nu_all = data['nu_fields'][valid_indices].flatten()
        ty_all = data['ty_fields'][valid_indices].flatten()
        
        print(f"E: mean={np.mean(E_all):.1f}, std={np.std(E_all):.1f}")
        print(f"ν: mean={np.mean(nu_all):.3f}, std={np.std(nu_all):.3f}")
        print(f"ty: mean={np.mean(ty_all):.2f}, std={np.std(ty_all):.2f}")
        
        # Displacement statistics
        u_all = data['displacements'][valid_indices]
        u_mag_all = np.sqrt(u_all[:, :, 0]**2 + u_all[:, :, 1]**2)
        print(f"Displacement: mean={np.mean(u_mag_all):.3e}, max={np.max(u_mag_all):.3e}")
    
    print(f"\nDataset saved to: {output_dir}")
    print("Files generated:")
    print(f"  - {output_dir}/mesh_info.npz: Mesh information")
    print(f"  - {output_dir}/boundary_info.npz: Boundary information")
    print(f"  - {output_dir}/hyperelastic_dataset_physics.h5: Main dataset")
    print(f"  - {output_dir}/split_indices.json: Train/val/test splits")

if __name__ == "__main__":
    main()