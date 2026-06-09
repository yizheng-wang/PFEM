# test_pino_platehole_T3_transolver_grid.py
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import gridspec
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
# New visualization functions for grid layout
# -----------------------------
def create_3row_grid_plot(x_list, y_list, ref_list, pred_list, err_list, 
                         filename, title="", cmap="rainbow", dpi=100):
    """
    Create a 3-row grid plot with 10 columns + colorbar for each row
    Row 1: Reference (Exact)
    Row 2: Prediction
    Row 3: Error
    Each plot is square shaped
    """
    n_samples = len(x_list)
    assert n_samples == 10, f"Expected 10 samples, got {n_samples}"
    
    # Create figure with appropriate size
    fig = plt.figure(figsize=(21, 6))  # Wider to accommodate 10 columns + colorbar
    
    # Create grid specification: 3 rows, 11 columns (10 for plots, 1 for colorbar)
    gs = gridspec.GridSpec(3, 11, figure=fig, 
                          width_ratios=[1]*10 + [0.1],  # 10 equal plots + colorbar
                          height_ratios=[1, 1, 1],  # 3 equal rows
                          wspace=0.05, hspace=0.05)
    
    # Process each row
    for row_idx, (data_list, row_label) in enumerate([(ref_list, "Reference"),
                                                     (pred_list, "Prediction"),
                                                     (err_list, "Error")]):
        # Plot 10 samples in this row
        for col_idx in range(10):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            
            # Get data for this sample
            x = x_list[col_idx]
            y = y_list[col_idx]
            data = data_list[col_idx]
            
            # Create scatter plot
            sc = ax.scatter(x, y, c=data, s=3, cmap=cmap, 
                          vmin=data.min() if row_idx == 2 else min(ref_list[col_idx].min(), pred_list[col_idx].min()),
                          vmax=data.max() if row_idx == 2 else max(ref_list[col_idx].max(), pred_list[col_idx].max()),
                          edgecolors='none')
            
            # Make plot square and remove axes
            ax.set_aspect('equal')
            ax.axis('off')
            
        
        # Add colorbar for this row
        cbar_ax = fig.add_subplot(gs[row_idx, 10])
        sm = plt.cm.ScalarMappable(cmap=cmap, 
                                  norm=plt.Normalize(vmin=data.min() if row_idx == 2 else min(min(d.min() for d in ref_list), min(d.min() for d in pred_list)),
                                                    vmax=data.max() if row_idx == 2 else max(max(d.max() for d in ref_list), max(d.max() for d in pred_list))))
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=10)

    

    plt.savefig(filename, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved grid plot: {filename}")


def save_single_square_plot(x, y, values, filename, title="", cmap="coolwarm", dpi=300):
    """
    Save a single square plot without axes
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(x, y, c=values, s=3, cmap=cmap, edgecolors='none')
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=dpi, bbox_inches='tight')
    plt.close()


# -----------------------------
# Load dataset
# -----------------------------
def load_fem_dataset_npz(path, start_idx, end_idx, pick = None):
    """
    Load dataset for specific range of indices
    """
    data = np.load(path, allow_pickle=True)
    
    coords = data["coord"]
    tris = data["tri"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    
    N = len(coords)
    
    samples = []

    if pick is not None:
        for i in pick:
            samples.append({
                "gid": int(i),
                "xy": coords[i].astype(np.float32),
                "tri": tris[i].astype(np.int64),
                "uv_exact": disp2Ds[i].astype(np.float32),
                "right_edges": right_edges_list[i].astype(np.int64),
                "left_nodes": left_nodes_list[i].astype(np.int64),
            })
        return samples

    # Validate indices
    if start_idx < 0 or end_idx > N or start_idx >= end_idx:
        raise ValueError(f"Invalid indices: start={start_idx}, end={end_idx}, dataset size={N}")
    
    
    for i in range(start_idx, end_idx):
        samples.append({
            "gid": int(i),
            "xy": coords[i].astype(np.float32),
            "tri": tris[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
        })
    
    return samples


# -----------------------------
# Main testing function
# -----------------------------
def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float32
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Device: {device}")
    print(f"Output directory: {args.out_dir}")
    
    # Load dataset for specified range (should be exactly 10 samples for grid)
    samples = load_fem_dataset_npz(args.path, args.start_idx, args.end_idx, args.pick_samples)
    print(f"Loaded {len(samples)} samples (indices {args.start_idx} to {args.end_idx-1})")
    
    # Load model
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
    
    # Load model weights
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded model from: {args.model_path}")
    else:
        raise ValueError("Please provide model path with --model_path")
    
    model.eval()
    
    # Material matrix
    C = elasticity_matrix(args.E, args.nu, mode=args.mode, device=device, dtype=dtype)
    
    # Lists to store data for grid plot
    x_list, y_list = [], []
    u_ref_list, u_pred_list, u_err_list = [], [], []
    v_ref_list, v_pred_list, v_err_list = [], [], []
    umag_ref_list, umag_pred_list, umag_err_list = [], [], []
    
    # Test each sample
    for sample_idx, sample in enumerate(samples):
        gid = sample["gid"]
        print(f"\nProcessing sample {sample_idx+1}/{len(samples)} (global ID: {gid})...")
        
        # Convert to torch tensors
        xy = torch.tensor(sample["xy"], device=device, dtype=dtype)
        tri = torch.tensor(sample["tri"], device=device, dtype=torch.long)
        right_edges = torch.tensor(sample["right_edges"], device=device, dtype=torch.long)
        left_nodes = torch.tensor(sample["left_nodes"], device=device, dtype=torch.long)
        uv_exact = torch.tensor(sample["uv_exact"], device=device, dtype=dtype)
        
        with torch.no_grad():
            # Get predictions
            Pi, U, W, uv_pred = total_potential_energy_T3(
                xy, tri, right_edges, left_nodes,
                model, C,
                traction=(args.tx, args.ty),
                Lx=args.Lx,
                use_soft_dirichlet=args.use_soft_dirichlet,
                dtype=dtype
            )
        
        # Convert to numpy for visualization
        x = sample["xy"][:, 0]
        y = sample["xy"][:, 1]
        uvp = uv_pred.detach().cpu().numpy()
        uve = uv_exact.detach().cpu().numpy()
        
        # Extract components
        u_pred, v_pred = uvp[:, 0], uvp[:, 1]
        u_exact, v_exact = uve[:, 0], uve[:, 1]
        u_err, v_err = uvp[:, 0] - uve[:, 0], uvp[:, 1] - uve[:, 1]
        
        # Magnitudes
        umag_pred = np.sqrt(u_pred**2 + v_pred**2)
        umag_exact = np.sqrt(u_exact**2 + v_exact**2)
        umag_err = np.sqrt(u_err**2 + v_err**2)
        
        # Store data for grid plots
        x_list.append(x)
        y_list.append(y)
        u_ref_list.append(u_exact)
        u_pred_list.append(u_pred)
        u_err_list.append(u_err)
        v_ref_list.append(v_exact)
        v_pred_list.append(v_pred)
        v_err_list.append(v_err)
        umag_ref_list.append(umag_exact)
        umag_pred_list.append(umag_pred)
        umag_err_list.append(umag_err)
        
        # Also save individual square plots
        sample_dir = os.path.join(args.out_dir, f"individual_plots")
        os.makedirs(sample_dir, exist_ok=True)
        
        # Save individual square plots
        save_single_square_plot(x, y, u_exact, 
                               os.path.join(sample_dir, f"ux_ref_gid{gid:04d}.png"), 
                               f"Ref #{sample_idx+1}", "coolwarm")
        save_single_square_plot(x, y, u_pred, 
                               os.path.join(sample_dir, f"ux_pred_gid{gid:04d}.png"), 
                               f"Pred #{sample_idx+1}", "coolwarm")
        save_single_square_plot(x, y, u_err, 
                               os.path.join(sample_dir, f"ux_err_gid{gid:04d}.png"), 
                               f"Error #{sample_idx+1}", "coolwarm")
        
        # Save error metrics
        l2_u = np.sqrt(np.mean(u_err**2))
        l2_v = np.sqrt(np.mean(v_err**2))
        l2_mag = np.sqrt(np.mean(umag_err**2))
        
        ref_u = np.sqrt(np.mean(u_exact**2)) + 1e-12
        ref_v = np.sqrt(np.mean(v_exact**2)) + 1e-12
        ref_mag = np.sqrt(np.mean(umag_exact**2)) + 1e-12
        
        rel_l2_u = l2_u / ref_u
        rel_l2_v = l2_v / ref_v
        rel_l2_mag = l2_mag / ref_mag
        
        # Save metrics to text file
        metrics = {
            "global_id": gid,
            "potential_energy": Pi.item(),
            "internal_energy": U.item(),
            "external_work": W.item(),
            "l2_u": float(l2_u),
            "l2_v": float(l2_v),
            "l2_mag": float(l2_mag),
            "rel_l2_u": float(rel_l2_u),
            "rel_l2_v": float(rel_l2_v),
            "rel_l2_mag": float(rel_l2_mag),
            "linf_u": float(np.max(np.abs(u_err))),
            "linf_v": float(np.max(np.abs(v_err))),
            "linf_mag": float(np.max(umag_err))
        }
        
        with open(os.path.join(sample_dir, f"metrics_gid{gid:04d}.txt"), "w") as f:
            for key, value in metrics.items():
                f.write(f"{key}: {value}\n")
        
        print(f"  Metrics: rel_L2(u)={rel_l2_u:.3e}, rel_L2(v)={rel_l2_v:.3e}, rel_L2(mag)={rel_l2_mag:.3e}")
    
    # Now create the 3-row grid plots
    print("\n" + "="*80)
    print("Creating 3-row grid plots...")
    
    # Create grid plots
    create_3row_grid_plot(x_list, y_list, u_ref_list, u_pred_list, u_err_list,
                         os.path.join(args.out_dir, "ux_grid_comparison.png"),
                         "u_x Component Comparison", "rainbow", args.dpi)
    
    create_3row_grid_plot(x_list, y_list, v_ref_list, v_pred_list, v_err_list,
                         os.path.join(args.out_dir, "uy_grid_comparison.png"),
                         "u_y Component Comparison", "rainbow", args.dpi)
    
    create_3row_grid_plot(x_list, y_list, umag_ref_list, umag_pred_list, umag_err_list,
                         os.path.join(args.out_dir, "umag_grid_comparison.png"),
                         "Displacement Magnitude Comparison", "rainbow", args.dpi)
    
    # Create a summary metrics file
    summary_metrics = []
    for i, sample in enumerate(samples):
        gid = sample["gid"]
        summary_metrics.append({
            "sample": i+1,
            "global_id": gid,
            "rel_L2_u": rel_l2_u,
            "rel_L2_v": rel_l2_v,
            "rel_L2_mag": rel_l2_mag
        })
    
    with open(os.path.join(args.out_dir, "summary_metrics.txt"), "w") as f:
        f.write("Summary of Test Results\n")
        f.write("="*50 + "\n")
        for metrics in summary_metrics:
            f.write(f"\nSample {metrics['sample']} (Global ID: {metrics['global_id']}):\n")
            f.write(f"  Relative L2 Error (u): {metrics['rel_L2_u']:.3e}\n")
            f.write(f"  Relative L2 Error (v): {metrics['rel_L2_v']:.3e}\n")
            f.write(f"  Relative L2 Error (magnitude): {metrics['rel_L2_mag']:.3e}\n")
    
    print(f"\nTesting completed! Results saved to: {args.out_dir}")
    print(f"Grid plots saved as:")
    print(f"  - {os.path.join(args.out_dir, 'ux_grid_comparison.png')}")
    print(f"  - {os.path.join(args.out_dir, 'uy_grid_comparison.png')}")
    print(f"  - {os.path.join(args.out_dir, 'umag_grid_comparison.png')}")
    print(f"Individual plots saved in: {os.path.join(args.out_dir, 'individual_plots')}")


def main():
    parser = argparse.ArgumentParser("Test PINO/Transolver on FEM unstructured T3 meshes with Grid Visualization")
    
    # Dataset
    parser.add_argument("--path", type=str, default="./data/elasticity/dataset.npz",
                       help="Path to dataset npz file")
    parser.add_argument("--start_idx", type=int, default=0,
                       help="Starting index of samples to test (for 10 samples)")
    parser.add_argument("--end_idx", type=int, default=10,
                       help="Ending index (exclusive) of samples to test")
    
    # Model
    parser.add_argument("--model_path", type=str, default="./results_pino_transolver/model.pt",
                       help="Path to trained model weights (.pt file)")
    
    # Physical parameters
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)
    parser.add_argument("--E", type=float, default=100.0)
    parser.add_argument("--nu", type=float, default=0.25)
    parser.add_argument("--mode", type=str, default="plane_stress", 
                       choices=["plane_stress", "plane_strain"])
    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1,
                       help="1: uv*=x/Lx, 0: exact index mask")
    
    # Output
    parser.add_argument("--out_dir", type=str, default="./test_results_contourf",
                       help="Output directory for test results")
    parser.add_argument("--cpu", action="store_true",
                       help="Force CPU usage")
    parser.add_argument("--dpi", type=int, default=100,
                       help="DPI for output images")
    # parser.add_argument("--pick_samples", type=list, default=[61, 52, 93, 109, 211, 213, 345, 468, 698, 630],
    #                    help="List of sample indices to pick")
    parser.add_argument("--pick_samples", type=list, default=[737, 733, 330, 480, 1296, 797, 919, 1051, 926, 1170],
                       help="List of sample indices to pick")
    # Model architecture (must match training)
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
    
    # Ensure we're testing exactly 10 samples for the grid layout
    if args.end_idx - args.start_idx != 10:
        print(f"Warning: Testing {args.end_idx - args.start_idx} samples. For optimal grid layout, use exactly 10 samples.")
        print("Continuing anyway...")
    
    test(args)


if __name__ == "__main__":
    main()