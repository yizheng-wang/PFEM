# test_hyperelastic_transolver_vs_fno_Q4_8x9.py
# ------------------------------------------------------------
# 8行 × 9列（再加1列 colorbar）对比图：
# 行顺序（默认“模板C”：先输入场，再输出）：
#   0 fy边界力场(节点力的 y 分量)
#   1 E
#   2 nu
#   3 |u| exact
#   4 |u| Transolver pred
#   5 |u| FNO pred
#   6 |e| Transolver
#   7 |e| FNO
#
# 每行最后一列放 colorbar，并且：
#   - Trans/FNO 的 pred 共用同一行范围 ranges["pred"]
#   - Trans/FNO 的 err  共用同一行范围 ranges["err"]
# ------------------------------------------------------------

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.gridspec import GridSpec

from model_dict import get_model


# ============================================================
# 0) Utility: quad -> tri (for plotting only)
# ============================================================
def quad_to_tri(quad: np.ndarray) -> np.ndarray:
    """
    quad: (Q,4) -> tri: (2Q,3) with (n1,n2,n3) and (n1,n3,n4)
    """
    q = quad
    t1 = np.stack([q[:, 0], q[:, 1], q[:, 2]], axis=1)
    t2 = np.stack([q[:, 0], q[:, 2], q[:, 3]], axis=1)
    tri = np.concatenate([t1, t2], axis=0)
    return tri


# ============================================================
# 1) Dataset loader (Q4 NPZ)
# ============================================================
def _as_dict(obj):
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def load_fem_dataset_Q4_with_materials_and_random_force(path, ntrain, ntest):
    """
    Expect NPZ fields (Q4):
      coord, quad, disp2D, right_edges, left_nodes, E_node, nu_node, boundary_info
    boundary_info: dict with keys node_indices, force_vectors, coordinates
    """
    data = np.load(path, allow_pickle=True)

    coords = data["coord"]
    quads = data["quad"]
    disp2Ds = data["disp2D"]
    right_edges_list = data["right_edges"]
    left_nodes_list = data["left_nodes"]
    E_nodes_list = data["E_node"]
    nu_nodes_list = data["nu_node"]
    boundary_info_list = data["boundary_info"]

    N = len(coords)
    assert ntrain + ntest <= N, f"ntrain+ntest={ntrain+ntest} exceeds dataset size N={N}"

    def build_sample(i):
        binfo = _as_dict(boundary_info_list[i])
        boundary_nodes = np.array(binfo["node_indices"], dtype=np.int64)
        boundary_forces = np.array(binfo["force_vectors"], dtype=np.float32)  # (nb,2)

        n_nodes = len(coords[i])
        node_forces = np.zeros((n_nodes, 2), dtype=np.float32)
        if len(boundary_nodes) > 0:
            node_forces[boundary_nodes] = boundary_forces

        return {
            "gid": int(i),
            "xy": coords[i].astype(np.float32),
            "quad": quads[i].astype(np.int64),
            "uv_exact": disp2Ds[i].astype(np.float32),
            "right_edges": right_edges_list[i].astype(np.int64),
            "left_nodes": left_nodes_list[i].astype(np.int64),
            "E_node": E_nodes_list[i].astype(np.float32),
            "nu_node": nu_nodes_list[i].astype(np.float32),
            "node_forces": node_forces.astype(np.float32),
        }

    train_samples = [build_sample(i) for i in range(ntrain)]
    test_samples = [build_sample(ntrain + i) for i in range(ntest)]
    return train_samples, test_samples


# ============================================================
# 2) Structured-grid conversion (scatter <-> grid)
# ============================================================
def infer_structured_grid(xy_np: np.ndarray):
    """
    xy_np: (N,2) numpy array, expected to be a structured grid but node ordering unknown.
    returns:
      xs (Nx,), ys (Ny,), Nx, Ny, ix (N,), iy (N,)
    """
    x = xy_np[:, 0]
    y = xy_np[:, 1]

    xs = np.unique(x); xs.sort()
    ys = np.unique(y); ys.sort()
    Nx = len(xs)
    Ny = len(ys)

    ix = np.searchsorted(xs, x)
    iy = np.searchsorted(ys, y)

    if ix.min() < 0 or ix.max() >= Nx or iy.min() < 0 or iy.max() >= Ny:
        raise RuntimeError("Grid index out of range. xy may not be perfectly structured.")

    return xs, ys, Nx, Ny, ix, iy


def scatter_to_grid(values_np, Nx, Ny, ix, iy):
    """
    values_np: (N,C) or (N,) numpy
    returns grid: (Ny,Nx,C) or (Ny,Nx)
    """
    if values_np.ndim == 1:
        grid = np.zeros((Ny, Nx), dtype=values_np.dtype)
        grid[iy, ix] = values_np
        return grid
    else:
        C = values_np.shape[1]
        grid = np.zeros((Ny, Nx, C), dtype=values_np.dtype)
        grid[iy, ix, :] = values_np
        return grid


def grid_to_scatter(grid_torch, ix, iy):
    """
    grid_torch: (Ny,Nx,C) torch
    ix, iy: numpy arrays (N,)
    returns scatter: (N,C) torch
    """
    device = grid_torch.device
    iy_t = torch.tensor(iy, device=device, dtype=torch.long)
    ix_t = torch.tensor(ix, device=device, dtype=torch.long)
    return grid_torch[iy_t, ix_t, :]


# ============================================================
# 3) FNO (match YOUR training script naming!)
# ============================================================
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        """
        x: (b, c, Ny, Nx) real
        """
        b, c, Ny, Nx = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")  # (b,c,Ny, Nx//2+1)

        out_ft = torch.zeros(
            b, self.out_channels, Ny, Nx // 2 + 1,
            device=x.device, dtype=torch.cfloat
        )

        m1 = min(self.modes1, Ny)
        m2 = min(self.modes2, Nx // 2 + 1)

        out_ft[:, :, :m1, :m2] = self.compl_mul2d(
            x_ft[:, :, :m1, :m2],
            self.weight[:, :, :m1, :m2]
        )

        x = torch.fft.irfft2(out_ft, s=(Ny, Nx), norm="ortho")
        return x


class FNO2d(nn.Module):
    def __init__(self, in_channels, out_channels, width=64, modes1=16, modes2=16, n_layers=4):
        super().__init__()
        self.fc0 = nn.Conv2d(in_channels, width, 1)

        # IMPORTANT: names must match your training ckpt
        self.spectral_layers = nn.ModuleList([
            SpectralConv2d(width, width, modes1, modes2) for _ in range(n_layers)
        ])
        self.w_layers = nn.ModuleList([
            nn.Conv2d(width, width, 1) for _ in range(n_layers)
        ])

        self.act = nn.GELU()
        self.fc1 = nn.Conv2d(width, width, 1)
        self.fc2 = nn.Conv2d(width, out_channels, 1)

    def forward(self, x):
        """
        x: (b, in_channels, Ny, Nx)
        """
        x = self.fc0(x)
        for spec, w in zip(self.spectral_layers, self.w_layers):
            x = self.act(spec(x) + w(x))
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x


# ============================================================
# 4) Safe state_dict loader
# ============================================================
def load_state_dict_safely(model, ckpt_path, device, strict=True):
    sd = torch.load(ckpt_path, map_location=device)

    # support {"state_dict": ...} or {"model": ...}
    if isinstance(sd, dict):
        if "state_dict" in sd:
            sd = sd["state_dict"]
        elif "model" in sd:
            sd = sd["model"]

    # strip DDP prefix "module."
    if isinstance(sd, dict) and any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    model.load_state_dict(sd, strict=strict)


# ============================================================
# 5) Predictors
# ============================================================
@torch.no_grad()
def predict_uv_transolver_one_sample(s, model, device, dtype, Lx, use_soft_dirichlet, fun_dim):
    xy = torch.tensor(s["xy"], device=device, dtype=dtype)            # (N,2)
    E  = torch.tensor(s["E_node"], device=device, dtype=dtype)        # (N,)
    nu = torch.tensor(s["nu_node"], device=device, dtype=dtype)       # (N,)
    f  = torch.tensor(s["node_forces"], device=device, dtype=dtype)   # (N,2)
    left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)

    xy_domain = xy.unsqueeze(0)  # (1,N,2)

    if fun_dim == 3:
        fun = torch.cat([E[:, None], nu[:, None], f[:, 1:2]], dim=1).unsqueeze(0)  # (1,N,3)
    else:
        fun = torch.cat([E[:, None], nu[:, None], f[:, 0:1], f[:, 1:2]], dim=1).unsqueeze(0)  # (1,N,4)

    uv_raw = model(xy_domain, fun)
    if uv_raw.dim() == 3:
        uv_raw = uv_raw[0]  # (N,2)

    if use_soft_dirichlet:
        free = (xy[:, 0] / float(Lx)).clamp(0.0, 1.0)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        if left_nodes.numel() > 0:
            free[left_nodes] = 0.0

    uv = uv_raw * free[:, None]
    return uv.detach().cpu().numpy()


@torch.no_grad()
def predict_uv_fno_one_sample(s, fno, device, dtype, Lx, use_soft_dirichlet, fun_dim, grid_cache=None):
    """
    FNO input is structured grid:
      fun_dim=3: [x,y,E,nu,fy] => Cin=5
      fun_dim=4: [x,y,E,nu,fx,fy] => Cin=6
    output: uv scatter (N,2) numpy
    """
    xy = torch.tensor(s["xy"], device=device, dtype=dtype)            # (N,2)
    E  = torch.tensor(s["E_node"], device=device, dtype=dtype)        # (N,)
    nu = torch.tensor(s["nu_node"], device=device, dtype=dtype)       # (N,)
    f  = torch.tensor(s["node_forces"], device=device, dtype=dtype)   # (N,2)
    left_nodes = torch.tensor(s["left_nodes"], device=device, dtype=torch.long)

    # mapping cache
    if grid_cache is None:
        xy_np = s["xy"]
        xs, ys, Nx, Ny, ix, iy = infer_structured_grid(xy_np)
        grid_cache = {"xs": xs, "ys": ys, "Nx": Nx, "Ny": Ny, "ix": ix, "iy": iy}

    Nx, Ny, ix, iy = grid_cache["Nx"], grid_cache["Ny"], grid_cache["ix"], grid_cache["iy"]

    # scatter -> grid
    xy_grid = scatter_to_grid(s["xy"], Nx, Ny, ix, iy)                     # (Ny,Nx,2)
    E_grid  = scatter_to_grid(s["E_node"], Nx, Ny, ix, iy)                 # (Ny,Nx)
    nu_grid = scatter_to_grid(s["nu_node"], Nx, Ny, ix, iy)                # (Ny,Nx)
    f_grid  = scatter_to_grid(s["node_forces"], Nx, Ny, ix, iy)            # (Ny,Nx,2)

    xy_grid_t = torch.tensor(xy_grid, device=device, dtype=dtype)          # (Ny,Nx,2)
    E_grid_t  = torch.tensor(E_grid, device=device, dtype=dtype).unsqueeze(-1)   # (Ny,Nx,1)
    nu_grid_t = torch.tensor(nu_grid, device=device, dtype=dtype).unsqueeze(-1)  # (Ny,Nx,1)
    f_grid_t  = torch.tensor(f_grid, device=device, dtype=dtype)           # (Ny,Nx,2)

    if fun_dim == 3:
        inp = torch.cat([xy_grid_t, E_grid_t, nu_grid_t, f_grid_t[..., 1:2]], dim=-1)  # (Ny,Nx,5)
    else:
        inp = torch.cat([xy_grid_t, E_grid_t, nu_grid_t, f_grid_t], dim=-1)            # (Ny,Nx,6)

    # FNO expects (b,c,Ny,Nx)
    inp = inp.permute(2, 0, 1).unsqueeze(0)  # (1,Cin,Ny,Nx)

    uv_grid = fno(inp)                      # (1,2,Ny,Nx)
    uv_grid = uv_grid[0].permute(1, 2, 0)   # (Ny,Nx,2)

    # grid -> scatter
    uv_raw = grid_to_scatter(uv_grid, ix, iy)  # (N,2)

    # Dirichlet
    if use_soft_dirichlet:
        free = (xy[:, 0] / float(Lx)).clamp(0.0, 1.0)
    else:
        free = torch.ones(xy.shape[0], device=device, dtype=dtype)
        if left_nodes.numel() > 0:
            free[left_nodes] = 0.0

    uv = uv_raw * free[:, None]
    return uv.detach().cpu().numpy(), grid_cache


# ============================================================
# 6) Ranges (share pred/err between Trans and FNO)
# ============================================================
def _gather_row_ranges(selected, preds_trans, preds_fno, Lx=4.0, add_soft_mask_to_force=True):
    """
    return ranges for:
      force_display (ty scatter), E, nu, ue (exact), pred (shared), err (shared)
    """
    force_all, E_all, nu_all = [], [], []
    ue_all = []
    pred_all = []
    err_all = []

    for s, uv_t, uv_f in zip(selected, preds_trans, preds_fno):
        force_display = build_force_display(s, Lx=Lx, add_soft_mask=add_soft_mask_to_force)
        force_all.append(force_display)

        E_all.append(s["E_node"])
        nu_all.append(s["nu_node"])

        uv_exact = s["uv_exact"]
        ue = np.sqrt((uv_exact**2).sum(axis=1))
        ue_all.append(ue)

        up_t = np.sqrt((uv_t**2).sum(axis=1))
        up_f = np.sqrt((uv_f**2).sum(axis=1))
        pred_all.append(up_t)
        pred_all.append(up_f)

        e_t = uv_t - uv_exact
        e_f = uv_f - uv_exact
        err_all.append(np.sqrt((e_t**2).sum(axis=1)))
        err_all.append(np.sqrt((e_f**2).sum(axis=1)))

    def mm(arrs):
        a = np.concatenate(arrs, axis=0)
        return float(a.min()), float(a.max())

    return {
        "force": mm(force_all),
        "E": mm(E_all),
        "nu": mm(nu_all),
        "ue": mm(ue_all),
        "pred": mm(pred_all),
        "err": mm(err_all),
    }

def build_force_display(sample, Lx=4.0, add_soft_mask=True):
    """
    sample: dict with keys ["xy","node_forces"] at least
    return: (N,) float, node-wise displayed force (ty) with optional soft mask
    """
    xy = sample["xy"]
    fy = np.asarray(sample["node_forces"], dtype=float)[:, 1]  # node-wise ty (0 except boundary)
    if add_soft_mask:
        free_mask = np.clip(xy[:, 0] / float(Lx), 0.0, 1.0)
        fy = fy * free_mask
    return fy
# ============================================================
# 7) Plot 8x9 (plus one colorbar column)
# ============================================================
def plot_8x9(selected, preds_trans, preds_fno, out_path, title="Q4 Hyperelastic: Transolver vs FNO (8x9)", add_soft_mask_to_force=True,
    Lx=4.0,
):
    """
    8行 × 9列：fy, E, nu, |u| exact, |u| trans, |u| fno, |e| trans, |e| fno
    每行最后一列 colorbar（每行一个）
    """
    assert len(selected) == 9, f"Need exactly 9 samples, got {len(selected)}"
    assert len(preds_trans) == 9 and len(preds_fno) == 9

    ranges = _gather_row_ranges(selected, preds_trans, preds_fno,
                                    Lx=Lx, add_soft_mask_to_force=add_soft_mask_to_force
                                )

    # ---- Row order (你要换行顺序就改这里！)
    ROW_ORDER = [
        ("force",      r"Boundary force $f_y$",                 "hot",     "force"),
        ("E",          r"Elastic modulus $E$",                  "viridis", "E"),
        ("nu",         r"Poisson ratio $\nu$",                  "plasma",  "nu"),
        ("ue",         r"Exact displacement $|u|$",             "rainbow", "ue"),
        ("trans_pred", r"Transolver predicted $|u|$",           "rainbow", "pred"),
        ("fno_pred",   r"FNO predicted $|u|$",                  "rainbow", "pred"),
        ("trans_err",  r"Transolver error $|u^{p}-u^{e}|$",     "magma", "err"),
        ("fno_err",    r"FNO error $|u^{p}-u^{e}|$",            "magma", "err"),
    ]

    nrow, ncol = len(ROW_ORDER), 9

    # ---- estimate domain aspect for compact figure height
    xy0 = selected[0]["xy"]
    x0, y0 = xy0[:, 0], xy0[:, 1]
    Lx_dom = float(x0.max() - x0.min())
    Ly_dom = float(y0.max() - y0.min())
    dom_aspect = Lx_dom / max(Ly_dom, 1e-12)  # ~4

    fig_w = 32.0
    fig_h = fig_w * (nrow / (ncol * dom_aspect)) + 0.9
    fig_h = max(fig_h, 6.0)

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(
        nrow, ncol + 1, figure=fig,
        width_ratios=[1]*ncol + [0.03],
        wspace=0.05, hspace=0.30
    )

    first_im_each_row = [None] * nrow

    # ---- draw grid
    for c in range(ncol):
        s = selected[c]
        xy = s["xy"]
        tri = quad_to_tri(s["quad"])
        x = xy[:, 0]
        y = xy[:, 1]
        triang = mtri.Triangulation(x, y, tri)

        uv_exact = s["uv_exact"]
        uv_t = preds_trans[c]
        uv_f = preds_fno[c]

        # fields
        force_fy = s["node_forces"][:, 1]
        E = s["E_node"]
        nu = s["nu_node"]

        ue = np.sqrt((uv_exact**2).sum(axis=1))
        up_t = np.sqrt((uv_t**2).sum(axis=1))
        up_f = np.sqrt((uv_f**2).sum(axis=1))

        ee_t = np.sqrt(((uv_t - uv_exact)**2).sum(axis=1))
        ee_f = np.sqrt(((uv_f - uv_exact)**2).sum(axis=1))

        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())

        for r, (row_key, _, cmap, range_key) in enumerate(ROW_ORDER):
            if row_key == "force":
                val = force_fy
            elif row_key == "E":
                val = E
            elif row_key == "nu":
                val = nu
            elif row_key == "ue":
                val = ue
            elif row_key == "trans_pred":
                val = up_t
            elif row_key == "fno_pred":
                val = up_f
            elif row_key == "trans_err":
                val = ee_t
            elif row_key == "fno_err":
                val = ee_f
            else:
                raise ValueError(f"Unknown row_key={row_key}")

            vmin, vmax = ranges[range_key]

            ax = fig.add_subplot(gs[r, c])

            if row_key == "force":
                # --- node-wise scatter like your 6-row plot ---
                force_display = build_force_display(s, Lx=Lx, add_soft_mask=add_soft_mask_to_force)
                im = ax.scatter(
                    x, y,
                    c=force_display,
                    s=8,
                    cmap=cmap,
                    vmin=vmin, vmax=vmax,
                    edgecolors="none"
                )
            else:
                # --- original filled contour via tripcolor ---
                im = ax.tripcolor(
                    triang, val,
                    shading="gouraud",
                    vmin=vmin, vmax=vmax, cmap=cmap
                )

            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal", adjustable="box")
            ax.margins(0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.6)

            if first_im_each_row[r] is None:
                first_im_each_row[r] = im

    # ---- colorbars + row labels (left-side)
    for r, (row_key, row_title, _, _) in enumerate(ROW_ORDER):
        # colorbar
        cax = fig.add_subplot(gs[r, ncol])
        cb = fig.colorbar(first_im_each_row[r], cax=cax)
        cb.ax.tick_params(labelsize=8, length=2)

        # row label on first plot
        ax0 = fig.add_subplot(gs[r, 0])
        ax0.set_title(row_title, fontsize=10, loc="left", pad=2)
        # remove duplicate axes (we just used it for title placement)
        ax0.remove()

    fig.subplots_adjust(left=0.01, right=0.985, top=0.97, bottom=0.02)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"[Saved] {out_path}")


# ============================================================
# 8) Main
# ============================================================
def main():
    parser = argparse.ArgumentParser("Test + 8x9 visualization: Transolver vs FNO (Q4 Hyperelastic)")

    parser.add_argument("--data_path", type=str, default="./data/hyper/training_data_beam_q4/hyperelastic_training_data_q4.npz")

    # ckpts
    parser.add_argument("--ckpt_trans", type=str, default="./results_hyperelastic_transolver_materials_random_force_beam_quad/model_epoch4970.pt")
    parser.add_argument("--ckpt_fno", type=str, default="./results_hyperelastic_fno_materials_random_force_beam_quad/model_epoch10000.pt")

    parser.add_argument("--out_dir", type=str, default="./results_compare_transolver_fno/test_viz")
    parser.add_argument("--out_name", type=str, default="compare_8x9.png")

    parser.add_argument("--ntrain", type=int, default=800)
    parser.add_argument("--ntest", type=int, default=200)

    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--Lx", type=float, default=4.0)
    parser.add_argument("--use_soft_dirichlet", type=int, default=1)

    # ---- Transolver args (must match training)
    parser.add_argument("--model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--unified_pos", type=int, default=0)
    parser.add_argument("--ref", type=int, default=16)
    parser.add_argument("--slice_num", type=int, default=128)

    # fun_dim (must match both trainings)
    parser.add_argument("--fun_dim", type=int, default=4)

    # ---- FNO args (must match training)
    parser.add_argument("--fno_width", type=int, default=64)
    parser.add_argument("--fno_layers", type=int, default=4)
    parser.add_argument("--fno_modes1", type=int, default=16)
    parser.add_argument("--fno_modes2", type=int, default=16)

    # sample selection
    parser.add_argument("--pick", type=str, default="selected", choices=["uniform", "random", "selected"])
    parser.add_argument("--seed", type=int, default=2025)

    args = parser.parse_args()
    args.use_soft_dirichlet = bool(args.use_soft_dirichlet)

    assert os.path.exists(args.data_path), f"data_path not found: {args.data_path}"
    assert os.path.exists(args.ckpt_trans), f"ckpt_trans not found: {args.ckpt_trans}"
    assert os.path.exists(args.ckpt_fno), f"ckpt_fno not found: {args.ckpt_fno}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    dtype = torch.float32
    print(f"[Device] {device}")

    # load dataset
    _, test_samples = load_fem_dataset_Q4_with_materials_and_random_force(args.data_path, args.ntrain, args.ntest)
    ntest = len(test_samples)
    print(f"[Data] ntest={ntest}")

    # -----------------------
    # build Transolver
    # -----------------------
    trans = get_model(args).Model(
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

    load_state_dict_safely(trans, args.ckpt_trans, device, strict=True)
    trans.eval()
    print(f"[Loaded Transolver ckpt] {args.ckpt_trans}")

    # -----------------------
    # build FNO
    # -----------------------
    cin = 5 if args.fun_dim == 3 else 6
    fno = FNO2d(
        in_channels=cin,
        out_channels=2,
        width=args.fno_width,
        modes1=args.fno_modes1,
        modes2=args.fno_modes2,
        n_layers=args.fno_layers
    ).to(device)

    load_state_dict_safely(fno, args.ckpt_fno, device, strict=True)
    fno.eval()
    print(f"[Loaded FNO ckpt] {args.ckpt_fno}")

    # pick 9 samples from test
    rng = np.random.default_rng(args.seed)
    if ntest <= 9:
        idx = np.arange(ntest)
    else:
        if args.pick == "random":
            idx = rng.choice(ntest, size=9, replace=False)
        if args.pick == "uniform":
            idx = np.linspace(0, ntest - 1, 9, dtype=int)
        if args.pick == "selected":
            idx = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90])

    selected = [test_samples[i] for i in idx]
    print(f"[Pick] indices={idx.tolist()}")

    # predict for both
    preds_trans = []
    preds_fno = []

    # FNO grid cache per sample (mapping can be reused across both predictor calls)
    grid_cache_list = [None] * len(selected)

    for k, s in enumerate(selected):
        uv_t = predict_uv_transolver_one_sample(
            s, trans, device, dtype,
            Lx=args.Lx,
            use_soft_dirichlet=args.use_soft_dirichlet,
            fun_dim=args.fun_dim
        )
        preds_trans.append(uv_t)

        uv_f, grid_cache = predict_uv_fno_one_sample(
            s, fno, device, dtype,
            Lx=args.Lx,
            use_soft_dirichlet=args.use_soft_dirichlet,
            fun_dim=args.fun_dim,
            grid_cache=grid_cache_list[k]
        )
        grid_cache_list[k] = grid_cache
        preds_fno.append(uv_f)

    out_path = os.path.join(args.out_dir, args.out_name)
    plot_8x9(
                selected, preds_trans, preds_fno, out_path,
                title="Q4 Hyperelastic: Transolver vs FNO (Inputs + Exact + Pred + Error)",
                add_soft_mask_to_force=True,
                Lx=args.Lx,
            )


if __name__ == "__main__":
    main()
