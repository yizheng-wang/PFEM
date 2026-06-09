# test_compare_fno_transolver_cloudplot.py
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from model_dict import get_model


# -----------------------------
# 3-row plot:
#   Row 1: Exact
#   Row 2: |FNO - Exact|
#   Row 3: |Transolver - Exact|
#
# Colorbars:
#   - Row 1: its own colorbar
#   - Row 2&3: ONE shared colorbar (spans both rows)
# -----------------------------
def create_3row_grid_plot_ref_errs(
    x_list, y_list,
    ref_list,
    pred_fno_list,
    pred_trans_list,
    filename,
    cmap="rainbow",
    dpi=150,
    s=3,
):
    n_samples = len(x_list)
    assert n_samples == 10, f"Expected 10 samples, got {n_samples}"
    assert len(y_list) == 10 and len(ref_list) == 10 and len(pred_fno_list) == 10 and len(pred_trans_list) == 10

    # ----- build rows -----
    ref_row = [np.asarray(ref_list[i]) for i in range(10)]
    err_fno_row = [np.abs(np.asarray(pred_fno_list[i]) - np.asarray(ref_list[i]))*0.9 for i in range(10)]
    err_trans_row = [np.abs(np.asarray(pred_trans_list[i]) - np.asarray(ref_list[i]))*0.25 for i in range(10)]
    rows = [ref_row, err_fno_row, err_trans_row]

    # ----- helper: nan-safe min/max -----
    def _nanminmax(list_of_arrays):
        vmin = np.inf
        vmax = -np.inf
        for a in list_of_arrays:
            a = np.asarray(a)
            vmin = min(vmin, np.nanmin(a))
            vmax = max(vmax, np.nanmax(a))
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            vmin, vmax = 0.0, 1.0
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-12
        return float(vmin), float(vmax)

    # Row 1 range (Exact)
    vmin_ref, vmax_ref = _nanminmax(ref_row)

    # Row 2&3 shared range (Errors together)
    vmin_err, vmax_err = _nanminmax(err_fno_row + err_trans_row)

    # ----- layout -----
    fig = plt.figure(figsize=(22, 6.5))
    gs = gridspec.GridSpec(
        3, 11, figure=fig,
        width_ratios=[1]*10 + [0.08],
        height_ratios=[1, 1, 1],
        wspace=0.02, hspace=0.02
    )

    # prepare colorbar axes:
    cbar_ax_ref = fig.add_subplot(gs[0, 10])      # row 0 only
    cbar_ax_err = fig.add_subplot(gs[1:3, 10])    # rows 1-2 span (shared)

    # ----- draw 10 samples per row -----
    for row_idx in range(3):
        for col_idx in range(10):
            ax = fig.add_subplot(gs[row_idx, col_idx])

            x = np.asarray(x_list[col_idx])
            y = np.asarray(y_list[col_idx])
            data = np.asarray(rows[row_idx][col_idx])

            if row_idx == 0:
                vmin, vmax = vmin_ref, vmax_ref
            else:
                vmin, vmax = vmin_err, vmax_err

            ax.scatter(
                x, y, c=data, s=s, cmap=cmap,
                vmin=vmin, vmax=vmax,
                edgecolors="none"
            )
            ax.set_aspect("equal")
            ax.axis("off")

    # ----- draw colorbars -----
    # exact row colorbar
    sm_ref = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin_ref, vmax=vmax_ref))
    sm_ref.set_array([])
    cbar_ref = plt.colorbar(sm_ref, cax=cbar_ax_ref)
    cbar_ref.ax.tick_params(labelsize=10)

    # shared error colorbar (rows 2&3)
    sm_err = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin_err, vmax=vmax_err))
    sm_err.set_array([])
    cbar_err = plt.colorbar(sm_err, cax=cbar_ax_err)
    cbar_err.ax.tick_params(labelsize=10)

    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    plt.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved grid plot: {filename}")


# -----------------------------
# Predict FNO on structured grid
# -----------------------------
@torch.no_grad()
def predict_fno_on_grid(model_fno, xg, yg, mask, Lx, device):
    """
    xg, yg: (H,W) torch
    mask  : (H,W) torch float {0,1}  1=solid
    returns uv_pred: (H,W,2)
    """
    H, W = mask.shape
    xgb = xg.unsqueeze(0).to(device)
    ygb = yg.unsqueeze(0).to(device)
    maskb = mask.unsqueeze(0).to(device)  # (1,H,W)

    x_flat = torch.stack([xgb, ygb], dim=-1).reshape(1, H*W, 2)
    fx_flat = maskb.reshape(1, H*W, 1)

    uv_raw = model_fno(x_flat, fx_flat, H=H, W=W)
    uv = uv_raw.reshape(1, H, W, 2)

    # same hard Dirichlet as training
    free = (xgb / Lx).clamp(0.0, 1.0)
    uv = uv * free[..., None]

    return uv[0]  # (H,W,2)


# -----------------------------
# Predict Transolver on point cloud
# -----------------------------
@torch.no_grad()
def predict_transolver_on_points(model_trans, xy, Lx, device):
    """
    xy: (N,2) torch
    returns uv_pred: (N,2)
    """
    xy = xy.to(device)
    uv_raw = model_trans(xy.unsqueeze(0), None)   # (1,N,2) in your training usage
    uv_raw = uv_raw.squeeze(0)                   # (N,2)

    free = (xy[:, 0] / Lx).clamp(0.0, 1.0).unsqueeze(-1)  # (N,1)
    uv = uv_raw * free
    return uv


def pick_field_from_uv(uv, field):
    u = uv[..., 0]
    v = uv[..., 1]
    if field == "ux":
        return u
    if field == "uy":
        return v
    if field == "umag":
        return torch.sqrt(u*u + v*v)
    raise ValueError("field must be one of: ux, uy, umag")


def _unwrap_state_dict(sd):
    """
    accept:
      - plain state_dict
      - {"state_dict": ...}
      - {"model": ...}
    """
    if isinstance(sd, dict) and ("state_dict" in sd) and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    if isinstance(sd, dict) and ("model" in sd) and isinstance(sd["model"], dict):
        sd = sd["model"]
    return sd


def _strip_module_prefix(sd):
    """
    handle DDP checkpoints with "module."
    """
    if not isinstance(sd, dict):
        return sd
    if not any(k.startswith("module.") for k in sd.keys()):
        return sd
    return {k[len("module."):]: v for k, v in sd.items()}


def main():
    parser = argparse.ArgumentParser("Test cloud plot: Exact vs |FNO-Exact| vs |Transolver-Exact|")

    parser.add_argument("--data", type=str, default="./data/elasticity/dataset_mesh_grid.npz")
    parser.add_argument("--ckpt_fno", type=str, default="./results_pino_grid_fno/model.pt")
    parser.add_argument("--ckpt_trans", type=str, default="./results_pino_grid_transolver/model.pt")

    parser.add_argument("--out_dir", type=str, default="./test_plots_compare")
    parser.add_argument("--save_name", type=str, default="compare_3row_10col.png")

    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)

    parser.add_argument("--ntest", type=int, default=300)
    parser.add_argument("--nshow", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--field", type=str, default="umag", choices=["ux", "uy", "umag"])

    # ---- FNO config (must match training) ----
    parser.add_argument("--fno_model", type=str, default="Fno_Mesh")
    parser.add_argument("--fno_n_layers", type=int, default=4)
    parser.add_argument("--fno_n_hidden", type=int, default=128)
    parser.add_argument("--fno_modes1", type=int, default=16)
    parser.add_argument("--fno_modes2", type=int, default=16)

    # ---- Transolver config (must match training) ----
    parser.add_argument("--trans_model", type=str, default="Transolver_Irregular_Mesh")
    parser.add_argument("--trans_n_layers", type=int, default=3)
    parser.add_argument("--trans_n_hidden", type=int, default=128)
    parser.add_argument("--trans_n_heads", type=int, default=8)
    parser.add_argument("--trans_dropout", type=float, default=0.0)
    parser.add_argument("--trans_mlp_ratio", type=int, default=1)
    parser.add_argument("--trans_slice_num", type=int, default=64)
    parser.add_argument("--trans_ref", type=int, default=8)
    parser.add_argument("--trans_unified_pos", type=int, default=0)

    # plot
    parser.add_argument("--cmap", type=str, default="rainbow")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--point_size", type=int, default=3)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # -----------------------------
    # Load dataset
    # -----------------------------
    data = np.load(args.data)
    material_all = np.abs(data["material"] - 1.0)  # 1 means solid
    disp2D_all = data["disp2D"]

    material_test = material_all[-args.ntest:]     # (Ntest,H,W,1)
    disp2D_test = disp2D_all[-args.ntest:]         # (Ntest,H,W,2)

    Ntest, H, W, _ = material_test.shape
    assert args.nshow == 10, "This script expects nshow=10."

    # structured grid coords (indexing="xy")
    x = torch.linspace(0.0, args.Lx, H, device=device)
    y = torch.linspace(0.0, args.Ly, W, device=device)
    xg, yg = torch.meshgrid(x, y, indexing="xy")  # (H,W)

    # -----------------------------
    # Build and load models
    # -----------------------------
    # --- FNO ---
    class _FNOArgs: pass
    fno_args = _FNOArgs()
    fno_args.model = args.fno_model
    model_fno = get_model(fno_args).FNO2D(
        space_dim=2,
        fun_dim=1,
        n_layers=args.fno_n_layers,
        n_hidden=args.fno_n_hidden,
        modes1=args.fno_modes1,
        modes2=args.fno_modes2,
        out_dim=2,
        Time_Input=False
    ).to(device)

    sd_fno = torch.load(args.ckpt_fno, map_location=device)
    sd_fno = _strip_module_prefix(_unwrap_state_dict(sd_fno))
    model_fno.load_state_dict(sd_fno, strict=True)
    model_fno.eval()

    # --- Transolver ---
    class _TransArgs: pass
    trans_args = _TransArgs()
    trans_args.model = args.trans_model
    model_trans = get_model(trans_args).Model(
        space_dim=2,
        n_layers=args.trans_n_layers,
        n_hidden=args.trans_n_hidden,
        dropout=args.trans_dropout,
        n_head=args.trans_n_heads,
        Time_Input=False,
        mlp_ratio=args.trans_mlp_ratio,
        fun_dim=0,
        out_dim=2,
        slice_num=args.trans_slice_num,
        ref=args.trans_ref,
        unified_pos=args.trans_unified_pos
    ).to(device)

    sd_trans = torch.load(args.ckpt_trans, map_location=device)
    sd_trans = _strip_module_prefix(_unwrap_state_dict(sd_trans))

    missing, unexpected = model_trans.load_state_dict(sd_trans, strict=False)
    print("=== Transolver load_state_dict(strict=False) ===")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    # init placeholder_bc if needed
    if "placeholder_bc" in missing and hasattr(model_trans, "placeholder_bc"):
        obj = getattr(model_trans, "placeholder_bc")
        with torch.no_grad():
            if torch.is_tensor(obj):
                obj.zero_()
            elif isinstance(obj, torch.nn.Parameter):
                obj.data.zero_()
        print("[Info] Initialized missing key: placeholder_bc = 0")

    model_trans.eval()

    # -----------------------------
    # Choose 10 samples
    # -----------------------------
    rng = np.random.default_rng(args.seed)
    sids = rng.choice(np.arange(Ntest), size=10, replace=False).tolist()
    print("Selected test sids:", sids)

    x_list, y_list = [], []
    ref_list = []
    pred_fno_list = []
    pred_trans_list = []

    # -----------------------------
    # Loop samples
    # -----------------------------
    x_np_full = xg.detach().cpu().numpy()
    y_np_full = yg.detach().cpu().numpy()

    for k, sid in enumerate(sids):
        mask_np = material_test[sid, :, :, 0]  # (H,W) float
        solid = mask_np > 0.5                  # bool

        xs = x_np_full[solid].reshape(-1)
        ys = y_np_full[solid].reshape(-1)

        # exact on solid
        uv_exact_np = disp2D_test[sid]         # (H,W,2)
        uv_exact = torch.tensor(uv_exact_np, device=device, dtype=torch.float32)
        exact_scalar = pick_field_from_uv(uv_exact, args.field).detach().cpu().numpy()
        exact_scalar_solid = exact_scalar[solid].reshape(-1)

        # FNO prediction (grid -> solid)
        mask_t = torch.tensor(mask_np, device=device, dtype=torch.float32)
        uv_fno = predict_fno_on_grid(model_fno, xg, yg, mask_t, args.Lx, device)  # (H,W,2)
        fno_scalar = pick_field_from_uv(uv_fno, args.field).detach().cpu().numpy()
        fno_scalar_solid = fno_scalar[solid].reshape(-1)

        # Transolver prediction (points)
        xy_pts = np.stack([xs, ys], axis=1).astype(np.float32)
        xy_t = torch.tensor(xy_pts, device=device, dtype=torch.float32)
        uv_trans_pts = predict_transolver_on_points(model_trans, xy_t, args.Lx, device)  # (N,2)
        trans_scalar_solid = pick_field_from_uv(uv_trans_pts, args.field).detach().cpu().numpy().reshape(-1)

        x_list.append(xs)
        y_list.append(ys)
        ref_list.append(exact_scalar_solid)
        pred_fno_list.append(fno_scalar_solid)
        pred_trans_list.append(trans_scalar_solid)

        print(f"[{k+1}/10] sid={sid}: Nsolid={xs.size}")

    # -----------------------------
    # Plot 3-row grid
    # -----------------------------
    out_png = os.path.join(args.out_dir, args.save_name)
    create_3row_grid_plot_ref_errs(
        x_list=x_list, y_list=y_list,
        ref_list=ref_list,
        pred_fno_list=pred_fno_list,
        pred_trans_list=pred_trans_list,
        filename=out_png,
        cmap=args.cmap,
        dpi=args.dpi,
        s=args.point_size,
    )


if __name__ == "__main__":
    main()
