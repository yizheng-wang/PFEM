import os
import argparse
import numpy as np
import torch
import json
from model_dict import get_model
from utils.normalizer import UnitTransformer
import matplotlib.pyplot as plt
import random

# -----------------------------
# Elasticity matrix
# -----------------------------
def elasticity_matrix(E, nu, mode="plane_stress", device="cpu", dtype=torch.float32):
    if mode == "plane_stress":
        fac = E / (1.0 - nu**2)
        C = fac * torch.tensor([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ], device=device, dtype=dtype)
    else:
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        C = fac * torch.tensor([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]
        ], device=device, dtype=dtype)
    return C

def total_potential_energy_Q4(
    xg, yg, mask,
    model, C,
    traction=(1.0, 0.0),
    Lx=5.0,
    dtype=torch.float32
):
    """
    Q4 bilinear element, structured grid, indexing="xy"

    Convention (VERY IMPORTANT):
      xg, yg, mask shape: (B, Ny, Nx)
      dim-0: y-direction
      dim-1: x-direction
    """

    device = xg.device
    B, Ny, Nx = mask.shape
    tx, ty = traction

    # -------------------------------------------------
    # 1) Model prediction on nodes
    # -------------------------------------------------
    x_flat = torch.stack([xg, yg], dim=-1).reshape(B, Ny * Nx, 2)
    fx_flat = mask.reshape(B, Ny * Nx, 1)

    uv_raw = model(x_flat, fx_flat, H=Ny, W=Nx)
    uv = uv_raw.reshape(B, Ny, Nx, 2)

    # Hard Dirichlet at x=0
    free = (xg / Lx).clamp(0.0, 1.0)
    uv = uv * free[..., None]

    u = uv[..., 0]
    v = uv[..., 1]

    # -------------------------------------------------
    # 2) Geometry: dx, dy (indexing="xy")
    # -------------------------------------------------
    dx = (xg[0, 0, 1] - xg[0, 0, 0]).abs()
    dy = (yg[0, 1, 0] - yg[0, 0, 0]).abs()

    if dx <= 0 or dy <= 0:
        raise ValueError(f"Bad dx/dy: dx={dx}, dy={dy}")

    dx = dx.expand(B)
    dy = dy.expand(B)

    detJ = (dx * dy) / 4.0

    inv_dx = (2.0 / dx)[:, None, None]
    inv_dy = (2.0 / dy)[:, None, None]

    # -------------------------------------------------
    # 3) Q4 nodal values (xy version)
    #
    #  4 ---- 3
    #  |      |
    #  1 ---- 2
    #
    # -------------------------------------------------
    u1 = u[:, 0:-1, 0:-1]
    u2 = u[:, 0:-1, 1: ]
    u3 = u[:, 1: , 1: ]
    u4 = u[:, 1: , 0:-1]

    v1 = v[:, 0:-1, 0:-1]
    v2 = v[:, 0:-1, 1: ]
    v3 = v[:, 1: , 1: ]
    v4 = v[:, 1: , 0:-1]

    m1 = mask[:, 0:-1, 0:-1]
    m2 = mask[:, 0:-1, 1: ]
    m3 = mask[:, 1: , 1: ]
    m4 = mask[:, 1: , 0:-1]

    me = 0.25 * (m1 + m2 + m3 + m4)

    # -------------------------------------------------
    # 4) Internal energy (2x2 Gauss)
    # -------------------------------------------------
    a = 1.0 / np.sqrt(3.0)
    gauss = [(-a, -a), (a, -a), (a, a), (-a, a)]

    U = torch.zeros((), device=device, dtype=dtype)

    for xi, eta in gauss:
        dN1_dxi  = -0.25 * (1 - eta)
        dN2_dxi  =  0.25 * (1 - eta)
        dN3_dxi  =  0.25 * (1 + eta)
        dN4_dxi  = -0.25 * (1 + eta)

        dN1_deta = -0.25 * (1 - xi)
        dN2_deta = -0.25 * (1 + xi)
        dN3_deta =  0.25 * (1 + xi)
        dN4_deta =  0.25 * (1 - xi)

        dN1_dx = dN1_dxi * inv_dx
        dN2_dx = dN2_dxi * inv_dx
        dN3_dx = dN3_dxi * inv_dx
        dN4_dx = dN4_dxi * inv_dx

        dN1_dy = dN1_deta * inv_dy
        dN2_dy = dN2_deta * inv_dy
        dN3_dy = dN3_deta * inv_dy
        dN4_dy = dN4_deta * inv_dy

        du_dx = dN1_dx*u1 + dN2_dx*u2 + dN3_dx*u3 + dN4_dx*u4
        dv_dy = dN1_dy*v1 + dN2_dy*v2 + dN3_dy*v3 + dN4_dy*v4
        du_dy = dN1_dy*u1 + dN2_dy*u2 + dN3_dy*u3 + dN4_dy*u4
        dv_dx = dN1_dx*v1 + dN2_dx*v2 + dN3_dx*v3 + dN4_dx*v4

        strain = torch.stack([du_dx, dv_dy, du_dy + dv_dx], dim=-1)
        stress = torch.einsum("...i,ij->...j", strain, C)
        w = 0.5 * torch.sum(strain * stress, dim=-1)

        U = U + torch.sum(w * me * detJ[:, None, None])

    # -------------------------------------------------
    # 5) External work on right boundary (x = Lx)
    # -------------------------------------------------
    uR = u[:, :, -1]
    vR = v[:, :, -1]
    mR = mask[:, :, -1]

    u2e = uR[:, 0:-1]
    u3e = uR[:, 1: ]
    v2e = vR[:, 0:-1]
    v3e = vR[:, 1: ]
    me_edge = 0.5 * (mR[:, 0:-1] + mR[:, 1:])

    Wext = torch.zeros((), device=device, dtype=dtype)

    for eta in [-a, a]:
        N2 = 0.5 * (1 - eta)
        N3 = 0.5 * (1 + eta)

        ugp = N2*u2e + N3*u3e
        vgp = N2*v2e + N3*v3e

        Wext = Wext + torch.sum(
            (tx*ugp + ty*vgp) * me_edge * (dy[:, None] * 0.5)
        )

    Pi = U - Wext
    return Pi, U.detach(), Wext.detach(), uv


def evaluate_dataset_Q4(
    material, disp2D,
    model, C,
    xg, yg,
    args, device, dtype
):
    """
    Rel-L2 error evaluated ONLY on solid domain.

    material: (Ntest, H, W, 1)   1 = solid, 0 = void
    disp2D  : (Ntest, H, W, 2)
    """

    model.eval()

    rel_l2_u_list = []
    rel_l2_v_list = []

    eps = 1e-12  # 防止除零

    with torch.no_grad():
        for i in range(material.shape[0]):

            # -----------------------------
            # data
            # -----------------------------
            mask = torch.tensor(
                material[i, :, :, 0],
                device=device,
                dtype=dtype
            )                       # (H,W)

            uv_exact = torch.tensor(
                disp2D[i],
                device=device,
                dtype=dtype
            )                       # (H,W,2)

            xgb = xg.unsqueeze(0)
            ygb = yg.unsqueeze(0)

            # -----------------------------
            # prediction
            # -----------------------------
            Pi, U, W, uv_pred = total_potential_energy_Q4(
                xgb, ygb,
                mask.unsqueeze(0),
                model, C,
                traction=(args.tx, args.ty),
                Lx=args.Lx,
                dtype=dtype
            )

            uv_pred = uv_pred[0]    # (H,W,2)

            # -----------------------------
            # solid-domain mask
            # -----------------------------
            solid = mask > 0.5      # bool (H,W)

            # -----------------------------
            # errors (solid only)
            # -----------------------------
            err_u = (uv_pred[..., 0] - uv_exact[..., 0])[solid]
            err_v = (uv_pred[..., 1] - uv_exact[..., 1])[solid]

            ref_u = uv_exact[..., 0][solid]
            ref_v = uv_exact[..., 1][solid]

            # -----------------------------
            # L2 norms
            # -----------------------------
            l2_u = torch.sqrt(torch.mean(err_u ** 2))
            l2_v = torch.sqrt(torch.mean(err_v ** 2))

            ref_u = torch.sqrt(torch.mean(ref_u ** 2)) + eps
            ref_v = torch.sqrt(torch.mean(ref_v ** 2)) + eps

            rel_l2_u_list.append((l2_u / ref_u).item())
            rel_l2_v_list.append((l2_v / ref_v).item())

    return {
        "mean_rel_L2_u": float(np.mean(rel_l2_u_list)),
        "mean_rel_L2_v": float(np.mean(rel_l2_v_list)),
        "std_rel_L2_u":  float(np.std(rel_l2_u_list)),
        "std_rel_L2_v":  float(np.std(rel_l2_v_list)),
    }


def visualize_one_Q4(
    material, disp2D,
    model, C,
    xg, yg,
    args, device, dtype,
    sid=0, tag="final"
):
    model.eval()

    mask = torch.tensor(material[sid, :, :, 0], device=device, dtype=dtype)
    uv_exact = torch.tensor(disp2D[sid], device=device, dtype=dtype)

    with torch.no_grad():
        Pi, U, W, uv_pred = total_potential_energy_Q4(
            xg.unsqueeze(0), yg.unsqueeze(0),
            mask.unsqueeze(0),
            model, C,
            traction=(args.tx, args.ty),
            Lx=args.Lx,
            dtype=dtype
        )

    uv_pred = uv_pred[0]

    err = uv_pred - uv_exact

    # 相对误差
    l2_u = torch.sqrt(torch.mean(err[..., 0] ** 2))
    l2_v = torch.sqrt(torch.mean(err[..., 1] ** 2))
    ref_u = torch.sqrt(torch.mean(uv_exact[..., 0] ** 2))
    ref_v = torch.sqrt(torch.mean(uv_exact[..., 1] ** 2))

    rel_l2_u = (l2_u / ref_u).item()
    rel_l2_v = (l2_v / ref_v).item()

    print(
        f"[viz Q4 sid={sid}] Pi={Pi.item():.3e}  "
        f"L2(u)={rel_l2_u:.3e}  L2(v)={rel_l2_v:.3e}"
    )

    # --------- numpy ----------
    x = xg.cpu().numpy()
    y = yg.cpu().numpy()

    u_pred = uv_pred[..., 0].cpu().numpy()
    v_pred = uv_pred[..., 1].cpu().numpy()
    u_exact = uv_exact[..., 0].cpu().numpy()
    v_exact = uv_exact[..., 1].cpu().numpy()

    u_err = u_pred - u_exact
    v_err = v_pred - v_exact

    umag_pred = np.sqrt(u_pred**2 + v_pred**2)
    umag_exact = np.sqrt(u_exact**2 + v_exact**2)
    umag_err = np.sqrt(u_err**2 + v_err**2)

    mask_np = material[sid, :, :, 0] > 0   # True = solid

    def save_field(val, name):
        val_plot = val.copy()
        val_plot[~mask_np] = np.nan        # <<< 关键一行

        plt.figure(figsize=(6, 5))
        plt.pcolormesh(
            x, y, val_plot,
            shading="auto",
            cmap="coolwarm"
        )
        plt.colorbar()
        plt.gca().set_aspect("equal")
        plt.title(f"{name} ({tag}) sid={sid}")
        plt.tight_layout()
        plt.savefig(
            os.path.join(args.out_dir, f"{name}_{tag}_sid{sid}.png"),
            dpi=300
        )
        plt.close()

    def save_combined_field(pred, exact, err, name, err_label, title_extra=""):
        """
        在一张图中显示：
        - Prediction
        - Exact
        - Error
        使用 pcolormesh + NaN mask（显示孔洞）
        """

        pred_p = pred.copy()
        exact_p = exact.copy()
        err_p = err.copy()

        # mask 掉孔洞
        pred_p[~mask_np] = np.nan
        exact_p[~mask_np] = np.nan
        err_p[~mask_np] = np.nan

        # pred / exact 统一颜色范围
        vmin = np.nanmin([pred_p.min(), exact_p.min()])
        vmax = np.nanmax([pred_p.max(), exact_p.max()])

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # --- Prediction ---
        im0 = axes[0].pcolormesh(
            x, y, pred_p,
            shading="auto",
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax
        )
        axes[0].set_aspect("equal")
        axes[0].set_title("Prediction")
        plt.colorbar(im0, ax=axes[0])

        # --- Exact ---
        im1 = axes[1].pcolormesh(
            x, y, exact_p,
            shading="auto",
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax
        )
        axes[1].set_aspect("equal")
        axes[1].set_title("Exact")
        plt.colorbar(im1, ax=axes[1])

        # --- Error ---
        im2 = axes[2].pcolormesh(
            x, y, err_p,
            shading="auto",
            cmap="coolwarm"
        )
        axes[2].set_aspect("equal")
        axes[2].set_title(f"Error ({err_label})")
        plt.colorbar(im2, ax=axes[2])

        fig.suptitle(
            f"{name} ({tag}) sid={sid} {title_extra}",
            fontsize=14
        )

        for ax in axes:
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        plt.tight_layout()
        plt.savefig(
            os.path.join(args.out_dir, f"{name}_combined_{tag}_sid{sid}.png"),
            dpi=300
        )
        plt.close()


    save_field(u_pred,  "ux_pred")
    save_field(u_exact, "ux_exact")
    save_field(u_err,   "ux_error")

    save_field(v_pred,  "uy_pred")
    save_field(v_exact, "uy_exact")
    save_field(v_err,   "uy_error")

    save_field(umag_pred,  "umag_pred")
    save_field(umag_exact, "umag_exact")
    save_field(umag_err,   "umag_error")

    # --- 组合图（Prediction / Exact / Error）---
    save_combined_field(
        u_pred, u_exact, u_err,
        name="ux",
        err_label=f"L2={rel_l2_u:.3e}",
        title_extra=f"Pi={Pi.item():.2e}"
    )

    save_combined_field(
        v_pred, v_exact, v_err,
        name="uy",
        err_label=f"L2={rel_l2_v:.3e}",
        title_extra=f"Pi={Pi.item():.2e}"
    )

    linf = np.nanmax(umag_err)
    save_combined_field(
        umag_pred, umag_exact, umag_err,
        name="umag",
        err_label=f"Linf={linf:.3e}",
        title_extra=f"Pi={Pi.item():.2e}"
    )

# -----------------------------
# Training
# -----------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- load data ----
    data = np.load(args.path)
    material = np.abs(data["material"] - 1.0)[:args.ntrain]  # (B,H,W,1)
    disp = data["disp2D"][:args.ntrain]

    material_test = np.abs(data["material"] - 1.0)[-args.ntest:]  # 1 means solid
    disp2D_test = data["disp2D"][-args.ntest:]

    B, H, W, _ = material.shape
    dx = args.Lx / (H - 1)
    dy = args.Ly / (W - 1)

	# ---- grid ----
    x = torch.linspace(0, args.Lx, H, device=device)
    y = torch.linspace(0, args.Ly, W, device=device)
    xg, yg = torch.meshgrid(x, y, indexing="xy")

    xg = torch.tensor(xg, device=device, dtype=torch.float32)
    yg = torch.tensor(yg, device=device, dtype=torch.float32)

    # ---- model ----
    model = get_model(args).FNO2D(
        space_dim=2,
        fun_dim=1,
        n_layers=args.n_layers,
        n_hidden=args.n_hidden,
        modes1=args.modes1,
        modes2=args.modes2,
        out_dim=2,
        Time_Input=False
    ).to(device)

    C = elasticity_matrix(args.E, args.nu, args.mode, device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 用于记录 metrics 历史
    metrics_history = []

    for it in range(1, args.iters + 1):
        ids = np.random.choice(args.ntrain, args.batch_size, replace=False)

        mask = torch.tensor(material[ids, :, :, 0], device=device, dtype=torch.float32)
        xgb = xg[None].repeat(args.batch_size, 1, 1)
        ygb = yg[None].repeat(args.batch_size, 1, 1)

        Pi, U, Wext, uv = total_potential_energy_Q4(
            xgb, ygb, mask,
            model, C,
            traction=(args.tx, args.ty),
            Lx=args.Lx,
            dtype=torch.float32
        )

        opt.zero_grad()
        Pi.backward()
        opt.step()

        if it % args.print_every == 0:
            print(f"[{it:6d}] Pi={Pi.item():.6e}  U={U.item():.6e}  W={Wext.item():.6e}")

        if it % args.save_every == 0 or it == args.iters:
            torch.save(model.state_dict(), os.path.join(args.out_dir, "model.pt"))

            visualize_one_Q4(
                material_test, disp2D_test,
                model, C,
                xg, yg,
                args, device, dtype=torch.float32,
                sid=random.randint(0, args.ntest-1), tag=f"it{it}"
            )

            metrics = evaluate_dataset_Q4(
                material_test, disp2D_test,
                model, C,
                xg, yg,
                args, device, dtype=torch.float32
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

    torch.save(model.state_dict(), os.path.join(args.out_dir, "model.pt"))
    print("Training finished.")
    print(f"Metrics history saved to: {os.path.join(args.out_dir, 'metrics_history.json')}")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser("FNO-Mesh PINO (structured grid)")

    parser.add_argument("--path", type=str, default="./data/elasticity/dataset_mesh_grid.npz")
    parser.add_argument("--Lx", type=float, default=5.0)
    parser.add_argument("--Ly", type=float, default=5.0)

    parser.add_argument("--E", type=float, default=100.0)
    parser.add_argument("--nu", type=float, default=0.25)
    parser.add_argument("--mode", type=str, default="plane_stress")

    parser.add_argument("--tx", type=float, default=1.0)
    parser.add_argument("--ty", type=float, default=0.0)

    parser.add_argument("--model", type=str, default="Fno_Mesh")
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_hidden", type=int, default=128)

    parser.add_argument("--modes1", type=int, default=16)
    parser.add_argument("--modes2", type=int, default=16)

    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--iters", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--print_every", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=100)

    parser.add_argument("--ntrain", type=int, default=1000)
    parser.add_argument("--ntest", type=int, default=300)
    parser.add_argument("--out_dir", type=str, default="./results_pino_grid_fno")
    parser.add_argument('--save_name', type=str, default='elas_Fno_pino')


    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
