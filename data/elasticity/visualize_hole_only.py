import os
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 网格
# -----------------------------
Lx, Ly = 5.0, 5.0
Nx, Ny = 200, 200

xs = np.linspace(0.0, Lx, Nx)
ys = np.linspace(0.0, Ly, Ny)
X, Y = np.meshgrid(xs, ys)

# -----------------------------
# 孔洞函数
# -----------------------------
from data_generate import hole_mask_grf_blob
# 或：
# from fem_plate_hole_T3 import hole_mask_grf_multi_keep_solid_connected

# -----------------------------
# 输出目录
# -----------------------------
out_dir = "vis_holes_grf"
os.makedirs(out_dir, exist_ok=True)

# -----------------------------
# 批量生成
# -----------------------------
Nsamples = 1300
seed0 = 0

for i in range(Nsamples):
    seed = seed0 + i

    hole = hole_mask_grf_blob(
        X, Y,
        alpha=10.0,
        tau=7.0,
        seed=seed,
        hole_frac=0.12
    )

    plt.figure(figsize=(3.5, 3.5))
    plt.imshow(
        hole,
        origin="lower",
        cmap="gray",        # True=白=孔
        extent=[0, Lx, 0, Ly]
    )
    plt.axis("off")
    plt.title(f"GRF hole (seed={seed})", fontsize=8)

    plt.tight_layout(pad=0.1)
    plt.savefig(
        os.path.join(out_dir, f"hole_{i:04d}.png"),
        dpi=200
    )
    plt.close()

    if i % 50 == 0:
        print(f"Saved {i}/{Nsamples}")
