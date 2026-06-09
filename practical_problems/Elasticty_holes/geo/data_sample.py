import os
import numpy as np
import matplotlib.pyplot as plt
import argparse


def save_mask_image(mask, save_path):
    """
    mask: (Ny, Nx), 1 = solid, 0 = void
    """
    plt.figure(figsize=(2.0, 2.0))
    plt.imshow(mask, cmap="gray_r", origin="lower")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=150)
    plt.close()


def visualize_all_material_masks(material, out_dir, prefix="sample"):
    """
    material: (N, Ny, Nx, 1)
    """
    os.makedirs(out_dir, exist_ok=True)
    N = material.shape[0]

    for i in range(N):
        mask = material[i, :, :, 0]
        save_path = os.path.join(out_dir, f"{prefix}_{i:04d}.png")
        save_mask_image(mask, save_path)

        if i % 100 == 0:
            print(f"[mask] saved {i}/{N}")


def main():
    parser = argparse.ArgumentParser("Visualize material distribution only")
    parser.add_argument(
        "--path",
        type=str,
        default="./data/elasticity/PlateHole_LxW_5.0x5.0_s200x200_n1300.npz"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./material_masks"
    )
    args = parser.parse_args()

    # ---- load dataset ----
    data = np.load(args.path)

    # 原始数据里：1 = void, 0 = solid
    # 你之前的写法是：abs(material - 1.0)
    material = np.abs(data["material"] - 1.0)   # (N, Ny, Nx, 1)

    print(f"Dataset loaded: {material.shape[0]} samples")

    # ---- visualize ----
    visualize_all_material_masks(
        material,
        out_dir=args.out_dir,
        prefix="mask"
    )

    print("All material masks saved.")


if __name__ == "__main__":
    main()
