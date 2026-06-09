import numpy as np
import matplotlib.pyplot as plt
import os

# -----------------------------
# Load data
# -----------------------------
data = np.load("./dataset.npz", allow_pickle=True)

coord = data["coord"]
tri = data["tri"]

Nsamples = len(coord)
print("Nsamples =", Nsamples)

# -----------------------------
# Output directory
# -----------------------------
out_dir = "vis_mesh"
os.makedirs(out_dir, exist_ok=True)

# -----------------------------
# Loop and save mesh only
# -----------------------------
for sid in range(Nsamples):
    print(f"Saving mesh {sid}/{Nsamples-1}")

    xy = coord[sid]
    tri0 = tri[sid]

    plt.figure(figsize=(5, 5))
    plt.triplot(
        xy[:, 0], xy[:, 1], tri0,
        linewidth=0.25, color="black"
    )
    plt.gca().set_aspect("equal")

    # 👇 关键两行
    plt.axis("off")

    plt.tight_layout(pad=0)
    plt.savefig(
        os.path.join(out_dir, f"mesh_{sid:03d}.png"),
        dpi=80,
        bbox_inches="tight",
        pad_inches=0
    )
    plt.close()

print("✅ All mesh figures saved.")
