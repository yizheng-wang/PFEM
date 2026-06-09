import os
import json
import numpy as np
import h5py
from pathlib import Path

def assert_same(a, b, name, atol=0.0):
    if a.shape != b.shape:
        raise ValueError(f"[{name}] shape mismatch: {a.shape} vs {b.shape}")
    if atol == 0.0:
        if not np.array_equal(a, b):
            raise ValueError(f"[{name}] content mismatch (array_equal failed)")
    else:
        if not np.allclose(a, b, atol=atol, rtol=0.0):
            raise ValueError(f"[{name}] content mismatch (allclose failed, atol={atol})")

def load_npz(path):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

def merge_folders(
    src_root=".",
    src_prefix="physics_training_data_",
    idx_start=1,
    idx_end=20,
    out_dir="physics_training_data",
    overwrite=False,
    regen_split=True,
    train_ratio=0.7,
    val_ratio=0.15,
    seed=1234,
):
    src_root = Path(src_root)
    out_dir = Path(out_dir)

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output dir exists: {out_dir}. Set overwrite=True to overwrite.")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # 1) Collect source folders
    # -----------------------------
    src_dirs = []
    for i in range(idx_start, idx_end + 1):
        d = src_root / f"{src_prefix}{i}"
        if not d.exists():
            raise FileNotFoundError(f"Missing folder: {d}")
        src_dirs.append(d)

    # -----------------------------
    # 2) Check mesh_info / boundary_info consistency
    # -----------------------------
    mesh0 = load_npz(src_dirs[0] / "mesh_info.npz")
    bnd0  = load_npz(src_dirs[0] / "boundary_info.npz")

    # Save mesh & boundary directly into output (after checking consistency)
    for d in src_dirs[1:]:
        mesh_i = load_npz(d / "mesh_info.npz")
        bnd_i  = load_npz(d / "boundary_info.npz")

        # mesh
        for k in mesh0.keys():
            assert_same(mesh0[k], mesh_i[k], f"mesh_info[{k}]", atol=0.0)

        # boundary
        for k in bnd0.keys():
            assert_same(bnd0[k], bnd_i[k], f"boundary_info[{k}]", atol=0.0)

    # Write mesh_info.npz / boundary_info.npz
    np.savez(out_dir / "mesh_info.npz", **mesh0)
    np.savez(out_dir / "boundary_info.npz", **bnd0)

    # -----------------------------
    # 3) Merge HDF5
    # -----------------------------
    # Inspect datasets structure from first file
    h5_0_path = src_dirs[0] / "hyperelastic_dataset_physics.h5"
    with h5py.File(h5_0_path, "r") as f0:
        keys = list(f0.keys())
        # Assume all datasets are sample-major: shape[0] = num_samples_in_file
        dset_specs = {}
        for k in keys:
            ds = f0[k]
            dset_specs[k] = {
                "dtype": ds.dtype,
                "shape_tail": ds.shape[1:],   # everything except sample dim
                "compression": ds.compression,
                "chunks": ds.chunks,
            }

    # Count total samples + collect per-folder successful/failed from attrs
    total_samples = 0
    total_success = 0
    all_failed = []

    src_num_samples = []
    for d in src_dirs:
        with h5py.File(d / "hyperelastic_dataset_physics.h5", "r") as f:
            ns = int(f.attrs.get("num_samples", f[keys[0]].shape[0]))
            ss = int(f.attrs.get("successful_samples", ns))
            failed_str = f.attrs.get("failed_samples", "[]")
            # failed_str may be stored as string repr
            try:
                failed_list = eval(failed_str) if isinstance(failed_str, str) else list(failed_str)
            except Exception:
                failed_list = []
            # convert to global indices later
            src_num_samples.append(ns)
            total_samples += ns
            total_success += ss
            all_failed.append(failed_list)

    out_h5_path = out_dir / "hyperelastic_dataset_physics.h5"
    if out_h5_path.exists() and overwrite:
        out_h5_path.unlink()

    with h5py.File(out_h5_path, "w") as fout:
        # create output datasets
        out_dsets = {}
        for k, spec in dset_specs.items():
            shape = (total_samples, ) + tuple(spec["shape_tail"])
            # keep compression if exists, else no compression
            kwargs = {}
            if spec["compression"] is not None:
                kwargs["compression"] = spec["compression"]
            # chunks: if original has chunks, keep; else let h5py decide
            if spec["chunks"] is not None:
                # chunks must match dimensionality
                kwargs["chunks"] = (min(spec["chunks"][0], total_samples),) + tuple(spec["chunks"][1:])
            out_dsets[k] = fout.create_dataset(k, shape=shape, dtype=spec["dtype"], **kwargs)

        # copy/merge data
        offset = 0
        global_failed = []
        for folder_idx, d in enumerate(src_dirs):
            in_h5_path = d / "hyperelastic_dataset_physics.h5"
            with h5py.File(in_h5_path, "r") as fin:
                ns = int(fin.attrs.get("num_samples", fin[keys[0]].shape[0]))

                # Sanity check structure matches
                for k in keys:
                    if k not in fin:
                        raise KeyError(f"Missing dataset '{k}' in {in_h5_path}")
                    if fin[k].shape[1:] != dset_specs[k]["shape_tail"]:
                        raise ValueError(
                            f"Dataset '{k}' tail shape mismatch in {in_h5_path}: "
                            f"{fin[k].shape[1:]} vs {dset_specs[k]['shape_tail']}"
                        )

                # Copy blocks
                for k in keys:
                    out_dsets[k][offset:offset+ns, ...] = fin[k][...]

                # convert failed indices to global
                failed_list = all_failed[folder_idx]
                for fi in failed_list:
                    global_failed.append(int(offset + fi))

            offset += ns

        # set attrs (use first file's attrs as base, then override key ones)
        with h5py.File(h5_0_path, "r") as f0:
            for ak, av in f0.attrs.items():
                # copy everything as-is first
                fout.attrs[ak] = av

        # override key attrs
        fout.attrs["num_samples"] = total_samples
        fout.attrs["successful_samples"] = total_success
        fout.attrs["failed_samples"] = str(sorted(global_failed))

        # If you want to ensure correct Nx,Ny,n_nodes etc, keep from mesh0
        # (you saved mesh_info/boundary_info already)
        # But also keep the commonly used ones if present:
        if "n_nodes" in fout.attrs:
            fout.attrs["n_nodes"] = int(mesh0["nodes"].shape[0])

    # -----------------------------
    # 4) split_indices.json
    # -----------------------------
    if regen_split:
        rng = np.random.default_rng(seed)
        indices = np.arange(total_samples, dtype=int)
        rng.shuffle(indices)

        n_train = int(total_samples * train_ratio)
        n_val = int(total_samples * val_ratio)
        n_test = total_samples - n_train - n_val

        split_indices = {
            "train": indices[:n_train].tolist(),
            "val": indices[n_train:n_train+n_val].tolist(),
            "test": indices[n_train+n_val:].tolist(),
        }
        with open(out_dir / "split_indices.json", "w", encoding="utf-8") as f:
            json.dump(split_indices, f, indent=2)

    print("\n✅ Merge done!")
    print(f"Output dir: {out_dir.resolve()}")
    print(f"Total samples: {total_samples}")
    if regen_split:
        print("Split file: split_indices.json regenerated.")

if __name__ == "__main__":
    merge_folders(
        src_root=".",              # 改成你的路径（如果不在当前目录）
        src_prefix="physics_training_data_",
        idx_start=1,
        idx_end=20,
        out_dir="physics_training_data_beam",
        overwrite=False,           # 如果你确定要覆盖已有 physics_training_data，设 True
        regen_split=True,          # 是否重新生成 split
        train_ratio=0.7,
        val_ratio=0.15,
        seed=1234,
    )
