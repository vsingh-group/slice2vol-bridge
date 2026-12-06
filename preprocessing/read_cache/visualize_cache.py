"""
Visualize slices from an HDF5 cache file.

Modes:
  first   -- first N slices from the slice_map  (default)
  single  -- evenly sampled slices from one volume
  random  -- randomly sampled slices from the cache

Usage:
  python visualize_cache.py <cache.h5> [--mode first|single|random]
                            [--num_slices 100] [--vol_idx 0] [--seed 42]
                            [--out output.png]
"""

import argparse
import os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _extract_slice(volume, si_axis, slice_idx):
    if si_axis == 0:
        return volume[slice_idx, :, :]
    elif si_axis == 1:
        return volume[:, slice_idx, :]
    else:
        return volume[:, :, slice_idx]


def visualize_cache_slices(cache_file, num_slices=100, grid_size=(10, 10),
                           output_file="slice_visualization.png", figsize=(20, 20)):
    """Visualize the first N slices from the slice_map (across all volumes)."""
    with h5py.File(cache_file, "r") as f:
        total_slices = f["metadata"].attrs.get("total_slices", 0)
        print(f"Total slices in cache: {total_slices}")
        if total_slices == 0:
            print("No slices found in cache!"); return

        slice_map = f["slice_map"][:]
        n = min(num_slices, len(slice_map))
        print(f"Visualizing first {n} slices...")

        rows, cols = grid_size
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        fig.suptitle(f"First {n} Slices from Cache", fontsize=16, y=0.995)
        axes_flat = axes.flatten()

        for i in range(n):
            info       = slice_map[i]
            vol_idx    = info["vol_idx"]
            slice_idx  = info["slice_idx"]
            slice_pos  = info["slice_position"]
            vol_key    = f"vol_{vol_idx}"
            volume     = f["volumes"][vol_key][:]
            si_axis    = f["volumes"][vol_key].attrs.get("si_axis", 2)
            sl         = _extract_slice(volume, si_axis, slice_idx)
            ax         = axes_flat[i]
            ax.imshow(sl, cmap="gray", vmin=-1, vmax=1)
            ax.set_title(f"V{vol_idx}_S{slice_idx}\nPos:{slice_pos:.2f}", fontsize=8, pad=2)
            ax.axis("off")

        for i in range(n, rows * cols):
            axes_flat[i].axis("off")

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_file}")
    print(f"\nSlice statistics:")
    shown = slice_map[:n]
    print(f"  Volume indices : {shown['vol_idx'].min()} – {shown['vol_idx'].max()}")
    print(f"  Slice indices  : {shown['slice_idx'].min()} – {shown['slice_idx'].max()}")
    print(f"  Avg brain ratio: {shown['brain_content_ratio'].mean():.3f}")


def visualize_single_volume(cache_file, vol_idx=0, num_slices=100, grid_size=(10, 10),
                            output_file="volume_slices.png", figsize=(20, 20)):
    """Visualize evenly sampled slices from a single volume."""
    with h5py.File(cache_file, "r") as f:
        vol_key = f"vol_{vol_idx}"
        if vol_key not in f["volumes"]:
            print(f"Volume {vol_idx} not found in cache!"); return

        volume      = f["volumes"][vol_key][:]
        si_axis     = f["volumes"][vol_key].attrs.get("si_axis", 2)
        slice_range = f["volumes"][vol_key].attrs.get("slice_range", (0, volume.shape[si_axis]))
        subject_id  = f["volumes"][vol_key].attrs.get("subject_id", "Unknown")

    print(f"Volume {vol_idx} (Subject: {subject_id})")
    print(f"  Shape: {volume.shape}  SI axis: {si_axis}  Slice range: {slice_range}")

    start, end = slice_range
    n = min(num_slices, end - start)
    slice_indices = np.linspace(start, end - 1, n, dtype=int)

    rows, cols = grid_size
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.suptitle(f"Volume {vol_idx} (Subject: {subject_id}) – {n} Slices",
                 fontsize=16, y=0.995)
    axes_flat = axes.flatten()

    for i, idx in enumerate(slice_indices):
        sl  = _extract_slice(volume, si_axis, idx)
        pos = (idx - start) / max(1, end - start - 1)
        ax  = axes_flat[i]
        ax.imshow(sl, cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"Slice {idx}\nPos:{pos:.2f}", fontsize=8, pad=2)
        ax.axis("off")

    for i in range(n, rows * cols):
        axes_flat[i].axis("off")

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_file}")


def visualize_random_slices(cache_file, num_slices=100, grid_size=(10, 10),
                            output_file="random_slices.png", figsize=(20, 20), seed=42):
    """Visualize randomly sampled slices from the cache."""
    np.random.seed(seed)

    with h5py.File(cache_file, "r") as f:
        total_slices = f["metadata"].attrs.get("total_slices", 0)
        print(f"Total slices in cache: {total_slices}")
        if total_slices == 0:
            print("No slices found in cache!"); return

        slice_map = f["slice_map"][:]
        n = min(num_slices, len(slice_map))
        chosen = np.sort(np.random.choice(len(slice_map), n, replace=False))
        print(f"Visualizing {n} random slices...")

        rows, cols = grid_size
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        fig.suptitle(f"{n} Random Slices from Cache", fontsize=16, y=0.995)
        axes_flat = axes.flatten()

        for i, map_idx in enumerate(chosen):
            info      = slice_map[map_idx]
            vol_idx   = info["vol_idx"]
            slice_idx = info["slice_idx"]
            slice_pos = info["slice_position"]
            vol_key   = f"vol_{vol_idx}"
            volume    = f["volumes"][vol_key][:]
            si_axis   = f["volumes"][vol_key].attrs.get("si_axis", 2)
            sl        = _extract_slice(volume, si_axis, slice_idx)
            ax        = axes_flat[i]
            ax.imshow(sl, cmap="gray", vmin=-1, vmax=1)
            ax.set_title(f"V{vol_idx}_S{slice_idx}\nPos:{slice_pos:.2f}", fontsize=8, pad=2)
            ax.axis("off")

        for i in range(n, rows * cols):
            axes_flat[i].axis("off")

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache_file",    type=str)
    parser.add_argument("--mode",        type=str, default="first",
                        choices=["first", "single", "random"])
    parser.add_argument("--num_slices",  type=int, default=100)
    parser.add_argument("--vol_idx",     type=int, default=0)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--out",         type=str, default=None)
    args = parser.parse_args()

    base = os.path.splitext(args.cache_file)[0]

    if args.mode == "first":
        out = args.out or f"{base}_first{args.num_slices}.png"
        visualize_cache_slices(args.cache_file, num_slices=args.num_slices, output_file=out)

    elif args.mode == "single":
        out = args.out or f"{base}_vol{args.vol_idx}.png"
        visualize_single_volume(args.cache_file, vol_idx=args.vol_idx,
                                num_slices=args.num_slices, output_file=out)

    elif args.mode == "random":
        out = args.out or f"{base}_random{args.num_slices}_seed{args.seed}.png"
        visualize_random_slices(args.cache_file, num_slices=args.num_slices,
                                seed=args.seed, output_file=out)
