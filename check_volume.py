"""Check a saved case-study volume and render its three anatomical planes."""

import argparse

import numpy as np
import torch


# A coronal training slice preserves the first two LIA dimensions.
PLANES = (("Coronal", 0), ("Axial", 2), ("Sagittal", 1))


def load_volume(path):
    volume = torch.load(path, map_location="cpu", weights_only=True)["volume"]
    if volume.shape != (1, 256, 256, 256):
        raise ValueError(f"Expected [1, 256, 256, 256], got {tuple(volume.shape)}")
    volume = volume[0].float().numpy()
    if not np.isfinite(volume).all() or volume.max() == volume.min():
        raise ValueError("Volume must be finite and nonconstant.")
    return volume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", help="Path to sample.pt")
    parser.add_argument("--reference", help="Optional sample.pt for the same seed")
    parser.add_argument("--montage", help="Optional output PNG")
    args = parser.parse_args()

    volume = load_volume(args.sample)
    print(f"Volume shape {volume.shape}, intensity range [{volume.min():.5f}, {volume.max():.5f}]")
    for plane, axis in PLANES:
        tv = np.abs(np.diff(volume, axis=axis)).mean()
        print(f"{plane} mean absolute adjacent-slice difference: {tv:.6f}")

    if args.reference:
        reference = load_volume(args.reference)
        difference = volume - reference
        print(f"Reference mean absolute error: {np.abs(difference).mean():.6g}")
        print(f"Reference max absolute error: {np.abs(difference).max():.6g}")
        correlation = np.corrcoef(volume.ravel(), reference.ravel())[0, 1]
        print(f"Reference Pearson correlation: {correlation:.8f}")

    if args.montage:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(3, 3, figsize=(7.5, 7.5), layout="constrained")
        for row, (plane, axis) in zip(axes, PLANES):
            for plot, position in zip(row, (80, 120, 160)):
                section = np.take(volume, position, axis=axis)
                # Display anterior at the top of axial views and superior at
                # the top of the other planes.
                section = section[::-1] if plane == "Axial" else section.T
                plot.imshow(section, cmap="gray", vmin=-1, vmax=1)
                plot.set_title(f"{plane} {position}")
                plot.axis("off")
        figure.savefig(args.montage, dpi=140)


if __name__ == "__main__":
    main()
