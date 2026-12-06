"""
Instant-NGP 3D Volume super-resolution.
Trains a multiresolution hash-grid INR on a brain volume, then queries it at a
higher resolution to produce a super-resolved output saved as a .npy file.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import argparse
import time
from tqdm import tqdm
import nibabel as nib

try:
    import tinycudann as tcnn
except ImportError:
    raise ImportError(
        "tiny-cuda-nn is required. Install with:\n"
        "pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
    )


# ============================================================================
# Model
# ============================================================================

class InstantNGPVolume(nn.Module):
    def __init__(self, n_input_dims=3, n_output_dims=1,
                 encoding_config=None, network_config=None, enable_jit=True):
        super().__init__()

        if encoding_config is None:
            encoding_config = {
                "otype": "HashGrid",
                "n_levels": 16,
                "n_features_per_level": 2,
                "log2_hashmap_size": 19,
                "base_resolution": 16,
                "per_level_scale": 2.0,
            }

        if network_config is None:
            network_config = {
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": 64,
                "n_hidden_layers": 2,
            }

        self.model = tcnn.NetworkWithInputEncoding(
            n_input_dims=n_input_dims,
            n_output_dims=n_output_dims,
            encoding_config=encoding_config,
            network_config=network_config,
        )
        if enable_jit and tcnn.supports_jit_fusion():
            try:
                self.model.jit_fusion = True
            except RuntimeError as error:
                print(f"Could not enable tiny-cuda-nn JIT: {error}")

    def forward(self, coords):
        original_shape = coords.shape
        if len(coords.shape) == 3:
            coords = coords.reshape(-1, coords.shape[-1])

        coords_normalized = torch.clamp((coords + 1.0) / 2.0, 0.0, 1.0)
        output = self.model(coords_normalized)

        if len(original_shape) == 3:
            output = output.reshape(original_shape[0], -1, output.shape[-1])

        return {'model_in': coords, 'model_out': output}


# ============================================================================
# Data
# ============================================================================

def get_mgrid(sidelen, dim=3):
    if isinstance(sidelen, int):
        sidelen = dim * (sidelen,)

    pixel_coords = np.stack(
        np.mgrid[:sidelen[0], :sidelen[1], :sidelen[2]], axis=-1
    )[None, ...].astype(np.float32)

    pixel_coords[..., 0] = pixel_coords[..., 0] / max(sidelen[0] - 1, 1)
    pixel_coords[..., 1] = pixel_coords[..., 1] / (sidelen[1] - 1)
    pixel_coords[..., 2] = pixel_coords[..., 2] / (sidelen[2] - 1)

    pixel_coords -= 0.5
    pixel_coords *= 2.0
    return torch.Tensor(pixel_coords).view(-1, dim)


class Volume3DDataset(Dataset):
    def __init__(self, volume_path, n_samples_per_batch=2**18):
        if volume_path.endswith('.npy'):
            volume = np.load(volume_path).astype(np.float32)
        elif volume_path.endswith('.mgz'):
            volume = nib.load(volume_path).get_fdata().astype(np.float32)
        else:
            raise ValueError(f"Unsupported format: {volume_path}")

        volume = (volume - volume.min()) / (volume.max() - volume.min())
        volume = volume * 2.0 - 1.0

        if volume.ndim == 3:
            volume = volume[..., None]

        self.shape = volume.shape[:3]
        self.channels = volume.shape[3]
        self.mgrid = get_mgrid(self.shape, dim=3)
        self.data = torch.from_numpy(volume).reshape(-1, self.channels)
        self.total_points = self.mgrid.shape[0]
        self.N_samples = n_samples_per_batch

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        idx = torch.randint(0, self.total_points, (self.N_samples,))
        return {'coords': self.mgrid[idx]}, {'img': self.data[idx]}


# ============================================================================
# Training
# ============================================================================

def train(model, dataloader, epochs, lr, steps_til_summary):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_steps = 0

    with tqdm(total=len(dataloader) * epochs) as pbar:
        for epoch in range(epochs):
            for model_input, gt in dataloader:
                model_input = {k: v.cuda() for k, v in model_input.items()}
                gt = {k: v.cuda() for k, v in gt.items()}

                if total_steps == 0 and model.model.jit_fusion:
                    try:
                        with torch.no_grad():
                            model(model_input['coords'][:, :10000])
                        print("Compiled tiny-cuda-nn JIT kernels.")
                    except RuntimeError as error:
                        print(f"Disabling tiny-cuda-nn JIT after compilation failed: {error}")
                        model.model.jit_fusion = False

                out = model(model_input['coords'])
                loss = ((out['model_out'] - gt['img']) ** 2).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                pbar.update(1)

                if total_steps % steps_til_summary == 0:
                    tqdm.write(f"Epoch {epoch}  loss {loss.item():.6f}")

                total_steps += 1


# ============================================================================
# Inference
# ============================================================================

def save_prediction(model, volume_shape, output_path, batch_size=100000):
    coords = get_mgrid(volume_shape, dim=3).cuda()
    predictions = []

    model.eval()
    with torch.no_grad():
        for i in range(0, coords.shape[0], batch_size):
            pred = model(coords[i:i + batch_size])['model_out']
            predictions.append(pred.cpu())

    volume = torch.cat(predictions).view(*volume_shape, -1).squeeze(-1).numpy()
    with open(output_path + ".tmp", "wb") as file:
        np.save(file, volume)
    os.replace(output_path + ".tmp", output_path)
    print(f"Saved {volume.shape} → {output_path}")
    return volume


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--volume_path',        type=str,   required=True)
    parser.add_argument('--output_path',        type=str,   default=None,
                        help='Where to save predicted_volume_superres.npy '
                             '(overrides --superres_dir)')
    parser.add_argument('--superres_dir',       type=str,   default=None,
                        help='Root dir for superres outputs. Saves to '
                             'SUPERRES_DIR/<subject_id>/predicted_volume_superres.npy '
                             'where subject_id is the parent folder of volume_path.')

    # Hash-grid encoding
    parser.add_argument('--n_levels',               type=int,   default=16)
    parser.add_argument('--n_features_per_level',   type=int,   default=2)
    parser.add_argument('--log2_hashmap_size',       type=int,   default=19)
    parser.add_argument('--base_resolution',         type=int,   default=16)
    parser.add_argument('--per_level_scale',         type=float, default=2.0)

    # Network
    parser.add_argument('--n_neurons',          type=int,   default=64)
    parser.add_argument('--n_hidden_layers',    type=int,   default=2)
    parser.add_argument('--use_cutlass',        action='store_true')
    parser.add_argument('--disable_jit',       action='store_true')

    # Training
    parser.add_argument('--num_epochs',             type=int,   default=1000)
    parser.add_argument('--lr',                     type=float, default=1e-2)
    parser.add_argument('--n_samples_per_batch',    type=int,   default=2**18)
    parser.add_argument('--steps_til_summary',      type=int,   default=1000)

    # Super-resolution output resolution
    parser.add_argument('--output_resolution', type=int, nargs=3, default=None,
                        metavar=('D', 'H', 'W'),
                        help='Output resolution (depth height width). '
                             'Example: --output_resolution 256 256 2048')

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for tiny-cuda-nn")

    # Determine output directory
    subject_id = os.path.basename(os.path.dirname(os.path.abspath(args.volume_path)))
    if args.output_path is not None:
        out_dir = os.path.dirname(os.path.abspath(args.output_path))
    elif args.superres_dir is not None:
        out_dir = os.path.join(args.superres_dir, subject_id)
    else:
        out_dir = os.path.dirname(os.path.abspath(args.volume_path))

    os.makedirs(out_dir, exist_ok=True)
    output_path_1 = args.output_path or os.path.join(out_dir, 'predicted_volume_superres.npy')

    print(f"Volume     : {args.volume_path}")
    print(f"Subject ID : {subject_id}")
    print(f"Output dir : {out_dir}")

    dataset = Volume3DDataset(args.volume_path, n_samples_per_batch=args.n_samples_per_batch)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, pin_memory=True)

    print(f"Volume shape   : {dataset.shape}")
    print(f"Points/batch   : {dataset.N_samples:,} / {dataset.total_points:,}")

    encoding_config = {
        "otype": "HashGrid",
        "n_levels": args.n_levels,
        "n_features_per_level": args.n_features_per_level,
        "log2_hashmap_size": args.log2_hashmap_size,
        "base_resolution": args.base_resolution,
        "per_level_scale": args.per_level_scale,
    }
    network_config = {
        "otype": "CutlassMLP" if args.use_cutlass else "FullyFusedMLP",
        "activation": "ReLU",
        "output_activation": "None",
        "n_neurons": args.n_neurons,
        "n_hidden_layers": args.n_hidden_layers,
    }

    model = InstantNGPVolume(
        n_input_dims=3,
        n_output_dims=dataset.channels,
        encoding_config=encoding_config,
        network_config=network_config,
        enable_jit=not args.disable_jit,
    ).cuda()

    print(f"Parameters     : {sum(p.numel() for p in model.parameters()):,}")
    print("Training...")

    train(model, dataloader, args.num_epochs, args.lr, args.steps_til_summary)

    # Save 256 x 256 x 2048
    shape_1 = tuple(args.output_resolution) if args.output_resolution else dataset.shape
    print(f"\nSaving {shape_1} ...")
    save_prediction(model, shape_1, output_path_1)

if __name__ == '__main__':
    main()
