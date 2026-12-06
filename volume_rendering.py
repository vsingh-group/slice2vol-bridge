"""Hash-grid rendering and score-Jacobian warm starts for the volume sampler."""

import math

import numpy as np
import torch
from tqdm import tqdm

try:
    import tinycudann as tcnn
except ImportError:
    raise ImportError(
        "tiny-cuda-nn is required. Install with:\n"
        "pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
    )


# ============================================================================
# Instant-NGP Model
# ============================================================================


class InstantNGPVolume(torch.nn.Module):
    """
    Instant-NGP model for 3D volume representation.
    Uses multiresolution hash encoding + small MLP.
    """
    def __init__(self,
                 n_input_dims=3,
                 n_output_dims=1,
                 encoding_config=None,
                 network_config=None,
                 enable_jit=True):
        super().__init__()

        # Default encoding configuration matching Instant-NGP paper
        if encoding_config is None:
            encoding_config = {
                "otype": "HashGrid",
                "n_levels": 16,
                "n_features_per_level": 2,
                "log2_hashmap_size": 19,
                "base_resolution": 16,
                "per_level_scale": 2.0,
            }

        # Default network configuration
        if network_config is None:
            network_config = {
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": 64,
                "n_hidden_layers": 2,
            }

        # Create the combined encoding + network model
        self.model = tcnn.NetworkWithInputEncoding(
            n_input_dims=n_input_dims,
            n_output_dims=n_output_dims,
            encoding_config=encoding_config,
            network_config=network_config
        )

        # Enable JIT fusion if available and requested
        self.jit_enabled = False
        if enable_jit and tcnn.supports_jit_fusion():
            try:
                self.model.jit_fusion = True
                self.jit_enabled = True
            except Exception as e:
                print(f"Warning: Failed to enable JIT fusion: {e}")
                self.model.jit_fusion = False

    def forward(self, coords):
        """
        Query the INR at given coordinates.

        Args:
            coords: shape (N, 3) or (B, N, 3), range [-1, 1]

        Returns:
            output: shape (N, C) or (B, N, C)
        """
        original_shape = coords.shape
        if len(coords.shape) == 3:  # (B, N, 3)
            batch_size = coords.shape[0]
            coords = coords.reshape(-1, coords.shape[-1])
        else:
            batch_size = None

        # Normalize coordinates from [-1, 1] to [0, 1] for hash encoding
        coords_normalized = (coords + 1.0) / 2.0
        coords_normalized = torch.clamp(coords_normalized, 0.0, 1.0)

        # Forward through the model
        output = self.model(coords_normalized)

        # Restore batch dimension if present
        if batch_size is not None:
            output = output.reshape(batch_size, -1, output.shape[-1])

        return output



def build_gaussian_slab_kernel(fwhm_idx: float, N: int = 9, range_mul: float = 1.5,
                               device='cuda', dtype=torch.float32):
    """
    Build Gaussian slab kernel for weighted depth sampling.
    When N=1, returns a hard slice (single point at offset=0, weight=1).
    """
    assert N % 2 == 1, "Use odd N for symmetry."

    if N == 1:
        t = torch.tensor([0.0], device=device, dtype=dtype)
        w = torch.tensor([1.0], device=device, dtype=dtype)
        return t, w

    sigma = fwhm_idx / (2.0 * math.sqrt(2.0 * math.log(2.0)) + 1e-12)
    half = range_mul * fwhm_idx
    t = torch.linspace(-half, half, steps=N, device=device, dtype=dtype)
    w = torch.exp(-0.5 * (t / (sigma + 1e-12))**2)
    w = w / (w.sum() + 1e-12)
    return t, w



def render_slabs_batched(f_theta, z0_tensor, t_offsets, w_weights,
                         H=256, W=256, D=256, inr_chunk=None, xy_grid=None):
    """
    Fully vectorised: builds all n_slices × N_offsets coordinates with zero Python loops.

    Args:
        z0_tensor: (n_slices,) float32 tensor of center depth indices (on device)
        t_offsets: (N_offsets,) depth offsets
        w_weights: (N_offsets,) kernel weights
        inr_chunk: max points per INR call (None = all at once)
        xy_grid  : precomputed (H, W, 2) XY grid in [-1,1]; pass once from the
                   outer loop to avoid rebuilding it every step

    Returns:
        x_batch: (n_slices, C, H, W)
    """
    device = next(f_theta.parameters()).device
    f_theta.train()
    n_slices  = z0_tensor.shape[0]
    N_offsets = len(t_offsets)

    # ── XY grid (H, W, 2) — identical for every slice ────────────────────────
    if xy_grid is None:
        y = torch.linspace(-1.0, 1.0, H, device=device)
        x = torch.linspace(-1.0, 1.0, W, device=device)
        Y, X = torch.meshgrid(y, x, indexing='ij')
        xy_grid = torch.stack([X, Y], dim=-1)            # (H, W, 2)

    # ── Z values: broadcast (n_slices,1) + (1,N_offsets) → (n_slices,N_offsets) ──
    z_vals = (z0_tensor.unsqueeze(1) + t_offsets.unsqueeze(0)).clamp(0.0, D - 1.0)
    z_norm = 2.0 * z_vals / (D - 1) - 1.0               # (n_slices, N_offsets)

    # ── assemble (n_slices, N_offsets, H, W, 3) — no Python loops ────────────
    xy = xy_grid.unsqueeze(0).unsqueeze(0).expand(n_slices, N_offsets, H, W, 2)
    z  = z_norm.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(n_slices, N_offsets, H, W, 1)
    coords_flat = torch.cat([xy, z], dim=-1).reshape(-1, 3)

    total_pts = coords_flat.shape[0]
    if inr_chunk is None or inr_chunk >= total_pts:
        outputs_flat = f_theta(coords_flat)
    else:
        chunks = []
        for i in range(0, total_pts, inr_chunk):
            chunks.append(f_theta(coords_flat[i:i + inr_chunk]))
        outputs_flat = torch.cat(chunks, dim=0)

    C = outputs_flat.shape[-1]
    outputs = outputs_flat.reshape(n_slices, N_offsets, H, W, C)

    # Weighted sum over depth offsets → (n_slices, H, W, C)
    x_batch = (outputs * w_weights.view(1, N_offsets, 1, 1, 1)).sum(dim=1)
    return x_batch.permute(0, 3, 1, 2)  # (n_slices, C, H, W)



def _hash_params(f_theta):
    """Return hash-grid parameter tensors, falling back to all params if unavailable."""
    try:
        params = list(f_theta.model.encoding.parameters())
        if params:
            return params
    except AttributeError:
        pass
    return list(f_theta.parameters())



def _inject_sgld_noise(f_theta, noise_std: float, hash_only: bool = True):
    """Add zero-mean Gaussian noise to INR parameters (SGLD Langevin term)."""
    if noise_std <= 0.0:
        return
    params = _hash_params(f_theta) if hash_only else list(f_theta.parameters())
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn(p.shape, device=p.device, dtype=p.dtype) * noise_std)



def instantngp_edm_sampler(
    net_2d,              # 2D EDM denoiser (frozen)
    f_theta,             # InstantNGPVolume model (to be optimized)
    num_steps=40,
    sigma_min=0.002,
    sigma_max=80,
    rho=7,
    S_churn=0,
    S_min=0,
    S_max=float('inf'),
    S_noise=1,
    slab_fwhm_idx=1.5,
    slab_n=5,
    lr_base=5e-3,
    sigma_ref=1.0,
    grad_clip=1.0,
    update_fraction=0.1,
    n_slices_per_step=32,
    use_adam=True,
    max_lr_scale=2.0,
    z_min=0,
    z_max=255,
    verbose=True,
    use_sgld=False,
    sgld_temp=1e-5,
    sgld_temp_power=1.0,
    sgld_sigma_gate=0.0,
):
    """
    Fit a local INR center using score Jacobian chaining.

    Optimizes INR parameters θ by:
    1. Rendering slices x(θ) from the INR
    2. Computing slice scores (D(y, σ) - y) / σ² at noisy renderings y
    3. Backpropagating L = Σ⟨x, d⟩ to get ∇_θ L
    4. Updating θ with σ-aware step size

    Args:
        net_2d: Pretrained 2D EDM denoiser (frozen)
        f_theta: InstantNGPVolume model to optimize
        num_steps: Number of sampling steps
        sigma_min/max, rho: Karras schedule parameters
        S_churn, S_min, S_max, S_noise: Stochastic sampling parameters
        slab_fwhm_idx, slab_n: Slab rendering parameters
        lr_base: Base learning rate for optimizer
        sigma_ref: Reference noise level for scaling
        grad_clip: Gradient clipping value
        update_fraction: Target update size (for step size estimation)
        n_slices_per_step: Number of slices to use per optimization step
        use_adam: Use Adam optimizer (vs. SGD)
        max_lr_scale: Maximum LR scaling factor (prevents explosion at small σ)
        verbose: Print detailed logs
        use_sgld: Inject Langevin noise into hash-grid params after each step
        sgld_temp: Temperature T; noise std = sqrt(2·lr_base·T)
        sgld_temp_power: Step-decay exponent when sigma_gate=0; T_i = T·(1-i/N)^power
        sgld_sigma_gate: If > 0, inject noise only when sigma_val > gate (constant T, no decay)

    Returns:
        f_theta: Optimized INR model (modified in-place)
    """
    if num_steps == 0:
        return f_theta
    device = next(f_theta.parameters()).device

    # Clamp sigma range to model's capabilities
    sigma_min = max(sigma_min, getattr(net_2d, 'sigma_min', sigma_min))
    sigma_max = min(sigma_max, getattr(net_2d, 'sigma_max', sigma_max))

    # Create time schedule (Karras schedule)
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) *
               (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho

    if hasattr(net_2d, 'round_sigma'):
        t_steps = net_2d.round_sigma(t_steps)
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])  # Append t=0

    # Build slab kernel
    t_offsets, w_weights = build_gaussian_slab_kernel(
        slab_fwhm_idx, N=slab_n, range_mul=1.5, device=device, dtype=torch.float32
    )

    # Precompute spatial XY grid once (reused every step)
    _y = torch.linspace(-1.0, 1.0, 256, device=device)
    _x = torch.linspace(-1.0, 1.0, 256, device=device)
    _Y, _X = torch.meshgrid(_y, _x, indexing='ij')
    xy_grid = torch.stack([_X, _Y], dim=-1)   # (256, 256, 2)

    # Setup optimizer
    if use_adam:
        optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr_base)
    else:
        optimizer = torch.optim.SGD(f_theta.parameters(), lr=lr_base)

    # Sampling loop — progress bar on stderr so it doesn't pollute the log
    early_stop_step = None
    pbar = tqdm(
        enumerate(zip(t_steps[:-1], t_steps[1:])),
        total=num_steps,
        desc="SJC",
        unit="step",
        dynamic_ncols=True,
    )
    for i, (t_cur, t_next) in pbar:
        # Langevin churn
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = t_cur + gamma * t_cur
        if hasattr(net_2d, 'round_sigma'):
            t_hat = net_2d.round_sigma(t_hat)

        sigma_val = float(t_hat)

        # Sample slice indices
        depth_range = z_max - z_min + 1
        if n_slices_per_step >= depth_range:
            slice_indices = torch.arange(z_min, z_max + 1, device=device, dtype=torch.float32)
        else:
            slice_indices = torch.randint(
                z_min, z_max + 1, (n_slices_per_step,), device=device
            ).float()
        n = slice_indices.shape[0]

        # === SCORE JACOBIAN CHAINING (batched) ===
        optimizer.zero_grad()

        # Phase 1: render all slabs in one batched INR call
        x_batch = render_slabs_batched(
            f_theta, slice_indices,
            t_offsets=t_offsets, w_weights=w_weights,
            H=256, W=256, D=256,
            xy_grid=xy_grid,
        )  # (n, C, H, W)

        # Phase 2: add noise
        x_noisy = x_batch + sigma_val * torch.randn_like(x_batch)

        # Phase 3: batched class labels
        class_labels = None
        if hasattr(net_2d, 'label_dim') and net_2d.label_dim:
            L = int(net_2d.label_dim)
            z_train = (slice_indices * (L - 1) / 255.0).round().long().clamp(0, L - 1)
            class_labels = torch.zeros(n, L, device=device, dtype=x_batch.dtype)
            class_labels.scatter_(1, z_train.unsqueeze(1), 1.0)

        # Phase 4: single batched denoiser call (no gradient)
        with torch.no_grad():
            sigma_tensor = torch.full((n,), sigma_val, device=device, dtype=x_batch.dtype)
            denoised = net_2d(x_noisy, sigma_tensor, class_labels)

        # Phase 5: SJC loss
        d_batch = ((denoised - x_noisy) / (sigma_val**2 + 1e-8)).detach()
        loss = -(x_batch * d_batch).sum() / n
        loss.backward()

        # === GRADIENT NORM + CLIP ===
        dt = (t_next - t_hat).item()
        with torch.no_grad():
            gnorm = torch.nn.utils.clip_grad_norm_(
                f_theta.parameters(), max_norm=float('inf')
            ).item()

            if gnorm < 1e-10:
                pbar.set_postfix(sigma=f"{sigma_val:.3f}", gnorm="tiny", status="skip")
                continue

            if not math.isfinite(gnorm):
                early_stop_step = i + 1
                tqdm.write(
                    f"WARNING: non-finite gradient norm at step {early_stop_step}/{num_steps} "
                    f"(σ={sigma_val:.4f}). Stopping early and saving current volume."
                )
                break

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(f_theta.parameters(), max_norm=grad_clip)

            raw_scale = sigma_ref / (sigma_val + 1e-8)
            lr_scale  = min(raw_scale, max_lr_scale)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_base * lr_scale * abs(dt)

        # === UPDATE ===
        optimizer.step()

        # SGLD: inject Langevin noise into hash-grid params after each step.
        # Two modes controlled by sgld_sigma_gate:
        #   gate=0  → soft decay: T_i = T·(1-i/N)^power  (largest noise at step 0 / high σ)
        #   gate>0  → hard gate: constant T while sigma_val > gate, silent below it
        # In both cases noise std = sqrt(2·lr_base·T), using lr_base not the σ-scaled lr.
        if use_sgld:
            if sgld_sigma_gate > 0.0:
                temp = sgld_temp if sigma_val > sgld_sigma_gate else 0.0
            else:
                t_frac = i / max(num_steps - 1, 1)
                temp = sgld_temp * (1.0 - t_frac) ** sgld_temp_power
            noise_std = math.sqrt(max(2.0 * lr_base * temp, 0.0))
            _inject_sgld_noise(f_theta, noise_std, hash_only=True)

        pbar.set_postfix(sigma=f"{sigma_val:.3f}", gnorm=f"{gnorm:.2f}")

    if early_stop_step is None:
        tqdm.write("Sampling complete.")
    else:
        tqdm.write(f"Saved volume from step {early_stop_step - 1}/{num_steps}.")

    return f_theta



def generate_volume_from_inr(f_theta, D=256, H=256, W=256, batch_size=100000, device='cuda'):
    """
    Generate a full 3D volume by querying the trained INR at all voxel locations.

    Args:
        f_theta: Trained InstantNGPVolume model
        D, H, W: Volume dimensions
        batch_size: Number of points to query at once

    Returns:
        volume: (C, D, H, W) tensor
    """
    f_theta.eval()

    # Create full coordinate grid
    z_coords = torch.linspace(0, D-1, D, device=device)
    y_coords = torch.linspace(0, H-1, H, device=device)
    x_coords = torch.linspace(0, W-1, W, device=device)

    Z, Y, X = torch.meshgrid(z_coords, y_coords, x_coords, indexing='ij')

    # Normalize to [-1, 1]
    X_norm = 2.0 * (X / (W - 1)) - 1.0
    Y_norm = 2.0 * (Y / (H - 1)) - 1.0
    Z_norm = 2.0 * (Z / (D - 1)) - 1.0

    coords = torch.stack([X_norm, Y_norm, Z_norm], dim=-1)  # (D, H, W, 3)
    coords_flat = coords.reshape(-1, 3)  # (D*H*W, 3)

    # Query INR in batches
    outputs = []
    with torch.no_grad():
        for i in range(0, coords_flat.shape[0], batch_size):
            batch_coords = coords_flat[i:i+batch_size]
            batch_output = f_theta(batch_coords)  # (batch, C)
            outputs.append(batch_output)

    outputs = torch.cat(outputs, dim=0)  # (D*H*W, C)

    # Reshape to volume
    C = outputs.shape[-1]
    volume = outputs.reshape(D, H, W, C).permute(3, 0, 1, 2)  # (C, D, H, W)

    return volume
