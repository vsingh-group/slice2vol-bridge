"""Sample a 3D implicit neural volume with annealed slice-ratio Langevin updates.

The volume parameters follow θ(z) = θ* + U z, where θ* is a fitted INR
center, U is an orthogonal basis, and the latent prior is N(0, λ_z I).

At each step the sampler renders a slice mini-batch, adds Gaussian noise,
and evaluates the EDM score (D(y, σ) - y) / σ². It subtracts the local
Gaussian reference score and pulls the difference back into latent
coordinates through the renderer. The Langevin drift combines this
gradient with the latent prior score -z / λ_z.

The schedule has an annealing phase, a fixed-noise phase, and an optional
refinement phase with Langevin noise set to zero. Use sample_case_study.sh
for the ADNI configuration.
"""

import os
import math
import pickle
import argparse

import numpy as np
import torch
from tqdm import tqdm

import dnnlib
from volume_rendering import (
    InstantNGPVolume,
    instantngp_edm_sampler,
    generate_volume_from_inr,
    render_slabs_batched,
    build_gaussian_slab_kernel,
)


# ── z-space utilities ─────────────────────────────────────────────────────────

def _get_params(f_theta, hash_only):
    """Return the relevant parameter tensors (hash-grid or all)."""
    if hash_only:
        try:
            ps = list(f_theta.model.encoding.parameters())
            if ps:
                return ps
        except AttributeError:
            pass
    return list(f_theta.parameters())


def _dot(a, b):
    """Inner product between two column representations (list of tensors)."""
    return sum(float((u * v).sum()) for u, v in zip(a, b))


def _make_u_basis(param_shapes, r, seed_off, device, masks=None):
    """
    Build r orthonormal directions via sequential modified Gram-Schmidt.
    Each direction is a list of tensors matching param_shapes.
    """
    if masks is not None:
        assert len(masks) == len(param_shapes)
    cols = []
    for k in range(r):
        gen = torch.Generator(device=device)
        gen.manual_seed((seed_off + k) % (1 << 31))
        col = [torch.randn(sh, generator=gen, device=device, dtype=torch.float32)
               for sh in param_shapes]
        if masks is not None:
            col = [c * m for c, m in zip(col, masks)]
        # Subtract projections onto already-accepted columns
        for prev in cols:
            proj = _dot(col, prev)
            col = [c - proj * p for c, p in zip(col, prev)]
        norm = math.sqrt(_dot(col, col))
        if norm < 1e-10:
            # Degenerate direction: try a fallback seed, then re-orthogonalize
            gen2 = torch.Generator(device=device)
            gen2.manual_seed((seed_off + k + 1_000_003) % (1 << 31))
            col = [torch.randn(sh, generator=gen2, device=device, dtype=torch.float32)
                   for sh in param_shapes]
            if masks is not None:
                col = [c * m for c, m in zip(col, masks)]
            for prev in cols:
                proj = _dot(col, prev)
                col = [c - proj * p for c, p in zip(col, prev)]
            norm = math.sqrt(_dot(col, col))
        col = [c / max(norm, 1e-12) for c in col]
        cols.append(col)
    return cols


def _hash_level_param_counts(args):
    """Approximate tiny-cuda-nn HashGrid parameter counts per level."""
    max_entries = 2 ** int(args.log2_hashmap)
    counts = []
    per_level_scale = float(getattr(args, "per_level_scale", 2.0))
    for level in range(int(args.n_levels)):
        res = int(math.ceil(float(args.base_res) * (per_level_scale ** level)))
        entries = min(max_entries, max(res ** 3, 1))
        counts.append(entries * int(args.n_features))
    return counts


def _make_hash_level_masks(param_shapes, args, level_min, level_max, device):
    """
    Build masks that keep only an approximate contiguous range of hash-grid levels.

    tiny-cuda-nn stores hash-grid levels contiguously.  Exact padding can vary by
    build, so we map the estimated cumulative level fraction onto the actual
    flattened parameter count instead of assuming exact offsets.
    """
    total_params = sum(int(np.prod(tuple(sh))) for sh in param_shapes)
    if total_params <= 0:
        return None, 0, 0

    counts = _hash_level_param_counts(args)
    n_levels = len(counts)
    lo = max(0, min(int(level_min), n_levels - 1))
    hi = max(lo, min(int(level_max), n_levels - 1))
    cum = np.cumsum([0] + counts).astype(np.float64)
    est_total = max(float(cum[-1]), 1.0)
    start = int(round(total_params * (cum[lo] / est_total)))
    end = int(round(total_params * (cum[hi + 1] / est_total)))
    end = max(start + 1, min(end, total_params))

    flat = torch.zeros(total_params, device=device, dtype=torch.float32)
    flat[start:end] = 1.0
    masks = []
    offset = 0
    for sh in param_shapes:
        n = int(np.prod(tuple(sh)))
        masks.append(flat[offset:offset + n].reshape(sh))
        offset += n
    return masks, start, end


def _apply_z_delta(params, u_cols, delta_z):
    """In-place: params += Σ_k delta_z[k] * U[:,k]"""
    with torch.no_grad():
        for k, u_k in enumerate(u_cols):
            dz = float(delta_z[k])
            if abs(dz) < 1e-30:
                continue
            for p, u_p in zip(params, u_k):
                p.data.add_(dz * u_p.to(p.dtype))


def _set_params_from_z(params, params_center, u_cols, z):
    """Reset params to θ* + U z."""
    with torch.no_grad():
        for p, c in zip(params, params_center):
            p.data.copy_(c)
        _apply_z_delta(params, u_cols, z)


def _params_to_z_grad(param_grads, u_cols, device):
    """Project parameter gradient to z-space: g_z[k] = <U[:,k], grad>."""
    r = len(u_cols)
    g_z = torch.zeros(r, device=device, dtype=torch.float32)
    for k, u_k in enumerate(u_cols):
        for grad, u_p in zip(param_grads, u_k):
            if grad is not None:
                g_z[k] += float((grad.float() * u_p).sum())
    return g_z


def _param_std_to_z_std(param_std, n_params, rank):
    """Convert desired per-parameter std to z std for an orthonormal rank-r basis."""
    if param_std <= 0.0:
        return 0.0
    return float(param_std) * math.sqrt(max(int(n_params), 1) / max(int(rank), 1))


# ── Jacobian (finite-difference) and Woodbury ─────────────────────────────────

def _render_single_nograd(f_theta, z_idx, t_offsets, w_weights, xy_grid):
    device = next(f_theta.parameters()).device
    z_t = torch.tensor([float(z_idx)], device=device)
    with torch.no_grad():
        x = render_slabs_batched(f_theta, z_t, t_offsets, w_weights, xy_grid=xy_grid)
    return x[0]  # (C, H, W)


def compute_Ai(f_theta_star, params_star, u_cols, x_star_flat,
               z_idx, t_offsets, w_weights, xy_grid, fd_eps):
    """
    Compute A_i = J_i* U ∈ R^{d×r} via finite differences at θ*.

    x_star_flat : (d,) float32 GPU tensor — the flattened MAP slice.
    Returns A_i on CPU (avoids holding all slices on GPU simultaneously).
    """
    r = len(u_cols)
    device = x_star_flat.device
    z_t = torch.tensor([float(z_idx)], device=device)

    # Save θ* so we can restore exactly after each perturbation
    saved = [p.data.clone() for p in params_star]

    A_cols = []
    for k in range(r):
        # Restore, then perturb by +ε u_k
        for p, s in zip(params_star, saved):
            p.data.copy_(s)
        for p, u_p in zip(params_star, u_cols[k]):
            p.data.add_(fd_eps * u_p.to(p.dtype))

        with torch.no_grad():
            x_pert = render_slabs_batched(
                f_theta_star, z_t, t_offsets, w_weights, xy_grid=xy_grid
            )[0]
        col = (x_pert.reshape(-1).float() - x_star_flat) / fd_eps
        A_cols.append(col.cpu())

    # Final restore to θ*
    for p, s in zip(params_star, saved):
        p.data.copy_(s)

    return torch.stack(A_cols, dim=1)  # (d, r) on CPU


def woodbury_apply(A_i_cpu, lambda_z, sigma, r_vec, sigma_floor):
    """
    Apply C^{-1} r  where  C = A Λ A^T + σ_eff² I  via Woodbury (r×r solve).

    A_i_cpu : (d, r) on CPU.
    r_vec   : (d,) on GPU.
    Returns  : C^{-1} r on the same device as r_vec.
    """
    device = r_vec.device
    A = A_i_cpu.to(device=device, dtype=torch.float32)   # (d, r)
    r_size = A.shape[1]
    sigma_eff2 = max(float(sigma) ** 2 + float(sigma_floor) ** 2, 1e-6)

    At_r = A.T @ r_vec                                             # (r,)
    AtA  = A.T @ A                                                  # (r, r)
    M    = torch.diag(torch.full((r_size,), 1.0 / lambda_z,
                                 device=device)) + AtA / sigma_eff2  # (r, r)
    M_inv_At_r = torch.linalg.solve(M, At_r / sigma_eff2)          # (r,)
    return (r_vec - A @ M_inv_At_r) / sigma_eff2


# ── Precomputation helpers ────────────────────────────────────────────────────

def precompute_x_star(f_theta_star, z_min, z_max,
                      t_offsets, w_weights, xy_grid, verbose):
    """Cache all MAP slices x_i* = S_i(θ*) on GPU."""
    cache = {}
    rng = range(z_min, z_max + 1)
    for z in (tqdm(rng, desc="Caching x*") if verbose else rng):
        cache[z] = _render_single_nograd(
            f_theta_star, z, t_offsets, w_weights, xy_grid
        ).detach()
    return cache  # z_idx → (C, H, W) GPU tensor


def precompute_A(f_theta_star, params_star, u_cols, x_star_cache,
                 z_min, z_max, t_offsets, w_weights, xy_grid, fd_eps, verbose):
    """Cache A_i = J_i* U for all slices. Stored on CPU to save VRAM."""
    A_cache = {}
    rng = range(z_min, z_max + 1)
    desc = f"Computing A_i (r={len(u_cols)} FD passes/slice)"
    for z in (tqdm(rng, desc=desc) if verbose else rng):
        x_star_flat = x_star_cache[z].reshape(-1).float()
        A_cache[z] = compute_Ai(
            f_theta_star, params_star, u_cols, x_star_flat, z,
            t_offsets, w_weights, xy_grid, fd_eps
        )  # (d, r) on CPU
    return A_cache


# ── Main Langevin loop ────────────────────────────────────────────────────────

def langevin_sample(
    net_2d,
    f_theta_star,
    f_theta_k,              # working INR (modified in-place, must equal θ* on entry)
    x_star_cache,           # z_idx → (C,H,W) GPU tensor
    A_cache,                # z_idx → (d,r) CPU tensor, or None → isotropic
    u_cols,                 # list-of-r lists of per-param tensors
    params_star,
    params_k,
    t_offsets, w_weights, xy_grid,
    # Phase A: annealing (sigma_max → sigma_min, no sample collection)
    anneal_steps=100,
    sigma_min=0.2,
    sigma_max=80.0,
    rho=7.0,
    sigma_data=0.5,
    # Phase B: stationary sampling at fixed sigma=sigma_min
    burn_in=100,
    # Phase C: optional deterministic cleanup after noisy sampling
    refine_steps=0,
    refine_sigma=None,   # Defaults to sigma_min.
    # prior
    lambda_z=1.0,
    sigma_floor=0.1,
    # step size
    eta=1e-4,
    eta_decay=1e-3,
    beta_scale=1.0,
    phase_a_den_start=1.0,
    phase_a_prior_start=1.0,
    den_weight_final=1.0,
    prior_weight_final=1.0,
    # Langevin noise temperature
    langevin_temp=1.0,
    phase_b_temp=1.0,
    noise_sigma_gate=0.0,
    sigma_scaled_temp=False,
    init_z_std=0.0,
    init_shrink_on_nan=0.5,
    min_init_z_std=0.0,
    # rendering
    n_slices_per_step=4,
    z_min=0,
    z_max=255,
    # misc
    g_clip_z=100.0,
    score_clip=10.0,
    preserve_density_scale=True,
    verbose=True,
    device="cuda",
    chain_seed=0,
):
    r = len(u_cols)

    # Seed this chain's noise independently from other chains.
    torch.manual_seed(chain_seed)
    torch.cuda.manual_seed_all(chain_seed)

    # Clamp sigma range to what the 2D model supports
    sigma_min = max(sigma_min, float(getattr(net_2d, 'sigma_min', sigma_min)))
    sigma_max = min(sigma_max, float(getattr(net_2d, 'sigma_max', sigma_max)))

    mixing_time = lambda_z / max(eta, 1e-30)
    z_norm_tgt = math.sqrt(lambda_z * r)
    beta_max   = beta_scale / (sigma_min ** 2 + sigma_data ** 2)
    max_step   = eta * (g_clip_z if g_clip_z > 0 else float("inf"))
    if verbose:
        tqdm.write(
            f"  [chain seed={chain_seed}] λ_z/η mixing_time ≈ {mixing_time:.0f} steps  "
            f"burn_in={burn_in}  refine={refine_steps}  z_norm_target ≈ {z_norm_tgt:.1f}"
        )
        tqdm.write(
            f"  β_max(σ_min)={beta_max:.3f}  "
            f"g_clip_z={g_clip_z if g_clip_z > 0 else 'disabled'}  "
            f"max_det_step=η·clip={max_step:.1f}  "
            f"(target: < {z_norm_tgt/5:.1f})"
        )
        tqdm.write(
            f"  Langevin T: phaseA={langevin_temp:g}  phaseB={phase_b_temp:g}  "
            f"noise_sigma_gate={noise_sigma_gate if noise_sigma_gate > 0 else 'disabled'}  "
            f"init_z_std={init_z_std:g}  shrink_on_nan={init_shrink_on_nan:g}  "
            f"preserve_density_scale={preserve_density_scale}"
        )
        if phase_a_den_start < 1.0 or phase_a_prior_start < 1.0:
            tqdm.write(
                f"  Annealing weights: denominator {phase_a_den_start:g}→{den_weight_final:g}, "
                f"prior {phase_a_prior_start:g}→{prior_weight_final:g}"
            )
        if den_weight_final < 1.0 or prior_weight_final < 1.0:
            tqdm.write(
                f"  Stationary surrogate tempering: den_weight={den_weight_final:g}, "
                f"prior_weight={prior_weight_final:g}"
            )
        if g_clip_z > 0 and max_step > z_norm_tgt / 5:
            tqdm.write(
                f"  WARNING: max det step ({max_step:.1f}) > z_norm_target/5 ({z_norm_tgt/5:.1f}). "
                f"Consider --g_clip_z {z_norm_tgt / 5 / eta:.2f}"
            )
        if mixing_time > burn_in:
            tqdm.write(
                f"  WARNING: mixing_time ({mixing_time:.0f}) > burn_in ({burn_in}). "
                f"Increase --burn_in or raise --eta."
            )

    def sigma_anneal(step):
        """Phase A: Karras schedule from sigma_max to sigma_min."""
        tau = step / max(anneal_steps - 1, 1)
        sig = (sigma_max ** (1 / rho) +
               tau * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        if hasattr(net_2d, 'round_sigma'):
            sig = float(net_2d.round_sigma(torch.tensor([sig]))[0])
        return sig

    def beta_of(sig):
        return beta_scale / (sig ** 2 + sigma_data ** 2)

    # Phase B uses fixed sigma = sigma_min, fixed beta
    sig_stat = sigma_min
    if hasattr(net_2d, 'round_sigma'):
        sig_stat = float(net_2d.round_sigma(torch.tensor([sig_stat]))[0])
    beta_stat = beta_of(sig_stat)

    # Phase C uses refine_sigma (defaults to sigma_min for backward compat)
    _rs = refine_sigma if refine_sigma is not None else sigma_min
    _rs = max(_rs, float(getattr(net_2d, 'sigma_min', _rs)))
    if hasattr(net_2d, 'round_sigma'):
        _rs = float(net_2d.round_sigma(torch.tensor([_rs]))[0])
    sig_refine  = _rs
    beta_refine = beta_of(sig_refine)

    # z_0 is either the MAP center or a prior-scaled initial offset.  The offset
    # creates coarse sample diversity before low-sigma cleanup, avoiding speckle.
    params_center = [p.data.clone() for p in params_k]
    active_init_z_std = float(init_z_std)
    if active_init_z_std > 0.0:
        z_dir = torch.randn(r, device=device, dtype=torch.float32)
        z_k = z_dir * (active_init_z_std * math.sqrt(lambda_z))
        _apply_z_delta(params_k, u_cols, z_k)
    else:
        z_dir = None
        z_k = torch.zeros(r, device=device, dtype=torch.float32)

    # Disable gradients on ALL f_theta_k parameters once.  Only params_k will
    # be re-enabled inside the loop; other params (e.g. MLP when hash_only=True)
    # never need gradients and this avoids wasted allocation.
    for p in f_theta_k.parameters():
        p.requires_grad_(False)

    # Rolling checkpoint — updated after every successful step.
    # On NaN (render or gradient), we restore here rather than just zeroing
    # g_slice, because zeroing leaves params_k in their corrupted state.
    _ckpt_z      = z_k.clone()
    _ckpt_params = [p.data.clone() for p in params_k]

    def _restore_checkpoint():
        nonlocal z_k
        z_k = _ckpt_z.clone()
        for p, c in zip(params_k, _ckpt_params):
            p.data.copy_(c)

    def _save_checkpoint():
        nonlocal _ckpt_z, _ckpt_params
        _ckpt_z = z_k.clone()
        for i, p in enumerate(params_k):
            _ckpt_params[i].copy_(p.data)

    def _shrink_initial_offset(reason):
        nonlocal z_k, active_init_z_std, _ckpt_z
        if z_dir is None or active_init_z_std <= min_init_z_std:
            return False
        shrink = min(max(float(init_shrink_on_nan), 0.0), 1.0)
        if shrink <= 0.0 or shrink >= 1.0:
            return False
        active_init_z_std = max(active_init_z_std * shrink, min_init_z_std)
        z_k = z_dir * (active_init_z_std * math.sqrt(lambda_z))
        _set_params_from_z(params_k, params_center, u_cols, z_k)
        _ckpt_z = z_k.clone()
        for i, p in enumerate(params_k):
            _ckpt_params[i].copy_(p.data)
        tqdm.write(
            f"  step {step}: {reason}; shrinking initial z std to "
            f"{active_init_z_std:.4g} and retrying from MAP-centered state"
        )
        return True

    depth_range = z_max - z_min + 1
    total_steps = anneal_steps + burn_in + refine_steps

    pbar = tqdm(range(total_steps), desc="Langevin", disable=not verbose)

    for step in pbar:
        # ── Phase A / B / C split ─────────────────────────────────────────────
        in_phase_b = anneal_steps <= step < anneal_steps + burn_in
        in_phase_c = step >= anneal_steps + burn_in
        if step < anneal_steps:
            sig  = sigma_anneal(step)
            beta = beta_of(sig)
            phase_label = "A"
            phase_tau = step / max(anneal_steps - 1, 1)
            den_weight = phase_a_den_start + phase_tau * (den_weight_final - phase_a_den_start)
            prior_weight = phase_a_prior_start + phase_tau * (prior_weight_final - phase_a_prior_start)
        elif in_phase_b:
            sig  = sig_stat
            beta = beta_stat
            phase_label = "B"
            den_weight = den_weight_final
            prior_weight = prior_weight_final
        else:
            sig  = sig_refine
            beta = beta_refine
            phase_label = "C"
            den_weight = den_weight_final
            prior_weight = prior_weight_final

        # Phase A: decaying step (warm-up).  Phase B: constant (time-homogeneous kernel).
        # Phase C: deterministic cleanup with the same sigma/beta and no injected noise.
        if step < anneal_steps:
            eta_k = eta / (1.0 + step * eta_decay)
        else:
            eta_k = eta

        if in_phase_c:
            noise_temp = 0.0
        else:
            base_temp = phase_b_temp if in_phase_b else langevin_temp
            if sigma_scaled_temp:
                # T_k = T0 * sigma_k / sigma_max: noise decays with sigma so the
                # chain always mixes before sigma sharpens further.  This converts
                # Phase A into genuine simulated annealing and avoids the need for
                # a separate noise_sigma_gate.
                noise_temp = base_temp * (sig / max(sigma_max, 1e-8))
            else:
                noise_temp = base_temp
            if noise_sigma_gate > 0.0 and sig <= noise_sigma_gate:
                noise_temp = 0.0

        # ── mini-batch of slice indices ───────────────────────────────────────
        if n_slices_per_step >= depth_range:
            batch_z = torch.arange(z_min, z_max + 1,
                                   device=device, dtype=torch.float32)
        else:
            batch_z = torch.randint(z_min, z_max + 1,
                                    (n_slices_per_step,), device=device).float()
        n_b = batch_z.shape[0]

        # ── render S_i(θ_k) with gradient w.r.t. params_k ───────────────────
        for p in params_k:
            p.requires_grad_(True)   # only params_k; rest already disabled above

        x_batch = render_slabs_batched(
            f_theta_k, batch_z, t_offsets, w_weights, xy_grid=xy_grid
        )  # (n_b, C, H, W)

        # Early NaN check: corrupted params produce NaN renders; restore and skip.
        if not torch.isfinite(x_batch).all():
            for p in params_k:
                p.requires_grad_(False)
                p.grad = None
            if _shrink_initial_offset("non-finite x_batch"):
                continue
            tqdm.write(f"  step {step}: non-finite x_batch → restoring checkpoint")
            _restore_checkpoint()
            continue

        # ── MAP reference slices ──────────────────────────────────────────────
        x_star_b = torch.stack([x_star_cache[int(z)] for z in batch_z])

        # ── add noise, run denoiser ───────────────────────────────────────────
        y_batch = x_batch + sig * torch.randn_like(x_batch)

        class_labels = None
        if hasattr(net_2d, "label_dim") and net_2d.label_dim:
            L = int(net_2d.label_dim)
            z_tr = (batch_z * (L - 1) / 255.0).round().long().clamp(0, L - 1)
            class_labels = torch.zeros(n_b, L, device=device, dtype=x_batch.dtype)
            class_labels.scatter_(1, z_tr.unsqueeze(1), 1.0)

        sig_t = torch.full((n_b,), sig, device=device, dtype=x_batch.dtype)
        with torch.no_grad():
            denoised = net_2d(y_batch.detach(), sig_t, class_labels)

        # NaN from the denoiser (fp16 overflow on unusual x values) → restore.
        if not torch.isfinite(denoised).all():
            for p in params_k:
                p.requires_grad_(False)
                p.grad = None
            if _shrink_initial_offset(f"non-finite denoised (σ={sig:.3f})"):
                continue
            tqdm.write(f"  step {step}: non-finite denoised (σ={sig:.3f}) → restoring checkpoint")
            _restore_checkpoint()
            continue

        # ── numerator score  s_q = (D - y) / σ² ─────────────────────────────
        s_q = (denoised - y_batch.detach()) / (sig ** 2 + 1e-8)

        # ── denominator score  s_μ = -C^{-1}(y - x*) ────────────────────────
        y_minus_xstar = (y_batch - x_star_b).detach()

        if A_cache is not None:
            s_mu_list = []
            for b in range(n_b):
                z_idx = int(batch_z[b].item())
                r_vec  = y_minus_xstar[b].reshape(-1).float()
                Cinv_r = woodbury_apply(A_cache[z_idx], lambda_z, sig, r_vec, sigma_floor)
                s_mu_list.append(-Cinv_r.reshape_as(y_minus_xstar[b]))
            s_mu = torch.stack(s_mu_list)
        else:
            # Isotropic approximation: C ≈ (σ_floor² + σ²) I
            sigma_eff2 = max(sig ** 2 + sigma_floor ** 2, 1e-6)
            s_mu = -y_minus_xstar / sigma_eff2

        # ── ratio score = s_q - w_den*s_μ ───────────────────────────────────
        # The reference-score weight follows the annealing schedule.
        s_ratio = (s_q - den_weight * s_mu).detach()

        # NaN in s_ratio (e.g. s_mu overflow at small σ) → skip backward.
        if not torch.isfinite(s_ratio).all():
            for p in params_k:
                p.requires_grad_(False)
                p.grad = None
            if _shrink_initial_offset(f"non-finite s_ratio (σ={sig:.3f})"):
                continue
            tqdm.write(f"  step {step}: non-finite s_ratio (σ={sig:.3f}) → restoring checkpoint")
            _restore_checkpoint()
            continue

        # ── pull back to z-space via backprop ─────────────────────────────────
        # Clamp s_ratio before backward.  tinycudann uses fp16 internally; the
        # backward accumulates pixel gradients across 256×256 pixels per hash
        # entry, so even finite s_ratio can overflow fp16 if its magnitude is
        # large.  Clamping bounds the per-pixel gradient entering the backward.
        s_ratio = s_ratio.clamp(-score_clip, score_clip)

        # Use .mean() (divides by n_b × C × H × W) so each pixel contributes
        # s_ratio / (n_b*C*H*W) to the gradient — 65536× smaller than sum/n_b,
        # preventing accumulation overflow in tinycudann's fp16 backward.
        loss = (x_batch * s_ratio).mean()
        loss.backward()

        param_grads = [
            p.grad.float() if p.grad is not None
            else torch.zeros_like(p, dtype=torch.float32)
            for p in params_k
        ]
        g_slice = _params_to_z_grad(param_grads, u_cols, device)
        if preserve_density_scale:
            # The mean() loss above divides by B*C*H*W.  The target pullback is
            # averaged over slices only, so restore the per-slice image size here
            # after the numerically stable backward pass.
            g_slice = g_slice * float(x_batch[0].numel())

        for p in params_k:
            p.requires_grad_(False)
            if p.grad is not None:
                p.grad = None

        # NaN in g_slice means the backward exploded.  Restore and skip so we
        # don't compound corruption across steps.
        if not torch.isfinite(g_slice).all():
            if _shrink_initial_offset("non-finite g_slice"):
                continue
            tqdm.write(f"  step {step}: non-finite g_slice → restoring checkpoint")
            _restore_checkpoint()
            continue

        # ── prior score + Langevin update ─────────────────────────────────────
        prior_score = -prior_weight * z_k / lambda_z
        # Scale the likelihood gradient by beta here so g_clip_z bounds the
        # contribution in z-space units (not raw g_slice before beta).
        # At small sigma, beta = 1/(σ²+σ_d²) can be large; clipping g_slice
        # alone (before β) leaves the actual step η·β·g_clip_z unconstrained.
        likelihood_grad = beta * g_slice
        if g_clip_z > 0.0:
            lg_norm = likelihood_grad.norm()
            if lg_norm > g_clip_z:
                likelihood_grad = likelihood_grad * (g_clip_z / lg_norm)

        g_k = prior_score + likelihood_grad

        noise_z = torch.randn(r, device=device, dtype=torch.float32)
        noise_scale = math.sqrt(max(2.0 * eta_k * noise_temp, 0.0))
        delta_z = eta_k * g_k + noise_scale * noise_z

        _apply_z_delta(params_k, u_cols, delta_z)
        z_k = z_k + delta_z

        # ── save rolling checkpoint after a clean step ────────────────────────
        _save_checkpoint()

        if verbose:
            pbar.set_postfix(
                phase=phase_label,
                sigma=f"{sig:.3f}",
                eta=f"{eta_k:.2e}",
                z=f"{z_k.norm().item():.1f}",
                z_tgt=f"{math.sqrt(lambda_z * r):.1f}",
                lg=f"{likelihood_grad.norm().item():.2f}",
                wd=f"{den_weight:.2g}",
                wp=f"{prior_weight:.2g}",
                T=f"{noise_temp:.2g}",
                dz=f"{delta_z.norm().item():.2f}",
            )

    z_final = z_k.cpu()
    sd_final = {k: v.cpu().clone() for k, v in f_theta_k.state_dict().items()}
    return z_final, sd_final


# ── INR factory ───────────────────────────────────────────────────────────────

def _make_inr(args, n_out, device):
    enc = {
        "otype": "HashGrid",
        "n_levels": args.n_levels,
        "n_features_per_level": args.n_features,
        "log2_hashmap_size": args.log2_hashmap,
        "base_resolution": args.base_res,
        "per_level_scale": 2.0,
    }
    net = {
        "otype": "FullyFusedMLP",
        "activation": "ReLU",
        "output_activation": args.output_activation,
        "n_neurons": args.n_neurons,
        "n_hidden_layers": args.n_hidden,
    }
    return InstantNGPVolume(
        n_input_dims=3, n_output_dims=n_out,
        encoding_config=enc, network_config=net, enable_jit=True
    ).to(device)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    pa = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    pa.add_argument("--network", required=True, help="Path to pretrained 2D EDM .pkl")
    pa.add_argument("--outdir",  required=True, help="Output directory")
    pa.add_argument("--device",  default="cuda:0")
    pa.add_argument("--seed",    type=int, default=0)

    # MAP estimation
    pa.add_argument("--map_steps",     type=int,   default=40)
    pa.add_argument("--map_lr",        type=float, default=5e-3)
    pa.add_argument("--map_n_slices",  type=int,   default=32)
    pa.add_argument("--map_grad_clip",     type=float, default=1.0)
    pa.add_argument("--map_max_lr_scale",  type=float, default=2.0)
    pa.add_argument("--map_sigma_min", type=float, default=0.2)
    pa.add_argument("--map_sigma_max", type=float, default=80.0)
    pa.add_argument("--map_rho",       type=float, default=7.0)
    pa.add_argument("--map_s_churn",   type=float, default=40.0)
    pa.add_argument("--map_s_min",     type=float, default=0.05)
    pa.add_argument("--map_s_max",     type=float, default=50.0)
    pa.add_argument("--map_use_sgld",  action="store_true", default=False,
                    help="Inject stochastic updates into the hash grid during global INR fitting.")
    pa.add_argument("--map_sgld_temp", type=float, default=1e-5,
                    help="Noise temperature during global INR fitting.")
    pa.add_argument("--map_sgld_sigma_gate", type=float, default=0.0,
                    help="If >0, inject SGLD noise only while sigma > gate during Phase 0")
    pa.add_argument("--map_init_perturb_scale", type=float, default=0.0,
                    help="Standard deviation of the initial Gaussian INR parameter offset.")
    pa.add_argument("--map_pkl",       default="",
                    help="Load MAP from this .pt file (skips re-estimation)")

    # Per-chain SJC centers
    pa.add_argument("--chain_sjc_warmstart", action="store_true",
                    help="Fit a local INR center before each Langevin chain.")
    pa.add_argument("--chain_fresh_init", action="store_true",
                    help="Initialize each chain with its own randomly seeded INR.")
    pa.add_argument("--chain_sjc_steps", type=int, default=100,
                    help="Number of steps used to fit each local INR center.")
    pa.add_argument("--chain_sjc_sigma_min", type=float, default=None,
                    help="Minimum noise level for fitting a local INR center. Defaults to --map_sigma_min.")
    pa.add_argument("--chain_sjc_lr", type=float, default=5e-3,
                    help="Base learning rate for fitting a local INR center.")
    pa.add_argument("--chain_sjc_s_churn", type=float, default=80.0,
                    help="EDM churn during local INR fitting.")
    pa.add_argument("--chain_sjc_s_min", type=float, default=0.05)
    pa.add_argument("--chain_sjc_s_max", type=float, default=50.0)
    pa.add_argument("--chain_sjc_use_sgld", action="store_true",
                    help="Inject stochastic updates into the hash grid during local INR fitting.")
    pa.add_argument("--chain_sjc_sgld_temp", type=float, default=1e-5)
    pa.add_argument("--chain_sjc_sgld_gate", type=float, default=20.0)
    pa.add_argument("--save_chain_center", action="store_true",
                    help="Save the fitted center volume and INR parameters for each chain.")
    pa.add_argument("--chain_init_perturb_scale", type=float, default=0.0,
                    help="Standard deviation of the Gaussian offset applied to hash-grid parameters before local fitting.")
    pa.add_argument("--chain_init_z_std", type=float, default=0.0,
                    help="Standard deviation of the initial latent offset in prior units.")

    # INR architecture
    pa.add_argument("--n_levels",          type=int, default=16)
    pa.add_argument("--n_features",        type=int, default=2)
    pa.add_argument("--log2_hashmap",      type=int, default=19)
    pa.add_argument("--base_res",          type=int, default=16)
    pa.add_argument("--n_neurons",         type=int, default=64)
    pa.add_argument("--n_hidden",          type=int, default=2)
    pa.add_argument("--output_activation", default="None")

    # Slab rendering
    pa.add_argument("--slab_fwhm", type=float, default=1.5)
    pa.add_argument("--slab_n",    type=int,   default=5)
    pa.add_argument("--z_min",     type=int,   default=0)
    pa.add_argument("--z_max",     type=int,   default=255)

    # z-space prior
    pa.add_argument("--rank",      type=int,   default=32,
                    help="r: dimensionality of z-space")
    pa.add_argument("--lambda_z",  type=float, default=1.0,
                    help="Prior variance per z-dimension (Λ = lambda_z I)")
    pa.add_argument("--hash_only", action="store_true", default=True,
                    help="Apply z-basis only to hash-grid params (default True)")
    pa.add_argument("--no_hash_only", dest="hash_only", action="store_false")
    pa.add_argument("--basis_mode", choices=["all", "coarse_hash"], default="all",
                    help="Draw basis directions from all selected parameters or only the specified coarse hash levels.")
    pa.add_argument("--basis_level_min", type=int, default=0,
                    help="First hash-grid level used when --basis_mode=coarse_hash.")
    pa.add_argument("--basis_level_max", type=int, default=3,
                    help="Last hash-grid level included in the coarse basis.")

    # Denominator / prior
    pa.add_argument("--sigma_floor",  type=float, default=0.1,
                    help="Noise floor for denominator covariance C")
    pa.add_argument("--use_woodbury", action="store_true", default=False,
                    help="Exact Woodbury inversion with FD Jacobians (slower)")
    pa.add_argument("--fd_eps",       type=float, default=1e-3,
                    help="Finite-difference ε for Jacobian computation")
    pa.add_argument("--sigma_data",   type=float, default=0.5,
                    help="EDM sigma_data used in beta schedule")

    # Langevin schedule
    pa.add_argument("--anneal_steps", type=int,   default=100,
                    help="Phase A: sigma annealing steps (no sample collection)")
    pa.add_argument("--sigma_min",    type=float, default=0.2,
                    help="Noise level at the end of annealing and during the fixed-noise phase.")
    pa.add_argument("--sigma_max",    type=float, default=80.0)
    pa.add_argument("--rho",          type=float, default=7.0)
    pa.add_argument("--eta",          type=float, default=1e-4,
                    help="Base Langevin step size")
    pa.add_argument("--eta_decay",    type=float, default=1e-3,
                    help="Step-size decay: η_k = η / (1 + k * decay)")
    pa.add_argument("--beta_scale",   type=float, default=1.0,
                    help="Global scale for the likelihood term")
    pa.add_argument("--sjc_explore", action="store_true",
                    help="Start the annealing phase with zero prior and reference-score weights.")
    pa.add_argument("--phase_a_den_start", type=float, default=1.0,
                    help="Initial reference-score weight during annealing.")
    pa.add_argument("--phase_a_prior_start", type=float, default=1.0,
                    help="Initial latent-prior weight during annealing.")
    pa.add_argument("--den_weight", type=float, default=1.0,
                    help="Reference-score weight after annealing.")
    pa.add_argument("--prior_weight", type=float, default=1.0,
                    help="Latent-prior weight after annealing.")
    pa.add_argument("--n_slices",     type=int,   default=4,
                    help="Slices per Langevin step (mini-batch)")
    pa.add_argument("--burn_in",      type=int,   default=100,
                    help="Number of fixed-noise iterations after annealing.")
    pa.add_argument("--refine_steps", type=int,   default=0,
                    help="Number of refinement iterations with Langevin noise set to zero.")
    pa.add_argument("--refine_sigma", type=float, default=None,
                    help="Noise level for evaluating the scores during refinement. Defaults to --sigma_min.")
    pa.add_argument("--n_samples",    type=int,   default=10,
                    help="Number of independent chains to run (one sample per chain)")
    pa.add_argument("--g_clip_z",     type=float, default=100.0,
                    help="Maximum norm of the scaled slice-score gradient in latent space. Zero disables clipping.")
    pa.add_argument("--score_clip",   type=float, default=10.0,
                    help="Elementwise bound on the slice-ratio score before the renderer pullback.")
    pa.add_argument("--langevin_temp", type=float, default=1.0,
                    help="Phase A Langevin noise temperature multiplier T.")
    pa.add_argument("--phase_b_temp", type=float, default=1.0,
                    help="Langevin noise temperature in the fixed-noise phase.")
    pa.add_argument("--noise_sigma_gate", type=float, default=0.0,
                    help="If positive, inject Langevin noise only above this noise level.")
    pa.add_argument("--sigma_scaled_temp", action="store_true", default=False,
                    help="Scale the Langevin temperature by the current noise level divided by the maximum.")
    pa.add_argument("--init_z_std", type=float, default=0.0,
                    help="Standard deviation of the per-chain initial latent offset in prior units.")
    pa.add_argument("--init_param_std", type=float, default=0.0,
                    help="Set the initial latent offset from the specified per-parameter standard deviation.")
    pa.add_argument("--lambda_param_std", type=float, default=0.0,
                    help="Set the latent prior variance from the specified per-parameter standard deviation.")
    pa.add_argument("--init_shrink_on_nan", type=float, default=0.5,
                    help="If the initial offset makes the denoiser/render "
                         "non-finite, multiply init_z_std by this factor and "
                         "retry from the MAP-centered state.")
    pa.add_argument("--min_init_z_std", type=float, default=0.0,
                    help="Lower bound for automatic initial-offset shrinkage.")
    pa.add_argument("--resample_basis_per_chain", action="store_true",
                    help="Use a different random z basis for each chain. Only "
                         "supported without --use_woodbury, because Woodbury "
                         "A_i is tied to the basis.")
    pa.add_argument("--preserve_density_scale", action="store_true", default=True,
                    help="Restore the C*H*W factor after mean() backward so the "
                         "pullback matches (1/B)Σ J^T score (default).")
    pa.add_argument("--no_preserve_density_scale", dest="preserve_density_scale",
                    action="store_false",
                    help="Use the pixel mean when scaling the renderer pullback.")

    # Output
    pa.add_argument("--quiet",    action="store_true")

    args = pa.parse_args()
    if args.use_woodbury and args.resample_basis_per_chain:
        pa.error("--resample_basis_per_chain is not supported with --use_woodbury")
    if args.use_woodbury and args.chain_sjc_warmstart:
        pa.error("--chain_sjc_warmstart is incompatible with --use_woodbury")
    if args.sjc_explore:
        args.phase_a_den_start = 0.0
        args.phase_a_prior_start = 0.0
    args.phase_a_den_start = min(max(args.phase_a_den_start, 0.0), 1.0)
    args.phase_a_prior_start = min(max(args.phase_a_prior_start, 0.0), 1.0)
    args.den_weight = min(max(args.den_weight, 0.0), 1.0)
    args.prior_weight = min(max(args.prior_weight, 0.0), 1.0)
    if args.chain_sjc_sigma_min is None:
        args.chain_sjc_sigma_min = args.map_sigma_min
    verbose = not args.quiet
    os.makedirs(args.outdir, exist_ok=True)
    device = args.device

    # Auto-detect map_state.pt in outdir when --map_pkl is not given
    if not args.map_pkl:
        default_map = os.path.join(args.outdir, "map_state.pt")
        if os.path.isfile(default_map):
            print(f"Auto-detected MAP at {default_map}")
            args.map_pkl = default_map

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    # ── Load 2D denoiser ──────────────────────────────────────────────────────
    print(f"Loading 2D EDM model from {args.network} …")
    with dnnlib.util.open_url(args.network) as f:
        net_2d = pickle.load(f)["ema"].to(device)
    net_2d.eval()
    n_out = net_2d.img_channels

    # ── Build two INR instances (star = frozen MAP, k = working copy) ─────────
    f_theta_star = _make_inr(args, n_out, device)
    f_theta_k    = _make_inr(args, n_out, device)

    # ── Phase 0: MAP estimation ───────────────────────────────────────────────
    if args.map_pkl and os.path.isfile(args.map_pkl):
        print(f"Loading MAP from {args.map_pkl}")
        sd = torch.load(args.map_pkl, map_location=device, weights_only=True)
        f_theta_star.load_state_dict(sd.get("f_theta_state", sd))
    else:
        print("\n=== Phase 0: MAP estimation ===")
        if args.map_init_perturb_scale > 0.0:
            with torch.no_grad():
                for p in f_theta_star.parameters():
                    p.add_(args.map_init_perturb_scale * torch.randn_like(p))
            print(f"  INR params perturbed with scale={args.map_init_perturb_scale}")
        f_theta_star = instantngp_edm_sampler(
            net_2d=net_2d,
            f_theta=f_theta_star,
            num_steps=args.map_steps,
            sigma_min=args.map_sigma_min,
            sigma_max=args.map_sigma_max,
            rho=args.map_rho,
            S_churn=args.map_s_churn,
            S_min=args.map_s_min,
            S_max=args.map_s_max,
            slab_fwhm_idx=args.slab_fwhm,
            slab_n=args.slab_n,
            lr_base=args.map_lr,
            grad_clip=args.map_grad_clip,
            max_lr_scale=args.map_max_lr_scale,
            n_slices_per_step=args.map_n_slices,
            use_adam=True,
            z_min=args.z_min,
            z_max=args.z_max,
            verbose=verbose,
            use_sgld=args.map_use_sgld,
            sgld_temp=args.map_sgld_temp,
            sgld_sigma_gate=args.map_sgld_sigma_gate,
        )
        map_path = os.path.join(args.outdir, "map_state.pt")
        torch.save({"f_theta_state": f_theta_star.state_dict()}, map_path)
        print(f"MAP saved → {map_path}")

    f_theta_k.load_state_dict(f_theta_star.state_dict())

    # Save the global INR as a diagnostic.
    map_vol_path = os.path.join(args.outdir, "map_volume.pt")
    if not os.path.isfile(map_vol_path):
        print("\nGenerating MAP volume from trained INR (Phase 0 result) ...")
        map_volume = generate_volume_from_inr(f_theta_star, D=256, H=256, W=256, device=device)
        torch.save({
            "volume": map_volume.cpu(),
            "f_theta_state": {k: v.cpu().clone() for k, v in f_theta_star.state_dict().items()},
        }, map_vol_path)
        print(f"MAP volume saved → {map_vol_path}")
    else:
        print(f"MAP volume already exists at {map_vol_path}, skipping render.")

    # ── Slab kernel + XY grid ─────────────────────────────────────────────────
    t_offsets, w_weights = build_gaussian_slab_kernel(
        args.slab_fwhm, N=args.slab_n, device=device, dtype=torch.float32
    )
    _y = torch.linspace(-1.0, 1.0, 256, device=device)
    _x = torch.linspace(-1.0, 1.0, 256, device=device)
    _Y, _X = torch.meshgrid(_y, _x, indexing="ij")
    xy_grid = torch.stack([_X, _Y], dim=-1)

    # ── z-space setup ─────────────────────────────────────────────────────────
    params_star  = _get_params(f_theta_star, args.hash_only)
    params_k     = _get_params(f_theta_k,    args.hash_only)
    param_shapes = [p.shape for p in params_star]
    P = sum(s.numel() for s in param_shapes)
    r = args.rank
    init_z_std = args.init_z_std
    if args.init_param_std > 0.0:
        init_z_std = _param_std_to_z_std(args.init_param_std, P, r)
    if args.lambda_param_std > 0.0:
        args.lambda_z = _param_std_to_z_std(args.lambda_param_std, P, r) ** 2

    print(f"\n=== Phase 1: z-space setup ===")
    print(f"  P={P:,} params  r={r}  hash_only={args.hash_only}")
    print(f"  λ_z={args.lambda_z}  σ_floor={args.sigma_floor}")
    if args.init_param_std > 0.0:
        print(f"  init_param_std={args.init_param_std} → init_z_std={init_z_std:.3f}")
    if args.lambda_param_std > 0.0:
        print(f"  lambda_param_std={args.lambda_param_std} → λ_z={args.lambda_z:.3f}")
    print(f"  prior={'Woodbury (FD Jacobian)' if args.use_woodbury else 'isotropic'}")

    basis_masks = None
    if args.basis_mode == "coarse_hash":
        if not args.hash_only:
            raise ValueError("--basis_mode coarse_hash requires --hash_only")
        basis_masks, mask_start, mask_end = _make_hash_level_masks(
            param_shapes, args, args.basis_level_min, args.basis_level_max, device=device
        )
        active_frac = (mask_end - mask_start) / max(P, 1)
        print(
            f"  basis=coarse_hash levels [{args.basis_level_min}, {args.basis_level_max}]  "
            f"active_params≈{mask_end - mask_start:,}/{P:,} ({100 * active_frac:.2f}%)"
        )
    else:
        print("  basis=all selected params")

    seed_off = args.seed * 100_003   # prime offset so seeds don't collide
    u_cols = None
    if not args.resample_basis_per_chain or args.chain_init_z_std > 0.0:
        print(f"  Building shared orthogonal basis (r={r}, Gram-Schmidt) …")
        u_cols = _make_u_basis(param_shapes, r, seed_off, device=device, masks=basis_masks)

    # ── Cache MAP slices x_i* ─────────────────────────────────────────────────
    # Cache the shared reference slices when all chains use the same center.
    x_star_cache = None
    if not args.chain_sjc_warmstart:
        print("\nCaching MAP reference slices x_i* …")
        x_star_cache = precompute_x_star(
            f_theta_star, args.z_min, args.z_max,
            t_offsets, w_weights, xy_grid, verbose=verbose,
        )

    # ── (Optional) Precompute A_i = J_i* U ───────────────────────────────────
    A_cache = None
    if args.use_woodbury:
        n_slices = args.z_max - args.z_min + 1
        print(f"\nPrecomputing A_i ({n_slices} slices × {r} FD passes = "
              f"{n_slices * r} renders) …")
        A_cache = precompute_A(
            f_theta_star, params_star, u_cols, x_star_cache,
            args.z_min, args.z_max,
            t_offsets, w_weights, xy_grid, args.fd_eps, verbose=verbose,
        )

    # ── Phase 2: independent Langevin chains ─────────────────────────────────
    steps_per_chain = args.anneal_steps + args.burn_in + args.refine_steps
    print(f"\n=== Phase 2: {args.n_samples} independent Langevin chains ===")
    print(f"  steps/chain={steps_per_chain}  "
          f"(anneal={args.anneal_steps}, burn_in={args.burn_in}, refine={args.refine_steps})")
    print(f"  Phase A σ: [{args.sigma_max} → {args.sigma_min}]  "
          f"Phase B σ fixed={args.sigma_min}")
    print(f"  η={args.eta}  η_decay={args.eta_decay}  β_scale={args.beta_scale}")
    print(f"  Ratio tempering: denominator {args.phase_a_den_start}→{args.den_weight}  "
          f"prior {args.phase_a_prior_start}→{args.prior_weight}")
    print(f"  Langevin T: phaseA={args.langevin_temp}  phaseB={args.phase_b_temp}  "
          f"noise_gate={args.noise_sigma_gate if args.noise_sigma_gate > 0 else 'off'}")
    if args.chain_sjc_warmstart:
        print(
            f"  Local INR fit: steps={args.chain_sjc_steps}  "
            f"churn={args.chain_sjc_s_churn}  "
            f"sgld={args.chain_sjc_use_sgld}"
        )
    print(f"  init_z_std={init_z_std}  "
          f"basis={'per-chain' if args.resample_basis_per_chain else 'shared'}")
    print(f"  preserve_density_scale={args.preserve_density_scale}")
    print(f"  n_slices/step={args.n_slices}  base_seed={args.seed}\n")

    # Chain seed spacing: use a large prime so seeds don't accidentally collide
    # with the basis seed_off used to build u_cols.
    CHAIN_PRIME = 6_700_417

    collected_z  = []

    for idx in range(args.n_samples):
        chain_seed = args.seed * CHAIN_PRIME + idx
        sample_dir = os.path.join(args.outdir, f"sample_{idx:04d}")
        sample_path = os.path.join(sample_dir, "sample.pt")
        if os.path.isfile(sample_path):
            checkpoint = torch.load(sample_path, map_location="cpu", weights_only=True)
            if checkpoint["chain_seed"] != chain_seed or checkpoint["z"].shape != (r,):
                raise ValueError(f"Saved sample does not match seed or rank: {sample_path}")
            collected_z.append(checkpoint["z"])
            del checkpoint
            print(f"--- chain {idx + 1}/{args.n_samples}  already saved, skipping ---")
            continue

        print(f"--- chain {idx + 1}/{args.n_samples}  seed={chain_seed} ---")

        # Initialize the INR from the chain seed or the shared center.
        if args.chain_fresh_init:
            torch.manual_seed(chain_seed)
            torch.cuda.manual_seed_all(chain_seed)
            f_theta_k = _make_inr(args, n_out, device)
            if args.map_init_perturb_scale > 0.0:
                with torch.no_grad():
                    for p in f_theta_k.parameters():
                        p.add_(args.map_init_perturb_scale * torch.randn_like(p))
        else:
            # Reset working INR to MAP center before each chain.
            f_theta_k.load_state_dict(f_theta_star.state_dict())

        for p in f_theta_k.parameters():
            p.requires_grad_(True)
            p.grad = None

        # Select the working INR parameters for this chain.
        params_k = _get_params(f_theta_k, args.hash_only)

        # Optional small perturbation around the starting point (MAP or fresh init).
        gen = torch.Generator(device=device)
        gen.manual_seed(chain_seed)
        if args.chain_init_z_std > 0.0:
            delta_z = torch.randn(r, generator=gen, device=device, dtype=torch.float32)
            delta_z = delta_z * (args.chain_init_z_std * math.sqrt(args.lambda_z))
            _apply_z_delta(params_k, u_cols, delta_z)
        elif args.chain_init_perturb_scale > 0.0:
            with torch.no_grad():
                for p in _get_params(f_theta_k, args.hash_only):
                    p.add_(args.chain_init_perturb_scale *
                           torch.randn(p.shape, generator=gen, device=device, dtype=p.dtype))

        x_star_cache_chain = x_star_cache
        if args.chain_sjc_warmstart:
            tqdm.write(f"  Fitting local INR center ({args.chain_sjc_steps} steps) …")
            torch.manual_seed(chain_seed)
            torch.cuda.manual_seed_all(chain_seed)
            np.random.seed(chain_seed % (1 << 32))
            f_theta_k = instantngp_edm_sampler(
                net_2d=net_2d,
                f_theta=f_theta_k,
                num_steps=args.chain_sjc_steps,
                sigma_min=args.chain_sjc_sigma_min,
                sigma_max=args.sigma_max,
                rho=args.rho,
                S_churn=args.chain_sjc_s_churn,
                S_min=args.chain_sjc_s_min,
                S_max=args.chain_sjc_s_max,
                slab_fwhm_idx=args.slab_fwhm,
                slab_n=args.slab_n,
                lr_base=args.chain_sjc_lr,
                grad_clip=args.map_grad_clip,
                max_lr_scale=args.map_max_lr_scale,
                n_slices_per_step=max(args.n_slices, args.map_n_slices),
                use_adam=True,
                z_min=args.z_min,
                z_max=args.z_max,
                verbose=verbose,
                use_sgld=args.chain_sjc_use_sgld,
                sgld_temp=args.chain_sjc_sgld_temp,
                sgld_sigma_gate=args.chain_sjc_sgld_gate,
            )
            tqdm.write("  Rendering the local reference slices …")
            x_star_cache_chain = precompute_x_star(
                f_theta_k, args.z_min, args.z_max,
                t_offsets, w_weights, xy_grid, verbose=verbose,
            )

            if args.save_chain_center:
                center_dir = os.path.join(args.outdir, f"center_{idx:04d}")
                os.makedirs(center_dir, exist_ok=True)
                center_volume = generate_volume_from_inr(
                    f_theta_k, D=256, H=256, W=256, device=device
                )
                torch.save({
                    "volume": center_volume.cpu(),
                    "chain_seed": chain_seed,
                    "f_theta_state": {
                        k: v.cpu().clone() for k, v in f_theta_k.state_dict().items()
                    },
                }, os.path.join(center_dir, "center.pt"))
                del center_volume
        if args.resample_basis_per_chain:
            chain_basis_seed = seed_off + (idx + 1) * CHAIN_PRIME
            print(f"  Rebuilding per-chain U basis seed_off={chain_basis_seed} …")
            u_cols_chain = _make_u_basis(
                param_shapes, r, chain_basis_seed, device=device, masks=basis_masks
            )
        else:
            u_cols_chain = u_cols

        z_final, sd_final = langevin_sample(
            net_2d=net_2d,
            f_theta_star=f_theta_star,
            f_theta_k=f_theta_k,
            x_star_cache=x_star_cache_chain,
            A_cache=A_cache,
            u_cols=u_cols_chain,
            params_star=params_star,
            params_k=params_k,
            t_offsets=t_offsets,
            w_weights=w_weights,
            xy_grid=xy_grid,
            anneal_steps=args.anneal_steps,
            sigma_min=args.sigma_min,
            sigma_max=args.sigma_max,
            rho=args.rho,
            sigma_data=args.sigma_data,
            lambda_z=args.lambda_z,
            sigma_floor=args.sigma_floor,
            eta=args.eta,
            eta_decay=args.eta_decay,
            beta_scale=args.beta_scale,
            phase_a_den_start=args.phase_a_den_start,
            phase_a_prior_start=args.phase_a_prior_start,
            den_weight_final=args.den_weight,
            prior_weight_final=args.prior_weight,
            langevin_temp=args.langevin_temp,
            phase_b_temp=args.phase_b_temp,
            noise_sigma_gate=args.noise_sigma_gate,
            sigma_scaled_temp=args.sigma_scaled_temp,
            init_z_std=init_z_std,
            init_shrink_on_nan=args.init_shrink_on_nan,
            min_init_z_std=args.min_init_z_std,
            n_slices_per_step=args.n_slices,
            z_min=args.z_min,
            z_max=args.z_max,
            burn_in=args.burn_in,
            refine_steps=args.refine_steps,
            refine_sigma=args.refine_sigma,
            g_clip_z=args.g_clip_z,
            score_clip=args.score_clip,
            preserve_density_scale=args.preserve_density_scale,
            verbose=verbose,
            device=device,
            chain_seed=chain_seed,
        )
        del u_cols_chain, x_star_cache_chain

        collected_z.append(z_final)

        # Render and save immediately after each chain completes.
        os.makedirs(sample_dir, exist_ok=True)

        f_theta_k.load_state_dict(sd_final)
        volume = generate_volume_from_inr(f_theta_k, D=256, H=256, W=256, device=device)

        torch.save({
            "volume": volume.cpu(),
            "z": z_final,
            "chain_seed": chain_seed,
            "f_theta_state": sd_final,
        }, sample_path + ".tmp")
        os.replace(sample_path + ".tmp", sample_path)

        print(f"  z_norm={z_final.norm():.3f}  "
              f"vol=[{volume.min():.3f}, {volume.max():.3f}]  → {sample_dir}/\n")
        del volume
        torch.cuda.empty_cache()

    # Save z-vectors for later analysis
    if collected_z:
        z_stack = torch.stack(collected_z, dim=0)  # (n_samples, r)
        torch.save(
            {"z_samples": z_stack,
             "chain_seeds": [args.seed * CHAIN_PRIME + i for i in range(args.n_samples)]},
            os.path.join(args.outdir, "z_samples.pt"),
        )

    print(f"\nDone — {len(collected_z)} samples saved to {args.outdir}/")


if __name__ == "__main__":
    main()
