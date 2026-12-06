#!/usr/bin/env bash
set -euo pipefail

network="${1:?Usage: $0 NETWORK_PKL OUTDIR [N_SAMPLES]}"
outdir="${2:?Usage: $0 NETWORK_PKL OUTDIR [N_SAMPLES]}"
count="${3:-1}"
sampler="$(dirname "$0")/langevin_sampler.py"

# Fit a separate INR center for each chain.
exec python "$sampler" \
    --network "$network" --outdir "$outdir" --n_samples "$count" --seed 0 \
    --map_steps 0 --map_max_lr_scale 10.0 --map_n_slices 64 --map_grad_clip 0 \
    --z_min 16 --z_max 208 --slab_n 1 \
    --chain_sjc_warmstart --chain_fresh_init --save_chain_center \
    --chain_sjc_steps 200 --chain_sjc_sigma_min 0.2 --chain_sjc_s_churn 100 \
    --chain_sjc_use_sgld --chain_sjc_sgld_temp 1e-5 --chain_sjc_sgld_gate 20 \
    --chain_sjc_s_max 80.0 --sjc_explore \
    --rank 32 --basis_mode coarse_hash --basis_level_max 5 --resample_basis_per_chain \
    --lambda_z 20 --den_weight 1.0 --prior_weight 1.0 \
    --sigma_max 80 --sigma_min 1.0 --rho 7 --sigma_floor 0.2 \
    --sigma_scaled_temp --langevin_temp 2.0 --eta 5e-4 --n_slices 4 \
    --anneal_steps 300 --burn_in 100 --refine_steps 50 --refine_sigma 0.2 --g_clip_z 100
