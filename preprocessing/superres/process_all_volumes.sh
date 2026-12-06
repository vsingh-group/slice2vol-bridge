#!/bin/bash
# Batch super-resolution: train an Instant-NGP INR on each brainmask_talairach.mgz
# and save predicted_volume_superres.npy alongside it.
#
# Reads volume paths from VOLUME_LIST_FILE (one brainmask_talairach.mgz per line).
# Skips volumes where predicted_volume_superres.npy already exists (resume support).
# Processes NUM_GPUS volumes in parallel, one per GPU.
#
# Usage:
#   ./process_all_volumes.sh --superres_dir /path/to/superres [OPTIONS]
#
# Options (can also be set via environment variables):
#   --superres_dir DIR     Output root for <subject_id>/predicted_volume_superres.npy [required]
#   --volume_list FILE     Text file with one brainmask_talairach.mgz path per line  [default: volume_list.txt]
#   --gpus "0 1"           Space-separated GPU IDs                                   [default: 0]
#   --python PATH          Python interpreter                                         [default: auto-detected]
#   --log_dir DIR          Per-job log directory                                      [default: ./run_logs/<timestamp>]

set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/instant_ngp_volume.py"

# ── Defaults (overridable via env vars) ────────────────────────────────────────
VOLUME_LIST_FILE="${VOLUME_LIST_FILE:-volume_list.txt}"
SUPERRES_DIR="${SUPERRES_DIR:-}"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
GPU_IDS_STR="${GPUS:-0}"
LOG_DIR="${LOG_DIR:-./run_logs/$(date +%Y%m%d_%H%M%S)}"

# ── Argument parsing ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --superres_dir) SUPERRES_DIR="$2"; shift 2 ;;
        --volume_list)  VOLUME_LIST_FILE="$2"; shift 2 ;;
        --gpus)         GPU_IDS_STR="$2"; shift 2 ;;
        --python)       PYTHON="$2"; shift 2 ;;
        --log_dir)      LOG_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [ -z "$SUPERRES_DIR" ]; then
    echo "ERROR: --superres_dir is required (or set \$SUPERRES_DIR)"; exit 1
fi

read -ra GPU_IDS <<< "$GPU_IDS_STR"

# Per-job stdout/stderr log dir (separate from the npy outputs)

# -----------------------------------------------------------------------

if [ ! -f "$VOLUME_LIST_FILE" ]; then
    echo "ERROR: $VOLUME_LIST_FILE not found"; exit 1
fi

mapfile -t ALL_VOLUMES < "$VOLUME_LIST_FILE"
total=${#ALL_VOLUMES[@]}

# Filter to pending volumes (no output yet in SUPERRES_DIR/<subject_id>/)
VOLUMES=()
for v in "${ALL_VOLUMES[@]}"; do
    subject_id="$(basename "$(dirname "$v")")"
    out="$SUPERRES_DIR/$subject_id/predicted_volume_superres.npy"
    [ ! -f "$out" ] && VOLUMES+=("$v")
done

echo "Total volumes : $total"
echo "Already done  : $((total - ${#VOLUMES[@]}))"
echo "To process    : ${#VOLUMES[@]}"
echo "GPUs          : ${GPU_IDS[*]}"

if [ ${#VOLUMES[@]} -eq 0 ]; then
    echo "Nothing to do."; exit 0
fi

mkdir -p "$LOG_DIR"
echo "Job logs      : $LOG_DIR"
echo ""

NUM_GPUS=${#GPU_IDS[@]}
unset pids

for ((i=0; i<${#VOLUMES[@]}; i+=NUM_GPUS)); do
    batch=$((i / NUM_GPUS + 1))
    echo "=== Batch $batch ==="

    for ((j=0; j<NUM_GPUS; j++)); do
        idx=$((i + j))
        [ $idx -ge ${#VOLUMES[@]} ] && break

        volume="${VOLUMES[$idx]}"
        gpu_id="${GPU_IDS[$j]}"
        subject_id="$(basename "$(dirname "$volume")")"

        if [ ! -f "$volume" ]; then
            echo "Input file not found: $volume" >&2
            exit 1
        fi

        echo "  GPU $gpu_id: $subject_id"

        (
            sleep $((j * 2))   # stagger start to avoid CUDA init race
            export CUDA_VISIBLE_DEVICES=$gpu_id
            "$PYTHON" "$SCRIPT" \
                --volume_path "$volume" \
                --superres_dir "$SUPERRES_DIR" \
                --num_epochs 1000 \
                --lr 1e-2 \
                --output_resolution 256 256 2048 \
                --n_samples_per_batch 262144 \
                >> "$LOG_DIR/${subject_id}_gpu${gpu_id}.log" 2>&1
            echo "[$(date '+%H:%M:%S')] GPU $gpu_id done: $subject_id (exit $?)"
        ) &
        pids[$j]=$!
    done

    echo "Waiting for batch $batch..."
    batch_failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || batch_failed=1
    done
    if ((batch_failed)); then
        echo "Super-resolution failed. See $LOG_DIR." >&2
        exit 1
    fi
    echo "Batch $batch done."
    echo ""
    unset pids
done

echo "========================================"
echo "All done. Check logs: $LOG_DIR"
