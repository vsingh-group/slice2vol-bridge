#!/bin/bash
# Register brainmask.mgz to MNI305 Talairach space using FreeSurfer.
#
# Single subject:
#   ./extract_brain_registration.sh SUBJECT_DIR
#   SUBJECT_DIR must contain brainmask.mgz and talairach.xfm
#
# Batch (auto-detect all pairs under a root directory):
#   ./extract_brain_registration.sh ADNI_ROOT
#   Skips subjects where brainmask_talairach.mgz already exists.

set -euo pipefail

FREESURFER_HOME="${FREESURFER_HOME:-/opt/freesurfer}"
LICENSE_FILE="${FS_LICENSE:-$FREESURFER_HOME/license.txt}"
FIND_ROOT="${1:?Usage: $0 SUBJECT_DIR_OR_ADNI_ROOT}"

if [ ! -d "$FREESURFER_HOME" ]; then
    echo "ERROR: FreeSurfer not found at $FREESURFER_HOME"; exit 1
fi

if [ ! -f "$LICENSE_FILE" ]; then
    echo "ERROR: FreeSurfer license not found: $LICENSE_FILE"; exit 1
fi

export FREESURFER_HOME
export FS_LICENSE="$LICENSE_FILE"
# Suspend strict mode around FreeSurfer's setup script — it references variables
# that may be unset in a clean environment, which would otherwise trip set -u.
set +euo pipefail
# shellcheck source=/dev/null
source "$FREESURFER_HOME/SetUpFreeSurfer.sh" 2>/dev/null
set -euo pipefail

MNI_TARGET="$FREESURFER_HOME/average/mni305.cor.mgz"
if [ ! -f "$MNI_TARGET" ]; then
    echo "ERROR: MNI305 target not found: $MNI_TARGET"; exit 1
fi

TOTAL=$(find "$FIND_ROOT" -name "brainmask.mgz" -type f | while read -r mgz; do
    dir="$(dirname "$mgz")"
    [ -f "$dir/talairach.xfm" ] || continue
    echo "$dir"
done | wc -l)

PENDING=$(find "$FIND_ROOT" -name "brainmask.mgz" -type f | while read -r mgz; do
    dir="$(dirname "$mgz")"
    [ -f "$dir/talairach.xfm" ] || continue
    [ ! -f "$dir/brainmask_talairach.mgz" ] || continue
    echo "$dir"
done | wc -l)

echo "FreeSurfer  : $FREESURFER_HOME"
echo "Root        : $FIND_ROOT"
echo "Total pairs : $TOTAL"
echo "Already done: $((TOTAL - PENDING))"
echo "To process  : $PENDING"

if [ "$PENDING" -eq 0 ]; then
    echo "Nothing to do."; exit 0
fi

find "$FIND_ROOT" -name "brainmask.mgz" -type f | sort | while read -r mgz; do
    dir="$(dirname "$mgz")"
    [ -f "$dir/talairach.xfm" ] || continue
    if [ -f "$dir/brainmask_talairach.mgz" ]; then
        echo "[skip] $dir"
        continue
    fi
    echo "[proc] $dir"
    if mri_vol2vol \
        --mov  "$dir/brainmask.mgz" \
        --targ "$MNI_TARGET" \
        --xfm  "$dir/talairach.xfm" \
        --o    "$dir/brainmask_talairach.mgz" \
        --interp nearest \
        2>&1; then
        echo "[done] $dir"
    else
        echo "[FAIL] $dir (mri_vol2vol exited with error — check output above)"
        exit 1
    fi
done

echo "Done."
