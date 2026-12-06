#!/bin/bash
# Build volume_list.txt — one brainmask_talairach.mgz path per line.
# Only includes subjects where registration has already been completed.
#
# Usage: ./build_volume_list.sh ADNI_ROOT OUTPUT_FILE

set -euo pipefail

ADNI_ROOT="${1:?Usage: $0 ADNI_ROOT OUTPUT_FILE}"
OUTPUT_FILE="${2:?Usage: $0 ADNI_ROOT OUTPUT_FILE}"

find "$ADNI_ROOT" -name "brainmask_talairach.mgz" -type f | sort > "$OUTPUT_FILE"

count=$(wc -l < "$OUTPUT_FILE")
echo "Found $count registered volumes → $OUTPUT_FILE"
