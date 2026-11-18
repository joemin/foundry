#!/bin/bash
# Run run_msa_mpnn_inference.sh inside the foundry MPNN apptainer.
#
# Usage:
#   CHECKPOINT=/path/to/msa_mpnn_latest.pt bash run_msa_mpnn_inference_apptainer.sh
#
# Build the image once with (spec: ~/apptainer_defs/foundry_mpnn.spec):
#   cd ~/apptainer_defs && apptainer build foundry_mpnn.sif foundry_mpnn.spec
#
# Environment variables (all optional except CHECKPOINT):
#   CHECKPOINT          msa_mpnn weights (required)
#   IS_LEGACY_WEIGHTS   True (default) for the original fused_mpnn weights, False for
#                       weights produced by training
#   OUT_DIR             output directory (default: ./results next to this script)
#   SIF                 the image (default: ~/apptainer_defs/foundry_mpnn.sif)
#   FOUNDRY_SRC         path to a foundry checkout. The image contains the code as it
#                       was when it was built; set this to run the code in your working
#                       tree instead, without rebuilding.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the msa_mpnn weights, e.g. msa_mpnn_latest.pt}"
IS_LEGACY_WEIGHTS="${IS_LEGACY_WEIGHTS:-True}"
OUT_DIR="${OUT_DIR:-${HERE}/results}"
SIF="${SIF:-${HOME}/apptainer_defs/foundry_mpnn.sif}"

[ -f "${SIF}" ] || { echo "Image not found: ${SIF} (see the build instructions above)" >&2; exit 1; }
[ -f "${CHECKPOINT}" ] || { echo "Checkpoint not found: ${CHECKPOINT}" >&2; exit 1; }
mkdir -p "${OUT_DIR}"

# $HOME, /tmp and the current directory are visible in the container by default.
# Also bind the directories used here, in case they live elsewhere (e.g. /projects).
binds=("${HERE}" "$(dirname "$(realpath "${CHECKPOINT}")")" "$(realpath "${OUT_DIR}")")
opts=()
for b in "${binds[@]}"; do opts+=(--bind "${b}"); done

# Use the GPU if there is one (not needed for a protein this small).
if command -v nvidia-smi > /dev/null 2>&1; then opts+=(--nv); fi

# Optionally run the code from a working tree instead of the copy in the image.
if [ -n "${FOUNDRY_SRC:-}" ]; then
    opts+=(--bind "${FOUNDRY_SRC}" --env "PYTHONPATH=${FOUNDRY_SRC}/models/mpnn/src")
fi

exec apptainer exec "${opts[@]}" \
    --env "CHECKPOINT=$(realpath "${CHECKPOINT}")" \
    --env "IS_LEGACY_WEIGHTS=${IS_LEGACY_WEIGHTS}" \
    --env "OUT_DIR=$(realpath "${OUT_DIR}")" \
    "${SIF}" bash "${HERE}/run_msa_mpnn_inference.sh"
