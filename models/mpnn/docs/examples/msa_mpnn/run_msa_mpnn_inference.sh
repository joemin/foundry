#!/bin/bash
# Example: design a sequence for 1LVM (a monomer) with MSA-MPNN.
#
# Usage:
#   CHECKPOINT=/path/to/msa_mpnn_latest.pt bash run_msa_mpnn_inference.sh
#
# There is no default checkpoint for msa_mpnn, so CHECKPOINT is required.
#   - Original (fused_mpnn) weights, e.g. msa_mpnn_latest.pt:  IS_LEGACY_WEIGHTS=True  (default)
#   - Weights produced by training (`python train.py msa_mpnn`, in
#     models/mpnn/src/mpnn; a checkpoint with a "model" key):   IS_LEGACY_WEIGHTS=False
#
# Needs the `mpnn` command (installed with foundry's `mpnn` package); no GPU is
# needed for a protein this size.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the msa_mpnn weights, e.g. msa_mpnn_latest.pt}"
IS_LEGACY_WEIGHTS="${IS_LEGACY_WEIGHTS:-True}"
OUT_DIR="${OUT_DIR:-${HERE}/results}"

# --- MSA settings ------------------------------------------------------------
# The first RAW_MSA_SEQS_CUTOFF rows of the a3m are kept (the query row is
# included), then SAMPLED_MSA_NUM_SEQS rows are sampled from those. Setting both to
# the same number uses all of them. The model was trained with 1024 rows.
RAW_MSA_SEQS_CUTOFF=64
SAMPLED_MSA_NUM_SEQS=64
# Fraction of MSA columns randomly hidden. 0.0 = use the whole MSA (what you
# normally want at inference time). Training used a random rate per example.
MSA_COLUMN_DROP_RATE=0.0

mpnn \
    --model_type msa_mpnn \
    --checkpoint_path "${CHECKPOINT}" \
    --is_legacy_weights "${IS_LEGACY_WEIGHTS}" \
    --structure_path "${HERE}/1lvm.pdb" \
    --msa_path "${HERE}/1lvm_msa_64seqs.a3m" \
    --raw_msa_seqs_cutoff "${RAW_MSA_SEQS_CUTOFF}" \
    --sampled_msa_num_seqs "${SAMPLED_MSA_NUM_SEQS}" \
    --msa_column_drop_rate "${MSA_COLUMN_DROP_RATE}" \
    --batch_size 2 \
    --number_of_batches 1 \
    --temperature 0.1 \
    --seed 0 \
    --out_directory "${OUT_DIR}"

echo "Designed sequences: ${OUT_DIR}/1lvm.fa"
echo "Designed structures (with per-residue confidence): ${OUT_DIR}/1lvm_b0_d*.cif"
