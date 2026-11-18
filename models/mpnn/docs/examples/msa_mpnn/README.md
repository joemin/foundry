# MSA-MPNN inference example

Designs a sequence for 1LVM (a monomer) conditioned on a multiple sequence alignment.

```bash
CHECKPOINT=/path/to/msa_mpnn_latest.pt bash run_msa_mpnn_inference.sh
```

| File | What it is |
|---|---|
| `run_msa_mpnn_inference.sh` | The example command, with the MSA settings explained |
| `run_msa_mpnn_inference_apptainer.sh` | Runs the script above inside the foundry MPNN apptainer |
| `1lvm.pdb` | Input structure |
| `1lvm_msa_64seqs.a3m` | The query plus 63 homologs (the top of the original 15k-sequence MSA) |

To run it in an apptainer instead (spec: `foundry_mpnn.spec`, which installs this repo
into the image):

```bash
cd ~/apptainer_defs && apptainer build foundry_mpnn.sif foundry_mpnn.spec   # once
CHECKPOINT=/path/to/msa_mpnn_latest.pt bash run_msa_mpnn_inference_apptainer.sh
```

The image holds the code as it was when built. Set `FOUNDRY_SRC=/path/to/foundry` to run
a working tree without rebuilding.

Outputs go to `results/`: `1lvm.fa` (designed sequences) and `1lvm_b0_d*.cif`
(structures with per-residue confidence).

## Checkpoint

There is no default checkpoint for `msa_mpnn`; pass one with `--checkpoint_path`
(the script reads it from `CHECKPOINT`).

* **Original fused_mpnn weights** (`msa_mpnn_latest.pt`): `--is_legacy_weights True`. The weights
  are remapped into this implementation on load (token order, MSA embedding, ...).
* **Weights you trained here** (`python train.py msa_mpnn`): `--is_legacy_weights False`.
  The inference command builds the default `MSAMPNN()` architecture (48 neighbors,
  64 MSA features), so a model trained with other `model_params` will not load
  correctly.

## MSA options

| Flag | Meaning |
|---|---|
| `--msa_path` | a3m file for a single-chain input |
| `--msa_paths` | one a3m per chain for complexes, e.g. `A:/path/a.a3m,B:/path/b.a3m` |
| `--raw_msa_seqs_cutoff` | keep the first N rows of each a3m (query row counts) |
| `--sampled_msa_num_seqs` | then sample N rows from those (query row counts) |
| `--msa_column_drop_rate` | fraction of MSA columns hidden; `0.0` uses the whole MSA |
| `--msa_pairing` | multi-chain only. `paired` (default) matches rows across chains by index and truncates to the shallowest chain; `unpaired` stacks the chains block-diagonally |

The query (wild-type) row is always hidden from the model, as in the original
implementation. If no MSA is given, the model runs in its "no MSA" mode, which is
not the same as an all-unknown MSA.

## Product of experts

MSA-MPNN logits can be combined with other experts at every decoding step. For
example, to mix in the per-column amino-acid frequencies of the MSA with weight 0.3
(the MPNN weight is `1 - sum(lambdas)`, here 0.7), add to the command:

```bash
--additional_experts msa \
--additional_expert_lambdas 0.3
```

`esm` and `wt_esm` (ESM-2) experts are also available (comma-separated list, one lambda each). They
need `fair-esm` and either `--checkpoint_esm` or cached logits in `--esm_cache_dir`; see
`mpnn.utils.inference` for the full list of settings.
