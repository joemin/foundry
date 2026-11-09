#!/usr/bin/env -S /bin/sh -c '"$(dirname "$0")/../../../../.ipd/shebang/mpnn_exec.sh" "$0" "$@"'

import os
import sys
from pathlib import Path

import pandas as pd
import torch
from atomworks.io.parser import STANDARD_PARSER_ARGS
from atomworks.ml.datasets.pandas_dataset import PandasDataset
from atomworks.ml.datasets.parsers.default_metadata_row_parsers import GenericDFParser
from atomworks.ml.samplers import (
    DistributedMixedSampler,
    calculate_weights_for_pdb_dataset_df,
)
from omegaconf import DictConfig
from torch.utils.data import DataLoader, WeightedRandomSampler

from mpnn._core.callbacks.metrics_logging import StoreValidationMetricsInDFCallback
from mpnn._core.datasets.structure import StructuralDatasetWrapper
from mpnn._core.utils.datasets import wrap_dataset_and_sampler_with_fallbacks
from mpnn._core.utils.weights import CheckpointConfig
from mpnn.collate.feature_collator import TokenBudgetAwareFeatureCollator
from mpnn.pipelines.mpnn import build_mpnn_transform_pipeline
from mpnn.samplers.samplers import PaddedTokenBudgetBatchSampler
from mpnn.trainers.mpnn import MPNNTrainer

model_type = sys.argv[1]

if model_type == "protein_mpnn":
    batch_size = 10000
    train_date_cutoff = "2021-08-02"
    clip_grad_max_norm = None
    train_structure_noise_default = 0.2
elif model_type == "ligand_mpnn":
    batch_size = 6000
    train_date_cutoff = "2022-12-16"
    clip_grad_max_norm = 1.0
    train_structure_noise_default = 0.1
elif model_type == "msa_mpnn":
    # Settings of the original MSA-MPNN (v38; msa-mpnn commit b3a906e).
    batch_size = 2000  # BATCH_TOKENS; also caps the size of training assemblies
    train_date_cutoff = "2024-01-01"  # DATE_CUTOFF (the dataset ends 2022-12-31)
    clip_grad_max_norm = 1.0  # GRADIENT_NORM
    train_structure_noise_default = 0.2  # BACKBONE_NOISE
else:
    raise ValueError(f"Unknown model_type: {model_type}")

# MSA-MPNN specifics (see mpnn.transforms.msa and mpnn.model.mpnn.MSAMPNN).
# NOTE: these MSAs are not the TrRosetta a3m files the original v38 model used.
msa_pipeline_args: dict = {}
model_params: dict | None = None
loss_params: dict | None = None
if model_type == "msa_mpnn":
    msa_pipeline_args = dict(
        msa_source="atomworks",
        protein_msa_dirs=[
            {"dir": "/projects/msa/lab", "extension": ".a3m.gz", "directory_depth": 1},
            {
                "dir": "/projects/msa/mmseqs_gpu",
                "extension": ".a3m.gz",
                "directory_depth": 2,
            },
            {
                "dir": "/projects/msa/hhblits",
                "extension": ".a3m.gz",
                "directory_depth": 2,
            },
        ],
        raw_msa_seqs_cutoff=1024,  # RAW_MSA_SEQS_CUTOFF
        n_msa=int(os.environ.get("MPNN_N_MSA", 1024)),  # SAMPLED_MSA_NUM_SEQS
        msa_pairing="paired",  # v38: rows paired across chains at random
    )
    model_params = dict(
        num_neighbors=48,  # NUM_NEIGHBORS
        dropout_rate=0.1,  # DROPOUT
        num_msa_edge_intermediate_features=64,  # MSA_FEATS
        rate_ignore_msa=0.25,  # IGNORE_MSA_RATE (per forward pass)
        train_msa_column_drop_rate=-1.0,  # random rate in [0, 1) per example
    )
    loss_params = dict(normalization_constant=2000.0)  # LOSS_TOKENS


def create_noam_scheduler(
    optimizer: torch.optim.Optimizer,
    d_model: int,
    warmup_steps: int = 4000,
    factor: float = 2,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Create a NoamOpt-style scheduler using standard PyTorch components.

    Args:
        optimizer: PyTorch optimizer
        d_model: Model dimension (for scaling)
        warmup_steps: Number of warmup steps
        factor: Scaling factor

    Returns:
        LambdaLR scheduler that implements NoamOpt schedule
    """

    def noam_lambda(step: int) -> float:
        # NoamOpt formula: factor * (d_model ** (-0.5)) * min(step ** (-0.5), step * warmup ** (-1.5))
        base_lr = factor * (d_model ** (-0.5))
        if step == 0:
            return 0.0  # Start with zero learning rate

        # Calculate the schedule component
        schedule = min(step ** (-0.5), step * warmup_steps ** (-1.5))
        return base_lr * schedule

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=noam_lambda)


def get_num_tokens(df: pd.DataFrame, idx: int | list[int] | tuple[int, ...]) -> int:
    """
    Extract the number of non-atomized tokens for a given index.

    Args:
        df: DataFrame containing the dataset
        idx: Index to extract token count from

    Returns:
        Number of non-atomized tokens for the sample at idx
    """
    if isinstance(idx, (list, tuple)):
        # If idx is a list/tuple, return the first element's token count
        idx = idx[0]
    return df.iloc[idx]["n_non_atomized_tokens"]


# Directory caching parsed structures (override with MPNN_CIF_CACHE_DIR).
CIF_CACHE_DIR = os.environ.get(
    "MPNN_CIF_CACHE_DIR", "/net/tukwila/akubaney/cifutils/cache"
)

# Common filters for MPNN datasets. NOTE: "n_prot == 1" is a per-row flag saying
# the query polymer unit is a protein (not that the assembly has one chain);
# training examples are whole processed assemblies, so multi-chain assemblies
# are included.
MPNN_FILTERS = [
    "resolution < 3.5 and ~method.str.contains('NMR')",
    "n_non_atomized_tokens >= 30",
    "cluster.notnull() and cluster != 'nan'",
    "method in ['X-RAY_DIFFRACTION', 'ELECTRON_MICROSCOPY']",
    f"n_non_atomized_tokens <= {batch_size}",
    "n_prot == 1",
]

MPNN_TRAIN_FILTERS = [
    f"deposition_date < '{train_date_cutoff}'",
] + MPNN_FILTERS

# Data loading setup
# Defaults can be overridden with environment variables (e.g. for smoke tests).
train_path = os.environ.get(
    "MPNN_TRAIN_PARQUET",
    "/projects/ml/datahub/dfs/mpnn/splits/2025_07_13/pn_units_df_train.parquet",
)
val_path = os.environ.get(
    "MPNN_VAL_PARQUET",
    "/projects/ml/datahub/dfs/mpnn/splits/2025_07_13/pn_units_df_val.parquet",
)
NUM_WORKERS = int(os.environ.get("MPNN_NUM_WORKERS", 12))
TRAIN_EXAMPLES_PER_EPOCH = int(os.environ.get("MPNN_TRAIN_EXAMPLES_PER_EPOCH", 20000))
VAL_EXAMPLES_PER_EPOCH = int(os.environ.get("MPNN_VAL_EXAMPLES_PER_EPOCH", 100))
MAX_EPOCHS = int(os.environ.get("MPNN_MAX_EPOCHS", 500))
ACCELERATOR = os.environ.get("MPNN_ACCELERATOR", "gpu")
PRECISION = os.environ.get("MPNN_PRECISION", "bf16-mixed")

# Load datasets
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Create different pipelines for training and inference
train_pipeline = build_mpnn_transform_pipeline(
    model_type=model_type,
    is_inference=False,
    minimal_return=True,
    train_structure_noise_default=train_structure_noise_default,
    **msa_pipeline_args,
)
inference_pipeline = build_mpnn_transform_pipeline(
    model_type=model_type,
    is_inference=True,
    minimal_return=True,
    # Validation: deterministic (unshuffled) row pairing.
    **({**msa_pipeline_args, "shuffle_msa_rows": False} if msa_pipeline_args else {}),
)

# Create train dataset with fallback
train_structural_dataset = StructuralDatasetWrapper(
    dataset=PandasDataset(
        data=train_df,
        id_column="example_id",
        name="pn_units_df_train",
        filters=MPNN_TRAIN_FILTERS,
    ),
    dataset_parser=GenericDFParser(
        example_id_colname="example_id",
        path_colname="path",
        assembly_id_colname="assembly_id",
    ),
    transform=train_pipeline,
    cif_parser_args={
        **STANDARD_PARSER_ARGS,
        "load_from_cache": True,
        "save_to_cache": True,
        "cache_dir": CIF_CACHE_DIR,
    },
)

train_fallback_dataset = StructuralDatasetWrapper(
    dataset=PandasDataset(
        data=train_df,
        id_column="example_id",
        name="pn_units_df_train",
        filters=MPNN_TRAIN_FILTERS,
    ),
    dataset_parser=GenericDFParser(
        example_id_colname="example_id",
        path_colname="path",
        assembly_id_colname="assembly_id",
    ),
    transform=train_pipeline,
    cif_parser_args={
        **STANDARD_PARSER_ARGS,
        "load_from_cache": True,
        "save_to_cache": True,
        "cache_dir": CIF_CACHE_DIR,
    },
)

# Calculate weights for train dataset
train_weights = calculate_weights_for_pdb_dataset_df(
    dataset_df=train_structural_dataset.data,
    beta=1.0,  # For chains
    alphas={"a_prot": 1.0, "a_nuc": 0, "a_ligand": 0, "a_loi": 0},
)

# Create train sampler with fallback
train_sampler = DistributedMixedSampler(
    datasets_info=[
        {
            "sampler": WeightedRandomSampler(
                # torch types weights as Sequence[float]; a Tensor is accepted at runtime.
                train_weights,  # type: ignore[arg-type]
                len(train_structural_dataset),
            ),
            "dataset": train_structural_dataset,
            "probability": 1.0,
        }
    ],
    num_replicas=1,
    rank=0,
    n_examples_per_epoch=TRAIN_EXAMPLES_PER_EPOCH,
)

train_fallback_sampler = WeightedRandomSampler(
    # torch types weights as Sequence[float]; a Tensor is accepted at runtime.
    train_weights,  # type: ignore[arg-type]
    len(train_structural_dataset),
)

train_dataset_with_fallback, train_sampler_with_fallback = (
    wrap_dataset_and_sampler_with_fallbacks(
        dataset_to_be_wrapped=train_structural_dataset,
        sampler_to_be_wrapped=train_sampler,
        dataset_to_fallback_to=train_fallback_dataset,
        sampler_to_fallback_to=train_fallback_sampler,
        n_fallback_retries=5,
    )
)

batched_train_sampler = PaddedTokenBudgetBatchSampler(
    sampler=train_sampler_with_fallback,
    get_num_tokens=lambda idx: get_num_tokens(train_structural_dataset.data, idx),
    max_tokens_with_padding=batch_size,
    shuffle_batches=True,
)

# Create val dataset with fallback
val_structural_dataset = StructuralDatasetWrapper(
    dataset=PandasDataset(
        data=val_df,
        id_column="example_id",
        name="pn_units_df_val",
        filters=MPNN_FILTERS,
    ),
    dataset_parser=GenericDFParser(
        example_id_colname="example_id",
        path_colname="path",
        assembly_id_colname="assembly_id",
    ),
    transform=inference_pipeline,
    cif_parser_args={
        **STANDARD_PARSER_ARGS,
        "load_from_cache": True,
        "save_to_cache": True,
        "cache_dir": CIF_CACHE_DIR,
    },
)

# Create val sampler with fallback
val_weights = calculate_weights_for_pdb_dataset_df(
    dataset_df=val_structural_dataset.data,
    beta=1.0,  # For chains
    alphas={"a_prot": 1.0, "a_nuc": 0, "a_ligand": 0, "a_loi": 0},
)

val_sampler = DistributedMixedSampler(
    datasets_info=[
        {
            "sampler": WeightedRandomSampler(val_weights, len(val_structural_dataset)),  # type: ignore[arg-type]
            "dataset": val_structural_dataset,
            "probability": 1.0,
        }
    ],
    num_replicas=1,
    rank=0,
    n_examples_per_epoch=VAL_EXAMPLES_PER_EPOCH,
)

# Create collator
collator = TokenBudgetAwareFeatureCollator(max_tokens_with_padding=batch_size)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset_with_fallback,
    batch_sampler=batched_train_sampler,
    num_workers=NUM_WORKERS,
    collate_fn=collator,
)

val_loaders = {
    "test_val": DataLoader(
        val_structural_dataset,
        sampler=val_sampler,
        num_workers=NUM_WORKERS,
        collate_fn=collator,
    )
}

# Create output directory for logs and checkpoints
output_dir = Path(os.environ.get("MPNN_OUTPUT_DIR", f"./mpnn_output_{model_type}"))
output_dir.mkdir(exist_ok=True)

# Create CSV logging callback
csv_callback = StoreValidationMetricsInDFCallback(
    save_dir=output_dir / "val_metrics", metrics_to_save="all"
)

# Create trainer with minimal configuration for testing
trainer = MPNNTrainer(
    model_type=model_type,
    accelerator=ACCELERATOR,
    devices_per_node=1,
    max_epochs=MAX_EPOCHS,
    output_dir=output_dir,
    callbacks=[csv_callback],
    precision=PRECISION,  # default bf16-mixed (v38 used fp16 AMP)
    clip_grad_max_norm=clip_grad_max_norm,
    model_params=model_params,
    loss=loss_params,
)

# Create minimal train_cfg for optimizer and scheduler construction
train_cfg = DictConfig(
    {
        "model": {
            "optimizer": {
                "_target_": "torch.optim.Adam",
                "lr": 1.0,  # This will be overridden by the NoamOpt scheduler
                "betas": [0.9, 0.98],  # NoamOpt uses (0.9, 0.98)
                "eps": 1e-9,  # NoamOpt uses 1e-9
                "weight_decay": 0.0,
            },
            "lr_scheduler": {
                "_target_": "__main__.create_noam_scheduler",
                "d_model": 128,  # Adjust based on your model's hidden dimension
                "warmup_steps": 4000,
                "factor": 2,
            },
        }
    }
)

# Initialize trainer state with train_cfg
trainer.initialize_or_update_trainer_state({"train_cfg": train_cfg})

# Launch Fabric (this sets up the distributed environment)
trainer.fabric.launch()

# Construct model
trainer.construct_model()

# Construct optimizer and scheduler
trainer.construct_optimizer()
trainer.construct_scheduler()


ckpt_dir = output_dir / "ckpt"
ckpt_config: CheckpointConfig | None
if ckpt_dir.exists():
    ckpt_config = CheckpointConfig(
        path=ckpt_dir, weight_loading_config=None, reset_optimizer=False
    )
else:
    ckpt_config = None

# Run the full training using fit method
print("Starting training...")
trainer.fit(train_loader=train_loader, val_loaders=val_loaders, ckpt_config=ckpt_config)
print("Training completed!")
