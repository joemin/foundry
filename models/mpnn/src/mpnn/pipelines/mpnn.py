import torch
from atomworks.constants import AF3_EXCLUDED_LIGANDS, STANDARD_AA, UNKNOWN_AA
from atomworks.enums import ChainTypeInfo
from atomworks.ml.transforms.atom_array import AddWithinChainInstanceResIdx
from atomworks.ml.transforms.atomize import (
    AtomizeByCCDName,
    FlagNonPolymersForAtomization,
)
from atomworks.ml.transforms.base import (
    AddData,
    Compose,
    ConditionalRoute,
    ConvertToTorch,
    Identity,
    SubsetToKeys,
    Transform,
)
from atomworks.ml.transforms.covalent_modifications import (
    AnnotateCovalentModifications,
)
from atomworks.ml.transforms.featurize_unresolved_residues import (
    MaskResiduesWithSpecificUnresolvedAtoms,
)
from atomworks.ml.transforms.filters import (
    FilterToSpecifiedPNUnits,
    HandleUndesiredResTokens,
    RemoveHydrogens,
    RemoveUnresolvedTokens,
)
from atomworks.ml.transforms.msa.msa import LoadPolymerMSAs
from mpnn.transforms.feature_aggregation.mpnn import (
    EncodeMPNNNonAtomizedTokens,
    FeaturizeAtomizedTokens,
    FeaturizeNonAtomizedTokens,
)
from mpnn.transforms.feature_aggregation.user_settings import (
    FeaturizeUserSettings,
)
from mpnn.transforms.msa import FeaturizeMSAFromLoadedMSAs, FeaturizeMSAFromPaths


def TrainingRoute(transform: Transform) -> ConditionalRoute:
    return ConditionalRoute(
        condition_func=lambda data: data["is_inference"],
        transform_map={True: Identity(), False: transform},
    )


def InferenceRoute(transform: Transform) -> ConditionalRoute:
    return ConditionalRoute(
        condition_func=lambda data: data["is_inference"],
        transform_map={False: Identity(), True: transform},
    )


def ModelTypeRoute(transform: Transform, model_type: str) -> ConditionalRoute:
    return ConditionalRoute(
        condition_func=lambda data: data["model_type"] == model_type,
        transform_map={True: transform, False: Identity()},
    )


def build_mpnn_transform_pipeline(
    *,
    model_type: str | None = None,
    occupancy_threshold_sidechain: float = 0.5,
    occupancy_threshold_backbone: float = 0.8,
    is_inference: bool = False,
    minimal_return: bool = False,
    train_structure_noise_default: float = 0.1,
    undesired_res_names: list[str] = AF3_EXCLUDED_LIGANDS,
    device: str | torch.device | None = None,
    msa_source: str = "paths",
    protein_msa_dirs: list[dict] | None = None,
    raw_msa_seqs_cutoff: int = 1024,
    n_msa: int = 1024,
    msa_pairing: str = "paired",
    shuffle_msa_rows: bool = True,
) -> Compose:
    """Build the MPNN transform pipeline.
    Args:
        model_type (str): Model type identifier to include in data. One of
            "protein_mpnn", "ligand_mpnn", "msa_mpnn". Must be provided.
            Defaults to None. For "msa_mpnn", MSA settings are read from the
            data dict (see mpnn.transforms.msa.FeaturizeMSAFromPaths).
        occupancy_threshold_sidechain (float): Minimum occupancy to consider
            sidechain atoms as present in masks. Defaults to 0.5.
        occupancy_threshold_backbone (float): Minimum occupancy to consider
            backbone atoms as resolved. Residues with backbone atoms below this
            threshold will be masked entirely. Defaults to 0.8.
        train_structure_noise_default (float): Default standard deviation of
            Gaussian noise to add to atomic coordinates during training for data
            augmentation. Defaults to 0.1.
        is_inference (bool): Whether this is inference mode. Defaults to
            False (training mode).
        minimal_return (bool): Whether to return minimal intermediate data.
            Defaults to False.
        undesired_res_names (list[str]): List of residue names to treat as
            undesired and handle accordingly. Defaults to AF3_EXCLUDED_LIGANDS.
        device (str | torch.device, optional): Device to move tensors to.
            Defaults to None, which leads to default ConvertToTorch behavior.
        msa_source (str): Only for "msa_mpnn". Where the MSA comes from:
            - "paths": user-provided a3m files read from the data dict (the
              inference route; see FeaturizeMSAFromPaths). No MSA given means
              the MSA is ignored by the model.
            - "atomworks": MSAs loaded by atomworks' LoadPolymerMSAs from
              ``protein_msa_dirs`` (the training/dataset route; see
              FeaturizeMSAFromLoadedMSAs).
        protein_msa_dirs (list[dict], optional): MSA directories for the
            "atomworks" route (atomworks' ``protein_msa_dirs`` format).
        raw_msa_seqs_cutoff (int): "atomworks" route: sequences read from the
            top of each MSA. Default: 1024 (original v38).
        n_msa (int): "atomworks" route: rows kept after combining chains (query
            plus random others). Default: 1024 (original v38).
        msa_pairing (str): "atomworks" route: "paired" (rows paired across
            chains after shuffling, truncated to the shallowest; original v38)
            or "unpaired" (block-diagonal).
        shuffle_msa_rows (bool): "atomworks" route: shuffle rows before
            pairing (random tie across chains).
    """
    # The explicit `is None` check is redundant at runtime (None is not in the tuple) but
    # lets mypy narrow model_type to `str` for the rest of the function.
    if model_type is None or model_type not in (
        "protein_mpnn",
        "ligand_mpnn",
        "msa_mpnn",
    ):
        raise ValueError(f"Unsupported model_type: {model_type}")

    if msa_source not in ("paths", "atomworks"):
        raise ValueError(
            f"msa_source must be 'paths' or 'atomworks', got {msa_source!r}"
        )
    msa_transforms: list[Transform] = []
    if model_type == "msa_mpnn":
        if msa_source == "paths":
            msa_transforms = [FeaturizeMSAFromPaths()]
        else:
            msa_transforms = [
                LoadPolymerMSAs(
                    protein_msa_dirs=protein_msa_dirs,
                    max_msa_sequences=raw_msa_seqs_cutoff,
                    use_paths_in_chain_info=False,
                ),
                FeaturizeMSAFromLoadedMSAs(
                    n_msa=n_msa, pairing=msa_pairing, shuffle_rows=shuffle_msa_rows
                ),
            ]

    transforms = [
        AddData({"model_type": model_type}),
        AddData({"is_inference": is_inference}),
        # + --------- Filters --------- +
        RemoveHydrogens(),
        # ... during training, filter to non-clashing chains (which are
        # pre-computed and stored in the "extra_info" key)
        TrainingRoute(
            FilterToSpecifiedPNUnits(
                extra_info_key_with_pn_unit_iids_to_keep="all_pn_unit_iids_after_processing"
            ),
        ),
        # ... during training, remove undesired residues (e.g., non-biological
        # crystallization artifacts), mapping to the closest canonical residue
        # name where possible
        TrainingRoute(
            HandleUndesiredResTokens(undesired_res_tokens=undesired_res_names),
        ),
        # + --------- Atomization --------- +
        # ... add within-chain instance res idx
        AddWithinChainInstanceResIdx(),
        # Preserve the checkpoint tokenization for side-chain and backbone adducts.
        AnnotateCovalentModifications(
            p_reassign_modified_residue=1.0, atomize_backbone_modifications=True
        ),
        # Atomization: keep standard AA + unknown AA as residues,
        # atomize everything else
        FlagNonPolymersForAtomization(),
        AtomizeByCCDName(
            atomize_by_default=True,
            res_names_to_ignore=list(STANDARD_AA + (UNKNOWN_AA,)),
            move_atomized_part_to_end=False,
            validate_atomize=False,
        ),
        # + --------- Occupancy filtering --------- +
        MaskResiduesWithSpecificUnresolvedAtoms(
            chain_type_to_atom_names={
                ChainTypeInfo.PROTEINS: [
                    "N",
                    "CA",
                    "C",
                    "O",
                ],  # MPNN needs backbone + oxygen
            },
            occupancy_threshold=occupancy_threshold_backbone,
        ),
        RemoveUnresolvedTokens(),
        # +-------- Encoding and featurization --------- +
        AddData({"input_features": dict()}),
        # Encode and featurize non-atomized tokens
        EncodeMPNNNonAtomizedTokens(occupancy_threshold=occupancy_threshold_sidechain),
        FeaturizeNonAtomizedTokens(),
        # MSAMPNN specific featurization: the MSA (all-UNK if none is given)
        *msa_transforms,
        # LigandMPNN specific featurization: featurize atomized tokens
        ModelTypeRoute(
            transform=FeaturizeAtomizedTokens(),
            model_type=model_type,
        ),
        # Featurize user settings
        FeaturizeUserSettings(
            is_inference=is_inference,
            minimal_return=minimal_return,
            train_structure_noise_default=train_structure_noise_default,
        ),
        # Convert to torch and subset keys
        ConvertToTorch(
            keys=["input_features"],
            # atomworks types ConvertToTorch's `device` as `str`, but the MPNN inference
            # engine forwards a `torch.device` (inference_engines/mpnn.py:333); preserve
            # that pass-through rather than stringifying it here.
            **({"device": device} if device is not None else {}),  # type: ignore[arg-type]
        ),
        SubsetToKeys(keys=["input_features", "atom_array"]),
    ]

    return Compose(transforms)
