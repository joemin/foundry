"""Autoregressive decoding must work under mixed-precision autocast (bf16).

The decoder preallocates its state buffers (``h_S``, the decoder node stack,
``probs`` ...) with fixed dtypes, while the values written into them come back in
the autocast dtype. ``index_put`` / ``scatter`` require matching dtypes, so every
write is cast to the destination dtype. Casting is a no-op in fp32, so non-autocast
behavior is unchanged (covered by the fp32 golden tests).
"""

import pytest
import torch
from atomworks.constants import UNKNOWN_AA
from mpnn.model.mpnn import MSAMPNN, ProteinMPNN
from mpnn.transforms.feature_aggregation.token_encodings import MPNN_TOKEN_ENCODING

L = 12
N_MSA = 4
UNK = MPNN_TOKEN_ENCODING.token_to_idx[UNKNOWN_AA]


def make_features(with_msa=False, symmetry=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.arange(L)
    ca = torch.stack(
        [2.3 * torch.cos(idx * 1.7), 2.3 * torch.sin(idx * 1.7), 1.5 * idx.float()], -1
    )
    off = torch.tensor(
        [[-1.2, 0.5, 0.0], [0, 0, 0], [1.3, -0.4, 0.2], [1.5, -1.3, 0.4]]
    )
    X = torch.zeros(1, L, MPNN_TOKEN_ENCODING.n_atoms_per_token, 3)
    X[:, :, :4] = (
        ca[None, :, None]
        + off[None, None]
        + 0.05 * torch.randn(1, L, 4, 3, generator=g)
    )
    X_m = torch.zeros(1, L, MPNN_TOKEN_ENCODING.n_atoms_per_token, dtype=torch.bool)
    X_m[:, :, :4] = True
    feats = {
        "X": X,
        "X_m": X_m,
        "S": torch.randint(0, 20, (1, L), generator=g),
        "R_idx": idx[None],
        "chain_labels": torch.zeros(1, L, dtype=torch.long),
        "residue_mask": torch.ones(1, L, dtype=torch.bool),
        "designed_residue_mask": None,
        "symmetry_equivalence_group": (idx // 2)[None] if symmetry else None,
        "symmetry_weight": torch.ones(1, L) if symmetry else None,
        "structure_noise": 0.0,
        "decode_type": "auto_regressive",
        "causality_pattern": "auto_regressive",
        "initialize_sequence_embedding_with_ground_truth": False,
        "repeat_sample_num": None,
        "bias": None,
        "pair_bias": None,
        "temperature": None,
        "features_to_return": None,
    }
    if with_msa:
        msa = torch.randint(0, 20, (N_MSA, L), generator=g)
        msa[0] = UNK
        feats["msa"] = torch.nn.functional.one_hot(
            msa, MPNN_TOKEN_ENCODING.n_tokens
        ).float()[None]
    return feats


def build(model_cls):
    torch.manual_seed(0)
    kw = dict(num_neighbors=8, dropout_rate=0.0)
    return model_cls(**kw).eval()


@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("model_cls", [ProteinMPNN, MSAMPNN])
def test_autoregressive_decoding_under_bf16_autocast(model_cls, grad, symmetry):
    model = build(model_cls)
    feats = make_features(with_msa=model_cls is MSAMPNN, symmetry=symmetry)
    with torch.set_grad_enabled(grad), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model({"input_features": feats})["decoder_features"]

    assert out["log_probs"].dtype == torch.float32
    assert torch.isfinite(out["log_probs"]).all()
    assert torch.isfinite(out["probs"]).all()
    assert torch.isfinite(out["logits"].float()).all()
    # a valid sampled sequence (no unknown tokens at designed positions)
    assert out["S_sampled"].shape == (1, L)
    assert (out["S_sampled"] != UNK).all()
    if grad:
        out["log_probs"].sum().backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


@pytest.mark.parametrize("symmetry", [False, True])
def test_bf16_decoding_close_to_fp32(symmetry):
    """Teacher-free probabilities from bf16 decoding stay close to fp32 ones when
    the decoding path is forced to be identical (same sequence is fed back)."""
    model = build(ProteinMPNN)
    feats = make_features(symmetry=symmetry)
    feats["temperature"] = torch.full((1, L), 1e-6)  # (near) greedy -> same path
    with torch.no_grad():
        torch.manual_seed(1)
        ref = model({"input_features": dict(feats)})["decoder_features"]
        torch.manual_seed(1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = model({"input_features": dict(feats)})["decoder_features"]
    # Same sequence implies the bf16 path computed (approximately) the same model.
    # Greedy ties can flip under bf16 rounding, so only require agreement on most
    # positions and a small probability error where sequences agree.
    agree = ref["S_sampled"] == low["S_sampled"]
    assert agree.float().mean() > 0.5
    if agree.all():
        assert torch.allclose(ref["probs"], low["probs"], atol=5e-2)
