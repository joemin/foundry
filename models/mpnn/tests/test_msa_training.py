"""Unit tests for the MSAMPNN training pieces (CPU, synthetic data)."""

import numpy as np
import pytest
import torch
from atomworks.constants import UNKNOWN_AA
from mpnn.model.layers.graph_embeddings import ProteinFeaturesMSA
from mpnn.model.mpnn import MSAMPNN
from mpnn.transforms import msa as msa_module
from mpnn.transforms.feature_aggregation.token_encodings import MPNN_TOKEN_ENCODING
from mpnn.transforms.msa import (
    UNK_IDX,
    FeaturizeMSAFromLoadedMSAs,
    combine_chain_msas,
    msa_ints_to_tokens,
)
from test_msa_mpnn import make_input_features, random_case

T2I = MPNN_TOKEN_ENCODING.token_to_idx
N_TOK = MPNN_TOKEN_ENCODING.n_tokens
UNK = T2I[UNKNOWN_AA]

# atomworks MSA integers: A=0 R=1 N=2 D=3 C=4 ... gap(-)=20 X=21 (see
# atomworks/ml/transforms/msa/_msa_constants.py)
AW_A, AW_R, AW_C, AW_GAP, AW_X = 0, 1, 4, 20, 21


def test_atomworks_msa_ints_map_to_mpnn_tokens():
    tokens = msa_ints_to_tokens(np.array([AW_A, AW_R, AW_C, AW_GAP, AW_X, 25, 26]))
    assert tokens[:3].tolist() == [T2I["ALA"], T2I["ARG"], T2I["CYS"]]
    assert (tokens[3:] == UNK).all()  # gaps, unknown, rare amino acids


def run_transform(monkeypatch, chain_ids, R_idx, polymer_msas, **kwargs):
    monkeypatch.setattr(
        msa_module, "residue_chain_ids", lambda atom_array: np.asarray(chain_ids)
    )
    data = {
        "atom_array": object(),
        "input_features": {"R_idx": np.asarray(R_idx, dtype=np.int32)},
        "polymer_msas_by_chain_id": polymer_msas,
    }
    return FeaturizeMSAFromLoadedMSAs(**kwargs).forward(data)["input_features"]["msa"]


def test_columns_follow_residue_indices_and_query_is_blanked(monkeypatch):
    # The chain has 6 residues in the MSA; residues 1 and 4 are unresolved (removed).
    msa = np.array(
        [
            [AW_A, AW_R, AW_C, AW_A, AW_R, AW_C],  # query
            [AW_C, AW_C, AW_C, AW_R, AW_R, AW_R],
        ]
    )
    out = run_transform(
        monkeypatch, ["A"] * 4, [0, 2, 3, 5], {"A": {"msa": msa}}, n_msa=None
    )
    assert out.shape == (2, 4)
    assert (out[0] == UNK_IDX).all()  # query row hidden
    assert out[1].tolist() == [T2I["CYS"], T2I["CYS"], T2I["ARG"], T2I["ARG"]]


def test_chain_without_msa_is_unknown_and_paired_depth_is_the_shallowest(monkeypatch):
    rng_msa = np.array([[AW_A] * 3, [AW_R] * 3, [AW_C] * 3])
    out = run_transform(
        monkeypatch,
        ["A", "A", "A", "B", "B"],
        [0, 1, 2, 0, 1],
        {"A": {"msa": rng_msa}},  # chain B has no MSA
        n_msa=None,
    )
    # Chain B contributes a single unknown row, so the paired MSA has depth 1.
    assert out.shape == (1, 5)
    assert (out == UNK_IDX).all()


def test_paired_training_pairs_random_rows_across_chains(monkeypatch):
    a = np.array([[AW_A] * 2] + [[AW_R] * 2] * 7)
    b = np.array([[AW_A] * 2] + [[AW_C] * 2] * 7)
    out = run_transform(
        monkeypatch,
        ["A", "A", "B", "B"],
        [0, 1, 0, 1],
        {"A": {"msa": a}, "B": {"msa": b}},
        n_msa=None,
        shuffle_rows=True,
    )
    assert out.shape == (8, 4)
    assert (out[0] == UNK_IDX).all()
    # Every kept row pairs an ARG row of chain A with a CYS row of chain B.
    assert (out[1:, :2] == T2I["ARG"]).all() and (out[1:, 2:] == T2I["CYS"]).all()


def test_unpaired_training_is_block_diagonal(monkeypatch):
    a = np.array([[AW_A] * 2, [AW_R] * 2, [AW_R] * 2])
    b = np.array([[AW_A] * 3, [AW_C] * 3])
    out = run_transform(
        monkeypatch,
        ["A", "A", "B", "B", "B"],
        [0, 1, 0, 1, 2],
        {"A": {"msa": a}, "B": {"msa": b}},
        n_msa=None,
        pairing="unpaired",
    )
    assert out.shape == (1 + 2 + 1, 5)
    assert out[1, :2].tolist() == [T2I["ARG"]] * 2 and (out[1, 2:] == UNK_IDX).all()
    assert (out[3, :2] == UNK_IDX).all() and out[3, 2:].tolist() == [T2I["CYS"]] * 3


def test_chains_with_interleaved_residues_are_scattered_back(monkeypatch):
    a = np.array([[AW_A, AW_A], [AW_R, AW_R]])
    b = np.array([[AW_A, AW_A], [AW_C, AW_C]])
    # Residue order A, B, A, B: columns must follow the residues, not the chains.
    out = run_transform(
        monkeypatch,
        ["A", "B", "A", "B"],
        [0, 0, 1, 1],
        {"A": {"msa": a}, "B": {"msa": b}},
        n_msa=None,
    )
    assert out[1].tolist() == [T2I["ARG"], T2I["CYS"], T2I["ARG"], T2I["CYS"]]


def test_msa_too_short_for_residue_indices_falls_back_to_unknown(monkeypatch, caplog):
    short = np.array([[AW_A] * 2, [AW_R] * 2])
    out = run_transform(
        monkeypatch, ["A"] * 3, [0, 1, 5], {"A": {"msa": short}}, n_msa=None
    )
    assert (out == UNK_IDX).all()
    assert "all-unknown" in caplog.text


def test_n_msa_subsamples_rows(monkeypatch):
    msa = np.array([[AW_A] * 2] + [[AW_R] * 2] * 30)
    out = run_transform(monkeypatch, ["A", "A"], [0, 1], {"A": {"msa": msa}}, n_msa=8)
    assert out.shape == (8, 2)


def test_shuffled_pairing_is_random_but_inference_pairing_is_not():
    a = np.arange(1, 9).reshape(8, 1)
    b = np.arange(101, 109).reshape(8, 1)
    plain = combine_chain_msas([a, b])
    assert plain.tolist() == np.concatenate([a, b], axis=1).tolist()
    shuffled = combine_chain_msas([a, b], np.random.default_rng(0))
    assert shuffled[0].tolist() == [1, 101]  # query rows stay together
    assert shuffled.tolist() != plain.tolist()


# ------------------------------------------------------------- model training
def train_inputs(**extra):
    X4, seq3, R_idx, msa = random_case(L=12, N=5)
    feats = make_input_features(X4, seq3, R_idx, msa)
    feats.update(extra)
    return {"input_features": feats}


def small_msa_model(**kw):
    torch.manual_seed(0)
    return MSAMPNN(num_neighbors=6, dropout_rate=0.0, **kw)


def test_training_mode_randomly_ignores_msa_at_the_configured_rate():
    never = small_msa_model(rate_ignore_msa=0.0).train()
    always = small_msa_model(rate_ignore_msa=1.0).train()
    for model, expected in ((never, False), (always, True)):
        ni = train_inputs()
        model(ni)
        assert ni["input_features"]["ignore_msa"] is expected
    # Ignoring decisions are random per forward pass.
    half = small_msa_model(rate_ignore_msa=0.5).train()
    decisions = set()
    for _ in range(30):
        ni = train_inputs()
        half(ni)
        decisions.add(ni["input_features"]["ignore_msa"])
    assert decisions == {True, False}


def test_training_mode_defaults_to_random_column_dropout_and_respects_overrides():
    model = small_msa_model(rate_ignore_msa=0.0).train()
    ni = train_inputs()
    model(ni)
    assert ni["input_features"]["msa_column_drop_rate"] == -1.0  # random rate
    # Values supplied by the caller are never overridden.
    ni = train_inputs(ignore_msa=True, msa_column_drop_rate=0.3)
    model(ni)
    assert ni["input_features"]["ignore_msa"] is True
    assert ni["input_features"]["msa_column_drop_rate"] == 0.3
    # Configurable, including disabling it.
    off = small_msa_model(rate_ignore_msa=0.0, train_msa_column_drop_rate=0.0).train()
    ni = train_inputs()
    off(ni)
    assert ni["input_features"]["msa_column_drop_rate"] == 0.0


def test_eval_mode_adds_nothing():
    model = small_msa_model().eval()
    ni = train_inputs()
    with torch.no_grad():
        model(ni)
    assert "ignore_msa" not in ni["input_features"]
    assert "msa_column_drop_rate" not in ni["input_features"]


def test_training_with_full_column_dropout_makes_msa_content_irrelevant():
    model = small_msa_model(rate_ignore_msa=0.0, train_msa_column_drop_rate=1.0).train()
    X4, seq3, R_idx, msa = random_case(L=12, N=5)
    outs = []
    for m in (msa, msa.flip(1)):
        torch.manual_seed(1)  # same decoding order
        ni = {"input_features": make_input_features(X4, seq3, R_idx, m)}
        outs.append(model(ni)["decoder_features"]["logits"])
    assert torch.allclose(outs[0], outs[1], atol=1e-6)


def test_training_backward_pass_updates_msa_layers():
    model = small_msa_model(rate_ignore_msa=0.0, train_msa_column_drop_rate=0.0).train()
    out = model(train_inputs())
    out["decoder_features"]["log_probs"].sum().backward()
    assert model.edge_combine.weight.grad.abs().sum() > 0
    assert model.graph_featurization_module.msa_edge_down.weight.grad.abs().sum() > 0


def test_column_dropout_is_independent_per_example():
    torch.manual_seed(0)
    mod = ProteinFeaturesMSA(num_neighbors=4)
    B, N, L = 6, 2, 200
    msa = torch.nn.functional.one_hot(
        torch.zeros(B, N, L, dtype=torch.long), N_TOK
    ).float()
    out = mod.drop_msa_columns(msa, -1.0)
    dropped = out[:, 0, :, UNK] == 1  # [B, L]
    fractions = dropped.float().mean(-1)
    # Each example has its own random rate and its own columns.
    assert fractions.std() > 0.05
    assert len({tuple(row.tolist()) for row in dropped}) == B
    # Columns are dropped for every sequence of an example at once.
    assert torch.equal(out[:, 0], out[:, 1])
    # A fixed rate gives about that fraction, and 0 / 1 are exact.
    assert mod.drop_msa_columns(msa, 0.0).equal(msa)
    assert (mod.drop_msa_columns(msa, 1.0)[..., UNK] == 1).all()
    assert abs(mod.drop_msa_columns(msa, 0.3)[..., UNK].mean().item() - 0.3) < 0.05


def test_training_pipeline_argument_validation():
    from mpnn.pipelines.mpnn import build_mpnn_transform_pipeline

    with pytest.raises(ValueError, match="msa_source"):
        build_mpnn_transform_pipeline(model_type="msa_mpnn", msa_source="nope")
    # Both routes build for msa_mpnn; other model types ignore the MSA options.
    build_mpnn_transform_pipeline(model_type="msa_mpnn", msa_source="paths")
    build_mpnn_transform_pipeline(
        model_type="msa_mpnn",
        msa_source="atomworks",
        protein_msa_dirs=[{"dir": "/x", "extension": ".a3m.gz"}],
    )
    build_mpnn_transform_pipeline(model_type="protein_mpnn")


@pytest.mark.parametrize("chunk", [1, 3, 7, None])
def test_chunked_msa_edges_match_unchunked_outputs_and_gradients(chunk):
    """Chunking the neighbors (with recomputation in the backward pass) is only a
    memory optimization: outputs and gradients must not change."""
    torch.manual_seed(0)
    B, L, N, M, K = 2, 9, 5, 4, 6
    reference = ProteinFeaturesMSA(
        num_neighbors=K, num_msa_edge_intermediate_features=M, msa_edge_chunk_size=None
    )
    chunked = ProteinFeaturesMSA(
        num_neighbors=K, num_msa_edge_intermediate_features=M, msa_edge_chunk_size=chunk
    )
    chunked.load_state_dict(reference.state_dict())
    E_idx = torch.randint(0, L, (B, L, K))
    results = []
    for module in (reference, chunked):
        msa_1 = torch.randn(B, L, N, M, generator=torch.Generator().manual_seed(1))
        msa_2 = torch.randn(B, L, N, M, generator=torch.Generator().manual_seed(2))
        msa_1.requires_grad_(True)
        msa_2.requires_grad_(True)
        out = module.compute_msa_edge_features(msa_1, msa_2, E_idx)
        (
            out * torch.arange(out.numel()).reshape(out.shape).float().sin()
        ).sum().backward()
        results.append(
            (out.detach(), msa_1.grad, msa_2.grad, module.msa_edge_down.weight.grad)
        )
    for ref, got in zip(*results):
        assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)
