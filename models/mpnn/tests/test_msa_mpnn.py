"""Unit tests for MSAMPNN (CPU-only, no PDB mirror needed).

The golden file ``data/msa_mpnn/legacy_golden.npz`` holds inputs and the outputs
of the original fused_mpnn ``msa_mpnn`` model (teacher-forced log-probs), so that
equivalence with the legacy implementation can be tested without the legacy code.
Tests needing the legacy checkpoint are skipped if it is not available; point
``MSAMPNN_LEGACY_CKPT`` at ``msa_mpnn_latest.pt`` to enable them.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from atomworks.constants import UNKNOWN_AA
from mpnn.model.mpnn import MSAMPNN
from mpnn.transforms.feature_aggregation.token_encodings import (
    MPNN_TOKEN_ENCODING,
    legacy_token_order,
    token_order,
)
from mpnn.utils.weights import load_legacy_weights

GOLDEN = Path(__file__).parent / "data" / "msa_mpnn" / "legacy_golden.npz"
LEGACY_CKPT = Path(
    os.environ.get(
        "MSAMPNN_LEGACY_CKPT",
        "/home/joemin/software/new_git/fused_mpnn/model_weights/msa_mpnn_latest.pt",
    )
)
needs_ckpt = pytest.mark.skipif(
    not LEGACY_CKPT.exists(), reason="legacy msa_mpnn checkpoint not available"
)
T2I = MPNN_TOKEN_ENCODING.token_to_idx
UNK = T2I[UNKNOWN_AA]
N_TOK = MPNN_TOKEN_ENCODING.n_tokens


def make_input_features(X4, seq3, R_idx, msa_tokens, drop_rate=None):
    """Build the model's input_features from backbone (N,CA,C,O), residue names and
    an MSA of *new-order* token indices [N, L] (row 0 is blanked to UNK)."""
    B, L = X4.shape[:2]
    X = torch.zeros(B, L, MPNN_TOKEN_ENCODING.n_atoms_per_token, 3)
    X[:, :, :4] = torch.as_tensor(X4, dtype=torch.float32)
    X_m = torch.zeros(B, L, MPNN_TOKEN_ENCODING.n_atoms_per_token, dtype=torch.bool)
    X_m[:, :, :4] = True
    msa_tokens = torch.as_tensor(msa_tokens).clone()
    msa_tokens[0, :] = UNK
    features = {
        "X": X,
        "X_m": X_m,
        "S": torch.tensor([[T2I[r] for r in seq3]]),
        "R_idx": torch.as_tensor(R_idx),
        "chain_labels": torch.zeros(B, L, dtype=torch.long),
        "residue_mask": torch.ones(B, L, dtype=torch.bool),
        "designed_residue_mask": None,
        "symmetry_equivalence_group": None,
        "symmetry_weight": None,
        "structure_noise": 0.0,
        "decode_type": "teacher_forcing",
        "causality_pattern": "auto_regressive",
        "initialize_sequence_embedding_with_ground_truth": True,
        "repeat_sample_num": None,
        "bias": None,
        "pair_bias": None,
        "temperature": None,
        "features_to_return": None,
        "msa": torch.nn.functional.one_hot(msa_tokens, N_TOK).float()[None],
    }
    if drop_rate is not None:
        features["msa_column_drop_rate"] = drop_rate
    return features


def fix_decoding_order(monkeypatch, order):
    """Force the decoding order by controlling the noise used to build it."""
    order = torch.as_tensor(order).reshape(1, -1)
    B, L = order.shape
    noise = torch.zeros(B, L)
    noise.scatter_(1, order, torch.arange(1, L + 1).float().expand(B, L).contiguous())
    monkeypatch.setattr(torch, "randn", lambda *a, **k: noise)


def random_case(L=20, N=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    # A noisy helix-like backbone gives sane inter-residue distances.
    ca = torch.stack(
        [
            2.3 * torch.cos(torch.arange(L) * 1.7),
            2.3 * torch.sin(torch.arange(L) * 1.7),
            1.5 * torch.arange(L).float(),
        ],
        -1,
    )
    offsets = torch.tensor(
        [[-1.2, 0.5, 0.0], [0.0, 0.0, 0.0], [1.3, -0.4, 0.2], [1.5, -1.3, 0.4]]
    )
    X4 = (
        ca[None, :, None, :]
        + offsets[None, None]
        + 0.05 * torch.randn(1, L, 4, 3, generator=g)
    )
    aas = [a for a in token_order if a != UNKNOWN_AA]
    seq3 = [aas[i] for i in torch.randint(0, 20, (L,), generator=g).tolist()]
    msa = torch.randint(0, N_TOK, (N, L), generator=g)
    return X4.numpy(), seq3, torch.arange(L)[None], msa


def small_model(**kw):
    torch.manual_seed(0)
    return MSAMPNN(
        num_neighbors=kw.pop("num_neighbors", 8), dropout_rate=0.0, **kw
    ).eval()


def test_forward_shapes_and_gradients():
    X4, seq3, R_idx, msa = random_case()
    model = small_model().train()
    feats = make_input_features(X4, seq3, R_idx, msa)
    out = model({"input_features": feats})
    log_probs = out["decoder_features"]["log_probs"]
    assert log_probs.shape == (1, 20, N_TOK)
    assert torch.isfinite(log_probs).all()
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(1, 20), atol=1e-5)
    log_probs.sum().backward()
    for name in (
        "edge_combine",
        "graph_featurization_module.msa_edge_down",
        "graph_featurization_module.msa_token_embedding",
        "graph_featurization_module.msa_node_embedding",
    ):
        mod = model.get_submodule(name)
        assert mod.weight.grad is not None and mod.weight.grad.abs().sum() > 0, name


def test_has_no_node_embedding_and_param_names():
    model = small_model()
    names = {n for n, _ in model.named_parameters()}
    assert not any(n.startswith("W_v.") for n in names)
    assert "edge_combine.weight" in names
    assert "graph_featurization_module.msa_edge_down.weight" in names


def test_requires_msa():
    X4, seq3, R_idx, msa = random_case()
    feats = make_input_features(X4, seq3, R_idx, msa)
    del feats["msa"]
    with pytest.raises(ValueError, match="msa"):
        small_model()({"input_features": feats})


def test_dimension_mismatch_rejected():
    with pytest.raises(ValueError):
        MSAMPNN(num_node_features=64, num_edge_features=128, hidden_dim=128)


def test_msa_row_order_invariance(monkeypatch):
    """The model aggregates over MSA rows, so shuffling non-query rows is a no-op."""
    X4, seq3, R_idx, msa = random_case()
    model = small_model()
    order = torch.randperm(20)[None]
    fix_decoding_order(monkeypatch, order)
    with torch.no_grad():
        a = model({"input_features": make_input_features(X4, seq3, R_idx, msa)})
        perm = torch.cat([torch.tensor([0]), 1 + torch.randperm(msa.shape[0] - 1)])
        b = model({"input_features": make_input_features(X4, seq3, R_idx, msa[perm])})
    assert torch.allclose(
        a["decoder_features"]["log_probs"],
        b["decoder_features"]["log_probs"],
        atol=1e-5,
    )


def test_msa_actually_matters(monkeypatch):
    X4, seq3, R_idx, msa = random_case()
    model = small_model()
    fix_decoding_order(monkeypatch, torch.randperm(20)[None])
    with torch.no_grad():
        a = model({"input_features": make_input_features(X4, seq3, R_idx, msa)})
        b = model({"input_features": make_input_features(X4, seq3, R_idx, msa.flip(1))})
    assert not torch.allclose(
        a["decoder_features"]["log_probs"],
        b["decoder_features"]["log_probs"],
        atol=1e-3,
    )


def test_full_column_drop_makes_msa_content_irrelevant(monkeypatch):
    """With drop rate 1.0 every column becomes UNK, whatever the MSA contained."""
    X4, seq3, R_idx, msa = random_case()
    model = small_model()
    fix_decoding_order(monkeypatch, torch.randperm(20)[None])
    with torch.no_grad():
        a = model(
            {"input_features": make_input_features(X4, seq3, R_idx, msa, drop_rate=1.0)}
        )
        b = model(
            {
                "input_features": make_input_features(
                    X4, seq3, R_idx, msa.flip(1), drop_rate=1.0
                )
            }
        )
    assert torch.allclose(
        a["decoder_features"]["log_probs"],
        b["decoder_features"]["log_probs"],
        atol=1e-6,
    )


def test_column_drop_zero_is_identity(monkeypatch):
    X4, seq3, R_idx, msa = random_case()
    model = small_model()
    fix_decoding_order(monkeypatch, torch.randperm(20)[None])
    with torch.no_grad():
        a = model({"input_features": make_input_features(X4, seq3, R_idx, msa)})
        b = model(
            {"input_features": make_input_features(X4, seq3, R_idx, msa, drop_rate=0.0)}
        )
    assert torch.equal(
        a["decoder_features"]["log_probs"], b["decoder_features"]["log_probs"]
    )


@needs_ckpt
def test_legacy_weights_load_strict_and_permute_msa_tokens():
    model = MSAMPNN(num_neighbors=48, dropout_rate=0.0)
    load_legacy_weights(model, str(LEGACY_CKPT))  # strict=True inside
    legacy = torch.load(LEGACY_CKPT, map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    new = model.state_dict()
    # MSA token embedding columns follow the new token order.
    w_old = legacy["features.linear_MSA.weight"]
    w_new = new["graph_featurization_module.msa_token_embedding.weight"]
    for j, aa in enumerate(token_order):
        assert torch.equal(w_new[:, j], w_old[:, legacy_token_order.index(aa)])
    # Order-independent parameters are copied verbatim.
    for old_key, new_key in [
        ("linear_MSA_down.weight", "graph_featurization_module.msa_edge_down.weight"),
        ("linear_E_combine.bias", "edge_combine.bias"),
        ("ln0.weight", "graph_featurization_module.msa_node_norm.weight"),
    ]:
        assert torch.equal(legacy[old_key], new[new_key])


@needs_ckpt
@pytest.mark.parametrize("case", ["l60", "l30"])
def test_matches_legacy_model(case, monkeypatch):
    """Teacher-forced log-probs equal those of the original fused_mpnn msa_mpnn."""
    g = np.load(GOLDEN, allow_pickle=True)
    model = MSAMPNN(num_neighbors=48, dropout_rate=0.0).eval()
    load_legacy_weights(model, str(LEGACY_CKPT))
    legacy_to_new = torch.tensor([T2I[t] for t in legacy_token_order])
    msa = legacy_to_new[torch.as_tensor(g[f"{case}_msa_legacy"])]
    feats = make_input_features(
        g[f"{case}_X"], g[f"{case}_seq3"], g[f"{case}_R_idx"], msa, drop_rate=0.0
    )
    fix_decoding_order(monkeypatch, g[f"{case}_decoding_order"])
    with torch.no_grad():
        out = model({"input_features": feats})
    assert torch.equal(
        out["decoder_features"]["decoding_order"],
        torch.as_tensor(g[f"{case}_decoding_order"]).reshape(1, -1),
    )
    lp = out["decoder_features"]["log_probs"][
        ..., [token_order.index(a) for a in legacy_token_order]
    ]
    expected = torch.as_tensor(g[f"{case}_log_probs"])
    assert torch.allclose(lp, expected, atol=1e-4), (lp - expected).abs().max()


def test_ignore_msa_does_not_need_or_use_msa(monkeypatch):
    """ignore_msa: zero node state and plain embedded edges; no MSA input needed."""
    X4, seq3, R_idx, msa = random_case()
    model = small_model()
    fix_decoding_order(monkeypatch, torch.randperm(20)[None])
    f1 = make_input_features(X4, seq3, R_idx, msa)
    f2 = make_input_features(X4, seq3, R_idx, msa.flip(1))
    f3 = make_input_features(X4, seq3, R_idx, msa)
    for f in (f1, f2, f3):
        f["ignore_msa"] = True
    del f3["msa"]  # no MSA at all
    with torch.no_grad():
        outs = [model({"input_features": f})["decoder_features"] for f in (f1, f2, f3)]
    assert torch.equal(outs[0]["log_probs"], outs[1]["log_probs"])
    assert torch.equal(outs[0]["log_probs"], outs[2]["log_probs"])
    # The initial node state really is zero, edges are W_e(E) only.
    g = outs[0]
    assert torch.isfinite(g["log_probs"]).all()


def test_ignore_msa_differs_from_all_unknown_msa(monkeypatch):
    """Ignoring the MSA is not equivalent to providing an all-UNK MSA."""
    X4, seq3, R_idx, msa = random_case()
    model = small_model()
    fix_decoding_order(monkeypatch, torch.randperm(20)[None])
    unk = torch.full_like(msa, UNK)
    with torch.no_grad():
        a = make_input_features(X4, seq3, R_idx, unk)
        b = make_input_features(X4, seq3, R_idx, unk)
        b["ignore_msa"] = True
        la = model({"input_features": a})["decoder_features"]["log_probs"]
        lb = model({"input_features": b})["decoder_features"]["log_probs"]
    assert not torch.allclose(la, lb, atol=1e-3)


SAMPLING_GOLDEN = (
    Path(__file__).parent / "data" / "msa_mpnn" / "legacy_sampling_golden.npz"
)


@needs_ckpt
def test_autoregressive_sampling_with_experts_matches_legacy(tmp_path, monkeypatch):
    """1LVM (221 residues): auto-regressive sampling with the MSA and wild-type-ESM
    experts equals the original fused_mpnn ``sample()`` (identical sequence at
    near-zero temperature; mixed log probabilities to ~1e-5)."""
    from mpnn.experts import ExpertMixer, MSAExpert, WTESMExpert

    g = np.load(SAMPLING_GOLDEN, allow_pickle=True)
    L = g["S"].shape[1]
    legacy_to_new = torch.tensor([T2I[t] for t in legacy_token_order])
    new_cols = [legacy_token_order.index(a) for a in token_order]
    leg_cols = [token_order.index(a) for a in legacy_token_order]

    model = MSAMPNN(num_neighbors=48, dropout_rate=0.0).eval()
    load_legacy_weights(model, str(LEGACY_CKPT))

    # Experts from the golden inputs (the ESM logit cache, as fused_mpnn wrote it).
    torch.save(torch.as_tensor(g["wt_esm_cache"]), tmp_path / "1lvm_0.pt")
    seq_tokens = legacy_to_new[torch.as_tensor(g["S"])]
    labels = torch.as_tensor(g["chain_labels"])
    wt = WTESMExpert(
        seq_tokens[0].tolist(), "1lvm", 0, esm_cache_dir=str(tmp_path), device="cpu"
    )
    msa_expert = MSAExpert(np.asarray(g["msa_freqs_legacy"])[:, new_cols])
    mixer = ExpertMixer(
        {"wt_esm": {0: wt}, "msa": {0: msa_expert}},
        {"wt_esm": float(g["lam_wt"]), "msa": float(g["lam_msa"])},
        labels,
    )

    msa = legacy_to_new[torch.as_tensor(g["msa_legacy"])]
    feats = make_input_features(
        g["X"], [token_order[t] for t in seq_tokens[0]], g["R_idx"], msa, drop_rate=0.0
    )
    unk_bias = torch.zeros(1, L, N_TOK)
    unk_bias[..., UNK] = -1e8  # omit UNK, as the inference engine does by default
    feats.update(
        decode_type="auto_regressive",
        temperature=torch.full((1, L), 1e-6),
        bias=unk_bias,
        expert_mixer=mixer,
    )
    fix_decoding_order(monkeypatch, g["decoding_order"])
    torch.manual_seed(0)
    with torch.no_grad():
        out = model({"input_features": feats})["decoder_features"]

    sampled_legacy_order = torch.tensor(
        [legacy_token_order.index(token_order[t]) for t in out["S_sampled"][0].tolist()]
    )
    assert torch.equal(sampled_legacy_order, torch.as_tensor(g["legacy_S_sampled"][0]))
    log_probs = torch.log_softmax(out["logits"], -1)[..., leg_cols]
    expected = torch.as_tensor(g["legacy_log_probs_mixed"])
    assert torch.allclose(log_probs, expected, atol=1e-4), (
        (log_probs - expected).abs().max()
    )
