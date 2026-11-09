"""Unit tests for the product-of-experts support (CPU, no ESM weights needed)."""

import numpy as np
import pytest
import torch
from atomworks.constants import UNKNOWN_AA
from mpnn.experts import (
    ESMExpert,
    Expert,
    ExpertMixer,
    MSAExpert,
    WTESMExpert,
    build_expert_mixer,
    msa_freqs_from_user_msas,
    msa_to_msa_freqs,
)
from mpnn.experts.esm import (
    get_optimal_esm_window,
    reindex_logits,
    tokens_to_sequence,
)
from mpnn.experts.mixer import chain_positions
from mpnn.transforms.feature_aggregation.token_encodings import (
    MPNN_TOKEN_ENCODING,
    legacy_token_order,
    token_order,
)
from mpnn.utils.inference import MPNNInferenceInput, parse_float_list
from test_msa_mpnn import (
    fix_decoding_order,
    make_input_features,
    random_case,
    small_model,
)

T2I = MPNN_TOKEN_ENCODING.token_to_idx
V = MPNN_TOKEN_ENCODING.n_tokens
UNK = T2I[UNKNOWN_AA]


class FixedExpert(Expert):
    """Expert returning a fixed log-prob vector per chain position."""

    def __init__(self, table):
        self.table = torch.as_tensor(table, dtype=torch.float32)

    def log_probs(self, chain_pos):
        return self.table[chain_pos]


def peaked(L, token, strength=50.0):
    """Log probs [L, V] concentrated on ``token``."""
    logits = torch.zeros(L, V)
    logits[:, token] = strength
    return torch.log_softmax(logits, -1)


# ---------------------------------------------------------------- frequencies
def test_msa_to_msa_freqs_counts_and_normalizes():
    A, C = T2I["ALA"], T2I["CYS"]
    msa = np.array([[A, C, UNK], [A, UNK, UNK], [C, UNK, UNK]])
    f = msa_to_msa_freqs(msa)
    assert f.shape == (3, V)
    assert np.allclose(f.sum(-1), 1.0)
    assert f[0, A] == pytest.approx(2 / 3) and f[0, C] == pytest.approx(1 / 3)
    assert f[1, C] == pytest.approx(1 / 3) and f[1, UNK] == pytest.approx(2 / 3)


def test_msa_to_msa_freqs_uninformative_column_gets_pseudocounts():
    msa = np.full((4, 1), UNK)  # only gaps
    f = msa_to_msa_freqs(msa)[0]
    # Pseudo-counts of 1 go to the 20 amino acids only; the 4 gaps still count.
    assert f[UNK] == pytest.approx(4 / 24)
    assert np.allclose(f[np.arange(V) != UNK], 1 / 24)


def test_msa_expert_log_probs_are_normalized_log_freqs():
    freqs = np.zeros((2, V), dtype=np.float32)
    freqs[0, 3] = 1.0
    freqs[1, 5] = 1.0
    lp = MSAExpert(freqs).log_probs(0)
    assert torch.isfinite(lp).all()
    assert torch.allclose(lp.exp().sum(), torch.tensor(1.0), atol=1e-5)
    assert lp.argmax() == 3 and MSAExpert(freqs).log_probs(1).argmax() == 5


def test_msa_freqs_from_user_msas_per_chain_and_wt_removal(tmp_path):
    A, C, D = T2I["ALA"], T2I["CYS"], T2I["ASP"]
    p = tmp_path / "x.a3m"
    p.write_text(">q\nACD\n>a\nACD\n>b\nAAD\n")
    seqs = {"A": np.array([A, C, D]), "B": np.array([A, C, D])}
    f = msa_freqs_from_user_msas(seqs, msa_path=str(p), remove_wt_from_msa=True)
    assert f.shape == (6, V)  # concatenated in chain order
    # With the query removed (blanked to UNK), column 1 has one C ("ACD"), one A
    # ("AAD") and one blank query entry.
    assert f[1, C] == pytest.approx(1 / 3) and f[1, A] == pytest.approx(1 / 3)
    assert f[1, UNK] == pytest.approx(1 / 3)
    f_wt = msa_freqs_from_user_msas(seqs, msa_path=str(p), remove_wt_from_msa=False)
    assert f_wt[1, C] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="requires"):
        msa_freqs_from_user_msas(seqs)


# -------------------------------------------------------------------- mixing
def test_chain_positions_multi_chain():
    labels = torch.tensor([[0, 0, 0, 1, 1, 2]])
    assert chain_positions(labels).tolist() == [[0, 1, 2, 0, 1, 0]]


def test_mixer_matches_the_legacy_formula():
    """logits = lambda_mpnn * log_softmax(mpnn) + sum_e lambda_e * logp_e"""
    torch.manual_seed(0)
    L = 5
    labels = torch.zeros(1, L, dtype=torch.long)
    e1 = FixedExpert(torch.log_softmax(torch.randn(L, V), -1))
    e2 = FixedExpert(torch.log_softmax(torch.randn(L, V), -1))
    mixer = ExpertMixer(
        {"esm": {0: e1}, "msa": {0: e2}}, {"esm": 0.3, "msa": 0.2}, labels
    )
    assert mixer.lambda_mpnn == pytest.approx(0.5)
    logits = torch.randn(1, 1, V)
    i = torch.tensor([[3]])
    got = mixer(logits, i)
    want = (
        0.5 * torch.log_softmax(logits, -1)
        + 0.3 * e1.table[3][None, None]
        + 0.2 * e2.table[3][None, None]
    )
    assert torch.allclose(got, want, atol=1e-6)


def test_mixer_uses_chain_relative_positions():
    labels = torch.tensor([[0, 0, 1, 1, 1]])
    table0 = torch.log_softmax(torch.randn(2, V), -1)
    table1 = torch.log_softmax(torch.randn(3, V), -1)
    mixer = ExpertMixer(
        {"msa": {0: FixedExpert(table0), 1: FixedExpert(table1)}}, {"msa": 1.0}, labels
    )
    logits = torch.zeros(1, 1, V)
    for residue, (table, pos) in {
        1: (table0, 1),
        2: (table1, 0),
        4: (table1, 2),
    }.items():
        got = mixer(logits, torch.tensor([[residue]]))
        assert torch.allclose(got[0, 0], table[pos], atol=1e-6)  # lambda_mpnn = 0


def test_mixer_lambda_validation_and_zero_weights():
    labels = torch.zeros(1, 3, dtype=torch.long)
    e = FixedExpert(torch.zeros(3, V))
    with pytest.raises(ValueError, match="sum of the expert lambdas"):
        ExpertMixer({"esm": {0: e}}, {"esm": 1.5}, labels)
    S = torch.zeros(1, 3, dtype=torch.long)
    assert build_expert_mixer(["esm"], [0.0], S=S, chain_labels=labels) is None
    assert build_expert_mixer([], [], S=S, chain_labels=labels) is None
    with pytest.raises(ValueError, match="Unknown expert"):
        build_expert_mixer(["foo"], [0.1], S=S, chain_labels=labels)
    with pytest.raises(ValueError, match="one weight|must match"):
        build_expert_mixer(["esm", "msa"], [0.1], S=S, chain_labels=labels)
    with pytest.raises(ValueError, match="requires an MSA"):
        build_expert_mixer(["msa"], [0.2], S=S, chain_labels=labels)


# ---------------------------------------------------------- model integration
def test_model_with_mixer_steers_sampling(monkeypatch):
    """A strongly peaked expert must dominate the sampled sequence, and the mixer
    must work together with repeat_sample_num > 1."""
    X4, seq3, R_idx, msa = random_case(L=12, N=4)
    model = small_model()
    target = T2I["TRP"]
    labels = torch.zeros(1, 12, dtype=torch.long)
    mixer = ExpertMixer(
        {"msa": {0: FixedExpert(peaked(12, target))}}, {"msa": 0.9}, labels
    )
    feats = make_input_features(X4, seq3, R_idx, msa)
    feats.update(
        decode_type="auto_regressive",
        temperature=torch.full((1, 12), 0.1),
        repeat_sample_num=2,
    )
    # Built for the original batch (B = 1); the model repeats it to 2 rows.
    feats["expert_mixer"] = mixer
    with torch.no_grad():
        out = model({"input_features": feats})
    sampled = out["decoder_features"]["S_sampled"]
    assert sampled.shape == (2, 12)
    assert (sampled == target).float().mean() > 0.9


def test_model_without_mixer_is_unchanged(monkeypatch):
    X4, seq3, R_idx, msa = random_case(L=10, N=3)
    model = small_model()
    fix_decoding_order(monkeypatch, torch.randperm(10)[None])

    def run(extra):
        feats = make_input_features(X4, seq3, R_idx, msa)
        feats.update(
            decode_type="auto_regressive",
            temperature=torch.full((1, 10), 1.0),
            **extra,
        )
        torch.manual_seed(0)
        with torch.no_grad():
            return model({"input_features": feats})["decoder_features"]["logits"]

    base = run({})
    # A mixer with only the model (lambda_mpnn = 1, no experts) leaves logits
    # equal to log_softmax of the model logits: same softmax, same sampling.
    labels = torch.zeros(1, 10, dtype=torch.long)
    mixed = run({"expert_mixer": ExpertMixer({}, {}, labels)})
    assert torch.allclose(
        torch.log_softmax(base, -1), torch.log_softmax(mixed, -1), atol=1e-5
    )


# ------------------------------------------------------------------ ESM cache
def make_esm_cache(tmp_path, name, label, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    cache = torch.randn(1, L + 2, 21, generator=g)
    path = tmp_path / f"{name}_{label}.pt"
    torch.save(cache, path)
    return cache


@pytest.mark.parametrize("cls", [ESMExpert, WTESMExpert])
def test_esm_expert_reads_legacy_cache_without_a_model(tmp_path, cls):
    L = 8
    cache = make_esm_cache(tmp_path, "prot", 0, L)
    tokens = [T2I["ALA"]] * L
    expert = cls(tokens, "prot", chain_id=0, esm_cache_dir=str(tmp_path), device="cpu")
    for pos in (0, 3, L - 1):
        lp = expert.log_probs(pos)
        legacy_lp = torch.log_softmax(cache[0, pos + 1], -1)
        # New token order is a permutation of the legacy order.
        want = legacy_lp[[legacy_token_order.index(a) for a in token_order]]
        assert lp.shape == (V,)
        assert torch.allclose(lp, want, atol=1e-6)


def test_esm_expert_missing_row_without_checkpoint_raises(tmp_path):
    pytest.importorskip("esm")
    expert = ESMExpert(
        [T2I["ALA"]] * 4, "prot", esm_cache_dir=str(tmp_path), device="cpu"
    )
    with pytest.raises(ValueError, match="checkpoint_esm"):
        expert.log_probs(1)


def test_esm_expert_stale_cache_shape_is_ignored(tmp_path):
    pytest.importorskip("esm")
    make_esm_cache(tmp_path, "prot", 0, L=10)  # cache for a different length
    expert = ESMExpert(
        [T2I["ALA"]] * 4, "prot", esm_cache_dir=str(tmp_path), device="cpu"
    )
    with pytest.raises(ValueError, match="checkpoint_esm"):
        expert.log_probs(0)  # stale cache is not used; ESM would be needed


def test_token_helpers():
    assert tokens_to_sequence([T2I["ALA"], T2I["TRP"], UNK]) == "AWX"
    x = torch.arange(20, dtype=torch.float32).repeat(1, 1, 1)
    r = reindex_logits(x)
    # 'L' is first in ESM order (value 0) and is index 9 in legacy MPNN order.
    assert r[0, 0, 9] == 0
    assert get_optimal_esm_window(5, 100, 1024) == [0, 100]
    assert get_optimal_esm_window(10, 3000, 1024) == [0, 1024]
    assert get_optimal_esm_window(2990, 3000, 1024) == [3000 - 1024, 3000]
    assert get_optimal_esm_window(1500, 3000, 1024) == [988, 2012]


# ------------------------------------------------------------------- settings
def test_expert_settings_parsing_and_validation():
    assert parse_float_list("0.3,0.2") == [0.3, 0.2]
    assert parse_float_list("0.4") == [0.4]
    assert parse_float_list("[0.3, 0.2]") == [0.3, 0.2]
    assert parse_float_list([0.3]) == [0.3]
    assert parse_float_list(None) is None and parse_float_list("") is None
    validate = MPNNInferenceInput._validate_msa_settings
    validate({"additional_experts": ["esm"], "additional_expert_lambdas": [0.4]})
    validate(
        {
            "additional_experts": ["msa"],
            "additional_expert_lambdas": [0.4],
            "msa_path": "/x.a3m",
        }
    )
    bad = [
        {"additional_experts": ["foo"], "additional_expert_lambdas": [0.1]},
        {"additional_experts": ["esm"], "additional_expert_lambdas": [0.1, 0.2]},
        {"additional_experts": ["esm"]},
        {
            "additional_experts": ["esm", "wt_esm"],
            "additional_expert_lambdas": [0.7, 0.7],
        },
        {"additional_experts": ["esm"], "additional_expert_lambdas": [-0.1]},
        {"additional_experts": ["msa"], "additional_expert_lambdas": [0.2]},
        {"additional_expert_lambdas": [0.2]},
        {"esm_cache_dir": 3},
    ]
    for d in bad:
        with pytest.raises((TypeError, ValueError)):
            validate(dict(d))
