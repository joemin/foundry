"""Unit tests for the MSA data utilities, collator support and CLI settings (CPU, no data needed)."""

import gzip

import numpy as np
import pytest
import torch
from atomworks.constants import UNKNOWN_AA
from mpnn.collate.feature_collator import FeatureCollator
from mpnn.model.layers.graph_embeddings import ProteinFeaturesMSA
from mpnn.transforms.feature_aggregation.token_encodings import MPNN_TOKEN_ENCODING
from mpnn.transforms.msa import (
    UNK_IDX,
    align_msa_to_sequence,
    blank_query_row,
    build_user_msa,
    combine_chain_msas,
    combine_chain_msas_unpaired,
    find_fuzzy_subarray,
    find_subarray,
    parse_a3m,
    sample_msa_rows,
)
from mpnn.utils.inference import MPNNInferenceInput, parse_msa_paths

T2I = MPNN_TOKEN_ENCODING.token_to_idx
A = T2I["ALA"]
C = T2I["CYS"]
D = T2I["ASP"]


def write_a3m(path, seqs):
    lines = []
    for i, s in enumerate(seqs):
        lines += [f">seq{i}", s]
    path.write_text("\n".join(lines) + "\n")


def test_unknown_token_is_last():
    assert UNK_IDX == T2I[UNKNOWN_AA] == MPNN_TOKEN_ENCODING.n_tokens - 1


def test_parse_a3m_maps_letters_gaps_and_drops_insertions(tmp_path):
    p = tmp_path / "x.a3m"
    # row 2 has a lowercase insertion ("w"), row 3 has an unknown letter ("X").
    write_a3m(p, ["ACD", "A-D", "ACwD", "AXD"])
    msa = parse_a3m(p)
    assert msa.shape == (4, 3)
    assert msa[0].tolist() == [A, C, D]
    assert msa[1].tolist() == [A, UNK_IDX, D]  # gap -> UNK
    assert msa[2].tolist() == [A, C, D]  # insertion dropped
    assert msa[3].tolist() == [A, UNK_IDX, D]  # unknown letter -> UNK


def test_parse_a3m_gz_and_max_seqs(tmp_path):
    p = tmp_path / "x.a3m.gz"
    with gzip.open(p, "wt") as f:
        f.write(">a\nACD\n>b\nACD\n>c\nACD\n")
    assert parse_a3m(p, max_seqs=2).shape == (2, 3)
    assert parse_a3m(p).shape == (3, 3)


def test_parse_a3m_ragged_rejected(tmp_path):
    p = tmp_path / "x.a3m"
    write_a3m(p, ["ACD", "AC"])
    with pytest.raises(ValueError, match="different lengths"):
        parse_a3m(p)


def test_find_subarray_exact_and_fuzzy():
    arr = np.array([5, A, C, D, 7, 8])
    assert find_subarray(arr, np.array([A, C, D])) == (1, 4)
    assert find_subarray(arr, np.array([D, C])) == (None, None)
    assert find_fuzzy_subarray(arr, np.array([A, C, 9])) == (1, 4)


def test_align_msa_crops_to_chain_and_validates_length():
    msa = np.array([[5, A, C, D, 7], [5, A, C, D, 7]])
    out = align_msa_to_sequence(msa, np.array([A, C, D]))
    assert out.shape == (2, 3) and out[0].tolist() == [A, C, D]
    with pytest.raises(ValueError, match="less than"):
        align_msa_to_sequence(msa[:, :2], np.array([A, C, D]))
    # trust: only truncates, no search
    assert align_msa_to_sequence(msa, np.array([5, A, C]), trust=True).shape == (2, 3)


def test_combine_chain_msas_pairs_rows_by_index_and_truncates():
    m1 = np.arange(12).reshape(4, 3)
    m2 = np.arange(100, 108).reshape(2, 4)
    out = combine_chain_msas([m1, m2])
    assert out.shape == (2, 7)
    assert np.array_equal(out[:, :3], m1[:2]) and np.array_equal(out[:, 3:], m2)


def test_sample_msa_rows_keeps_query_and_requested_depth():
    msa = np.arange(50).reshape(10, 5)
    rng = np.random.default_rng(0)
    out = sample_msa_rows(msa, 4, rng)
    assert out.shape == (4, 5) and np.array_equal(out[0], msa[0])
    rows = {tuple(r) for r in out[1:]}
    assert len(rows) == 3 and tuple(msa[0]) not in rows
    assert sample_msa_rows(msa, 0, rng) is msa and sample_msa_rows(msa, 99, rng) is msa


def test_blank_query_row_does_not_mutate_input():
    msa = np.array([[A, C], [C, D]])
    out = blank_query_row(msa)
    assert out[0].tolist() == [UNK_IDX, UNK_IDX] and out[1].tolist() == [C, D]
    assert msa[0].tolist() == [A, C]


def test_build_user_msa_without_msa_is_all_unknown():
    out = build_user_msa({"A": np.array([A, C, D])})
    assert out.shape == (1, 3) and (out == UNK_IDX).all()


def test_build_user_msa_single_path_for_homo_oligomer(tmp_path):
    p = tmp_path / "x.a3m"
    write_a3m(p, ["ACD", "ACD", "AAD"])
    seqs = {"A": np.array([A, C, D]), "B": np.array([A, C, D])}
    out = build_user_msa(seqs, msa_path=str(p))
    assert out.shape == (3, 6)
    assert (out[0] == UNK_IDX).all()  # query hidden
    assert out[2].tolist() == [A, A, D, A, A, D]


def test_build_user_msa_requires_all_chains(tmp_path):
    p = tmp_path / "x.a3m"
    write_a3m(p, ["ACD"])
    seqs = {"A": np.array([A, C, D]), "B": np.array([A, C, D])}
    with pytest.raises(ValueError, match="chain B"):
        build_user_msa(seqs, msa_paths={"A": str(p)})


def test_build_user_msa_cutoff_and_sampling(tmp_path):
    p = tmp_path / "x.a3m"
    write_a3m(p, ["ACD"] * 20)
    seqs = {"A": np.array([A, C, D])}
    assert build_user_msa(seqs, msa_path=str(p), raw_msa_seqs_cutoff=5).shape[0] == 5
    out = build_user_msa(
        seqs, msa_path=str(p), sampled_msa_num_seqs=7, rng=np.random.default_rng(1)
    )
    assert out.shape[0] == 7


def test_collator_pads_msa_depth_and_length_with_unknown():
    def example(N, L):
        return {
            "input_features": {
                "msa": torch.full((N, L), A, dtype=torch.long),
                "S": torch.zeros(L, dtype=torch.long),
            },
            "atom_array": None,
        }

    out = FeatureCollator()([example(3, 4), example(2, 6)])["input_features"]["msa"]
    assert out.shape == (2, 3, 6)
    assert (out[0, :, :4] == A).all() and (out[0, :, 4:] == UNK_IDX).all()
    assert (out[1, :2, :] == A).all() and (out[1, 2:, :] == UNK_IDX).all()


def test_index_and_onehot_msa_give_identical_edge_features():
    torch.manual_seed(0)
    mod = ProteinFeaturesMSA(num_neighbors=4).eval()
    B, N, L = 1, 3, 6
    tokens = torch.randint(0, MPNN_TOKEN_ENCODING.n_tokens, (B, N, L))
    X = torch.randn(B, L, MPNN_TOKEN_ENCODING.n_atoms_per_token, 3)

    def feats(msa):
        return {
            "X": X.clone(),
            "X_m": torch.ones(
                B, L, MPNN_TOKEN_ENCODING.n_atoms_per_token, dtype=torch.bool
            ),
            "S": torch.zeros(B, L, dtype=torch.long),
            "R_idx": torch.arange(L)[None],
            "chain_labels": torch.zeros(B, L, dtype=torch.long),
            "residue_mask": torch.ones(B, L, dtype=torch.bool),
            "structure_noise": 0.0,
            "msa": msa,
        }

    with torch.no_grad():
        a = mod(feats(tokens))
        b = mod(
            feats(torch.nn.functional.one_hot(tokens, MPNN_TOKEN_ENCODING.n_tokens))
        )
    for key in ("E", "E_msa", "V"):
        assert torch.allclose(a[key], b[key])


def test_parse_msa_paths_formats():
    assert parse_msa_paths(None) is None and parse_msa_paths("") is None
    assert parse_msa_paths("A:/x/a.a3m,B:/x/b.a3m") == {
        "A": "/x/a.a3m",
        "B": "/x/b.a3m",
    }
    assert parse_msa_paths('{"A": "/x/a.a3m"}') == {"A": "/x/a.a3m"}
    assert parse_msa_paths({"A": "p"}) == {"A": "p"}
    with pytest.raises(ValueError):
        parse_msa_paths("A/x/a.a3m")


@pytest.mark.parametrize(
    "bad",
    [
        {"msa_paths": 3},
        {"msa_path": 3},
        {"raw_msa_seqs_cutoff": -1},
        {"sampled_msa_num_seqs": 1.5},
        {"msa_column_drop_rate": "x"},
        {"msa_column_drop_rate": 1.5},
        {"blindly_trust_msa": "yes"},
    ],
)
def test_msa_setting_validation_rejects_bad_values(bad):
    with pytest.raises((TypeError, ValueError)):
        MPNNInferenceInput._validate_msa_settings(dict(bad))


def test_msa_setting_validation_accepts_good_values():
    MPNNInferenceInput._validate_msa_settings(
        {
            "msa_paths": "A:/x.a3m",
            "msa_path": None,
            "raw_msa_seqs_cutoff": 0,
            "sampled_msa_num_seqs": 64,
            "msa_column_drop_rate": 0.1,
            "blindly_trust_msa": False,
        }
    )


def test_combine_chain_msas_unpaired_is_block_diagonal():
    m1 = np.array([[A, C], [C, C], [D, D]])  # chain 1: depth 3, width 2
    m2 = np.array([[A, A, A], [D, D, D]])  # chain 2: depth 2, width 3
    out = combine_chain_msas_unpaired([m1, m2])
    assert out.shape == (1 + 2 + 1, 5)  # blank query row + (3-1) + (2-1)
    assert (out[0] == UNK_IDX).all()
    assert out[1].tolist() == [C, C, UNK_IDX, UNK_IDX, UNK_IDX]
    assert out[2].tolist() == [D, D, UNK_IDX, UNK_IDX, UNK_IDX]
    assert out[3].tolist() == [UNK_IDX, UNK_IDX, D, D, D]


def test_unpaired_never_shows_any_chain_query(tmp_path):
    p = tmp_path / "x.a3m"
    write_a3m(p, ["ACD", "AAD", "ADD"])
    seqs = {"A": np.array([A, C, D]), "B": np.array([A, C, D])}
    out = build_user_msa(seqs, msa_path=str(p), pairing="unpaired")
    assert out.shape == (1 + 2 + 2, 6)
    assert (out[0] == UNK_IDX).all()
    # Each chain's query ("ACD") is absent; only the other rows appear.
    assert [A, C, D] not in [r[:3].tolist() for r in out[1:]]
    assert [A, C, D] not in [r[3:].tolist() for r in out[1:]]


def test_paired_and_unpaired_agree_for_a_single_chain(tmp_path):
    p = tmp_path / "x.a3m"
    write_a3m(p, ["ACD", "AAD", "ADD", "CCD"])
    seqs = {"A": np.array([A, C, D])}
    paired = build_user_msa(seqs, msa_path=str(p), pairing="paired")
    unpaired = build_user_msa(seqs, msa_path=str(p), pairing="unpaired")
    assert np.array_equal(paired, unpaired)


def test_bad_pairing_rejected(tmp_path):
    seqs = {"A": np.array([A, C, D])}
    with pytest.raises(ValueError, match="pairing"):
        build_user_msa(seqs, pairing="diagonal")
    with pytest.raises(ValueError, match="msa_pairing"):
        MPNNInferenceInput._validate_msa_settings({"msa_pairing": "diagonal"})
    MPNNInferenceInput._validate_msa_settings({"msa_pairing": "unpaired"})
