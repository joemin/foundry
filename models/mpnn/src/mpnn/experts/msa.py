"""MSA column-frequency expert."""

from __future__ import annotations

import numpy as np
import torch

from mpnn.experts.base import Expert
from mpnn.transforms.feature_aggregation.token_encodings import (
    MPNN_TOKEN_ENCODING,
    legacy_token_order,
    token_order,
)
from mpnn.transforms.msa import (
    UNK_IDX,
    align_msa_to_sequence,
    parse_a3m,
)

# Index of each (new-order) token's column in a legacy-ordered array.
_NEW_FROM_LEGACY = [legacy_token_order.index(a) for a in token_order]


def msa_to_msa_freqs(msa: np.ndarray) -> np.ndarray:
    """Amino-acid frequencies per column.

    Args:
        msa: [N, L] token indices (MPNN token order; unknown/gap = UNK). The
            query row should already have been blanked if it is to be excluded.
    Returns:
        freqs: [L, vocab] frequencies (including the UNK/gap column). Columns
        with no information (only gaps) get a pseudo-count of 1 for every
        amino acid, as in fused_mpnn.
    """
    N, L = msa.shape
    V = MPNN_TOKEN_ENCODING.n_tokens
    counts = np.zeros((L, V), dtype=np.float32)
    for j in range(L):
        counts[j] = np.bincount(msa[:, j], minlength=V)[:V]
    no_info = counts[:, np.arange(V) != UNK_IDX].sum(axis=-1) == 0
    pseudo = np.ones(V, dtype=np.float32)
    pseudo[UNK_IDX] = 0.0
    counts[no_info] += pseudo
    return counts / counts.sum(axis=-1, keepdims=True)


def msa_freqs_from_user_msas(
    chain_seqs: dict[str, np.ndarray],
    msa_paths: dict[str, str] | None = None,
    msa_path: str | None = None,
    raw_msa_seqs_cutoff: int | None = None,
    sampled_msa_num_seqs: int | None = None,
    remove_wt_from_msa: bool = True,
    blindly_trust_msa: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Per-position MSA frequencies [L_total, vocab] for the MSA expert.

    Each chain's MSA is processed on its own (frequencies are *not* computed on
    the paired/truncated MSA), then concatenated in chain order.

    Args:
        sampled_msa_num_seqs: if set, uniformly subsample each chain's MSA to
            this many rows (the query row is always kept) before computing
            frequencies. (fused_mpnn does this for non-MSA-MPNN models.)
        remove_wt_from_msa: blank the query row so it does not contribute.
    """
    if not msa_paths and not msa_path:
        raise ValueError("The 'msa' expert requires msa_path or msa_paths.")
    if not msa_paths:
        msa_paths = {chain: msa_path for chain in chain_seqs}  # type: ignore[misc]
    from mpnn.transforms.msa import sample_msa_rows

    out = []
    for chain, seq in chain_seqs.items():
        if chain not in msa_paths:
            raise ValueError(f"MSA for chain {chain} not provided: {msa_paths}")
        msa = parse_a3m(msa_paths[chain], max_seqs=raw_msa_seqs_cutoff or None)
        msa = align_msa_to_sequence(msa, seq, chain, trust=blindly_trust_msa)
        if sampled_msa_num_seqs:
            msa = sample_msa_rows(msa, sampled_msa_num_seqs, rng)
        if remove_wt_from_msa:
            msa = msa.copy()
            msa[0, :] = UNK_IDX
        out.append(msa_to_msa_freqs(msa))
    return np.concatenate(out, axis=0)


class MSAExpert(Expert):
    """Log probabilities from MSA column frequencies of one chain."""

    def __init__(self, msa_freqs: np.ndarray | torch.Tensor):
        freqs = torch.as_tensor(msa_freqs, dtype=torch.float32) + 1e-6
        self.probs = freqs / freqs.sum(dim=-1, keepdim=True)  # [L_chain, vocab]

    def log_probs(self, chain_pos: int) -> torch.Tensor:
        return torch.log(self.probs[chain_pos])
