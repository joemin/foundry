"""MSA featurization for MSAMPNN.

The MSA is represented as integer token indices ``[N, L]`` (MPNN token order,
unknown/gap = UNK) aligned to the non-atomized (polymer) residues of the MPNN
input. Row 0 is the query (wild-type) row; MSAMPNN's featurizer sees it blanked
out (see ``blank_query_row``), exactly as the original fused_mpnn model does.
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Any

import numpy as np
from atomworks.constants import UNKNOWN_AA
from atomworks.ml.transforms.base import Transform
from atomworks.ml.utils.token import get_token_starts
from mpnn.transforms.feature_aggregation.token_encodings import (
    MPNN_TOKEN_ENCODING,
    legacy_token_order,
)

logger = logging.getLogger(__name__)

UNK_IDX = MPNN_TOKEN_ENCODING.token_to_idx[UNKNOWN_AA]

# One-letter alphabet of the legacy token order (alphabetical 1-letter codes).
_ONE_LETTER = "ACDEFGHIKLMNPQRSTVWY"
_LETTER_TO_TOKEN = {
    letter: MPNN_TOKEN_ENCODING.token_to_idx[three]
    for letter, three in zip(_ONE_LETTER, legacy_token_order[:20])
}
# 256-entry lookup table: anything that is not one of the 20 amino acids
# (gaps, X, B, Z, ...) becomes UNK.
_LUT = np.full(256, UNK_IDX, dtype=np.int64)
for _letter, _tok in _LETTER_TO_TOKEN.items():
    _LUT[ord(_letter)] = _tok


def parse_a3m(path: str | Path, max_seqs: int | None = None) -> np.ndarray:
    """Parse an a3m(.gz) file into MPNN token indices.

    Insertions (lowercase letters) are dropped. Labels are skipped.

    Args:
        path: Path to the a3m file (optionally gzipped).
        max_seqs: Keep at most this many sequences from the top (None/0: all).
    Returns:
        msa (np.ndarray): [N, L] int64 token indices (UNK for gaps/unknowns).
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    rows: list[bytes] = []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                continue
            line = line.rstrip()
            if not line:
                continue
            rows.append("".join(c for c in line if not c.islower()).encode("ascii"))
            if max_seqs and len(rows) >= max_seqs:
                break
    if not rows:
        raise ValueError(f"No sequences found in MSA file: {path}")
    lengths = {len(r) for r in rows}
    if len(lengths) != 1:
        raise ValueError(
            f"MSA file {path} has sequences of different lengths: {sorted(lengths)[:5]}"
        )
    arr = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), -1)
    return _LUT[arr]


def find_subarray(arr: np.ndarray, sub: np.ndarray) -> tuple[int | None, int | None]:
    """Exact (start, end) of the first occurrence of ``sub`` in ``arr``."""
    n, m = len(arr), len(sub)
    if m == 0 or m > n:
        return None, None
    windows = np.lib.stride_tricks.sliding_window_view(arr, m)
    idx = np.flatnonzero(np.all(windows == sub, axis=1))
    if idx.size == 0:
        return None, None
    return int(idx[0]), int(idx[0]) + m


def find_fuzzy_subarray(arr: np.ndarray, sub: np.ndarray) -> tuple[int, int]:
    """(start, end) of the window of ``arr`` with the fewest mismatches to ``sub``."""
    m = len(sub)
    windows = np.lib.stride_tricks.sliding_window_view(arr, m)
    best = int(np.argmin((windows != sub).sum(axis=1)))
    return best, best + m


def align_msa_to_sequence(
    msa: np.ndarray, chain_seq: np.ndarray, chain_name: str = "?", trust: bool = False
) -> np.ndarray:
    """Crop an MSA ``[N, L_msa]`` to the columns matching the structure's chain
    sequence ``chain_seq`` ``[L]`` (token indices), as in fused_mpnn.

    The MSA query (row 0) must be at least as long as the chain. If longer, the
    chain is located within the query (exactly, else by best fuzzy match). If
    ``trust`` the MSA is used as-is (only truncated to the chain length).
    """
    L = len(chain_seq)
    if trust:
        if msa.shape[1] < L:
            raise ValueError(
                f"MSA for chain {chain_name} has {msa.shape[1]} columns but the chain "
                f"has {L} residues."
            )
        return msa[:, :L]
    if msa.shape[1] < L:
        raise ValueError(
            f"The number of residues in the MSA ({msa.shape[1]}) is less than the "
            f"number of residues in chain {chain_name} ({L})."
        )
    if msa.shape[1] > L:
        start, end = find_subarray(msa[0], chain_seq)
        if start is None:
            start, end = find_fuzzy_subarray(msa[0], chain_seq)
            logger.warning(
                "Chain %s was not found exactly in its MSA query; using the best "
                "fuzzy match.",
                chain_name,
            )
        msa = msa[:, start:end]
    return msa


def combine_chain_msas(
    chain_msas: list[np.ndarray],
    shuffle_rng: np.random.Generator | None = None,
    warn: bool = True,
) -> np.ndarray:
    """Concatenate per-chain MSAs along the residue axis.

    Rows are paired by row index; all MSAs are truncated to the shallowest depth
    (this is the fused_mpnn inference behavior). If ``shuffle_rng`` is given, the
    non-query rows of every chain are shuffled before truncating, which pairs
    rows across chains at random (this is what the original MSA-MPNN training
    data loader did).
    """
    if shuffle_rng is not None:
        shuffled = []
        for m in chain_msas:
            rest = m[1:].copy()
            shuffle_rng.shuffle(rest)
            shuffled.append(np.concatenate([m[:1], rest], axis=0))
        chain_msas = shuffled
    depth = min(m.shape[0] for m in chain_msas)
    for m in chain_msas:
        if warn and m.shape[0] > depth:
            logger.warning(
                "An MSA of depth %d is truncated to %d to combine it with a "
                "shallower chain MSA.",
                m.shape[0],
                depth,
            )
    return np.concatenate([m[:depth] for m in chain_msas], axis=1)


def combine_chain_msas_unpaired(chain_msas: list[np.ndarray]) -> np.ndarray:
    """Stack per-chain MSAs block-diagonally (no pairing across chains).

    Every chain keeps all of its own (non-query) rows at its own columns, with
    the unknown token in all other chains' columns. Row 0 is a combined,
    all-unknown query row (the queries themselves are never shown to the
    model). The depth is 1 + the sum of the chains' (depth - 1).
    """
    L_total = sum(m.shape[1] for m in chain_msas)
    blocks = [np.full((1, L_total), UNK_IDX, dtype=np.int64)]
    offset = 0
    for m in chain_msas:
        width = m.shape[1]
        if m.shape[0] > 1:
            block = np.full((m.shape[0] - 1, L_total), UNK_IDX, dtype=np.int64)
            block[:, offset : offset + width] = m[1:]
            blocks.append(block)
        offset += width
    return np.concatenate(blocks, axis=0)


def sample_msa_rows(
    msa: np.ndarray, num_seqs: int | None, rng: np.random.Generator | None
) -> np.ndarray:
    """Keep the query row plus (up to) ``num_seqs - 1`` random other rows.

    ``num_seqs`` of None/0 keeps everything. The model aggregates over rows, so
    only *which* rows are kept matters, not their order.
    """
    n = msa.shape[0]
    if not num_seqs or num_seqs >= n:
        return msa
    rng = rng if rng is not None else np.random.default_rng()
    keep = rng.choice(n - 1, size=max(num_seqs - 1, 0), replace=False) + 1
    return msa[np.concatenate([[0], keep])]


def blank_query_row(msa: np.ndarray) -> np.ndarray:
    """Hide the query (wild-type) row by setting it to UNK, as the original model
    does for every MSA it sees."""
    msa = msa.copy()
    msa[0, :] = UNK_IDX
    return msa


def build_user_msa(
    chain_seqs: dict[str, np.ndarray],
    msa_paths: dict[str, str] | None = None,
    msa_path: str | None = None,
    raw_msa_seqs_cutoff: int | None = None,
    sampled_msa_num_seqs: int | None = None,
    blindly_trust_msa: bool = False,
    pairing: str = "paired",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build the (query-blanked) MSA ``[N, L]`` for a structure from user-provided
    a3m paths.

    Args:
        chain_seqs: Ordered mapping chain id -> token indices of its residues.
        msa_paths: chain id -> a3m path. Every chain must be present.
        msa_path: a single a3m used for every chain (overridden by msa_paths).
        raw_msa_seqs_cutoff: keep only this many sequences from the top of each
            a3m before anything else (None/0: all).
        sampled_msa_num_seqs: afterwards, keep this many rows (query + random
            others) (None/0: all).
        blindly_trust_msa: use MSAs without aligning them to the chain sequence.
        pairing: how chains' MSAs are combined: "paired" (fused_mpnn default:
            rows matched by index across chains, truncated to the shallowest
            depth) or "unpaired" (block-diagonal stacking, nothing truncated).
        rng: random generator for row subsampling.
    Returns:
        msa (np.ndarray): [N, L_total] int64 token indices; with no MSA given, a
            single all-UNK row (N=1).
    """
    L_total = sum(len(s) for s in chain_seqs.values())
    if pairing not in ("paired", "unpaired"):
        raise ValueError(f"pairing must be 'paired' or 'unpaired', got {pairing!r}")
    if not msa_paths and not msa_path:
        return np.full((1, L_total), UNK_IDX, dtype=np.int64)

    if not msa_paths:
        msa_paths = {chain: msa_path for chain in chain_seqs}  # type: ignore[misc]
    cache: dict[str, np.ndarray] = {}
    chain_msas = []
    for chain, seq in chain_seqs.items():
        if chain not in msa_paths:
            raise ValueError(
                f"MSA for chain {chain} not provided. Provide MSA paths for all "
                f"chains. MSAs provided: {msa_paths}"
            )
        path = str(msa_paths[chain])
        if path not in cache:
            cache[path] = parse_a3m(path, max_seqs=raw_msa_seqs_cutoff or None)
        chain_msas.append(
            align_msa_to_sequence(cache[path], seq, chain, trust=blindly_trust_msa)
        )
    if pairing == "paired":
        msa = combine_chain_msas(chain_msas)
    elif pairing == "unpaired":
        msa = combine_chain_msas_unpaired(chain_msas)
    else:
        raise ValueError(f"pairing must be 'paired' or 'unpaired', got {pairing!r}")
    msa = sample_msa_rows(msa, sampled_msa_num_seqs, rng)
    return blank_query_row(msa)


def residue_chain_ids(atom_array) -> np.ndarray:
    """Chain id (as the user knows it) of every non-atomized (MPNN) residue, in
    the same order as the MPNN input features."""
    non_atomized = atom_array[~atom_array.atomize]
    residue_level = non_atomized[get_token_starts(non_atomized)]
    return np.asarray(residue_level.chain_id)


def split_by_chain(values: np.ndarray, chain_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Group per-residue ``values`` by chain id (ordered by first appearance)."""
    return {c: values[chain_ids == c] for c in dict.fromkeys(chain_ids.tolist())}


class FeaturizeMSAFromPaths(Transform):
    """Add the MSA input feature for MSAMPNN from user-provided a3m files.

    Reads from the data dict (all optional):
        msa_paths (dict[str, str]): chain id -> a3m path.
        msa_path (str): a3m used for all chains.
        raw_msa_seqs_cutoff (int), sampled_msa_num_seqs (int),
        blindly_trust_msa (bool), msa_column_drop_rate (float),
        msa_pairing (str: "paired" | "unpaired"), msa_seed (int).
    Adds to ``input_features``:
        msa (np.ndarray): [N, L] int64 token indices; with no MSA given, a
            single all-UNK placeholder row.
        ignore_msa (bool): True if no MSA was given. The model then ignores
            the MSA entirely (as it was trained to), which is not the same as
            using an all-unknown MSA.
        msa_column_drop_rate (float): >= 0 enables whole-column dropout in the
            model (negative: random rate).
    """

    def check_input(self, data: dict[str, Any]) -> None:
        for key in ("atom_array", "input_features"):
            if key not in data:
                raise KeyError(f"FeaturizeMSAFromPaths requires '{key}' in data.")

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        atom_array = data["atom_array"]
        feats = data["input_features"]

        # Chain id (as the user knows it) of every non-atomized residue, in the
        # same order as the MPNN features.
        chain_ids = residue_chain_ids(atom_array)
        S = np.asarray(feats["S"])
        assert len(chain_ids) == len(S)

        chain_seqs = split_by_chain(S, chain_ids)

        seed = data.get("msa_seed")
        rng = np.random.default_rng(seed) if seed is not None else None
        msa = build_user_msa(
            chain_seqs,
            msa_paths=data.get("msa_paths"),
            msa_path=data.get("msa_path"),
            raw_msa_seqs_cutoff=data.get("raw_msa_seqs_cutoff"),
            sampled_msa_num_seqs=data.get("sampled_msa_num_seqs"),
            blindly_trust_msa=bool(data.get("blindly_trust_msa", False)),
            pairing=data.get("msa_pairing") or "paired",
            rng=rng,
        )
        feats["ignore_msa"] = not (data.get("msa_paths") or data.get("msa_path"))
        # Columns are in chain order; scatter back to the residue order of the
        # MPNN features (they only differ if a chain's residues are not
        # contiguous).
        order = np.concatenate([np.flatnonzero(chain_ids == c) for c in chain_seqs])
        msa_in_residue_order = np.empty_like(msa)
        msa_in_residue_order[:, order] = msa
        feats["msa"] = msa_in_residue_order
        feats["msa_column_drop_rate"] = float(data.get("msa_column_drop_rate") or 0.0)
        return data


def _build_atomworks_msa_lookup() -> np.ndarray:
    """Lookup from atomworks' MSA integer encoding to MPNN token indices.

    The 20 standard amino acids map to their tokens; gaps, unknown, ambiguous,
    rare and nucleotide codes map to UNK (like fused_mpnn's gaps/unknowns).
    """
    from atomworks.ml.transforms.msa._msa_constants import (
        AMINO_ACID_ONE_LETTER_TO_INT,
        MSA_INTEGER_TO_THREE_LETTER,
    )

    lut = np.full(max(MSA_INTEGER_TO_THREE_LETTER) + 1, UNK_IDX, dtype=np.int64)
    for letter, integer in AMINO_ACID_ONE_LETTER_TO_INT.items():
        if letter in _LETTER_TO_TOKEN:
            lut[integer] = _LETTER_TO_TOKEN[letter]
    return lut


def msa_ints_to_tokens(msa: np.ndarray) -> np.ndarray:
    """Convert an atomworks-encoded MSA of integers to MPNN token indices."""
    return _build_atomworks_msa_lookup()[np.asarray(msa).astype(np.int64)]


class FeaturizeMSAFromLoadedMSAs(Transform):
    """Training/dataset route: build the MSAMPNN MSA feature from MSAs loaded by
    atomworks' ``LoadPolymerMSAs`` (``data["polymer_msas_by_chain_id"]``).

    For every chain the MSA columns of the resolved, non-atomized (MPNN)
    residues are selected via ``R_idx`` (= ``within_chain_res_idx``, the
    zero-indexed residue position within the full chain, which is the MSA
    column). Chains without an MSA get a single all-unknown row (as in the
    original training data loader). Chains are then combined according to
    ``pairing`` and subsampled to ``n_msa`` rows.

    Args:
        n_msa: rows kept (query + random others); 0/None keeps all.
        pairing: "paired" (rows paired across chains by index after shuffling
            each chain's non-query rows (``shuffle_rows``), truncated to the
            shallowest chain; this is what v38's training data loader did) or
            "unpaired" (block-diagonal).
        shuffle_rows: shuffle rows before pairing (random tie across chains).

    Adds ``input_features["msa"]`` [N, L] token indices (query row blanked).
    """

    def __init__(
        self,
        n_msa: int | None = 1024,
        pairing: str = "paired",
        shuffle_rows: bool = True,
    ):
        if pairing not in ("paired", "unpaired"):
            raise ValueError(f"pairing must be 'paired' or 'unpaired', got {pairing!r}")
        self.n_msa = n_msa
        self.pairing = pairing
        self.shuffle_rows = shuffle_rows

    def check_input(self, data: dict[str, Any]) -> None:
        for key in ("atom_array", "input_features", "polymer_msas_by_chain_id"):
            if key not in data:
                raise KeyError(f"FeaturizeMSAFromLoadedMSAs requires '{key}' in data.")

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        feats = data["input_features"]
        chain_ids = residue_chain_ids(data["atom_array"])
        R_idx = np.asarray(feats["R_idx"]).astype(np.int64)
        assert len(chain_ids) == len(R_idx)

        chain_msas = []
        order = []
        for chain in dict.fromkeys(chain_ids.tolist()):
            rows = np.flatnonzero(chain_ids == chain)
            order.append(rows)
            L_c = len(rows)
            entry = data["polymer_msas_by_chain_id"].get(chain)
            if entry is None:
                chain_msas.append(np.full((1, L_c), UNK_IDX, dtype=np.int64))
                continue
            tokens = msa_ints_to_tokens(entry["msa"])  # [N_c, L_chain_full]
            cols = R_idx[rows]
            if cols.min() < 0 or cols.max() >= tokens.shape[1]:
                logger.warning(
                    "MSA of chain %s has %d columns but residue indices reach %d; "
                    "using an all-unknown MSA for it.",
                    chain,
                    tokens.shape[1],
                    cols.max(),
                )
                chain_msas.append(np.full((1, L_c), UNK_IDX, dtype=np.int64))
                continue
            chain_msas.append(tokens[:, cols])

        rng = np.random.default_rng()
        if self.pairing == "paired":
            msa = combine_chain_msas(
                chain_msas,
                shuffle_rng=rng if self.shuffle_rows else None,
                warn=False,  # truncation is expected (and noisy) in training
            )
        else:
            msa = combine_chain_msas_unpaired(chain_msas)
        msa = sample_msa_rows(msa, self.n_msa, rng)
        msa = blank_query_row(msa)

        # Columns are in chain order; scatter back to the residue order.
        order_idx = np.concatenate(order)
        out = np.empty_like(msa)
        out[:, order_idx] = msa
        feats["msa"] = out
        return data
