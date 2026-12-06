"""ESM-2 experts (masked and wild-type), compatible with fused_mpnn's logit cache.

Logits are cached on disk as ``{esm_cache_dir}/{pdb_id}_{chain_id}.pt``: a tensor
``[1, L + 2, 21]`` (BOS/EOS included) whose last dimension holds the 20 amino
acids in fused_mpnn's (legacy) order and, last, the ESM mask-token logit. A row of
zeros means "not computed yet". This is the exact layout fused_mpnn wrote, so
existing caches can be reused. The ESM model itself (``fair-esm``) is only
loaded if a needed row is missing from the cache.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from atomworks.constants import UNKNOWN_AA

from mpnn.experts.base import Expert
from mpnn.transforms.feature_aggregation.token_encodings import (
    MPNN_TOKEN_ENCODING,
    legacy_token_order,
    token_order,
)

ESM_MAX_WINDOW = 1024
_ESM_AA_ORDER = list("LAGVSERTIDPKQNFYMHWC")  # ESM-2 alphabet order of the 20 AAs
_LEGACY_ONE_LETTER = list("ACDEFGHIKLMNPQRSTVWY")  # == legacy_token_order[:20]
_NEW_FROM_LEGACY = [legacy_token_order.index(a) for a in token_order]
_ESM_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}

# MPNN token index -> one-letter code ('X' for unknown/other).
_TOKEN_TO_LETTER = {
    MPNN_TOKEN_ENCODING.token_to_idx[three]: letter
    for letter, three in zip(_LEGACY_ONE_LETTER, legacy_token_order[:20])
}
_UNK = MPNN_TOKEN_ENCODING.token_to_idx[UNKNOWN_AA]


def tokens_to_sequence(tokens) -> str:
    return "".join(_TOKEN_TO_LETTER.get(int(t), "X") for t in tokens)


def get_optimal_esm_window(
    mutation_position_relative: int, seq_len_wo_special: int, window_size: int
) -> list[int]:
    """Window of ``window_size`` with the position as centered as possible.

    Copied from ProteinGym (via fused_mpnn).
    """
    half = window_size // 2
    if seq_len_wo_special <= window_size:
        return [0, seq_len_wo_special]
    elif mutation_position_relative < half:
        return [0, window_size]
    elif mutation_position_relative >= seq_len_wo_special - half:
        return [seq_len_wo_special - window_size, seq_len_wo_special]
    else:
        return [
            max(0, mutation_position_relative - half),
            min(seq_len_wo_special, mutation_position_relative + half),
        ]


def reindex_logits(esm_logits: torch.Tensor) -> torch.Tensor:
    """Reorder the 20 amino-acid logits from ESM order to legacy MPNN order."""
    out = torch.zeros_like(esm_logits)
    for aa in _LEGACY_ONE_LETTER:
        out[:, :, _LEGACY_ONE_LETTER.index(aa)] = esm_logits[
            :, :, _ESM_AA_ORDER.index(aa)
        ]
    return out


def _load_esm(checkpoint_esm: str, device: torch.device):
    key = f"{checkpoint_esm}|{device}"
    if key not in _ESM_MODEL_CACHE:
        try:
            import esm
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The ESM experts need `fair-esm` (pip install fair-esm) whenever "
                "logits are not already in the cache."
            ) from e
        if not checkpoint_esm:
            raise ValueError(
                "checkpoint_esm is required to compute ESM logits that are not "
                "in the cache."
            )
        # fair-esm's own local loader calls torch.load() without weights_only=False, which
        # torch >= 2.6 rejects for the ESM-2 checkpoints (they pickle an argparse.Namespace).
        # Load the file here instead, then build the model with fair-esm's core builder.
        # weights_only=False unpickles arbitrary objects: only point checkpoint_esm at
        # ESM-2 weights you trust. Contact-regression weights are not needed for logits.
        model_data = torch.load(checkpoint_esm, map_location="cpu", weights_only=False)
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(
            Path(checkpoint_esm).stem, model_data, None
        )
        _ESM_MODEL_CACHE[key] = (model.eval().to(device), alphabet)
    return _ESM_MODEL_CACHE[key]


class _ESMExpertBase(Expert):
    """Shared logic of the masked and wild-type ESM experts for one chain."""

    MASKED: bool = True

    def __init__(
        self,
        chain_tokens,
        pdb_id: str | None,
        chain_id: Any = 0,
        checkpoint_esm: str | None = None,
        esm_cache_dir: str | None = None,
        device: str | torch.device | None = None,
    ):
        self.sequence = tokens_to_sequence(chain_tokens)
        self.L_seq = len(self.sequence)
        self.checkpoint_esm = checkpoint_esm
        self.device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.cache_path = None
        if pdb_id and esm_cache_dir is not None:
            os.makedirs(esm_cache_dir, exist_ok=True)
            self.cache_path = os.path.join(esm_cache_dir, f"{pdb_id}_{chain_id}.pt")
        self.full_logits_cache = torch.zeros(
            (1, self.L_seq + 2, 21), device=self.device
        )
        self._tokens = None  # ESM batch tokens, built lazily

    def log_probs(self, chain_pos: int) -> torch.Tensor:
        window_logits, start = self._get_esm_logits(chain_pos)
        logits = window_logits[:, chain_pos + 1 - start]  # [1, 21] legacy order
        lp = torch.nn.functional.log_softmax(logits, dim=-1)[0]
        return lp[_NEW_FROM_LEGACY].float().cpu()

    def _window(self, pos_tok: int) -> tuple[int, int]:
        L_tok = self.L_seq + 2
        if L_tok >= ESM_MAX_WINDOW:
            return tuple(  # type: ignore[return-value]
                get_optimal_esm_window(pos_tok, L_tok, ESM_MAX_WINDOW)
            )
        return 0, L_tok

    def _row_ready(self, start: int, end: int, pos_in_window: int) -> bool:
        window = self.full_logits_cache[:, start:end]
        return bool(torch.sum(window[:, pos_in_window]) != 0)

    def _get_esm_logits(self, pos: int) -> tuple[torch.Tensor, int]:
        pos_tok = pos + 1
        start, end = self._window(pos_tok)
        pos_in_window = pos_tok - start

        if self._row_ready(start, end, pos_in_window):
            return self.full_logits_cache[:, start:end], start

        if self.cache_path:
            if os.path.exists(self.cache_path):
                on_disk = torch.load(self.cache_path, map_location=self.device)
                if on_disk.shape == self.full_logits_cache.shape:
                    computed = on_disk.abs().sum(dim=-1, keepdim=True) != 0
                    self.full_logits_cache = torch.where(
                        computed, on_disk, self.full_logits_cache
                    )
                else:  # stale cache for a different sequence: overwrite below
                    torch.save(self.full_logits_cache, self.cache_path)
            else:
                torch.save(self.full_logits_cache, self.cache_path)
            if self._row_ready(start, end, pos_in_window):
                return self.full_logits_cache[:, start:end], start

        self._compute(start, end, pos_tok, pos_in_window)
        if self.cache_path:
            torch.save(self.full_logits_cache, self.cache_path)
        return self.full_logits_cache[:, start:end], start

    def _compute(self, start: int, end: int, pos_tok: int, pos_in_window: int) -> None:
        model, alphabet = _load_esm(self.checkpoint_esm or "", self.device)
        if self._tokens is None:
            converter = alphabet.get_batch_converter()
            _, _, tokens = converter([("", self.sequence)])
            self._tokens = tokens.to(self.device)
        with torch.no_grad():
            window_tokens = self._tokens.clone()[:, start:end]
            if self.MASKED:
                window_tokens[:, pos_in_window] = alphabet.mask_idx
            results = model(window_tokens)["logits"]
            aa_only = reindex_logits(results[:, :, 4:24])
            mask_logit = results[:, :, alphabet.mask_idx]
            if self.MASKED:
                # Only the masked position is valid in this forward pass.
                self.full_logits_cache[:, pos_tok, :20] = aa_only[:, pos_in_window]
                self.full_logits_cache[:, pos_tok, 20] = mask_logit[:, pos_in_window]
            else:
                # Nothing is masked, so every position in the window is valid.
                self.full_logits_cache[:, start:end, :20] = aa_only
                self.full_logits_cache[:, start:end, 20] = mask_logit


class ESMExpert(_ESMExpertBase):
    """ESM-2 predictions with the position being decoded masked."""

    MASKED = True


class WTESMExpert(_ESMExpertBase):
    """ESM-2 predictions on the unmasked wild-type sequence."""

    MASKED = False
