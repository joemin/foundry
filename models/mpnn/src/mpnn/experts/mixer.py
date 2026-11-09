"""Mix MPNN logits with expert log probabilities during decoding."""

from __future__ import annotations

import numpy as np
import torch

from mpnn.experts.base import Expert
from mpnn.experts.esm import ESMExpert, WTESMExpert
from mpnn.experts.msa import MSAExpert

EXPERT_NAMES = ("esm", "wt_esm", "msa")


def chain_positions(chain_labels: torch.Tensor) -> torch.Tensor:
    """0-based position of every residue within its own chain. [B, L] -> [B, L]."""
    B, L = chain_labels.shape
    same_chain = chain_labels[:, :, None] == chain_labels[:, None, :]
    earlier = torch.ones(L, L, dtype=torch.bool, device=chain_labels.device).tril(-1)
    return (same_chain & earlier).sum(-1)


class ExpertMixer:
    """Product of experts, as in fused_mpnn.

    For the residue being decoded::

        logits = lambda_mpnn * log_softmax(mpnn_logits) + sum_e lambda_e * logp_e

    (no renormalization; the model then adds bias, divides by temperature and
    softmaxes). ``lambda_mpnn = 1 - sum_e lambda_e``.

    Args:
        experts: expert name -> {chain label -> Expert}.
        lambdas: expert name -> weight (experts with weight <= 0 are skipped).
        chain_labels: [B, L] chain label of every residue (integer). If B is 1
            the structure is shared by every row of the (repeated) decoding
            batch.
    """

    def __init__(
        self,
        experts: dict[str, dict[int, Expert]],
        lambdas: dict[str, float],
        chain_labels: torch.Tensor,
    ):
        total = sum(lambdas.get(name, 0.0) for name in experts)
        self.lambda_mpnn = 1.0 - total
        if self.lambda_mpnn < 0 or self.lambda_mpnn > 1:
            raise ValueError(
                "The sum of the expert lambdas must be in [0, 1] "
                f"(got {total}; lambda_mpnn would be {self.lambda_mpnn})."
            )
        self.experts = experts
        self.lambdas = {n: float(lambdas[n]) for n in experts if lambdas[n] > 0}
        self.chain_labels = chain_labels
        self.chain_pos = chain_positions(chain_labels)
        self._cache: dict[tuple[str, int, int], torch.Tensor] = {}

    def _expert_log_probs(self, name: str, label: int, pos: int) -> torch.Tensor:
        key = (name, label, pos)
        if key not in self._cache:
            self._cache[key] = self.experts[name][label].log_probs(pos)
        return self._cache[key]

    def __call__(self, logits: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        """Mix logits [B, 1, V] at residue indices ``i`` [B, 1]."""
        B = logits.shape[0]
        mixed = self.lambda_mpnn * torch.nn.functional.log_softmax(logits, dim=-1)
        idx = i[:, 0].tolist()
        # The mixer is built for the original batch; the model may repeat it
        # along the batch dimension (repeat_sample_num), so a single structure
        # is broadcast to every row.
        single = self.chain_labels.shape[0] == 1
        for name, lam in self.lambdas.items():
            rows = []
            for b in range(B):
                layer = idx[b]
                row = 0 if single else b
                label = int(self.chain_labels[row, layer])
                pos = int(self.chain_pos[row, layer])
                rows.append(self._expert_log_probs(name, label, pos))
            stacked = torch.stack(rows, dim=0)[:, None, :].to(
                device=logits.device, dtype=logits.dtype
            )
            mixed = mixed + lam * stacked
        return mixed


def build_expert_mixer(
    expert_names: list[str],
    expert_lambdas: list[float],
    *,
    S: torch.Tensor,
    chain_labels: torch.Tensor,
    pdb_id: str | None = None,
    checkpoint_esm: str | None = None,
    esm_cache_dir: str | None = None,
    msa_freqs_by_chain: dict[int, np.ndarray] | None = None,
    device: str | torch.device | None = None,
) -> ExpertMixer | None:
    """Build an :class:`ExpertMixer` for one structure.

    Args:
        S: [B, L] token indices (the wild-type sequence).
        chain_labels: [B, L] integer chain labels.
        msa_freqs_by_chain: chain label -> [L_chain, V] frequencies (needed for
            the "msa" expert).
    Returns None if there are no experts with a positive lambda.
    """
    if len(expert_names) != len(expert_lambdas):
        raise ValueError("additional_experts and additional_expert_lambdas must match.")
    for name in expert_names:
        if name not in EXPERT_NAMES:
            raise ValueError(
                f"Unknown expert {name!r}; expected one of {EXPERT_NAMES}."
            )
    lambdas = dict(zip(expert_names, expert_lambdas))
    active = [n for n in expert_names if lambdas[n] > 0]
    if not active:
        return None

    labels = sorted({int(c) for c in chain_labels[0].tolist()})
    experts: dict[str, dict[int, Expert]] = {}
    for name in active:
        experts[name] = {}
        for label in labels:
            chain_tokens = S[0, chain_labels[0] == label].tolist()
            if name == "msa":
                if not msa_freqs_by_chain or label not in msa_freqs_by_chain:
                    raise ValueError(
                        "The 'msa' expert requires an MSA for every chain."
                    )
                experts[name][label] = MSAExpert(msa_freqs_by_chain[label])
            else:
                cls = ESMExpert if name == "esm" else WTESMExpert
                experts[name][label] = cls(
                    chain_tokens,
                    pdb_id,
                    chain_id=label,
                    checkpoint_esm=checkpoint_esm,
                    esm_cache_dir=esm_cache_dir,
                    device=device,
                )
    return ExpertMixer(experts, lambdas, chain_labels)
