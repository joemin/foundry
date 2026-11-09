import torch


class Expert:
    """A source of per-position amino-acid log probabilities for one chain.

    Log probabilities are over the MPNN token vocabulary (``MPNN_TOKEN_ENCODING``
    order, unknown token last).
    """

    def log_probs(self, chain_pos: int) -> torch.Tensor:
        """Log probabilities [vocab_size] for the residue at ``chain_pos``
        (0-based, within the chain)."""
        raise NotImplementedError
