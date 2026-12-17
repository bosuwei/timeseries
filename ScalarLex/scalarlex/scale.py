"""Text-conditioned density for global level and log standard deviation."""
from __future__ import annotations

import torch
from torch import nn

EMB_DIM = 1024
SCALE_DIM = 2


class ScaleMDN(nn.Module):
    """A separate mixture density head for standardized global attributes."""

    def __init__(self, emb_dim=EMB_DIM, hidden=256, n_comp=10, dim=SCALE_DIM):
        super().__init__()
        self.n_comp = n_comp
        self.dim = dim
        self.trunk = nn.Sequential(
            nn.Linear(emb_dim, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, n_comp * (1 + 2 * dim))

    def _params(self, emb):
        h = self.head(self.trunk(emb))
        logits = h[:, : self.n_comp]
        mu = h[:, self.n_comp : self.n_comp * (1 + self.dim)].view(-1, self.n_comp, self.dim)
        log_sigma = h[:, self.n_comp * (1 + self.dim):].view(-1, self.n_comp, self.dim)
        log_sigma = log_sigma.clamp(-7.0, 3.0)
        return logits, mu, log_sigma

    def nll(self, emb, target):
        """Negative log-likelihood of target (B,dim) under the mixture."""
        logits, mu, log_sigma = self._params(emb)
        log_w = torch.log_softmax(logits, dim=-1)                       # (B,K)
        x = target.unsqueeze(1)                                         # (B,1,dim)
        var = torch.exp(2 * log_sigma)
        log_comp = -0.5 * (((x - mu) ** 2) / var + 2 * log_sigma
                           + torch.log(torch.tensor(2 * torch.pi))).sum(-1)  # (B,K)
        return -torch.logsumexp(log_w + log_comp, dim=-1)              # (B,)
