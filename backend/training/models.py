"""PyTorch architectures compared in this project.

All models take the same input vector (see ``app.ml.kb``) and return logits over the 49
DDXPlus conditions, so they are interchangeable inside the intake agent.
"""

from __future__ import annotations

import torch
from torch import nn


class LogReg(nn.Module):
    def __init__(self, n_in: int, n_out: int, **_):
        super().__init__()
        self.lin = nn.Linear(n_in, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class ResidualMLP(nn.Module):
    """Pre-norm residual MLP. Small (≈2.5M params), fast on CPU at inference."""

    def __init__(self, n_in: int, n_out: int, hidden: int = 768, depth: int = 3, dropout: float = 0.15, **_):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(hidden * 2, hidden))
            for _ in range(depth)
        )
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class GroupSetTransformer(nn.Module):
    """Each answered question group becomes one token; unanswered groups are masked out.

    token_g = sum_{f in g} x_f * W_f  +  group_embedding_g
    A [CLS] token and a demographics token are always present. Attention runs only over
    the answered groups, so the model is a set function of what the patient has said.
    """

    def __init__(self, n_in: int, n_out: int, n_features: int, feature_group: torch.Tensor, n_groups: int,
                 d: int = 128, layers: int = 3, heads: int = 4, dropout: float = 0.1, **_):
        super().__init__()
        self.F, self.G = n_features, n_groups
        self.W = nn.Parameter(torch.randn(n_features, d) * 0.02)
        onehot = torch.zeros(n_features, n_groups)
        onehot[torch.arange(n_features), feature_group.long()] = 1.0
        self.register_buffer("onehot", onehot)
        self.group_emb = nn.Parameter(torch.randn(n_groups, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.demo = nn.Linear(n_in - n_features - n_groups, d)
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats, asked, demo = x[:, : self.F], x[:, self.F : self.F + self.G], x[:, self.F + self.G :]
        # (B, G, d): weighted sum of feature embeddings inside each group
        tok = torch.einsum("bf,fd,fg->bgd", feats, self.W, self.onehot) + self.group_emb
        b = x.shape[0]
        seq = torch.cat([self.cls.expand(b, -1, -1), self.demo(demo).unsqueeze(1), tok], 1)
        pad = torch.cat([torch.zeros(b, 2, dtype=torch.bool, device=x.device), asked < 0.5], 1)
        h = self.encoder(seq, src_key_padding_mask=pad)
        return self.head(h[:, 0])


ARCHS = {"logreg": LogReg, "mlp": ResidualMLP, "transformer": GroupSetTransformer}
