"""Finite scalar quantization and the dependency-aware ScalarLex prior.

The scalar grid is fixed. Projections and coordinate embeddings are learned.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class FiniteScalarQuantizer(nn.Module):
    """Finite scalar grid with asymmetric bounds for even numbers of levels.

    IDs are zero-based per-coordinate integers. Quantized coordinates use the
    centered integer grid divided by floor(L/2), matching the FSQ convention.
    """

    def __init__(self, levels=(8, 8, 8, 4, 4), eps=1e-3):
        super().__init__()
        if not levels or any(int(n) != n or n < 2 for n in levels):
            raise ValueError("Every FSQ level count must be an integer >= 2")
        if not 0 <= eps < 0.1:
            raise ValueError("eps must lie in [0, 0.1)")
        self.levels = tuple(int(n) for n in levels)
        self.num_dimensions = len(self.levels)
        self.num_codes = math.prod(self.levels)
        self.eps = float(eps)
        levels_tensor = torch.tensor(self.levels, dtype=torch.long)
        self.register_buffer("level_counts", levels_tensor)
        self.register_buffer("half_width", (levels_tensor // 2).float())

    def bound(self, z):
        if z.shape[-1] != self.num_dimensions:
            raise ValueError("Last dimension must equal number of FSQ dimensions")
        half_l = (self.level_counts.to(z) - 1) * (1 - self.eps) / 2
        offset = torch.where(self.level_counts % 2 == 0, 0.5, 0.0).to(z)
        shift = torch.tan(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def forward(self, z):
        bounded = self.bound(z)
        rounded = bounded.round()
        # STE applies to rounding *after* bounding, retaining tanh's derivative.
        q = (bounded + (rounded - bounded).detach()) / self.half_width.to(z)
        ids = rounded.long() + self.half_width.long()
        return {"q": q, "ids": ids,
                "coordinates": bounded / self.half_width.to(z)}

    def ids_to_coordinates(self, ids):
        if ids.shape[-1] != self.num_dimensions:
            raise ValueError("Expected per-coordinate IDs")
        if torch.any(ids < 0) or torch.any(ids >= self.level_counts):
            raise ValueError("FSQ coordinate ID out of range")
        return (ids.to(self.half_width.dtype) - self.half_width) / self.half_width


class ScalarStage1AR(nn.Module):
    """Slot-autoregressive decoder with a conditional within-slot scalar chain.

    Teacher forcing supplies the preceding units and earlier coordinates
    in the current unit. The final state predicts the four local attributes.
    """

    def __init__(self, *, num_layers, emb_dim=1024, d_model=256, nhead=8,
                 num_token=64, levels=(8, 8, 8, 4, 4), num_knob=4,
                 dropout=0.1):
        super().__init__()
        self.levels = tuple(int(n) for n in levels)
        self.num_dimensions = len(levels)
        self.num_code = math.prod(levels)
        self.num_token = num_token
        self.num_knob = num_knob
        self.d_model = d_model
        self.cond_proj = nn.Sequential(nn.Linear(emb_dim, d_model), nn.GELU(),
                                       nn.LayerNorm(d_model))
        self.code_embeds = nn.ModuleList([nn.Embedding(n + 1, d_model)
                                         for n in self.levels])
        self.knob_proj = nn.Linear(num_knob, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_token, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model, nhead, 4 * d_model, dropout, activation="gelu",
            batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers)
        self.dimension_context = nn.Linear(d_model, d_model)
        self.dimension_cell = nn.GRUCell(d_model, d_model)
        self.code_heads = nn.ModuleList([nn.Linear(d_model, n) for n in levels])
        self.knob_head = nn.Linear(d_model, num_knob)
        self.register_buffer("bos", torch.tensor(self.levels, dtype=torch.long))

    @staticmethod
    def _causal_mask(n, device):
        return torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), 1)

    def _step_inputs(self, codes, knobs):
        tok = sum(embedding(codes[..., j])
                  for j, embedding in enumerate(self.code_embeds))
        tok = tok / math.sqrt(self.num_dimensions) + self.knob_proj(knobs)
        return tok + self.pos_embed[:, :tok.shape[1]]

    def _dimension_chain(self, h, targets):
        shape = h.shape[:-1]
        state = self.dimension_context(h).reshape(-1, self.d_model)
        logits = []
        for j, head in enumerate(self.code_heads):
            # Score coordinate j before updating the state with its value.
            logits.append(head(state).reshape(*shape, self.levels[j]))
            state = self.dimension_cell(
                self.code_embeds[j](targets[..., j]).reshape(-1, self.d_model), state)
        return logits, state.reshape(*shape, self.d_model)

    def forward(self, emb, codes, knobs):
        if codes.ndim != 3 or codes.shape[-1] != self.num_dimensions:
            raise ValueError("codes must have shape [batch, slots, dimensions]")
        batch, length, _ = codes.shape
        if not 1 <= length <= self.num_token:
            raise ValueError("Invalid slot count")
        if knobs.shape != (batch, length, self.num_knob):
            raise ValueError("knobs must match batch and slot dimensions")
        bos = self.bos.view(1, 1, -1).expand(batch, 1, -1)
        in_codes = torch.cat([bos, codes[:, :-1]], 1)
        in_knobs = torch.cat([knobs.new_zeros(batch, 1, self.num_knob),
                              knobs[:, :-1]], 1)
        tgt = self._step_inputs(in_codes, in_knobs)
        h = self.decoder(tgt, self.cond_proj(emb).unsqueeze(1),
                         tgt_mask=self._causal_mask(length, emb.device))
        logits, final_state = self._dimension_chain(h, targets=codes)
        return logits, self.knob_head(final_state)
