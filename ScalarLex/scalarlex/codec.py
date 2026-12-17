"""Grouped scalar codec for complementary local temporal views."""
from __future__ import annotations

import torch
from torch import nn

from .models import FiniteScalarQuantizer


LEVELS = (8, 8, 8, 4, 4)
GROUPS = ((0, 2), (2, 4), (4, 5))


class RepresentationBottleneck(nn.Module):
    """Map trend, fluctuation and transient views to a single scalar tuple."""

    def __init__(self, levels=LEVELS, hidden=64, segment_length=32, latent_dim=8):
        super().__init__()
        if len(levels) != GROUPS[-1][1]:
            raise ValueError("Expected five scalar coordinates")
        self.levels = tuple(int(n) for n in levels)
        self.hidden = int(hidden)
        self.segment_length = int(segment_length)
        self.latent_dim = int(latent_dim)
        self.backbone = nn.Sequential(nn.Linear(segment_length, hidden), nn.GELU())
        self.heads = nn.ModuleList(nn.Linear(hidden, end-start) for start, end in GROUPS)
        self.decoder = nn.Sequential(nn.Linear(5, hidden), nn.GELU(),
                                     nn.Linear(hidden, latent_dim))
        self.quantizers = nn.ModuleList(
            FiniteScalarQuantizer(self.levels[start:end]) for start, end in GROUPS
        )

    def forward(self, full, views):
        if full.shape[-1] != self.segment_length:
            raise ValueError("Wrong local segment length")
        if views.shape != (*full.shape[:-1], 3, self.segment_length):
            raise ValueError("Three-view encoding needs [...,3,segment_length] views")
        parts = [quantizer(head(self.backbone(views[..., j, :])))
                 for j, (head, quantizer) in enumerate(zip(self.heads, self.quantizers))]
        result = {key: torch.cat([part[key] for part in parts], -1)
                  for key in ("q", "ids", "coordinates")}
        return {"z": self.decoder(result["q"]), **result}

    def decode_ids(self, ids):
        """Map IDs to normalized local latents; this is not the waveform decoder."""
        q = torch.cat([quantizer.ids_to_coordinates(ids[..., start:end])
                       for quantizer, (start, end) in zip(self.quantizers, GROUPS)], -1)
        return self.decoder(q)
