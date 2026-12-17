"""Deterministic, recurrence-aware local views used by the ScalarLex codec."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor
import torch.nn.functional as F


def _odd_kernel(kernel: int, length: int) -> int:
    kernel = max(1, min(int(kernel), int(length)))
    if kernel % 2 == 0:
        kernel = max(1, kernel - 1)
    return kernel


def smooth_1d(x: Tensor, kernel: int) -> Tensor:
    """Edge-padded moving average over the last dimension."""

    if x.ndim < 2:
        raise ValueError(f"expected at least 2 dimensions, got {tuple(x.shape)}")
    kernel = _odd_kernel(kernel, x.shape[-1])
    if kernel == 1:
        return x
    shape = x.shape
    flat = x.reshape(-1, 1, shape[-1])
    pad = kernel // 2
    flat = F.pad(flat, (pad, pad), mode="replicate")
    weight = torch.ones(1, 1, kernel, device=x.device, dtype=x.dtype) / kernel
    return F.conv1d(flat, weight).reshape(shape)


def standardize_shape(x: Tensor, eps: float = 1e-5) -> Tensor:
    return (x - x.mean(dim=-1, keepdim=True)) / (
        x.std(dim=-1, keepdim=True, unbiased=False) + eps
    )


@dataclass
class SemanticViews:
    skeleton: Tensor
    rhythm: Tensor
    event: Tensor
    event_mask: Tensor
    full: Tensor

    def as_tuple(self) -> Tuple[Tensor, Tensor, Tensor]:
        return self.skeleton, self.rhythm, self.event


def recurrence_aware_views(
    local_shape: Tensor,
    *,
    skeleton_kernel: int = 17,
    periodic_bins: int = 3,
    concentration_threshold: float = 0.25,
    concentration_temperature: float = 0.08,
    event_threshold: float = 2.5,
    event_temperature: float = 0.2,
) -> SemanticViews:
    """Separate repeated oscillations before detecting sparse transients."""

    full = standardize_shape(local_shape)
    skeleton = smooth_1d(full, skeleton_kernel)
    residual = full - skeleton
    spectrum = torch.fft.rfft(residual, dim=-1)
    power = spectrum.abs().square()
    power = power.clone()
    power[..., 0] = 0.0
    available = max(power.shape[-1] - 1, 0)
    count = min(max(int(periodic_bins), 0), available)
    spectral_mask = torch.zeros_like(power)
    if count:
        indices = power[..., 1:].topk(count, dim=-1).indices + 1
        spectral_mask.scatter_(-1, indices, 1.0)
    concentration = (power * spectral_mask).sum(-1, keepdim=True) / power.sum(
        -1, keepdim=True
    ).clamp_min(1e-8)
    recurrence_gate = torch.sigmoid(
        (concentration - concentration_threshold) / concentration_temperature
    )
    periodic = torch.fft.irfft(
        spectrum * spectral_mask, n=full.shape[-1], dim=-1
    ) * recurrence_gate

    transient = residual - periodic
    median = transient.median(dim=-1, keepdim=True).values
    mad = (transient - median).abs().median(dim=-1, keepdim=True).values.clamp_min(1e-3)
    event_mask = torch.sigmoid(
        (transient.abs() - event_threshold * mad)
        / (event_temperature * mad + 1e-4)
    )
    event = event_mask * transient
    rhythm = full - skeleton - event
    return SemanticViews(skeleton, rhythm, event, event_mask, full)
