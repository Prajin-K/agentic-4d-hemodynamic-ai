"""Circular Fourier temporal embedding for cardiovascular pulsatility.

Enforces exact C^inf periodicity across the cardiac cycle duration T:
    phi(t) = [sin(2*pi*k*t / T), cos(2*pi*k*t / T)] for k = 1, ..., K
Guarantees continuous smooth transitions between end-diastole and next-cycle onset.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class CircularFourierTimeEmbedding(nn.Module):
    """Circular Fourier embedding layer for periodic temporal input in PINNs.

    Transforms scalar time t into a multi-frequency harmonic coordinate representation:
        [sin(omega_1 * t), cos(omega_1 * t), ..., sin(omega_K * t), cos(omega_K * t)]
    where omega_k = 2 * pi * k / T_cardiac.

    Attributes:
        num_harmonics (int): Number of Fourier frequencies K (default 4).
        period (float): Cardiac cycle duration T in seconds (default 0.85s).
        include_raw_time (bool): Whether to append raw t to the embedding.
    """

    def __init__(
        self,
        num_harmonics: int = 4,
        period: float = 0.85,
        include_raw_time: bool = False,
    ):
        super().__init__()
        self.num_harmonics = num_harmonics
        self.period = float(period)
        self.include_raw_time = include_raw_time

        # Frequencies: omega_k = 2 * pi * k / T
        k_values = torch.arange(1, num_harmonics + 1, dtype=torch.float32)
        omegas = (2.0 * math.pi * k_values) / self.period
        self.register_buffer("omegas", omegas)

    @property
    def output_dim(self) -> int:
        """Total output dimension after temporal embedding."""
        base_dim = 2 * self.num_harmonics
        return base_dim + (1 if self.include_raw_time else 0)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embeds time tensor t of shape [B, 1] into periodic harmonic features.

        Args:
            t: Time tensor of shape [B, 1] or [B].

        Returns:
            features: Embedded tensor of shape [B, output_dim].
        """
        if t.ndim == 1:
            t = t.unsqueeze(-1)

        # t shape: [B, 1], omegas shape: [1, K] -> product shape: [B, K]
        phases = t * self.omegas.unsqueeze(0)

        sin_features = torch.sin(phases)
        cos_features = torch.cos(phases)

        # Interleave [sin(w1*t), cos(w1*t), sin(w2*t), cos(w2*t), ...]
        features = torch.cat([sin_features, cos_features], dim=-1)

        if self.include_raw_time:
            features = torch.cat([features, t], dim=-1)

        return features
