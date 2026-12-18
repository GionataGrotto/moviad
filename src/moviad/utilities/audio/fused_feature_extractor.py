"""Feature maps of two audio backbones on one grid, to give a feature-based detector (PatchCore) both at once.

The first backbone sets the grid (BEATs: time patches x 8 frequency bands, at 16 kHz); the maps of the second one (Cnn14) are
average-pooled onto it, so every patch of the fused map carries the features of both networks for the same stretch of time
and band of frequency. The channels of the two networks are concatenated; ``block_sizes`` gives how many channels come from
each, so that the detector can weigh them (``PatchCore(block_balance=True)`` scales every block to the same total variance).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FusedFeatureExtractor(nn.Module):
    """Waveforms ``[B, T]`` at ``sample_rate`` -> the maps of ``primary`` and those of ``secondary`` pooled onto the same grid.

    Args:
        primary: extractor whose grid is kept (e.g. ``BEATsFeatureExtractor``); it receives the waveforms as they are.
        secondary: extractor whose maps are pooled onto that grid (e.g. ``AudioFeatureExtractor("Cnn14", ...)``).
        sample_rate: rate of the input waveforms (the one of ``primary``).
        secondary_sample_rate: rate ``secondary`` expects; the waveforms are resampled to it when it differs.
    """

    quantized = False

    def __init__(self, primary: nn.Module, secondary: nn.Module, sample_rate: int, secondary_sample_rate: int):
        super().__init__()
        self.primary, self.secondary = primary, secondary
        self.sample_rate, self.secondary_sample_rate = int(sample_rate), int(secondary_sample_rate)
        self.block_sizes: list[int] = []
        self.spec_shape = None
        self.device = getattr(primary, "device", torch.device("cpu"))

    def to(self, device):
        self.device = torch.device(device)
        self.primary.to(self.device)
        self.secondary.to(self.device)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        self.primary.train(mode)
        self.secondary.train(mode)
        return self

    def _resample(self, waveforms: torch.Tensor) -> torch.Tensor:
        if self.secondary_sample_rate == self.sample_rate:
            return waveforms
        import torchaudio.functional as AF

        return AF.resample(waveforms, self.sample_rate, self.secondary_sample_rate)

    def forward(self, waveforms: torch.Tensor) -> list[torch.Tensor]:
        waveforms = waveforms.to(self.device)
        if waveforms.dim() == 3 and waveforms.shape[1] == 1:
            waveforms = waveforms.squeeze(1)
        first = list(self.primary(waveforms))
        height, width = first[0].shape[-2:]
        second = [F.adaptive_avg_pool2d(m.to(self.device), (height, width)) for m in self.secondary(self._resample(waveforms))]
        self.block_sizes = [sum(m.shape[1] for m in first), sum(m.shape[1] for m in second)]
        self.spec_shape = getattr(self.primary, "spec_shape", None)
        return first + second
