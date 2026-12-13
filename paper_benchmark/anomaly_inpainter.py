"""A spectrogram inpainter trained on the normal clips of one background: it predicts the log magnitude of the masked cells of a
spectrogram from the cells around them.

It replaces the filling of ``anomaly_removal`` (copying frames of the same clip), which breaks down when the background changes in
time or the anomaly is long. Trained with random masks (time bands, partial bands and blocks) on the normal training clips of the
background, so it learns what that background looks like; the mask that is filled at test time comes from the anomaly map of the
model, never from the truth. The log magnitude is normalised by the mean of the visible cells, so the level of the clip does not
matter.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-5


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(min(8, c_out), c_out), nn.GELU(),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(min(8, c_out), c_out), nn.GELU())


class InpaintNet(nn.Module):
    """A small U-Net: input (masked normalised log magnitude, mask), output the normalised log magnitude of every cell."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.channels = tuple(channels)
        self.downs = nn.ModuleList()
        previous = 2
        for c in channels:
            self.downs.append(_block(previous, c))
            previous = c
        self.ups = nn.ModuleList(_block(channels[i + 1] + channels[i], channels[i]) for i in reversed(range(len(channels) - 1)))
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips, h = [], x
        for i, block in enumerate(self.downs):
            h = block(h)
            if i < len(self.downs) - 1:
                skips.append(h)
                h = F.max_pool2d(h, 2)
        for block, skip in zip(self.ups, reversed(skips)):
            h = block(torch.cat([F.interpolate(h, size=skip.shape[-2:], mode="nearest"), skip], dim=1))
        return self.head(h)


def random_mask(freq: int, frames: int, rng: np.random.Generator, max_coverage: float = 0.8) -> torch.Tensor:
    """A training mask ``(freq, frames)``: 1 to 3 shapes among full-band time stretches (an event over all frequencies), time stretches
    on a band, and blocks, 0.1 to 2.5 s long (10 ms frames)."""
    mask = np.zeros((freq, frames), dtype=np.float32)
    for _ in range(int(rng.integers(1, 4))):
        width = int(rng.integers(10, min(250, frames) + 1))
        start = int(rng.integers(0, frames - width + 1))
        kind = rng.integers(3)
        if kind == 0:
            low, high = 0, freq
        else:
            height = int(rng.integers(freq // 8, freq + 1)) if kind == 1 else int(rng.integers(8, freq // 2 + 1))
            low = int(rng.integers(0, freq - height + 1))
            high = low + height
        mask[low:high, start:start + width] = 1.0
        if mask.mean() > max_coverage:
            break
    return torch.from_numpy(mask)


def _normalise(log_magnitude: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The log magnitude minus the mean of its visible cells (per clip), and that mean ``(B, 1, 1)``."""
    visible = 1 - mask
    mean = (log_magnitude * visible).sum(dim=(-2, -1), keepdim=True) / visible.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    return log_magnitude - mean, mean


class Inpainter:
    """A trained :class:`InpaintNet` with what it needs to be used."""

    def __init__(self, net: InpaintNet, device: torch.device):
        self.net, self.device = net.to(device).eval(), device

    @torch.no_grad()
    def predict(self, log_magnitude: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The log magnitude ``(freq, frames)`` with the masked cells (mask > 0.5) predicted; the visible cells are returned as they are."""
        hard = (mask > 0.5).float().to(self.device)
        x = log_magnitude.float().to(self.device)
        normalised, mean = _normalise(x[None], hard[None])
        out = self.net(torch.stack([normalised * (1 - hard[None]), hard[None]], dim=1))[:, 0] + mean
        return (x * (1 - hard) + out[0] * hard).cpu()


def train_inpainter(log_magnitudes: torch.Tensor, device: torch.device, steps: int = 3000, batch: int = 16, lr: float = 2e-3, seed: int = 0,
                    channels: tuple[int, ...] = (32, 64, 128, 256), log=print) -> Inpainter:
    """Train on the log magnitudes ``(clips, freq, frames)`` of normal clips: random masks, a random level (+-13 dB) per clip, L1 loss on
    the masked cells (and a tenth of it on all the cells)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = InpaintNet(channels).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=max(steps, 1), pct_start=0.1)
    count, freq, frames = log_magnitudes.shape
    net.train()
    for step in range(steps):
        index = torch.from_numpy(rng.integers(0, count, size=batch))
        x = log_magnitudes[index].float().to(device) + torch.from_numpy(rng.uniform(-1.5, 1.5, size=(batch, 1, 1))).float().to(device)
        mask = torch.stack([random_mask(freq, frames, rng) for _ in range(batch)]).to(device)
        target, mean = _normalise(x, mask)
        prediction = net(torch.stack([target * (1 - mask), mask], dim=1))[:, 0]
        error = (prediction - target).abs()
        loss = (error * mask).sum() / mask.sum().clamp_min(1.0) + 0.1 * error.mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        if log is not None and (step + 1) % max(1, steps // 10) == 0:
            log(f"inpainter: step {step + 1}/{steps}, loss {float(loss):.3f}")
    return Inpainter(net, device)


def load_or_train(log_magnitudes: torch.Tensor, device: torch.device, folder: Path | None, meta: dict, steps: int, retrain: bool = False,
                  log=print, channels: tuple[int, ...] = (32, 64, 128, 256)) -> Inpainter:
    """The inpainter saved in ``folder`` if it was trained with the same settings (``meta``), otherwise a new one (saved there)."""
    meta = {**meta, "model": "inpainter", "steps": int(steps), "channels": list(channels), "version": 1}
    if folder is not None and not retrain:
        weights, description = Path(folder) / "inpainter.pt", Path(folder) / "inpainter.json"
        if weights.exists() and description.exists() and json.loads(description.read_text(encoding="utf-8")) == json.loads(json.dumps(meta)):
            net = InpaintNet(channels)
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            if log is not None:
                log(f"inpainter: loaded from {folder}")
            return Inpainter(net, device)
    inpainter = train_inpainter(log_magnitudes, device, steps=steps, channels=channels, log=log)
    if folder is not None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in inpainter.net.state_dict().items()}, Path(folder) / "inpainter.pt")
        (Path(folder) / "inpainter.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        if log is not None:
            log(f"inpainter: saved in {folder}")
    return inpainter
