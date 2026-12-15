"""Counterfactual explanation of PatchCore in audio: every anomalous patch of the clip is replaced by the audio of the normal patch that
PatchCore compared it with (its nearest neighbour in the memory bank).

PatchCore keeps only the features of the patches it remembers, not where they come from: the provenance of every memory entry
(training clip, time patch, band) is recovered by embedding the training clips again in order and finding, for every entry, the
training patch it is a copy of (the coreset keeps exact copies). A BEATs patch is 16 filterbank frames x 16 mel bins (160 ms x
16 bands); the region of the STFT under it is replaced by the same region of the source clip, aligned in time, brought to the level
of the clip, with soft edges so that neighbouring patches cross-fade.

Two sources: ``train`` (the patch of the training clip that PatchCore remembers) and ``self`` (the normal patch of the same clip whose
features are closest to that memory entry: the same recording, so no change of microphone or level). ``random`` places the same
number of replacements on random patches, a control for the choice of the patches.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import anomaly_removal as ar

PATCH = 16  # BEATs: 16 filterbank frames x 16 mel bins per patch


@torch.no_grad()
def patch_scores(model, waveforms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The patch scores as PatchCore computes them (distance to the nearest memory entry, standardised by band when it is), the index
    of that entry and the patch features: ``(B, H, W)``, ``(B, H, W)``, ``(B, C, H, W)``."""
    if getattr(model, "domain_calibration", False) or getattr(model, "patch_reweighting", False):
        raise ValueError("the counterfactual supports PatchCore without domain calibration and re-weighting")
    embedding = model.embed(waveforms.float())
    model.memory_bank = model.memory_bank.to(embedding.device)
    scores, locations = model._patch_scores(embedding)
    if model.score_mean.numel():
        from moviad.models.audio.components.band_scores import standardize_by_band

        scores = standardize_by_band(scores, model.score_mean, model.score_std)
    return scores.cpu(), locations.cpu(), embedding


@torch.no_grad()
def build_provenance(model, clips: torch.Tensor, batch: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """For every memory entry, the training patch it was taken from: ``(entries, 3)`` = (clip, time patch, band), and the distance to
    it (0 for an exact copy). ``clips`` must be the training clips."""
    bank = model.memory_bank
    entries = bank.shape[0]
    best = torch.full((entries,), float("inf"))
    provenance = torch.zeros(entries, 3, dtype=torch.long)
    sizes = model.band_bank_sizes.tolist() if model.band_bank_sizes.numel() else None
    offsets = [sum(sizes[:b]) for b in range(len(sizes) + 1)] if sizes else None
    for start in range(0, clips.shape[0], batch):
        embedding = model.embed(clips[start:start + batch].float())  # (B, C, H, W)
        b, c, h, w = embedding.shape
        bank = bank.to(embedding.device)
        groups = [(band, offsets[band], offsets[band + 1]) for band in range(w)] if offsets else [(None, 0, entries)]
        for band, low, high in groups:
            if band is None:
                queries = embedding.permute(0, 2, 3, 1).reshape(-1, c)  # row = (clip * H + h) * W + band
            else:
                queries = embedding[:, :, :, band].permute(0, 2, 1).reshape(-1, c)  # row = clip * H + h
            for chunk in range(low, high, 4096):
                stop = min(high, chunk + 4096)
                distance, index = torch.cdist(bank[chunk:stop], queries, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1)  # exact: copies give 0
                distance, index = distance.cpu(), index.cpu()
                better = distance < best[chunk:stop]
                if band is None:
                    clip, rest = index // (h * w), index % (h * w)
                    found = torch.stack([start + clip, rest // w, rest % w], dim=1)
                else:
                    found = torch.stack([start + index // h, index % h, torch.full_like(index, band)], dim=1)
                best[chunk:stop] = torch.where(better, distance, best[chunk:stop])
                provenance[chunk:stop] = torch.where(better[:, None], found, provenance[chunk:stop])
    return provenance, best


def load_or_build_provenance(model, clips: torch.Tensor, folder: Path | None, meta: dict, stem: str = "patchcore", log=print) -> torch.Tensor:
    """The provenance saved in ``folder`` if it belongs to the same model and training clips, otherwise built (and saved)."""
    meta = {**meta, "entries": int(model.memory_bank.shape[0]), "version": 1}
    weights, description = (None, None) if folder is None else (Path(folder) / f"{stem}_provenance.pt", Path(folder) / f"{stem}_provenance.json")
    if weights is not None and weights.exists() and description.exists() and json.loads(description.read_text(encoding="utf-8")) == json.loads(json.dumps(meta)):
        if log is not None:
            log(f"counterfactual: provenance loaded from {folder}")
        return torch.load(weights, map_location="cpu", weights_only=True)
    provenance, distance = build_provenance(model, clips)
    if log is not None:
        log(f"counterfactual: provenance of {provenance.shape[0]} memory entries, largest distance to its source {float(distance.max()):.2e}")
    if weights is not None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        torch.save(provenance, weights)
        description.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return provenance


class PatchCoreCounterfactual:
    """Replaces the anomalous patches of a clip with the audio of the normal patches PatchCore compared them with."""

    def __init__(self, model, clips: torch.Tensor, provenance: torch.Tensor, crossfade: int = 5, seed: int = 0):
        self.model, self.clips, self.provenance = model, clips, provenance
        self.crossfade, self.seed = crossfade, seed
        self.taus: dict[float, float] = {}
        self._spectra: dict[int, torch.Tensor] = {}
        self._masks: dict[tuple, torch.Tensor] = {}

    def fit_thresholds(self, normal_clips: list[torch.Tensor], quantiles: tuple[float, ...] = (0.95, 0.99), batch: int = 8) -> dict[float, float]:
        """The patch-score thresholds: quantiles of the patch scores of normal clips."""
        scores = [patch_scores(self.model, torch.stack(normal_clips[i:i + batch]))[0].reshape(-1) for i in range(0, len(normal_clips), batch)]
        pooled = torch.cat(scores).numpy()
        self.taus = {q: float(np.quantile(pooled, q)) for q in quantiles}
        return self.taus

    def _source(self, index: int) -> torch.Tensor:
        if index not in self._spectra:
            if len(self._spectra) > 256:
                self._spectra.clear()
            self._spectra[index] = ar._stft(self.clips[index].float())[0]
        return self._spectra[index]

    def _patch_mask(self, h: int, w: int, frames: int, stft_frames: int) -> torch.Tensor:
        key = (h, w, frames, stft_frames)
        if key not in self._masks:
            rect = torch.zeros(frames, ar.MEL_BINS)
            rect[h * PATCH:(h + 1) * PATCH, w * PATCH:(w + 1) * PATCH] = 1.0
            if self.crossfade > 1:
                rect = F.avg_pool2d(rect[None, None], self.crossfade, stride=1, padding=self.crossfade // 2, count_include_pad=False)[0, 0]
            self._masks[key] = ar.to_stft_grid(rect, stft_frames)
        return self._masks[key]

    def replace(self, waveform: torch.Tensor, tau: float, source: str = "train", iterations: int = 1,
                random_patches: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """The clip with its patches above ``tau`` replaced (``iterations`` rounds, each looking at the clip again), and the union of
        the replaced regions on the STFT grid."""
        current = waveform.float()
        union = torch.zeros(ar.N_FFT // 2 + 1, ar.stft_frames(waveform.shape[0]))
        for _ in range(iterations):
            scores, locations, embedding = patch_scores(self.model, current[None])
            scores, locations, embedding = scores[0], locations[0], embedding[0]
            chosen = (scores > tau).nonzero().tolist()
            if not chosen:
                break
            if random_patches:
                rng = np.random.default_rng(self.seed)
                every = [(h, w) for h in range(scores.shape[0]) for w in range(scores.shape[1])]
                chosen = [every[i] for i in rng.choice(len(every), size=len(chosen), replace=False)]
            current, mask = self._paste(current, scores, locations, embedding, chosen, tau, source)
            union = torch.maximum(union, mask)
        return current, union

    def _paste(self, waveform, scores, locations, embedding, chosen, tau, source):
        spectrum, window = ar._stft(waveform)
        freq, stft_frames = spectrum.shape
        from moviad.utilities.audio.beats_feature_extractor import BEATsFeatureExtractor

        frames = BEATsFeatureExtractor.fbank_shape(waveform.shape[0])[0]
        masks = [self._patch_mask(h, w, frames, stft_frames) for h, w in chosen]
        coverage = torch.stack(masks).sum(dim=0)
        free = coverage < 0.5
        magnitude = spectrum.abs()
        numerator = torch.zeros_like(spectrum)
        bank = self.model.memory_bank
        for (h, w), mask in zip(chosen, masks):
            entry = int(locations[h, w])
            clip, h_source, _ = self.provenance[entry].tolist()
            source_spectrum = self._source(clip)
            if source == "self":
                normal = (scores[:, w] <= tau).nonzero().flatten()
                if len(normal):
                    target = bank[entry].to(embedding.device)
                    distance = torch.linalg.vector_norm(embedding[:, normal, w] - target[:, None], dim=0)
                    h_source = int(normal[int(distance.argmin())])
                    source_spectrum = spectrum
            rows = mask.sum(dim=1) > 0
            shifted = torch.roll(source_spectrum, shifts=(h - h_source) * PATCH, dims=1)
            # the level of the band in the clip (where nothing is replaced) over its level in the source
            gain = 1.0
            if source_spectrum is not spectrum:
                here = magnitude[rows][free[rows]]
                there = source_spectrum.abs()[rows]
                if here.numel() < 50:
                    here = magnitude[free] if int(free.sum()) >= 50 else magnitude
                    there = source_spectrum.abs()
                gain = float(here.median() / there.median().clamp_min(1e-8))
            numerator = numerator + mask * shifted * gain
        weight = coverage.clamp_min(1e-6)
        blend = coverage.clamp(max=1.0)
        filled = spectrum * (1 - blend) + (numerator / weight) * blend
        cleaned = torch.istft(filled, ar.N_FFT, hop_length=ar.HOP, win_length=ar.WIN_LENGTH, window=window, center=True, length=waveform.shape[0])
        return cleaned, blend
