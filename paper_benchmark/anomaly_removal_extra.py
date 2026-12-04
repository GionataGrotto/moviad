"""Numerical pieces of the anomaly removal experiment that do not depend on a model: calibration of the maps, localisation by region,
damage to the background, and the normal dictionary (NMF) of the ``nne`` filling.

Kept apart from ``anomaly_removal`` so that they can be tested and reused alone.
"""

from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------------------------------------- calibrated maps
def band_quantile_table(maps: list[np.ndarray], points: int = 101) -> np.ndarray:
    """The quantiles ``(points, bins)`` of the pixels of the maps of normal clips, one column per frequency band.

    A pixel of a map is high or low depending on the band it is in: the table says, band by band, what is usual for a normal clip."""
    stack = np.concatenate([np.asarray(m) for m in maps], axis=0)  # (clips * frames, bins)
    return np.quantile(stack, np.linspace(0.0, 1.0, points), axis=0)


def calibrate_map(anomaly_map: np.ndarray, table: np.ndarray) -> np.ndarray:
    """A map ``(frames, bins)`` as the p-value-like rank of each pixel among the normal pixels of its band: 0.99 = higher than 99% of
    them. Comparable between bands, between clips and between models."""
    grid = np.linspace(0.0, 1.0, table.shape[0])
    out = np.empty(anomaly_map.shape, dtype=np.float64)
    for band in range(anomaly_map.shape[1]):
        out[:, band] = np.interp(anomaly_map[:, band], table[:, band], grid)
    return out


def soft_gain(calibrated: np.ndarray, low: float = 0.90, high: float = 0.99) -> np.ndarray:
    """The mask of a calibrated map as a gradual gain: 0 below ``low``, 1 above ``high``, linear in between (no dilation, no blur)."""
    return np.clip((calibrated - low) / (high - low), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------- localisation
def aupro(anomaly_map: np.ndarray, truth: np.ndarray, max_fpr: float = 0.3, steps: int = 200) -> float:
    """Area under the per-region overlap curve (PRO) against the false positive rate, up to ``max_fpr``, normalised to 1.

    Every connected region of the truth counts the same, whatever its size: a short event weighs as much as a long one."""
    from scipy import ndimage

    truth = np.asarray(truth).astype(bool)
    regions, count = ndimage.label(truth)
    if count == 0 or truth.all():
        return float("nan")
    normal = ~truth
    thresholds = np.unique(np.quantile(anomaly_map, np.linspace(0.0, 1.0, steps)))[::-1]  # from the highest: nothing flagged
    fpr, pro = [0.0], [0.0]
    for tau in thresholds:
        flagged = anomaly_map > tau
        fpr.append(float((flagged & normal).sum() / normal.sum()))
        pro.append(float(np.mean([(flagged & (regions == r)).sum() / (regions == r).sum() for r in range(1, count + 1)])))
    fpr, pro = np.asarray(fpr), np.asarray(pro)
    keep = fpr <= max_fpr
    if keep.sum() < 2:
        return 0.0
    fpr, pro = fpr[keep], pro[keep]
    if fpr[-1] < max_fpr:  # the curve stops before max_fpr: it stays where it is
        fpr, pro = np.append(fpr, max_fpr), np.append(pro, pro[-1])
    return float(np.sum((fpr[1:] - fpr[:-1]) * (pro[1:] + pro[:-1]) / 2) / max_fpr)


# ---------------------------------------------------------------------------------------------- damage to the background
def damage_metrics(cleaned: torch.Tensor, reference: torch.Tensor, zone: torch.Tensor, floor_db: float = -60.0, min_cells: int = 5) -> dict[str, float]:
    """How much the background changed, in the two regions of the true mask, from the STFT magnitudes ``(freq, frames)``.

    ``outside_lsd_db``: mean absolute difference in dB, cell by cell, outside ``zone`` (the true anomaly region, bool): where nothing
    should have changed, so 0 is perfect. ``inside_band_db``: inside ``zone`` the cells cannot be compared one by one (a filling is
    plausible but not identical), so the mean level per frequency band is compared instead (mean absolute difference over the bands)."""
    eps = 1e-8
    cleaned_db = 20 * torch.log10(cleaned.double() + eps)
    reference_db = 20 * torch.log10(reference.double() + eps)
    loud = reference.double() > reference.double().max() * 10 ** (floor_db / 20)
    zone = zone.bool()
    outside = (~zone) & loud
    lsd = float((cleaned_db - reference_db).abs()[outside].mean()) if bool(outside.any()) else float("nan")
    inside = zone & loud
    bands = inside.sum(dim=1) >= min_cells
    if bool(bands.any()):
        count = inside.sum(dim=1).clamp_min(1)
        shift = ((cleaned_db - reference_db) * inside).sum(dim=1) / count
        band = float(shift[bands].abs().mean())
    else:
        band = float("nan")
    return {"outside_lsd_db": lsd, "inside_band_db": band}


# ---------------------------------------------------------------------------------------------- the normal dictionary
def learn_dictionary(magnitude: torch.Tensor, rank: int = 32, iterations: int = 100, seed: int = 0, max_frames: int = 4000) -> torch.Tensor:
    """A non-negative dictionary ``W`` ``(freq, rank)`` of the spectral shapes of normal clips (magnitude ``(freq, frames)``), by the
    multiplicative updates of NMF. Its columns have unit sum."""
    generator = torch.Generator().manual_seed(seed)
    v = magnitude.double()
    if v.shape[1] > max_frames:
        v = v[:, torch.randperm(v.shape[1], generator=generator)[:max_frames]]
    scale = float((v.mean() / rank).sqrt())
    w = torch.rand(v.shape[0], rank, generator=generator, dtype=torch.double) * scale + 1e-3
    h = torch.rand(rank, v.shape[1], generator=generator, dtype=torch.double) * scale + 1e-3
    for _ in range(iterations):
        h = h * (w.T @ v) / (w.T @ (w @ h) + 1e-9)
        w = w * (v @ h.T) / (w @ (h @ h.T) + 1e-9)
    return (w / w.sum(dim=0, keepdim=True).clamp_min(1e-12)).float()


def fit_activations(dictionary: torch.Tensor, magnitude: torch.Tensor, weight: torch.Tensor, iterations: int = 60) -> torch.Tensor:
    """The activations ``H`` ``(rank, frames)`` that make ``W H`` close to the magnitude where ``weight`` is large (the cells believed
    to be background): the masked cells do not take part in the fit."""
    w, v, m = dictionary.double(), magnitude.double() + 1e-6, weight.double()
    h = torch.full((w.shape[1], v.shape[1]), float(v.mean()) + 1e-3, dtype=torch.double)
    for _ in range(iterations):
        h = h * (w.T @ (m * v)) / (w.T @ (m * (w @ h)) + 1e-9)
    return h.float()
