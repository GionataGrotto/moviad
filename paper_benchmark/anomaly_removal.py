"""Does the model localise the anomaly where it really is? Remove it, score the result again and listen to it (EnvMix, BEATs).

For a few anomalous EnvMix test clips of different backgrounds, SNR levels and anomaly classes, the anomaly map of PatchCore (memory
1% of the patches) and of Dinomaly (both on BEATs) becomes a time-frequency mask; the masked region of the spectrogram is replaced by a
background estimate (the median magnitude of the same frequency in the frames that are not masked, never louder than the original),
the original phase is kept and the waveform is rebuilt. Then, for every clip and every mask (PatchCore, Dinomaly, and the ground-truth
mask as the best a mask can do):

* SI-SDR of the cleaned audio against the TRUE background (EnvMix keeps it) and the gain over the unprocessed clip;
* the anomaly score of PatchCore and of Dinomaly on the cleaned audio, as a percentile of the scores of the normal test clips: the
  mask of one model is judged by both models, because a model that scores audio cleaned with its own map is judged by construction;
* wav files (original, cleaned by each mask, true background, the anomaly) and a figure (spectrograms, maps, masks).

    python paper_benchmark/anomaly_removal.py --base-config paper_benchmark/config.beats_benchmark.json
    python paper_benchmark/anomaly_removal.py --base-config ... --combos siren:-6 street_music:0 --examples-per-combo 2
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import anomaly_removal_extra as extra

SAMPLE_RATE = 16000
N_FFT, WIN_LENGTH, HOP = 512, 400, 160  # the frames of the BEATs filterbank: 25 ms windows every 10 ms
MEL_BINS, MEL_LOW = 128, 20.0
DEFAULT_COMBOS = ("air_conditioner:0", "air_conditioner:-6", "engine_idling:-6", "engine_idling:0", "street_music:0", "street_music:6",
                  "children_playing:6", "children_playing:0", "siren:-6", "siren:0")
#: the files of an example, in the order to listen to them
AFTER_FILES = {"patchcore": "2_after_patchcore.wav", "dinomaly": "3_after_dinomaly.wav", "oracle": "4_after_oracle_mask.wav",
               "patchcore+fine": "7_after_patchcore_fine_mask.wav", "dinomaly+fine": "8_after_dinomaly_fine_mask.wav",
               "fused": "9_after_both_models_mask.wav", "patchcore+iter": "10_after_patchcore_iterative.wav",
               "dinomaly+iter": "11_after_dinomaly_iterative.wav", "audiosep": "12_after_audiosep.wav",
               "fused+iter": "13_after_both_iterative.wav", "fused+fine": "14_after_both_fine_mask.wav",
               "patchcore+tta": "15_after_patchcore_shift_average.wav", "dinomaly+tta": "16_after_dinomaly_shift_average.wav",
               "patchcore+occlusion": "17_after_patchcore_occlusion.wav", "dinomaly+occlusion": "18_after_dinomaly_occlusion.wav",
               "audiosep-bg": "19_after_audiosep_background.wav", "patchcore+cf": "20_after_patchcore_counterfactual.wav",
               "patchcore+cf-self": "21_after_patchcore_counterfactual_same_clip.wav"}
#: the methods of the blind listening test
BLIND_KEYS = ("patchcore", "dinomaly", "fused", "patchcore+iter", "fused+iter", "oracle", "patchcore+cf")
FILLS = ("cap", "replace", "sample", "nmf", "similar", "normal", "nne", "inpaint")
#: an error in dB is never reported below this: a clip left untouched has an error of -200 dB that would ruin every average
DB_FLOOR = -40.0
#: the optional families of methods of process_example
EXTRAS = ("adaptive", "fine", "fusion", "iterative", "shift", "occlusion", "random", "grid", "areas", "calibrated", "ceiling", "counterfactual")
#: the areas (share of the spectrogram) of the equal-area comparison
AREAS = (0.1, 0.2, 0.3, 0.4, 0.5)

README = """# Anomaly removal on EnvMix (BEATs): results to listen to and read

What was done: for every example (an EnvMix test clip: a background sound with an anomaly mixed in) the anomaly map of PatchCore (memory
1% of the patches) and of Dinomaly, both on BEATs, was turned into a time-frequency mask; the masked part of the spectrogram was filled
with an estimate of the background (median magnitude of the same frequency in the frames that are not masked), the original phase was
kept and the waveform was rebuilt. Every model is tried with several thresholds of its map (the 90th, 95th and 99th percentile of the
pixels of the normal test clips: `q0.9`, `q0.95`, `q0.99`), and with `area`: the threshold that gives a mask as big as the true one,
which separates how well the model localises from the choice of the threshold. The `oracle` mask is the ground-truth mask: the best a
mask can do, so it separates the limit of the removal method from the error of the models. Three ways of filling: `sample` (every masked cell takes the
value, with its phase, of a random unmasked frame at the same frequency: real background), `replace` (the masked cells get the
median background level) and `cap` (they are only lowered to it, never raised).

## Methods

Every method gets the same checks (the table columns below). `threshold` says which one:

* `q0.9`, `q0.95`, `q0.99`, `area`: a fixed threshold of the map, or the one that gives a mask as big as the true one.
* `rel0.5`: a threshold that follows the clip (halfway between the lowest and the highest value of its map).
* `q0.95+fine`: the mask of `q0.95` restricted to the cells of the STFT that really stick out of the background (3 dB above the median
  of their frequency): the map says where, the energy of the clip says what.
* `and`, `avg` (mask `fused`; the wav of `fused` is the `avg` one): the maps of the two models in units of their own thresholds, combined with the minimum (both must flag
  a pixel) or the mean.
* `q0.95x3`: remove, compute the map again, remove what is still flagged (at most 3 rounds, none if the clip already scores as normal).
* `audiosep` (only when it is installed): the source that AudioSep separates for the text of the anomaly class, subtracted from the clip.
* Fillings: `sample`, `replace`, `cap` and `nmf` (the magnitude of the masked cells is predicted by a low-rank model fitted on the rest
  of the clip, the phase is the one of `sample`).

More methods and checks:

* `tta`, `tta-area`: the map averaged over time shifts of the clip; `occlusion`, `occlusion-area`: the drop of the score when a block of
  the spectrogram is replaced with background. Their masks have the area of the main mask (no suffix) or of the true one (`-area`).
* mask `random`, `<model>-moved`: the main mask of a model moved to a wrong place. A method that does not beat it does not localise.
* mask `fused`: `wavg` (Dinomaly weighs double), `avg+fine`, `avgx3` (iterative), `avg-d1b1`... (widening and smoothing of the mask).
* Fillings `similar` (the unmasked frame of the clip that looks most like the surroundings) and `normal` (the same among normal
  training clips).
* `padim` is the judge: it scores the cleaned clips and never makes a mask, so its recovery does not favour any method.
* `report.md`: intervals, paired comparisons, breakdown by SNR, background and length of the anomaly, and the choice of the method on
  one half of the examples checked on the other half. `blind/` and `blind_key.csv`: the blind listening test.

Counterfactual of PatchCore (mask `patchcore-cf`, filling `counterfactual`): every patch that PatchCore finds anomalous (patch score
above the 95th or 99th percentile of the normal clips) is replaced by the audio of the normal patch it was compared with, its nearest
neighbour in the memory bank: `-train` takes it from the training clip it comes from (aligned in time, brought to the level of the
clip), `-self` from the normal patch of the same clip whose features are closest to it. `-x3` repeats the replacement three times,
`random patchcore-cf-...-moved` makes the same number of replacements on random patches. It is the answer of the model to "what should
have been there": the recovery of `patchcore` on these clips tells how faithful the counterfactual is to the model.

Filling `inpaint`: a small U-Net trained, for each background, on its normal training clips with random masks; it predicts the
magnitude of the masked cells from the cells around them (the phase is made consistent by Griffin-Lim). It is meant for what copying
frames of the clip (`sample`) does badly: backgrounds that change in time and long anomalies. The mask is still the one of the model.

Ceiling of the filling (`ceiling`): `q0.95+truefill`, `avg+truefill` and `truth+truefill` fill the same masks with the cells of the true
background (known in the test): the best any filling could do with those masks. `ceiling reference` replaces the whole clip by the true
background and must give a recovery of 1 (a check of the measure). If a mask with the true filling recovers much more than with `sample`,
the filling is the limit; if not, the limit is in the mask (the anomaly outside it) or in how the models score the clips.

From the review of the procedure:

* The area of a mask decides most of what it removes (half of the spectrogram masked removes 35-45 dB whatever the model): methods are
  compared at the same area. `top10` ... `top50` are the 10-50% of the pixels of a map (no dilation), `<model>-top20-moved` the same
  mask in a wrong place. `cal0.95` and `calsoft` use the map as the rank of each pixel among the normal pixels of its band, with no
  dilation (the dilation and the blur of the other masks are a post-processing that can raise a score without a better localisation).
* `outside lsd (dB)` is how much the background changed where the true mask is not (0 = nothing), `inside band (dB)` how far the level
  of each band is inside it. They need no model, so they favour none.
* `pctnorm_<model>`: where the score of the cleaned clip falls among normal clips that went through the same procedure (artefacts of the
  filling included), only for the main filling; `processed_normals.csv` has those scores and the report turns them into an AUROC.
* `nne` filling: a dictionary (NMF) of normal training frames; in the masked cells only the share it explains is kept, with the
  original phase (Wiener-like gain). It removes less of the background than the substitutions.
* `audiosep-class` uses the class of the anomaly (the label) and subtracts what it separates; `audiosep-bg` asks for "background noise"
  and keeps it, as AnomSep does with SAM-Audio.
* The judge `padim` shares BEATs with the two models: it is not independent of them. A judge on another backbone is not included.

`control error (dB)` is a check on the filling and the mask, not on the model: the same procedure is applied to the true background alone
(without the anomaly); it should leave it as it is, so the lower the better. Likewise `pct_<model>_control` in `metrics.csv` is where the
score of that clip falls after the procedure: if it rises, the procedure itself makes the clip look anomalous.

## Folders: `examples/<background>_snr<dB>_<anomaly class>_<clip>/`

| File | What it is |
|---|---|
| `1_before.wav` | the clip with the anomaly (the input) |
| `2_after_patchcore.wav` | the anomaly removed with the PatchCore mask (main threshold and filling) |
| `3_after_dinomaly.wav` | the anomaly removed with the Dinomaly mask (main threshold and filling) |
| `4_after_oracle_mask.wav` | the anomaly removed with the ground-truth mask (the best case) |
| `5_true_background.wav` | the background that is inside the clip (what a perfect removal would give) |
| `6_anomaly_only.wav` | the anomaly alone (what should disappear) |
| `7_` ... `12_after_*.wav` | the same for the fine mask, both models together, the iterative removal and AudioSep (when run) |
| `figure.png` | spectrograms: input, background, ground-truth mask, the two anomaly maps, the three cleaned clips |

All the files of one example share the same volume scale, so they can be compared by ear.

## Tables

* `metrics.csv`: one row per example, mask, threshold and filling, with every number.
* `summary.md`: the main threshold and filling, one row per example.
* `aggregate.md`: every mask, threshold and filling over the examples (medians of the dB columns, mean recovery).

How to read the columns:

* `anomaly removed (dB)`: how much the anomaly was attenuated (0 = untouched; 6 dB = half of its amplitude; 12 dB = a quarter).
* `background error (dB)`: how much the rest of the clip changed, relative to the background (lower = less damage).
* `mask area`: the share of the spectrogram that was masked.
* `pixel AUC`, `IoU`: how well the map (or its mask) overlaps the true anomaly.
* `recovery`: the share of the anomaly score that the removal took away, against the score of the true background (1 = the clip scores
  like the background, 0 = like the mixture). The models rate the background inside a clip as more anomalous than the normal test clips
  (it is quieter than they are used to), so `normal?` can stay `no` even for a perfect removal: recovery is the fairer reading.
* `score pct`: where the anomaly score of the clip falls among the scores of the normal test clips (0 = below all of them, 1 = above all
  of them). Before the removal it should be high, after it should be low. It is given for both detectors: a mask is judged by both
  models, because a model judging the audio cleaned with its own map would be judged by construction. `normal?`: the score is below the
  95th percentile of the normal clips (the clip would be called normal).

## How to read it

* Where `oracle` removes the anomaly and the model masks do not, the localisation of the model is the limit; `area` tells if it is the
  threshold (the `area` mask removes much more than the thresholded ones) or the position of the map (it does not either).
* Where the oracle is also poor, the limit is the method of removal (a sound that overlaps the background in frequency cannot be taken
  away without taking some background with it).
* The maps are coarse (patches of about 160 ms x 16 mel bands): a short event may be below what they resolve.
* The background and the anomaly that EnvMix stores do not have the level they have inside the clip (the stored background is off by a
  constant factor, and a mixture that would clip is divided by its peak while the stored anomaly is not): both are rescaled here by
  fitting the clip as their combination.
"""


# ---------------------------------------------------------------------------------------------- pure signal functions
def _mel(freq_hz: torch.Tensor) -> torch.Tensor:
    return 1127.0 * torch.log(1.0 + freq_hz / 700.0)


def to_stft_grid(mask_fbank: torch.Tensor, n_stft_frames: int) -> torch.Tensor:
    """A ``(frames, 128)`` map of the BEATs filterbank on the ``(n_fft/2 + 1, n_stft_frames)`` grid of the STFT (bilinear).

    The filterbank bins are equally spaced on the Kaldi mel scale between 20 Hz and Nyquist; the frame ``i`` covers the samples
    ``[160 i, 160 i + 400)``, so its centre is the centre of the (centred) STFT frame ``i + 1.25``.
    """
    frames = mask_fbank.shape[0]
    freqs = torch.arange(N_FFT // 2 + 1, dtype=torch.float32) * SAMPLE_RATE / N_FFT
    mel_low, mel_high = _mel(torch.tensor(MEL_LOW)), _mel(torch.tensor(SAMPLE_RATE / 2))
    delta = (mel_high - mel_low) / (MEL_BINS + 1)
    f_index = ((_mel(freqs) - mel_low) / delta - 1.0).clamp(0, MEL_BINS - 1)
    t_index = ((torch.arange(n_stft_frames, dtype=torch.float32) * HOP - WIN_LENGTH / 2) / HOP).clamp(0, frames - 1)
    t0, f0 = t_index.floor().long(), f_index.floor().long()
    t1, f1 = (t0 + 1).clamp(max=frames - 1), (f0 + 1).clamp(max=MEL_BINS - 1)
    wt, wf = (t_index - t0)[:, None], (f_index - f0)[None, :]
    m = mask_fbank.float()
    grid = (m[t0[:, None], f0[None, :]] * (1 - wt) * (1 - wf) + m[t1[:, None], f0[None, :]] * wt * (1 - wf)
            + m[t0[:, None], f1[None, :]] * (1 - wt) * wf + m[t1[:, None], f1[None, :]] * wt * wf)
    return grid.T  # (freq, time)


def maps_to_mask(anomaly_map: torch.Tensor, tau: float, dilate: int = 5, blur: int = 5) -> torch.Tensor:
    """``(frames, 128)`` anomaly map -> mask in [0, 1]: the pixels above ``tau``, grown by ``dilate`` and with soft edges (``blur``)."""
    mask = (anomaly_map.float() > tau).float()[None, None]
    if dilate > 1:
        mask = F.max_pool2d(mask, dilate, stride=1, padding=dilate // 2)
    if blur > 1:
        mask = F.avg_pool2d(mask, blur, stride=1, padding=blur // 2, count_include_pad=False)
    return mask[0, 0].clamp(0, 1)


def stft_frames(n_samples: int) -> int:
    """The number of frames of the (centred) STFT of ``n_samples`` samples."""
    return n_samples // HOP + 1


def _stft(waveform: torch.Tensor):
    window = torch.hann_window(WIN_LENGTH)
    spectrum = torch.stft(waveform, N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True, return_complex=True)
    return spectrum, window


def background_magnitude(magnitude: torch.Tensor, unmasked: torch.Tensor, min_background_frames: int = 5) -> torch.Tensor:
    """For every frequency the median magnitude over the frames outside the mask (the 20th percentile of all the frames if fewer than
    ``min_background_frames`` are left)."""
    background = torch.where(unmasked, magnitude, torch.full_like(magnitude, float("nan"))).nanmedian(dim=1).values
    fallback = torch.quantile(magnitude, 0.2, dim=1)
    return torch.where(unmasked.sum(dim=1) >= min_background_frames, background, fallback)


def nmf_magnitude(magnitude: torch.Tensor, observed: torch.Tensor, rank: int = 8, iterations: int = 60, seed: int = 0) -> torch.Tensor:
    """A low-rank model ``W H`` of the magnitude fitted only on the observed cells (1 in ``observed``): it predicts the background in
    the masked cells from the spectral shapes that the rest of the clip has (multiplicative updates of the weighted least squares).
    The columns of ``H`` of the frames that are (almost) all masked are copied from random observed frames."""
    generator = torch.Generator().manual_seed(seed)
    v, m = magnitude.double() + 1e-6, observed.double()
    scale = float((v.mean() / rank).sqrt())
    w = torch.rand(v.shape[0], rank, generator=generator, dtype=torch.double) * scale + 1e-3
    h = torch.rand(rank, v.shape[1], generator=generator, dtype=torch.double) * scale + 1e-3
    for _ in range(iterations):
        h = h * (w.T @ (m * v)) / (w.T @ (m * (w @ h)) + 1e-9)
        w = w * ((m * v) @ h.T) / ((m * (w @ h)) @ h.T + 1e-9)
    good = (m.mean(dim=0) >= 0.2).nonzero().flatten()
    bad = (m.mean(dim=0) < 0.2).nonzero().flatten()
    if len(good) == 0:
        return v.float()
    if len(bad):
        h[:, bad] = h[:, good[torch.randint(len(good), (len(bad),), generator=generator)]]
    return (w @ h).float()


def similar_frames(spectrum: torch.Tensor, mask: torch.Tensor, candidates: torch.Tensor, min_bins: int = 10, neighbours: int = 8,
                   choices: int = 3, seed: int = 0) -> torch.Tensor:
    """For every frame with a masked cell, a frame of ``candidates`` (complex, ``(freq, n)``) that looks like its surroundings.

    Compared in log magnitude on the frequencies of the frame that are not masked or, when there are fewer than ``min_bins``, on the
    mean of the nearest frames that are mostly unmasked; one of the ``choices`` closest candidates is taken (seeded)."""
    out = spectrum.clone()
    frames = (mask > 0).any(dim=0).nonzero().flatten()
    if len(frames) == 0:
        return out
    generator = torch.Generator().manual_seed(seed)
    log = torch.log(spectrum.abs() + 1e-6).double()
    candidate_log = torch.log(candidates.abs() + 1e-6).double()
    free = mask < 0.5
    mostly_free = (free.double().mean(dim=0) >= 0.5).nonzero().flatten()
    pool = mostly_free if len(mostly_free) else log.mean(dim=0).argsort()[: max(1, log.shape[1] // 5)]
    reference = log[:, frames].clone()  # (freq, m): what each frame is compared on
    weight = free[:, frames].double()
    poor = free[:, frames].sum(dim=0) < min_bins
    if bool(poor.any()):
        gaps = (pool[None, :] - frames[poor][:, None]).abs()
        nearest = pool[gaps.argsort(dim=1)[:, :neighbours]]  # (m_poor, k)
        reference[:, poor] = log[:, nearest].mean(dim=2)
        weight[:, poor] = 1.0
    # mean over the compared frequencies of (candidate - reference)^2, for every frame and candidate at once
    weighted = weight * reference
    distance = weight.T @ candidate_log**2 - 2 * weighted.T @ candidate_log + (weighted * reference).sum(dim=0)[:, None]
    distance = distance / weight.sum(dim=0).clamp_min(1.0)[:, None]
    k = min(choices, candidates.shape[1])
    best = distance.topk(k, dim=1, largest=False).indices
    pick = torch.randint(k, (len(frames), 1), generator=generator)
    out[:, frames] = candidates[:, best.gather(1, pick)[:, 0]]
    return out


_DICTIONARIES: dict = {}


def normal_dictionary(bank: torch.Tensor, rank: int = 32) -> torch.Tensor:
    """The NMF dictionary of the normal frames of ``bank`` (learned once per bank)."""
    key = (bank.data_ptr(), tuple(bank.shape), float(bank.abs().sum()), rank)
    if key not in _DICTIONARIES:
        _DICTIONARIES[key] = extra.learn_dictionary(bank.abs(), rank)
    return _DICTIONARIES[key]


def normal_bank(clips) -> torch.Tensor:
    """The STFT frames of some normal clips of the training set, side by side: the material of the ``normal`` filling."""
    return torch.cat([_stft(clip.float())[0] for clip in clips], dim=1)


class FillResources:
    """What some fillings need besides the clip: ``bank`` (frames of normal clips: ``normal``, ``nne``) and ``inpainter`` (an
    ``anomaly_inpainter.Inpainter`` trained on the normal clips of the background: ``inpaint``). Passed where a bank is expected."""

    def __init__(self, bank: torch.Tensor | None = None, inpainter=None):
        self.bank, self.inpainter = bank, inpainter


def _sampled_spectrum(spectrum: torch.Tensor, magnitude: torch.Tensor, unmasked: torch.Tensor, min_background_frames: int) -> torch.Tensor:
    """For every cell, the complex value of the same frequency in a random frame outside the mask (the quietest frames if few are left)."""
    generator = torch.Generator().manual_seed(0)
    quiet = magnitude.argsort(dim=1)[:, : max(min_background_frames, magnitude.shape[1] // 5)]
    weights = torch.where(unmasked, 1.0, 0.0)
    few = unmasked.sum(dim=1) < min_background_frames
    weights[few] = 0.0
    weights[few[:, None].expand_as(weights) & torch.zeros_like(weights, dtype=torch.bool).scatter(1, quiet, True)] = 1.0
    source = torch.multinomial(weights, magnitude.shape[1], replacement=True, generator=generator)  # (freq, frames)
    return torch.gather(spectrum, 1, source)


def inpaint_spectrum(spectrum: torch.Tensor, mask: torch.Tensor, inpainter, sampled: torch.Tensor, window: torch.Tensor, length: int,
                     iterations: int = 16) -> torch.Tensor:
    """The masked cells get the magnitude the inpainter predicts; their phase starts from ``sampled`` and is made consistent with the
    rest of the clip by a few Griffin-Lim rounds that keep the visible cells as they are."""
    magnitude = torch.exp(inpainter.predict(torch.log(spectrum.abs() + 1e-5), mask)).clamp_min(0)
    filled = spectrum * (1 - mask) + torch.polar(magnitude, torch.angle(sampled)) * mask
    for _ in range(iterations):
        rebuilt = torch.stft(torch.istft(filled, N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True, length=length),
                             N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True, return_complex=True)
        filled = spectrum * (1 - mask) + torch.polar(magnitude, torch.angle(rebuilt)) * mask
    return filled


def remove_from_stft(waveform: torch.Tensor, mask: torch.Tensor, min_background_frames: int = 5, mode: str = "replace",
                     bank: torch.Tensor | None = None) -> torch.Tensor:
    """The waveform with the masked cells of its STFT (``mask``: ``(n_fft/2 + 1, frames)`` in [0, 1]) filled with a background estimate.

    ``mode``: ``"cap"``: new magnitude ``(1 - m) |X| + m min(|X|, background)`` (it can only take energy away, but leaves the anomaly where
    its cell is already quieter than the background median); ``"replace"``: ``(1 - m) |X| + m background`` (the masked cells get the
    background level, whatever they had); ``"sample"``: every masked cell takes the complex value (magnitude and phase) of the same
    frequency in a random frame outside the mask, so the filled part is real background and not a flat smooth surface; ``"nmf"``: the
    magnitude of the masked cells is predicted by a low-rank model fitted on the cells outside the mask (the phase is the one of
    ``"sample"``); ``"similar"``: each masked frame takes the unmasked frame of the clip that looks most like its surroundings;
    ``"normal"``: the same, choosing among the frames of normal training clips (``bank``, brought to the level of the clip);
    ``"nne"``: the cells of the mask keep only the share that a dictionary of normal clips (``bank``) explains, with the original phase;
    ``"inpaint"``: the magnitude of the masked cells is predicted by an inpainter trained on the normal clips of the background
    (``bank`` is then a :class:`FillResources` with it), the phase made consistent by Griffin-Lim. ``bank`` may be a :class:`FillResources`.
    """
    if mode not in FILLS:
        raise ValueError(f"mode must be one of {FILLS}, got {mode!r}")
    inpainter = None
    if isinstance(bank, FillResources):
        bank, inpainter = bank.bank, bank.inpainter
    spectrum, window = _stft(waveform)
    magnitude, phase = spectrum.abs(), torch.angle(spectrum)
    mask = mask.clamp(0, 1)
    unmasked = mask < 0.5
    if mode == "inpaint":
        if inpainter is None:
            raise ValueError("the 'inpaint' filling needs an inpainter (FillResources(inpainter=...))")
        if not bool((mask > 0).any()):
            return waveform.clone()
        sampled = _sampled_spectrum(spectrum, magnitude, unmasked, min_background_frames)
        filled = inpaint_spectrum(spectrum, mask, inpainter, sampled, window, waveform.shape[0])
        return torch.istft(filled, N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True, length=waveform.shape[0])
    if mode in ("similar", "normal"):
        if mode == "normal":
            if bank is None:
                raise ValueError("the 'normal' filling needs a bank of frames of normal clips")
            level = magnitude[unmasked].median() / bank.abs().median().clamp_min(1e-8) if int(unmasked.sum()) > 100 else 1.0
            candidates = bank * level
        else:
            coverage = mask.mean(dim=0)
            good = (coverage < 0.25).nonzero().flatten()
            if len(good) < min_background_frames:
                good = coverage.argsort()[: max(min_background_frames, coverage.shape[0] // 5)]
            candidates = spectrum[:, good]
        mixed = spectrum * (1 - mask) + similar_frames(spectrum, mask, candidates) * mask
        return torch.istft(mixed, N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True, length=waveform.shape[0])
    if mode == "nne":
        if bank is None:
            raise ValueError("the 'nne' filling needs a bank of frames of normal clips")
        # the normal part is what the dictionary of normal clips explains in the cells outside the mask; where the mask is on, the gain of
        # a Wiener-like filter keeps the share of the cell that the dictionary explains and takes away the rest, with the original phase
        dictionary = normal_dictionary(bank)
        normal = dictionary @ extra.fit_activations(dictionary, magnitude, 1 - mask)
        residual = (magnitude - normal).clamp_min(0)
        keep = normal**2 / (normal**2 + residual**2 + 1e-12)
        return torch.istft(spectrum * (1 - mask * (1 - keep)), N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True,
                           length=waveform.shape[0])
    if mode in ("sample", "nmf"):
        sampled = _sampled_spectrum(spectrum, magnitude, unmasked, min_background_frames)
        mixed = spectrum * (1 - mask) + sampled * mask
        if mode == "nmf":
            model = nmf_magnitude(magnitude, unmasked.float())
            mixed = torch.polar(magnitude * (1 - mask) + model * mask, torch.angle(mixed))
        return torch.istft(mixed, N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True, length=waveform.shape[0])
    background = background_magnitude(magnitude, unmasked, min_background_frames)
    fill = torch.minimum(magnitude, background[:, None]) if mode == "cap" else background[:, None].expand_as(magnitude)
    cleaned = magnitude * (1 - mask) + mask * fill
    return torch.istft(torch.polar(cleaned, phase), N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True,
                       length=waveform.shape[0])


def remove_anomaly(waveform: torch.Tensor, mask_fbank: torch.Tensor, min_background_frames: int = 5, mode: str = "replace",
                   bank: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`remove_from_stft` with a mask on the grid of the filterbank (``(frames, 128)`` in [0, 1])."""
    if mode not in FILLS:
        raise ValueError(f"mode must be one of {FILLS}, got {mode!r}")
    return remove_from_stft(waveform, to_stft_grid(mask_fbank, stft_frames(waveform.shape[0])), min_background_frames, mode, bank)


def refine_mask(waveform: torch.Tensor, coarse: torch.Tensor, margin_db: float = 3.0, min_background_frames: int = 5) -> torch.Tensor:
    """The coarse STFT mask restricted to the cells that really stick out: those above the background of their frequency (the median
    outside the mask) by ``margin_db``. The map of the model says where (160 ms x 16 bands), the energy of the clip says what."""
    magnitude = _stft(waveform)[0].abs()
    background = background_magnitude(magnitude, coarse < 0.5, min_background_frames)
    active = (magnitude > background[:, None] * 10 ** (margin_db / 20)).float()[None, None]
    active = F.avg_pool2d(F.max_pool2d(active, 3, stride=1, padding=1), 3, stride=1, padding=1)[0, 0]
    return coarse * active.clamp(0, 1)


def si_sdr(estimate: torch.Tensor, reference: torch.Tensor) -> float:
    """Scale-invariant SDR in dB of ``estimate`` against ``reference``."""
    estimate, reference = estimate.double() - estimate.double().mean(), reference.double() - reference.double().mean()
    target = (estimate @ reference) / (reference @ reference).clamp_min(1e-20) * reference
    noise = estimate - target
    return float(10 * torch.log10((target @ target).clamp_min(1e-20) / (noise @ noise).clamp_min(1e-20)))


def split_mixture(mixture: torch.Tensor, background_clip: torch.Tensor, anomaly_clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The background and the anomaly as they are inside the mixture: ``(background, anomaly)`` with ``mixture = background + anomaly``.

    EnvMix stores neither with the level it has in the clip: the stored background is off by a constant factor, and a mixture that
    would clip is divided by its peak while the stored anomaly is not. The mixture is linear in the two stored clips, so their two
    factors are fitted by least squares and the anomaly is taken with its fitted one.
    """
    basis = torch.stack([background_clip.double(), anomaly_clip.double()], dim=1)
    factors = torch.linalg.lstsq(basis, mixture.double()[:, None]).solution[:, 0]
    error = float((basis @ factors - mixture.double()).norm() / mixture.double().norm().clamp_min(1e-20))
    if error > 1e-2:
        print(f"warning: the clip is not a combination of its background and anomaly (relative error {error:.3f})", flush=True)
    anomaly = (factors[1] * anomaly_clip.double()).to(mixture.dtype)
    return mixture - anomaly, anomaly


def removal_metrics(cleaned: torch.Tensor, mixture: torch.Tensor, anomaly: torch.Tensor) -> dict[str, float]:
    """How much of the anomaly is gone and how much the background changed.

    The reference is ``mixture - anomaly``, the background that is really inside the clip (the ``bg_clip`` that EnvMix stores is not:
    it is louder by a constant factor). With ``r = cleaned - reference`` and ``alpha = <r, anomaly> / <anomaly, anomaly>``:
    ``anomaly_left`` is alpha (1 = untouched, 0 = gone), ``anomaly_removed_db`` is ``-20 log10 |alpha|`` and ``background_error_db`` is the
    energy of what is left of ``r`` once the anomaly is taken out, relative to the energy of the background (lower = less damage).
    """
    reference = mixture.double() - anomaly.double()
    a = anomaly.double()
    residual = cleaned.double() - reference
    alpha = float((residual @ a) / (a @ a).clamp_min(1e-20))
    rest = residual - alpha * a
    return {"si_sdr_cleaned": si_sdr(cleaned, reference), "anomaly_left": alpha,
            "anomaly_removed_db": float(-20 * np.log10(max(abs(alpha), 1e-3))),
            "background_error_db": float(max(10 * np.log10(max(float(rest @ rest), 1e-20) / float(reference @ reference)), DB_FLOOR))}


def area_threshold(anomaly_map: np.ndarray, fraction: float) -> float:
    """The threshold that keeps the ``fraction`` of the pixels of the map with the highest values (a mask as big as the true one)."""
    return float(np.quantile(anomaly_map, 1.0 - min(max(fraction, 1e-4), 0.999)))


def adaptive_threshold(anomaly_map: np.ndarray, relative: float) -> float:
    """A threshold that follows the clip: ``relative`` of the way from the lowest to the highest value of its map."""
    low, high = float(np.min(anomaly_map)), float(np.max(anomaly_map))
    return low + relative * (high - low)


def normalise_map(anomaly_map: np.ndarray, tau: float) -> np.ndarray:
    """The map in units of its own threshold (1 = at the threshold), so that the maps of two models can be combined."""
    return anomaly_map / tau if tau > 0 else anomaly_map - tau + 1.0


def fuse_maps(maps: dict[str, np.ndarray], taus: dict[str, float], how: str = "and", weights: dict[str, float] | None = None) -> np.ndarray:
    """The maps of several models in units of their thresholds, combined: ``and`` = the minimum (a pixel counts only if every model
    flags it), ``avg`` = the mean (weighted by ``weights`` when given). The fused map is at its threshold where it is 1."""
    stack = np.stack([normalise_map(m, taus[name]) for name, m in maps.items()])
    if how == "and":
        return stack.min(axis=0)
    return np.average(stack, axis=0, weights=None if weights is None else [weights.get(name, 1.0) for name in maps])


def score_recovery(mixture_score: float, cleaned_score: float, background_score: float, min_gap: float = 0.15) -> float:
    """The share of the anomaly score that the removal took away: 1 = the clip scores like the true background, 0 = like the mixture.
    NaN when the mixture does not score at least ``min_gap`` (relative) above its own background (nothing to recover). The models see
    the background inside a clip as more anomalous than the normal clips, so the percentile among the normal clips cannot reach
    "normal" even for a perfect removal: this is measured against the background that is really in the clip."""
    gap = mixture_score - background_score
    if gap <= min_gap * abs(mixture_score):
        return float("nan")
    return float(np.clip((mixture_score - cleaned_score) / gap, -1.0, 1.5))


def percentile_of(score: float, normal_scores: np.ndarray) -> float:
    """The share of the normal test clips whose score is below ``score`` (0 = lower than all of them, 1 = higher than all)."""
    return float((np.asarray(normal_scores) < score).mean())


def pick_examples(categories: dict[int, str], labels: list[int], count: int) -> list[int]:
    """Indices of ``count`` anomalous clips of different anomaly classes (the first of each class, in clip order)."""
    chosen, seen = [], set()
    for index, label in enumerate(labels):
        category = categories.get(index)
        if label == 1 and category is not None and category not in seen:
            chosen.append(index)
            seen.add(category)
        if len(chosen) == count:
            break
    return chosen


# ---------------------------------------------------------------------------------------------- one clip
class Detector:
    """A fitted model seen through its anomaly map and score, with what is needed to read them (thresholds, normal scores)."""

    def __init__(self, name: str, model, device: torch.device, thresholds: dict[float, float] | None = None, normal_scores=None):
        self.name, self.model, self.device = name, model, device
        self.thresholds = dict(thresholds or {})  # quantile of the pixels of the normal clips -> threshold of the map
        self.normal_scores = np.asarray([] if normal_scores is None else normal_scores)
        self.calibration: np.ndarray | None = None  # the quantiles of the normal pixels, band by band (extra.band_quantile_table)

    def calibrated(self, anomaly_map: np.ndarray) -> np.ndarray:
        """The map as the rank of each pixel among the normal pixels of its band (0 to 1)."""
        return extra.calibrate_map(anomaly_map, self.calibration)

    @torch.no_grad()
    def maps_and_scores(self, waveforms: list[torch.Tensor], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """The maps ``(n, frames, bins)`` and the scores ``(n,)`` of several clips of the same length, ``batch_size`` at a time."""
        maps, scores, start = [], [], 0
        while start < len(waveforms):
            try:
                out = self.model(torch.stack([w.float() for w in waveforms[start : start + batch_size]]).to(self.device))
            except torch.cuda.OutOfMemoryError:  # a GPU shared with others: smaller batches
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                continue
            maps.append(out[0][:, 0].detach().cpu().numpy())
            scores.append(out[1].detach().cpu().numpy().reshape(-1))
            start += batch_size
        return np.concatenate(maps), np.concatenate(scores).astype(float)

    def map_and_score(self, waveform: torch.Tensor) -> tuple[np.ndarray, float]:
        maps, scores = self.maps_and_scores([waveform])
        return maps[0], float(scores[0])


def localisation_metrics(anomaly_map: np.ndarray, truth: np.ndarray, tau: float) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    truth = truth.astype(bool)
    predicted = anomaly_map > tau
    union = (predicted | truth).sum()
    out = {"iou": float((predicted & truth).sum() / union) if union else float("nan"), "predicted_fraction": float(predicted.mean())}
    out["pixel_auc"] = float(roc_auc_score(truth.ravel(), anomaly_map.ravel())) if 0 < truth.sum() < truth.size else float("nan")
    out["aupro"] = extra.aupro(anomaly_map, truth, steps=100)
    return out


def shifted_map(detector: Detector, waveform: torch.Tensor, shifts: tuple[int, ...] = tuple(range(0, 16, 2))) -> np.ndarray:
    """The mean of the maps of the clip shifted in time by some frames (circularly), each shifted back: the patches of the model are
    16 frames long, so this places the borders of a region with more precision."""
    maps = detector.maps_and_scores([torch.roll(waveform, shift * HOP) for shift in shifts])[0]
    return np.mean([np.roll(m, -shift, axis=0) for m, shift in zip(maps, shifts)], axis=0)


def occlusion_map(detector: Detector, waveform: torch.Tensor, block_frames: int = 25, block_bins: int = 32, mode: str = "sample") -> np.ndarray:
    """What the score of the model depends on: one block of the spectrogram at a time is replaced with background, and the map is the
    drop of the score (the grid of the filterbank)."""
    anomaly_map, score = detector.map_and_score(waveform)
    out = np.zeros(anomaly_map.shape, dtype=np.float32)
    frames, bins = anomaly_map.shape
    blocks = [(slice(t, t + block_frames), slice(f, f + block_bins)) for t in range(0, frames, block_frames) for f in range(0, bins, block_bins)]
    occluded = []
    for block_ in blocks:
        mask = torch.zeros(frames, bins)
        mask[block_] = 1.0
        occluded.append(remove_anomaly(waveform, mask, mode=mode))
    for block_, after in zip(blocks, detector.maps_and_scores(occluded)[1]):
        out[block_] = score - after
    return out


def shifted_mask(mask: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """The same mask (shape and area) in a wrong place: rolled in time and frequency by between a quarter and three quarters."""
    rng = np.random.default_rng(seed)
    shift = tuple(int(rng.integers(size // 4, 3 * size // 4 + 1)) for size in mask.shape)
    return torch.roll(mask, shift, dims=(0, 1))


def iterate(waveform: torch.Tensor, look, mode: str, iterations: int, bank: torch.Tensor | None = None):
    """Remove, look again and remove what is still flagged, up to ``iterations`` times. ``look(clip)`` gives the mask on the grid of
    the filterbank, or None to stop. Returns the cleaned clip and the union of the masks."""
    current = waveform
    union = torch.zeros(N_FFT // 2 + 1, stft_frames(waveform.shape[0]))
    for _ in range(iterations):
        fbank_mask = look(current)
        if fbank_mask is None:
            break
        mask = to_stft_grid(fbank_mask, union.shape[1])
        union = torch.maximum(union, mask)
        current = remove_from_stft(current, mask, mode=mode, bank=bank)
    return current, union


def iterative_remove(detector: Detector, waveform: torch.Tensor, tau: float, mode: str, iterations: int, limit: float,
                     bank: torch.Tensor | None = None):
    """:func:`iterate` with one model: nothing is removed once the score of the clip is at most ``limit`` (a normal clip)."""
    def look(clip):
        anomaly_map, score = detector.map_and_score(clip)
        return None if score <= limit else maps_to_mask(torch.as_tensor(anomaly_map), tau)

    return iterate(waveform, look, mode, iterations, bank)


def _fused_look(detectors: dict[str, Detector], taus: dict[str, float], limits: dict[str, float]):
    def look(clip):
        maps, scores = {}, {}
        for name, detector in detectors.items():
            maps[name], scores[name] = detector.map_and_score(clip)
        if all(scores[name] <= limits[name] for name in detectors):
            return None
        return maps_to_mask(torch.as_tensor(fuse_maps(maps, taus, "avg")), 1.0)

    return look


def _fixed_apply(mask: torch.Tensor, bank=None):
    return lambda w, mode: (remove_from_stft(w, mask, mode=mode, bank=bank), mask)


def _truefill_apply(mask: torch.Tensor, reference: torch.Tensor):
    """The ceiling of any filling: the masked cells take the cells of the TRUE background (known in the test). What the masks could
    achieve with a perfect filling; applied to the background itself it changes nothing."""
    def apply(w, mode):
        spectrum, window = _stft(w)
        true_spectrum = _stft(reference)[0]
        m = mask.clamp(0, 1)
        cleaned = torch.istft(spectrum * (1 - m) + true_spectrum * m, N_FFT, hop_length=HOP, win_length=WIN_LENGTH, window=window, center=True,
                              length=w.shape[0])
        return cleaned, mask
    return apply


def _fine_apply(coarse: torch.Tensor, margin_db: float, bank=None):
    def apply(w, mode):
        mask = refine_mask(w, coarse, margin_db)
        return remove_from_stft(w, mask, mode=mode, bank=bank), mask
    return apply


def _iterative_apply(detector: Detector, tau: float, iterations: int, limit: float, bank=None):
    return lambda w, mode: iterative_remove(detector, w, tau, mode, iterations, limit, bank)


def _fused_iterative_apply(look, iterations: int, bank=None):
    return lambda w, mode: iterate(w, look, mode, iterations, bank)


def _counterfactual_apply(counterfactual, tau: float, source: str, iterations: int = 1, random_patches: bool = False):
    return lambda w, mode: counterfactual.replace(w, tau, source, iterations, random_patches)


def _separator_apply(separator, prompt: str, keep: bool):
    """``keep``: the clip is what the separator extracts (the background, with a generic prompt); otherwise the extracted source (the
    anomaly, with its class as prompt: it uses the label) is subtracted from the clip."""
    return lambda w, mode: (separator(w, prompt) if keep else w - separator(w, prompt), None)


class AudioSepSeparator:
    """AudioSep (text-queried source separation) run in its own environment, one process per clip: the separated source is
    subtracted from the clip. Needs the AudioSep repository, its checkpoint and a python with its requirements."""

    def __init__(self, python: str, repo: Path, checkpoint: Path | None = None, device: str = "cuda"):
        self.python, self.repo, self.device = python, Path(repo).expanduser().resolve(), device
        self.checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else self.repo / "checkpoint" / "audiosep_base_4M_steps.ckpt"

    def __call__(self, waveform: torch.Tensor, prompt: str) -> torch.Tensor:
        import subprocess
        import tempfile

        import torchaudio.functional as AF
        from scipy.io import wavfile

        scale = 0.9 / float(waveform.abs().max().clamp_min(1e-8))
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "mixture.wav", Path(tmp) / "separated.wav"
            save_wav(source, waveform, scale)
            code = ("import os, sys, torch; repo, ckpt, src, text, out, dev = sys.argv[1:7]; os.chdir(repo); sys.path.insert(0, repo); "
                    "from pipeline import build_audiosep, inference; device = torch.device(dev); "
                    "model = build_audiosep(config_yaml='config/audiosep_base.yaml', checkpoint_path=ckpt, device=device); "
                    "inference(model, src, text, out, device)")
            subprocess.run([self.python, "-c", code, str(self.repo), str(self.checkpoint), str(source), prompt, str(target), self.device], check=True)
            rate, data = wavfile.read(target)
        data = torch.from_numpy(data.astype(np.float32) / (32768.0 if data.dtype == np.int16 else 1.0))
        if data.ndim > 1:
            data = data.mean(dim=1)
        estimate = AF.resample(data, rate, SAMPLE_RATE) / scale
        out = torch.zeros_like(waveform)
        n = min(len(out), len(estimate))
        out[:n] = estimate[:n]
        return out


def _limits(scorers: dict[str, Detector], normal_quantile: float) -> dict[str, float]:
    return {name: float(np.quantile(d.normal_scores, normal_quantile)) if len(d.normal_scores) else float("inf") for name, d in scorers.items()}


def build_variants(detectors: dict[str, Detector], mixture: torch.Tensor, maps: dict[str, np.ndarray], truth_mask: np.ndarray | None,
                   quantiles: tuple[float, ...], main_q: float, main_mode: str, extras: tuple[str, ...], bank, limits: dict[str, float],
                   iterations: int, relative: float, margin_db: float, separator=None, prompt: str = "",
                   reference: torch.Tensor | None = None, counterfactual=None) -> list[dict]:
    """The methods applied to one clip: ``{"mask", "threshold", "apply", "loc", "key", "fills"}`` each. Without ``truth_mask`` (a normal
    clip put through the same procedure) the methods that need it (the true area, the oracle) are left out."""
    truth = None if truth_mask is None else torch.as_tensor(truth_mask).float()
    truth_fraction = None if truth is None else float(truth.mean())
    frames = stft_frames(mixture.shape[0])
    on_stft = lambda fbank_mask: to_stft_grid(fbank_mask, frames)  # noqa: E731
    only_main = (main_mode,)
    variants: list[dict] = []

    def add(mask, threshold, apply, localisation=None, key=None, fills=None):
        variants.append({"mask": mask, "threshold": threshold, "apply": apply, "loc": localisation or {}, "key": key, "fills": fills})

    def where(anomaly_map, tau):
        return {} if truth_mask is None else localisation_metrics(anomaly_map, truth_mask, tau)

    fixed = lambda fbank_mask: _fixed_apply(on_stft(fbank_mask), bank)  # noqa: E731
    for name, detector in detectors.items():
        amap, tensor = maps[name], torch.as_tensor(maps[name])
        for q in quantiles:
            tau = detector.thresholds[q]
            add(name, f"q{q:g}", fixed(maps_to_mask(tensor, tau)), where(amap, tau), name if q == main_q else None)
        if truth is not None:
            tau = area_threshold(amap, truth_fraction)
            add(name, "area", fixed(maps_to_mask(tensor, tau)), where(amap, tau))
        main_mask = maps_to_mask(tensor, detector.thresholds[main_q])
        main_fraction = float((amap > detector.thresholds[main_q]).mean())
        if "ceiling" in extras and reference is not None:
            add(name, f"q{main_q:g}+truefill", _truefill_apply(on_stft(main_mask), reference), fills=("truefill",))
        if "adaptive" in extras:
            tau = adaptive_threshold(amap, relative)
            add(name, f"rel{relative:g}", fixed(maps_to_mask(tensor, tau)), where(amap, tau))
        if "fine" in extras:
            add(name, f"q{main_q:g}+fine", _fine_apply(on_stft(main_mask), margin_db, bank), key=f"{name}+fine")
        if "iterative" in extras:
            add(name, f"q{main_q:g}x{iterations}", _iterative_apply(detector, detector.thresholds[main_q], iterations, limits[name], bank), key=f"{name}+iter")
        if "random" in extras:
            add("random", f"{name}-moved", fixed(shifted_mask(main_mask)))
        for family, make_map in (("shift", shifted_map), ("occlusion", occlusion_map)):
            if family not in extras:
                continue
            other = make_map(detector, mixture)
            short = "tta" if family == "shift" else "occlusion"
            for suffix, fraction, key in (("", main_fraction, f"{name}+{short}"), ("-area", truth_fraction, None)):
                if fraction is None:
                    continue
                tau = area_threshold(other, fraction)
                add(name, short + suffix, fixed(maps_to_mask(torch.as_tensor(other), tau)), where(other, tau), key)
        if "areas" in extras:
            for area in AREAS:
                tau = area_threshold(amap, area)
                mask = maps_to_mask(tensor, tau, 1, 3)
                add(name, f"top{round(100 * area)}", fixed(mask), where(amap, tau), fills=only_main)
                if area in (0.2, 0.4):
                    add("random", f"{name}-top{round(100 * area)}-moved", fixed(shifted_mask(mask)), fills=only_main)
        if "calibrated" in extras and detector.calibration is not None:
            rank = detector.calibrated(amap)
            add(name, "cal0.95", fixed(maps_to_mask(torch.as_tensor(rank), 0.95, 1, 3)), where(rank, 0.95), fills=only_main)
            add(name, "calsoft", fixed(torch.as_tensor(extra.soft_gain(rank)).float()), where(rank, 0.9), fills=only_main)
    if "fusion" in extras and len(detectors) > 1:
        taus = {name: detector.thresholds[main_q] for name, detector in detectors.items()}
        own = {name: maps[name] for name in detectors}
        weighted = {name: (2.0 if name == "dinomaly" else 1.0) for name in detectors}  # Dinomaly localises better
        for how, label_, weights in (("and", "and", None), ("avg", "avg", None), ("avg", "wavg", weighted)):
            fused = fuse_maps(own, taus, how, weights)
            add("fused", label_, fixed(maps_to_mask(torch.as_tensor(fused), 1.0)), where(fused, 1.0), "fused" if label_ == "avg" else None)
        average_map = fuse_maps(own, taus, "avg")
        average = torch.as_tensor(average_map)
        if "ceiling" in extras and reference is not None:
            add("fused", "avg+truefill", _truefill_apply(on_stft(maps_to_mask(average, 1.0)), reference), fills=("truefill",))
        if "fine" in extras:
            add("fused", "avg+fine", _fine_apply(on_stft(maps_to_mask(average, 1.0)), margin_db, bank), key="fused+fine")
        if "iterative" in extras:
            add("fused", f"avgx{iterations}", _fused_iterative_apply(_fused_look(detectors, taus, limits), iterations, bank), key="fused+iter")
        if "grid" in extras:
            for dilate, blur in ((1, 1), (3, 3), (9, 5)):
                add("fused", f"avg-d{dilate}b{blur}", fixed(maps_to_mask(average, 1.0, dilate, blur)))
        if "areas" in extras:
            for area in AREAS:
                tau = area_threshold(average_map, area)
                mask = maps_to_mask(average, tau, 1, 3)
                add("fused", f"top{round(100 * area)}", fixed(mask), where(average_map, tau), fills=only_main)
                if area in (0.2, 0.4):
                    add("random", f"fused-top{round(100 * area)}-moved", fixed(shifted_mask(mask)), fills=only_main)
    if counterfactual is not None and "counterfactual" in extras and counterfactual.taus:
        main_cf = 0.95 if 0.95 in counterfactual.taus else min(counterfactual.taus)
        for q, tau in counterfactual.taus.items():
            for source in ("train", "self"):
                key = ("patchcore+cf" if source == "train" else "patchcore+cf-self") if q == main_cf else None
                add("patchcore-cf", f"q{q:g}-{source}", _counterfactual_apply(counterfactual, tau, source), key=key, fills=("counterfactual",))
        tau = counterfactual.taus[main_cf]
        add("patchcore-cf", f"q{main_cf:g}-train-x{iterations}", _counterfactual_apply(counterfactual, tau, "train", iterations), fills=("counterfactual",))
        add("random", f"patchcore-cf-q{main_cf:g}-moved", _counterfactual_apply(counterfactual, tau, "train", 1, True), fills=("counterfactual",))
    if truth is not None:
        add("oracle", "truth", fixed(maps_to_mask(truth, 0.5)), key="oracle")
        if "ceiling" in extras and reference is not None:
            add("oracle", "truth+truefill", _truefill_apply(on_stft(maps_to_mask(truth, 0.5)), reference), fills=("truefill",))
    if "ceiling" in extras and reference is not None:  # the check of the measure: all the clip replaced by the true background must give 1
        add("ceiling", "reference", _truefill_apply(torch.ones(N_FFT // 2 + 1, frames), reference), fills=("truefill",))
    if separator is not None:
        add("audiosep-class", "text", _separator_apply(separator, prompt, False), key="audiosep", fills=("separate",))
        add("audiosep-bg", "background noise", _separator_apply(separator, "background noise", True), key="audiosep-bg", fills=("separate",))
    return variants


def process_normals(detectors: dict[str, Detector], clips: list[torch.Tensor], quantiles: tuple[float, ...], main_q: float, main_mode: str,
                    extras: tuple[str, ...], bank, iterations: int = 3, relative: float = 0.5, margin_db: float = 3.0, normal_quantile: float = 0.95,
                    judges: dict[str, Detector] | None = None, counterfactual=None) -> dict[tuple, np.ndarray]:
    """Normal clips put through the same procedure (each with the mask its own map gives, in the main filling): the scores they get,
    ``{(mask, threshold, model): scores}``. A clip that has lost its anomaly is compared with these, not with the raw normal clips: the
    artefacts of the filling are in both."""
    scorers = {**detectors, **(judges or {})}
    limits = _limits(scorers, normal_quantile)
    found: dict[tuple, list[float]] = {}
    for clip in clips:
        maps = {name: detector.map_and_score(clip)[0] for name, detector in detectors.items()}
        variants = [v for v in build_variants(detectors, clip, maps, None, quantiles, main_q, main_mode, extras, bank, limits, iterations, relative, margin_db,
                                              counterfactual=counterfactual) if v["fills"] in (None, (main_mode,), ("counterfactual",))]
        cleaned = [v["apply"](clip, (v["fills"] or (main_mode,))[0])[0] for v in variants]
        for name, detector in scorers.items():
            for variant, score in zip(variants, detector.maps_and_scores(cleaned)[1]):
                found.setdefault((variant["mask"], variant["threshold"], name), []).append(float(score))
    return {key: np.asarray(values) for key, values in found.items()}


def process_example(detectors: dict[str, Detector], mixture: torch.Tensor, anomaly: torch.Tensor, truth_mask: np.ndarray, label: str,
                    quantiles: tuple[float, ...] = (0.95,), modes: tuple[str, ...] = ("replace",), normal_quantile: float = 0.95,
                    save=None, main_threshold: str | None = None, main_mode: str | None = None, extras: tuple[str, ...] = EXTRAS,
                    separator=None, prompt: str = "", iterations: int = 3, relative: float = 0.5, margin_db: float = 3.0,
                    judges: dict[str, Detector] | None = None, bank: torch.Tensor | None = None,
                    processed: dict[tuple, np.ndarray] | None = None, counterfactual=None) -> list[dict]:
    """One row per method, mask and way of filling it.

    Masks: every detector with a threshold per quantile (``q0.95``...) and with the area of the true mask (``area``, which separates the
    quality of the localisation from the choice of the threshold), and ``oracle`` (the true mask: the best a mask can do). ``extras``:
    ``adaptive`` (a threshold that follows the clip: ``rel0.5``), ``fine`` (the mask of the main threshold restricted to the cells that
    stick out of the background in the STFT), ``fusion`` (the maps of the two models combined: ``and``, ``avg``), ``iterative`` (remove,
    look again, remove), ``shift`` (maps averaged over time shifts, same area as the main mask and as the true one), ``occlusion`` (the
    drop of the score when a block is removed), ``random`` (the main mask of each model moved to a wrong place: what any mask of that
    size achieves), ``grid`` (other widenings and smoothings of the fused mask), ``areas`` (the top 10-50% of every map, with moved
    controls: methods compared at the same area), ``calibrated`` (the map as the rank of each pixel among the normal pixels of its band,
    as a hard mask and as a gradual gain, no dilation). ``separator``: AudioSep, subtracting the source of the class of the anomaly
    (uses the label) and keeping what it extracts with the prompt "background noise". ``judges`` score the cleaned clips but make no
    mask. ``counterfactual``: the anomalous patches of PatchCore replaced by the normal patches it compared them with (``counterfactual``,
    see ``anomaly_counterfactual``), from the training clip it remembers (``train``) or from the closest normal patch of the same clip
    (``self``), once or iterated, and the same number of replacements on random patches (``random``). ``ceiling``: the same masks filled with the true background (``truefill``, the best any filling could do), and the clip replaced
    entirely by it (``ceiling reference``, which must give a recovery of 1: a check of the measure). ``bank``: frames of normal clips for
    the ``normal`` and ``nne`` fillings. ``processed``: the scores of normal clips put through
    the same procedure (see :func:`process_normals`), for ``pctnorm_<model>``.

    Each cleaned clip is judged against the background inside the clip (``mixture - anomaly``) and scored again by every model. As a
    control the same procedure is applied to that background alone: ``control_error_db`` is how much it changes it and
    ``pct_<model>_control`` where the score of the result falls. Without a model: ``outside_lsd_db``, how much the background changed
    where the true mask is not, and ``inside_band_db``, how far the level per band is inside it. ``save(key, cleaned)`` is called for the
    main threshold and filling of each method, and for the oracle.
    """
    reference = mixture - anomaly
    main_threshold = main_threshold or f"q{quantiles[0]:g}"
    main_q = float(main_threshold[1:])
    main_mode = main_mode or modes[0]
    scorers = {**detectors, **(judges or {})}
    maps, mixture_scores, reference_scores = {}, {}, {}
    for name, detector in scorers.items():
        maps[name], mixture_scores[name] = detector.map_and_score(mixture)
        reference_scores[name] = detector.map_and_score(reference)[1]
    limits = _limits(scorers, normal_quantile)
    variants = build_variants(detectors, mixture, maps, truth_mask, quantiles, main_q, main_mode, extras, bank, limits, iterations, relative,
                              margin_db, separator, prompt, reference, counterfactual)
    mixture_sdr = si_sdr(mixture, reference)
    reference_energy = float(reference.double() @ reference.double())
    reference_magnitude = _stft(reference)[0].abs()
    truth_stft = to_stft_grid(torch.as_tensor(truth_mask).float(), stft_frames(mixture.shape[0])) > 0.5
    zone = F.max_pool2d(truth_stft.float()[None, None], 9, stride=1, padding=4)[0, 0] > 0.5  # the true region, a little wider
    results = []  # (variant, filling, cleaned clip, mask, control clip)
    for variant in variants:
        for mode in variant["fills"] or modes:
            cleaned, mask = variant["apply"](mixture, mode)
            results.append((variant, mode, cleaned, mask, variant["apply"](reference, mode)[0]))
    clips = [r[2] for r in results] + [r[4] for r in results]
    scored = {name: detector.maps_and_scores(clips)[1] for name, detector in scorers.items()}
    rows = []
    for position, (variant, mode, cleaned, mask, control) in enumerate(results):
        if save is not None and variant["key"] and mode in (main_mode, "separate", "counterfactual"):
            save(variant["key"], cleaned)
        row = {"example": label, "mask": variant["mask"], "threshold": variant["threshold"], "mode": mode,
               "mask_fraction": float(mask.mean()) if mask is not None else float("nan"),
               "si_sdr_mixture": mixture_sdr, **removal_metrics(cleaned, mixture, anomaly)}
        row["si_sdr_gain"] = row["si_sdr_cleaned"] - mixture_sdr
        diff = control.double() - reference.double()
        row["control_error_db"] = float(max(10 * np.log10(max(float(diff @ diff), 1e-20) / max(reference_energy, 1e-20)), DB_FLOOR))
        row.update(extra.damage_metrics(_stft(cleaned)[0].abs(), reference_magnitude, zone))
        row.update({f"loc_{k}": v for k, v in variant["loc"].items()})
        for name, detector in scorers.items():
            after = float(scored[name][position])
            after_control = float(scored[name][len(results) + position])
            others = None if processed is None or mode not in (main_mode, "counterfactual") else processed.get((variant["mask"], variant["threshold"], name))
            row.update({f"score_{name}_mixture": mixture_scores[name], f"score_{name}_cleaned": after,
                        f"score_{name}_background": reference_scores[name],
                        f"pct_{name}_mixture": percentile_of(mixture_scores[name], detector.normal_scores),
                        f"pct_{name}_cleaned": percentile_of(after, detector.normal_scores),
                        f"pct_{name}_control": percentile_of(after_control, detector.normal_scores),
                        f"pctnorm_{name}": percentile_of(after, others) if others is not None else float("nan"),
                        f"recovery_{name}": score_recovery(mixture_scores[name], after, reference_scores[name]),
                        f"normal_{name}_cleaned": bool(after <= limits[name])})
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- figure
def save_figure(path: Path, mixture, background, maps: dict[str, np.ndarray], truth: np.ndarray, cleaned: dict[str, torch.Tensor]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from moviad.utilities.audio.beats_feature_extractor import BEATsFbank

    fbank = BEATsFbank()
    spec = lambda w: fbank(w.float().unsqueeze(0))[0, 0].T.numpy()  # noqa: E731  (mel bins x frames)
    panels = [("mixture", spec(mixture)), ("true background", spec(background)), ("ground-truth mask", truth.T)]
    panels += [(f"map: {name}", m.T) for name, m in maps.items()]
    panels += [(f"cleaned ({name})", spec(w)) for name, w in cleaned.items()]
    columns = 4
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 2.6 * rows))
    for axis in np.atleast_1d(axes).ravel():
        axis.axis("off")
    for axis, (title, image) in zip(np.atleast_1d(axes).ravel(), panels):
        axis.axis("on")
        axis.imshow(image, origin="lower", aspect="auto", cmap="magma")
        axis.set_title(title, fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_wav(path: Path, waveform: torch.Tensor, scale: float) -> None:
    """A 16-bit mono wav, with the standard library: torchaudio.save needs a backend that not every installation has."""
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    samples = ((waveform.float() * scale).clamp(-1, 1) * 32767).round().short().numpy()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(samples.tobytes())


# ---------------------------------------------------------------------------------------------- saved models
DEFAULT_PATCHCORE = "patchcore_beats_std_1pct"
PADIM_STATE = ("random_dimensions", "gauss_mean", "gauss_cov", "score_mean", "score_std", "fit_grid")


def trained_state(name: str, model) -> dict[str, torch.Tensor]:
    """What training changed, without BEATs (a pretrained, frozen copy of it is loaded again with the model).

    PatchCore: its buffers (the memory, the standardisation of the features and of the scores). Dinomaly: the bottleneck and the decoder.
    """
    if name == "dinomaly":
        return {k: v.detach().cpu() for k, v in model.trainable.state_dict().items()}
    if name == "padim":  # the Gaussians are plain attributes, not part of the state of the module
        return {k: torch.as_tensor(getattr(model, k)).detach().cpu() for k in PADIM_STATE if getattr(model, k) is not None}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("feature_extractor.")}


def checkpoint_meta(name: str, cfg: dict, background: str, snr: float, seed: int, train_size: int) -> dict:
    keys = ("backbone", "layers", "patchcore_band_banks", "patchcore_score_std", "patchcore_memory_fraction", "memory_bank_size", "epochs", "dinomaly_distance")
    return {"model": name, "background": background, "snr": float(snr), "seed": int(seed), "train_size": int(train_size),
            "config": {k: cfg.get(k) for k in keys}}


def save_checkpoint(name: str, model, folder: Path, meta: dict, stem: str | None = None) -> None:
    """``stem``: the file name (default: the model), so that two variants of one model do not overwrite each other."""
    stem = stem or name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(trained_state(name, model), folder / f"{stem}.pt")
    (folder / f"{stem}.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def load_checkpoint(name: str, model, folder: Path, meta: dict, stem: str | None = None) -> bool:
    """Load a saved model into ``model`` if it was trained with the same settings on the same data; False (nothing loaded) otherwise."""
    stem = stem or name
    weights, description = folder / f"{stem}.pt", folder / f"{stem}.json"
    if not (weights.exists() and description.exists()):
        return False
    if json.loads(description.read_text(encoding="utf-8")) != json.loads(json.dumps(meta)):
        print(f"{name}: the saved model in {folder} was trained with other settings: it is trained again", flush=True)
        return False
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if name == "padim":
        for key, value in state.items():
            if key == "random_dimensions":
                model.random_dimensions.data = value.to(model.random_dimensions.device)
            elif key in ("gauss_mean", "gauss_cov"):
                setattr(model, key, value.numpy())  # numpy, as PaDiM keeps them
            elif key == "fit_grid":
                model.fit_grid = tuple(int(v) for v in value)
            else:
                setattr(model, key, value)
        model._inference_cache = {}
    elif name == "dinomaly":
        model.trainable.load_state_dict(state)
    else:
        model.load_state_dict(state, strict=False)  # the BEATs weights are not in the file
    return True


def load_base_config(path: Path) -> dict:
    """The config with the defaults of the benchmark (``memory_bank_size``, ``batch_size``...): the runners load it this way, and the
    models are built here without passing through them."""
    from benchmark_common import load_config

    return load_config(Path(path).expanduser())


# ---------------------------------------------------------------------------------------------- the experiment
def summary_table(rows: list[dict], detectors: list[str], mode: str | None = None) -> str:
    """The rows of one way of filling (default: the first found), one per example, mask and threshold."""
    mode = mode or rows[0]["mode"]
    header = ["example", "mask", "threshold", "mask area", "anomaly removed (dB)", "background error (dB)", "control error (dB)"]
    for name in detectors:
        header += [f"{name}: score pct before", f"{name}: score pct after", f"{name}: normal?"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        if r["mode"] not in (mode, "subtract"):
            continue
        cells = [r["example"], r["mask"], r["threshold"], f"{100 * r['mask_fraction']:.0f}%", f"{r['anomaly_removed_db']:.1f}", f"{r['background_error_db']:.1f}",
                 f"{r['control_error_db']:.1f}"]
        for name in detectors:
            cells += [f"{r[f'pct_{name}_mixture']:.2f}", f"{r[f'pct_{name}_cleaned']:.2f}", "yes" if r[f"normal_{name}_cleaned"] else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def aggregate_table(rows: list[dict], detectors: list[str]) -> str:
    """Every mask, threshold and filling over the examples: medians of the dB columns (the errors are floored at -40 dB), the mean share
    of the anomaly score that was recovered (``recovery``: 1 = like the true background; clips with nothing to recover are left out)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["mask"], r["threshold"], r["mode"]), []).append(r)
    header = ["mask", "threshold", "fill", "examples", "mask area", "anomaly removed (dB, median)", "background error (dB, median)",
              "control error (dB, median)", "pixel AUC", "IoU"]
    header += [f"{name}: recovery" for name in detectors] + ["recovery (mean of the models)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    def stat(values, how=np.nanmean):
        values = [float(v) for v in values if v != "" and v is not None]
        return float(how(values)) if values and not np.all(np.isnan(values)) else float("nan")

    for (mask, threshold, mode), group in groups.items():
        recoveries = [stat([r.get(f"recovery_{name}", "") for r in group]) for name in detectors]
        cells = [mask, threshold, mode, str(len(group)), f"{100 * stat([r['mask_fraction'] for r in group]):.0f}%",
                 f"{stat([r['anomaly_removed_db'] for r in group], np.nanmedian):.1f}",
                 f"{stat([r['background_error_db'] for r in group], np.nanmedian):.1f}",
                 f"{stat([r['control_error_db'] for r in group], np.nanmedian):.1f}",
                 f"{stat([r.get('loc_pixel_auc', '') for r in group]):.2f}", f"{stat([r.get('loc_iou', '') for r in group]):.2f}"]
        cells += [f"{v:.2f}" for v in recoveries] + [f"{stat(recoveries):.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_blind(output: Path, label: str, folder: Path, keys: list[str]) -> None:
    """The blind listening test: the cleaned clips of an example as ``A.wav``, ``B.wav``... in a random (seeded) order, with the input and
    the true background; ``blind_key.csv`` (outside the folder) says which is which and ``blind/scores.csv`` is the sheet to fill."""
    import zlib

    order = list(np.random.default_rng(zlib.crc32(label.encode())).permutation(len(keys)))
    target = output / "blind" / label
    target.mkdir(parents=True, exist_ok=True)
    for source, name in (("1_before.wav", "input.wav"), ("5_true_background.wav", "reference_background.wav")):
        if (folder / source).exists():
            shutil.copyfile(folder / source, target / name)
    scores, key = output / "blind" / "scores.csv", output / "blind_key.csv"
    for path, header in ((scores, "example,clip,anomaly_removed_0_to_5,background_quality_0_to_5,notes"), (key, "example,clip,method")):
        if not path.exists():
            path.write_text(header + "\n", encoding="utf-8")
    with scores.open("a", encoding="utf-8") as score_file, key.open("a", encoding="utf-8") as key_file:
        for position, index in enumerate(order):
            letter = "ABCDEFGHIJ"[position]
            shutil.copyfile(folder / AFTER_FILES[keys[index]], target / f"{letter}.wav")
            score_file.write(f"{label},{letter},,,\n")
            key_file.write(f"{label},{letter},{keys[index]}\n")


def run_combo(base: dict, background_name: str, snr: float, seed: int, examples: int, output: Path, quantiles: tuple[float, ...],
              models_dir: Path | None = None, retrain: bool = False, modes: tuple[str, ...] = ("sample", "replace", "cap", "nmf"),
              main_quantile: float | None = None, main_mode: str | None = None, extras: tuple[str, ...] = EXTRAS,
              separator=None, iterations: int = 3, judge: str | None = "padim", bank_clips: int = 12, normals: int = 16,
              normals_out: list | None = None, inpaint_steps: int = 3000, patchcore_variant: str = DEFAULT_PATCHCORE) -> list[dict]:
    from moviad.datasets.audio_dataset import SpectrogramBinarizer
    from benchmark_common import fit_model, make_model, resolve_device, set_seed
    from run_beats_benchmark import build_config
    from run_envmix import build_loaders

    configs = {"patchcore": build_config(base, "envmix", patchcore_variant, str(output), [seed], [seed]),
               "dinomaly": build_config(base, "envmix", "dinomaly_beats", str(output), [seed], [seed])}
    if judge:
        configs[judge] = build_config(base, "envmix", f"{judge}_beats", str(output), [seed], [seed])
    config = configs["patchcore"]
    device = resolve_device(config.get("device", "auto"))
    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:7.1f} s] {message}", flush=True)

    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        log(f"device {torch.cuda.get_device_name(device)}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    set_seed(seed)
    # one dataset for both models: they have to see the same clips
    log("loading UrbanSound8K and ESC-50 (if nothing happens for 5 minutes the position of the program is printed)")
    faulthandler.dump_traceback_later(300, repeat=True)
    try:
        train_dataset, test_dataset, train_loader, test_loader, _ = build_loaders(config, background_name, snr, seed, False, "patchcore")
    finally:
        faulthandler.cancel_dump_traceback_later()
    log(f"data ready: {len(train_dataset)} training clips")
    input_size = tuple(int(d) for d in test_dataset.img_shape[1:])
    detectors = {}
    folder_models = None if models_dir is None else models_dir / f"{background_name}_snr{snr:g}_seed{seed}"
    stems = {name: name for name in configs}
    if patchcore_variant != DEFAULT_PATCHCORE:  # another file: the saved 1% model is kept
        stems["patchcore"] = f"patchcore-{patchcore_variant}"
    for name, cfg in configs.items():
        log(f"{name}: building the model")
        model = make_model(name, cfg, device, input_size, class_name=background_name)
        meta = checkpoint_meta(name, cfg, background_name, snr, seed, len(train_dataset))
        if folder_models is not None and not retrain and load_checkpoint(name, model, folder_models, meta, stems[name]):
            print(f"{name}: model loaded from {folder_models}", flush=True)
        else:
            log(f"{name}: training")
            fit_model(name, model, train_loader, test_loader, cfg, device, False)
            if folder_models is not None:
                save_checkpoint(name, model, folder_models, meta, stems[name])
                print(f"{name}: model saved in {folder_models}", flush=True)
        model.eval()
        detectors[name] = Detector(name, model.to(device), device)
    judges = {judge: detectors.pop(judge)} if judge else {}
    every = {**detectors, **judges}
    bank = None
    if "normal" in modes or "nne" in modes:
        step = max(1, len(train_dataset) // bank_clips)
        bank = normal_bank([torch.as_tensor(train_dataset[i]) for i in range(0, len(train_dataset), step)][:bank_clips])
    def training_clips() -> list[torch.Tensor]:
        length = int(torch.as_tensor(train_dataset[0]).shape[-1])
        clips = [torch.as_tensor(train_dataset[i]).float().reshape(-1) for i in range(len(train_dataset))]
        return [F.pad(c, (0, max(0, length - c.shape[0])))[:length] for c in clips]

    inpainter = None
    if "inpaint" in modes:
        from anomaly_inpainter import load_or_train

        clips = training_clips()
        log_magnitudes = torch.stack([torch.log(_stft(c)[0].abs() + 1e-5) for c in clips])
        log(f"inpainter: {len(clips)} normal training clips")
        inpainter = load_or_train(log_magnitudes, device, folder_models, {"background": background_name, "snr": float(snr), "seed": int(seed),
                                  "train_size": len(clips)}, inpaint_steps, retrain, log)
    resources = FillResources(bank, inpainter) if (bank is not None or inpainter is not None) else None
    # thresholds and normal scores from the normal clips of the test set
    labels, normal_maps, normal_clips = [], {name: [] for name in every}, []
    normal_scores = {name: [] for name in every}
    log("scoring the test clips for the thresholds")
    for images, label_batch, _masks, _tmp, _ in test_loader:
        for name, detector in every.items():
            maps, scores, _ = detector.model(images.float().to(device))
            keep = (label_batch == 0).nonzero().flatten().tolist()
            normal_maps[name] += [maps[i, 0].detach().cpu().numpy() for i in keep]
            normal_scores[name] += [float(scores[i]) for i in keep]
        labels += [int(x) for x in label_batch]
        normal_clips += [images[i].float() for i in (label_batch == 0).nonzero().flatten().tolist()]
    for name, detector in every.items():
        pixels = np.concatenate([m.ravel() for m in normal_maps[name]])
        detector.thresholds = {q: float(np.quantile(pixels, q)) for q in quantiles}
        detector.normal_scores = np.asarray(normal_scores[name])
        detector.calibration = extra.band_quantile_table(normal_maps[name])
    main_q = quantiles[0] if main_quantile is None else main_quantile
    first_mode = main_mode or modes[0]
    counterfactual = None
    if "counterfactual" in extras and "patchcore" in detectors and hasattr(detectors["patchcore"].model, "memory_bank"):
        from anomaly_counterfactual import PatchCoreCounterfactual, load_or_build_provenance

        clips = torch.stack(training_clips())
        model = detectors["patchcore"].model
        provenance = load_or_build_provenance(model, clips, folder_models, {"background": background_name, "snr": float(snr), "seed": int(seed),
                                              "train_size": int(clips.shape[0]), "variant": patchcore_variant}, stems["patchcore"], log)
        counterfactual = PatchCoreCounterfactual(model, clips, provenance)
        taus = counterfactual.fit_thresholds(normal_clips, (0.95, 0.99))
        log("counterfactual: patch thresholds " + ", ".join(f"q{q:g} = {t:.3f}" for q, t in taus.items()))
    processed = None
    if normals > 0 and normal_clips:
        log(f"normal clips put through the same procedure: {min(normals, len(normal_clips))}")
        processed = process_normals(detectors, normal_clips[:normals], quantiles, main_q, first_mode, extras, resources, iterations, judges=judges,
                                    counterfactual=counterfactual)
        if normals_out is not None:
            normals_out += [{"combo": f"{background_name}:{snr:g}", "mask": "none", "threshold": "raw", "model": n,
                             "scores": " ".join(f"{v:.6g}" for v in d.normal_scores)} for n, d in every.items()]
            normals_out += [{"combo": f"{background_name}:{snr:g}", "mask": m, "threshold": t, "model": n, "scores": " ".join(f"{v:.6g}" for v in values)}
                            for (m, t, n), values in processed.items()]
    underlying = test_dataset.dataset  # the AudioAnomalyDataset: the clips, their true background and the anomaly
    chosen = pick_examples(getattr(underlying, "anomaly_category_mapping", {}), labels, examples)
    rows = []
    for number, index in enumerate(chosen, 1):
        log(f"example {number}/{len(chosen)}: clip {index}")
        sample = underlying.dataset[index]
        energy = np.asarray(test_dataset[index][2]).squeeze()
        truth = SpectrogramBinarizer.by_energy_threshold(0.4, energy)
        category = underlying.anomaly_category_mapping[index]
        label = f"{background_name}_snr{snr:g}_{category}_{index}"
        folder = output / "examples" / label
        scale = 0.9 / float(sample.audio_clip.abs().max().clamp_min(1e-8))
        cleaned_audio = {}

        def save(variant, cleaned, folder=folder, scale=scale):
            cleaned_audio[variant] = cleaned
            save_wav(folder / AFTER_FILES[variant], cleaned, scale)

        background, anomaly = split_mixture(sample.audio_clip, sample.bg_clip, sample.anomaly_clip)  # see split_mixture and the README
        new_rows = process_example(detectors, sample.audio_clip, anomaly, truth, label, quantiles=quantiles, modes=modes, save=save,
                                main_threshold=None if main_quantile is None else f"q{main_quantile:g}", main_mode=main_mode,
                                extras=extras, separator=separator, prompt=str(category).replace("_", " "), iterations=iterations,
                                judges=judges, bank=resources, processed=processed, counterfactual=counterfactual)
        seconds = (sample.anomaly_end_idx - sample.anomaly_start_idx) / SAMPLE_RATE
        for row in new_rows:
            row.update({"combo": f"{background_name}:{snr:g}", "background": background_name, "clip_snr": float(snr), "anomaly_class": str(category), "anomaly_seconds": float(seconds)})
        rows += new_rows
        save_wav(folder / "1_before.wav", sample.audio_clip, scale)  # the same scale for every file of the example: the levels are comparable
        save_wav(folder / "5_true_background.wav", background, scale)
        save_wav(folder / "6_anomaly_only.wav", anomaly, scale)
        write_blind(output, label, folder, [k for k in BLIND_KEYS if k in cleaned_audio])
        maps = {name: d.map_and_score(sample.audio_clip)[0] for name, d in detectors.items()}
        try:  # the audio and the numbers are already written: a problem with the figure must not stop the run
            save_figure(folder / "figure.png", sample.audio_clip, background, maps, truth,
                        {k: v for k, v in cleaned_audio.items() if k in BLIND_KEYS})
        except Exception as error:  # noqa: BLE001
            print(f"figure not written for {label}: {error!r}", flush=True)
    log(f"{len(chosen)} examples done")
    del detectors, judges, every
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/paper_benchmark/anomaly_removal"))
    parser.add_argument("--combos", nargs="+", default=list(DEFAULT_COMBOS), metavar="BACKGROUND:SNR_DB")
    parser.add_argument("--examples-per-combo", type=int, default=6)
    parser.add_argument("--judge", choices=("padim", "none"), default="padim", help="a third model that scores the cleaned clips and makes no mask")
    parser.add_argument("--seed", type=int, default=1, help="not 0: with 0 the contamination of EnvMix is not seeded")
    parser.add_argument("--quantiles", nargs="+", type=float, default=[0.9, 0.95, 0.99],
                        help="the map thresholds: these quantiles of the pixels of the normal test clips (every one is evaluated)")
    parser.add_argument("--modes", nargs="+", choices=FILLS, default=["sample", "inpaint"], help="how the masked part is filled (normal, nne, replace, cap, nmf and similar are weaker)")
    parser.add_argument("--patchcore-variant", choices=("patchcore_beats_std_1pct", "patchcore_beats_std"), default=DEFAULT_PATCHCORE,
                        help="patchcore_beats_std: memory of 30000 patches (saved apart from the 1%% one)")
    parser.add_argument("--inpaint-steps", type=int, default=3000, help="training steps of the inpainter of each background (saved with the models)")
    parser.add_argument("--normals", type=int, default=16, help="normal test clips put through the same procedure, for the comparison with processed normals")
    parser.add_argument("--main-quantile", type=float, default=0.95, help="the threshold of the wav files and of the main table")
    parser.add_argument("--main-mode", choices=FILLS, default="sample", help="the way of filling of the wav files and of the main table")
    parser.add_argument("--extras", nargs="*", choices=EXTRAS, default=list(EXTRAS), help="the families of methods to try besides the plain thresholds")
    parser.add_argument("--iterations", type=int, default=3, help="the maximum number of rounds of the iterative removal")
    parser.add_argument("--audiosep-python", help="python of an environment with AudioSep installed: enables the AudioSep separation")
    parser.add_argument("--audiosep-dir", type=Path, help="the AudioSep repository (it holds config/ and checkpoint/)")
    parser.add_argument("--audiosep-checkpoint", type=Path, help="default: <audiosep-dir>/checkpoint/audiosep_base_4M_steps.ckpt")
    parser.add_argument("--models-dir", type=Path, default=Path("results/paper_benchmark/anomaly_removal_models"),
                        help="where the trained models are saved and loaded from (a repeated run does not train again)")
    parser.add_argument("--retrain", action="store_true", help="train again even if a saved model exists")
    parser.add_argument("--no-save", action="store_true", help="do not save or load models")
    args = parser.parse_args()
    base = load_base_config(args.base_config)
    quantiles = tuple(sorted(set(args.quantiles) | {args.main_quantile}))
    separator = None
    if args.audiosep_python:
        if not args.audiosep_dir:
            parser.error("--audiosep-python needs --audiosep-dir")
        separator = AudioSepSeparator(args.audiosep_python, args.audiosep_dir, args.audiosep_checkpoint)
    all_rows: list[dict] = []
    normal_records: list[dict] = []
    for stale in (args.output_dir / "blind_key.csv", args.output_dir / "blind" / "scores.csv"):
        stale.unlink(missing_ok=True)
    for combo in args.combos:
        background, snr = combo.rsplit(":", 1)
        print(f"\n===== {background} at {float(snr):g} dB", flush=True)
        all_rows += run_combo(base, background, float(snr), args.seed, args.examples_per_combo, args.output_dir, quantiles,
                              None if args.no_save else args.models_dir, args.retrain, tuple(args.modes), args.main_quantile, args.main_mode,
                              tuple(args.extras), separator, args.iterations, None if args.judge == "none" else args.judge, normals=args.normals,
                              normals_out=normal_records, inpaint_steps=args.inpaint_steps, patchcore_variant=args.patchcore_variant)
        if all_rows:  # written after every combo: a crash keeps what is done
            args.output_dir.mkdir(parents=True, exist_ok=True)
            fields = list(dict.fromkeys(k for row in all_rows for k in row))
            with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(all_rows)
            if normal_records:
                with (args.output_dir / "processed_normals.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["combo", "mask", "threshold", "model", "scores"])
                    writer.writeheader()
                    writer.writerows(normal_records)
            detector_names = ["patchcore", "dinomaly"] + ([] if args.judge == "none" else [args.judge])
            (args.output_dir / "summary.md").write_text(summary_table(all_rows, detector_names, args.main_mode) + "\n", encoding="utf-8")
            (args.output_dir / "aggregate.md").write_text(aggregate_table(all_rows, detector_names) + "\n", encoding="utf-8")
            (args.output_dir / "README.md").write_text(README, encoding="utf-8")
    if all_rows:
        from anomaly_removal_report import write_report

        write_report(args.output_dir / "metrics.csv", args.output_dir / "report.md")
        archive = shutil.make_archive(str(args.output_dir), "zip", root_dir=args.output_dir)  # the folder to download
        print(f"\nResults in {args.output_dir}\nZip to download: {archive}")
    else:
        print("\nNo example was produced")


if __name__ == "__main__":
    main()
