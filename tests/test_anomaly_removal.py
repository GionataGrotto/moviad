import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_benchmark"))

import anomaly_removal as ar  # noqa: E402
from moviad.utilities.audio.beats_feature_extractor import BEATsFbank, BEATsFeatureExtractor  # noqa: E402

SR = 16000


def make_clip(seconds=4.0, seed=0):
    """Stationary noise + a 1 kHz tone between 1.5 s and 2.5 s: ``(mixture, background, tone)``."""
    generator = torch.Generator().manual_seed(seed)
    n = int(SR * seconds)
    background = torch.randn(n, generator=generator) * 0.05
    t = torch.arange(n) / SR
    tone = torch.sin(2 * torch.pi * 1000 * t) * 0.5 * ((t > 1.5) & (t < 2.5)).float()
    return background + tone, background, tone


def tone_mask(frames, bins=128, low=40, high=80):
    """The region of the tone in the filterbank grid: the frames of 1.5-2.5 s and the mel bins around 1 kHz."""
    mask = torch.zeros(frames, bins)
    mask[145:255, low:high] = 1.0
    return mask


def test_the_filterbank_grid_maps_onto_the_stft_grid_in_time_and_frequency():
    frames = BEATsFeatureExtractor.fbank_shape(SR * 4)[0]
    grid = ar.to_stft_grid(torch.zeros(frames, 128), 401)
    assert grid.shape == (ar.N_FFT // 2 + 1, 401)
    band = torch.zeros(frames, 128)
    band[:, 100] = 1.0  # a high mel bin
    grid = ar.to_stft_grid(band, 401)
    peak = int(grid.mean(dim=1).argmax())
    assert peak * SR / ar.N_FFT > 3000  # it lands on a high frequency
    column = torch.zeros(frames, 128)
    column[200, :] = 1.0  # one filterbank frame: samples 32000-32400, centred at 2.0125 s
    grid = ar.to_stft_grid(column, 401)
    assert abs(int(grid.mean(dim=0).argmax()) * ar.HOP / SR - 2.0125) < 0.02


def test_removing_the_masked_region_brings_the_audio_back_towards_the_background():
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    cleaned = ar.remove_anomaly(mixture, tone_mask(frames, low=35, high=85))
    assert cleaned.shape == mixture.shape
    assert ar.si_sdr(cleaned, background) > ar.si_sdr(mixture, background) + 5  # the tone is gone: several dB closer to the background
    assert cleaned.abs().max() < mixture.abs().max()


def test_an_empty_mask_changes_nothing_and_the_processing_never_adds_energy():
    mixture, _, _ = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    untouched = ar.remove_anomaly(mixture, torch.zeros(frames, 128))
    assert torch.allclose(untouched, mixture, atol=1e-4)
    everything = ar.remove_anomaly(mixture, torch.ones(frames, 128))
    assert everything.pow(2).sum() <= mixture.pow(2).sum() * 1.001


def test_si_sdr_is_scale_invariant_and_high_for_a_copy():
    generator = torch.Generator().manual_seed(0)
    reference = torch.randn(8000, generator=generator)
    assert ar.si_sdr(reference * 3.0, reference) > 60
    noisy = reference + 0.3 * torch.randn(8000, generator=generator)  # about 10 dB
    assert 8 < ar.si_sdr(noisy, reference) < 12


def test_the_mask_is_the_map_above_the_threshold_with_soft_edges():
    anomaly_map = torch.zeros(40, 20)
    anomaly_map[10:20, 5:10] = 2.0
    mask = ar.maps_to_mask(anomaly_map, tau=1.0)
    assert mask[15, 7] == 1.0 and mask[35, 15] == 0.0
    assert 0 < mask[8, 7] < 1  # a soft edge around the region
    assert ar.maps_to_mask(anomaly_map, tau=5.0).sum() == 0


def test_the_examples_are_anomalous_clips_of_different_classes():
    categories = {1: "dog", 2: "dog", 3: "frog", 5: "sheep", 6: "frog"}
    assert ar.pick_examples(categories, [0, 1, 1, 1, 0, 1, 1], 3) == [1, 3, 5]
    assert ar.pick_examples(categories, [0, 1, 1, 1, 0, 1, 1], 2) == [1, 3]
    assert ar.percentile_of(0.5, np.array([0.1, 0.2, 0.9, 1.0])) == 0.5


class EnergyDetector:
    """A stand-in for a model: the map is the energy of the filterbank above the median of its frequency, the score the largest value."""

    def __init__(self):
        self.fbank = BEATsFbank()

    def __call__(self, waveforms):
        spec = self.fbank(waveforms)[:, 0]  # (B, frames, 128)
        maps = (spec - spec.median(dim=1, keepdim=True).values).unsqueeze(1)
        return maps, maps.flatten(1).amax(dim=1), None


def test_the_experiment_scores_the_cleaned_clip_with_every_detector_and_against_the_true_background(tmp_path):
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    detector = ar.Detector("energy", EnergyDetector(), torch.device("cpu"))
    normal_maps, normal_scores = [], []
    for seed in range(1, 31):  # enough normal clips for the percentile not to be decided by a few of them
        _, normal, _ = make_clip(seed=seed)
        m, s = detector.map_and_score(normal)
        normal_maps.append(m)
        normal_scores.append(s)
    pixels = np.concatenate([m.ravel() for m in normal_maps])
    detector.thresholds = {0.9: float(np.quantile(pixels, 0.9)), 0.99: float(np.quantile(pixels, 0.99))}
    detector.normal_scores = np.array(normal_scores)
    saved = {}
    truth = tone_mask(frames, low=30, high=90).numpy()
    rows = ar.process_example({"energy": detector}, mixture, tone, truth, "demo", quantiles=(0.99, 0.9), modes=("replace", "cap"),
                              save=lambda v, w: saved.update({v: w}), extras=())
    assert {(r["mask"], r["threshold"]) for r in rows} == {("energy", "q0.99"), ("energy", "q0.9"), ("energy", "area"), ("oracle", "truth")}
    assert len(rows) == 8 and set(saved) == {"energy", "oracle"}  # saved: the main threshold (the first) and the oracle
    for row in rows:
        if row["mask"] == "oracle" or row["threshold"] == "q0.99":
            continue
        assert row["anomaly_removed_db"] > 6 and row["si_sdr_gain"] > 3
        assert row["pct_energy_mixture"] == 1.0 and row["pct_energy_cleaned"] <= row["pct_energy_mixture"]
    oracle = [r for r in rows if r["mask"] == "oracle" and r["mode"] == "replace"][0]
    assert oracle["anomaly_removed_db"] > 10 and oracle["background_error_db"] < -5
    assert oracle["score_energy_cleaned"] < 0.6 * oracle["score_energy_mixture"]
    tight = tone_mask(frames, low=41, high=47).numpy()  # the pixels that really hold the tone
    assert ar.localisation_metrics(detector.map_and_score(mixture)[0], tight, detector.thresholds[0.99])["pixel_auc"] > 0.9
    assert all(np.isfinite(r["control_error_db"]) and 0 <= r["pct_energy_control"] <= 1 for r in rows)
    assert ar.summary_table(rows, ["energy"], "replace").count(chr(10)) == 5
    assert ar.aggregate_table(rows, ["energy"]).count(chr(10)) == 9
    assert ar.score_recovery(4.0, 2.0, 1.0) == pytest.approx(2 / 3) and np.isnan(ar.score_recovery(2.0, 1.0, 1.9))


def _toy_detector(limit_quantile=0.99):
    detector = ar.Detector("energy", EnergyDetector(), torch.device("cpu"))
    maps, scores = [], []
    for seed in range(1, 21):
        m, s = detector.map_and_score(make_clip(seed=seed)[1])
        maps.append(m)
        scores.append(s)
    pixels = np.concatenate([m.ravel() for m in maps])
    detector.thresholds = {0.95: float(np.quantile(pixels, 0.95))}
    detector.normal_scores = np.array(scores)
    return detector


def test_every_family_of_methods_gives_rows_with_the_control_and_the_files_to_save():
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    detector = _toy_detector()
    saved = {}
    rows = ar.process_example({"energy": detector}, mixture, tone, tone_mask(frames, low=30, high=90).numpy(), "demo", quantiles=(0.95,),
                              modes=("sample", "nmf"), save=lambda k, w: saved.update({k: w}), main_mode="sample", iterations=2)
    thresholds = {r["threshold"] for r in rows}
    assert {"q0.95", "area", "rel0.5", "q0.95+fine", "q0.95x2", "truth"} <= thresholds
    assert {"energy", "energy+fine", "energy+iter", "oracle"} <= set(saved)
    assert {r["mode"] for r in rows} == {"sample", "nmf", "truefill"} and all(k in ar.AFTER_FILES for k in ("patchcore", "dinomaly", "patchcore+fine", "dinomaly+fine", "fused", "patchcore+iter", "dinomaly+iter", "audiosep", "audiosep-bg", "oracle"))
    oracle = [r for r in rows if r["mask"] == "oracle" and r["mode"] == "nmf"][0]
    assert oracle["anomaly_removed_db"] > 8


def test_a_separator_is_subtracted_and_a_normal_clip_is_left_alone_by_the_iterative_removal():
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    detector = _toy_detector()
    prompts = []

    def perfect(waveform, prompt):  # a separator that knows the tone and the background
        prompts.append(prompt)
        return background if prompt == "background noise" else tone

    rows = ar.process_example({"energy": detector}, mixture, tone, tone_mask(frames, low=30, high=90).numpy(), "demo", quantiles=(0.95,),
                              modes=("sample",), extras=("iterative",), separator=perfect, prompt="car horn", iterations=2)
    audiosep = [r for r in rows if r["mask"] == "audiosep-class"][0]
    kept = [r for r in rows if r["mask"] == "audiosep-bg"][0]
    assert audiosep["mode"] == kept["mode"] == "separate" and audiosep["anomaly_removed_db"] > 40 and kept["anomaly_removed_db"] > 40
    assert prompts == ["car horn", "car horn", "background noise", "background noise"]  # each: the clip and its control
    iterative = [r for r in rows if r["threshold"] == "q0.95x2"][0]
    normal_clip = make_clip(seed=99)[1]
    cleaned, union = ar.iterative_remove(detector, normal_clip, detector.thresholds[0.95], "sample", 2, float("inf"))
    assert torch.equal(cleaned, normal_clip) and union.sum() == 0  # the score is below the limit: nothing to remove
    assert iterative["anomaly_removed_db"] > 3


def test_the_fine_mask_keeps_only_what_sticks_out_and_the_fusion_needs_both_models():
    mixture, _, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    coarse = ar.to_stft_grid(tone_mask(frames, low=20, high=110), ar.stft_frames(mixture.shape[0]))
    fine = ar.refine_mask(mixture, coarse, margin_db=6.0)
    assert fine.mean() < coarse.mean() and fine.mean() > 0  # the tone (1.5-2.5 s, around 1 kHz) is inside the large coarse mask
    maps = {"a": np.array([[2.0, 0.5], [2.0, 2.0]]), "b": np.array([[2.0, 2.0], [0.5, 2.0]])}
    taus = {"a": 1.0, "b": 1.0}
    assert (ar.fuse_maps(maps, taus, "and") > 1).tolist() == [[True, False], [False, True]]
    assert (ar.fuse_maps(maps, taus, "avg") > 1).all()
    assert ar.normalise_map(np.array([2.0]), 2.0)[0] == 1.0 and ar.normalise_map(np.array([0.0]), -1.0)[0] == 2.0
    assert 0.0 < ar.adaptive_threshold(np.array([0.0, 4.0]), 0.5) == 2.0


@pytest.mark.parametrize("loudness", [0.2, 8.0])  # without and with the normalisation of a mixture that would clip
def test_the_background_and_the_anomaly_are_taken_with_the_level_they_have_in_the_mixture(loudness):
    from moviad.datasets.audio_dataset import AudioAnomalyDataset

    _, background, tone = make_clip()
    background = background * loudness
    stored_anomaly = tone.clone()
    mixture = AudioAnomalyDataset._mix_signal_with_noise(background, stored_anomaly, -6.0)  # scales stored_anomaly in place
    stored_background = background * 0.8
    assert (mixture.abs().max() >= 0.999) == (loudness > 1)
    found_background, found_anomaly = ar.split_mixture(mixture, stored_background, stored_anomaly)
    assert torch.allclose(found_background + found_anomaly, mixture, atol=1e-5)
    correlation = torch.corrcoef(torch.stack([found_background, background]))[0, 1]
    assert correlation > 0.9999  # the background alone, nothing of the anomaly left in it


def test_the_removal_metrics_tell_an_untouched_clip_from_a_clean_one():
    mixture, background, tone = make_clip()
    untouched = ar.removal_metrics(mixture, mixture, tone)
    assert abs(untouched["anomaly_left"] - 1) < 1e-6 and abs(untouched["anomaly_removed_db"]) < 1e-3
    clean = ar.removal_metrics(background, mixture, tone)
    assert clean["anomaly_removed_db"] > 40 and clean["background_error_db"] == ar.DB_FLOOR
    half = ar.removal_metrics(background + 0.5 * tone, mixture, tone)
    assert abs(half["anomaly_removed_db"] - 6.02) < 0.1


def test_replace_fills_the_masked_cells_with_the_background_and_cap_only_lowers_them():
    generator = torch.Generator().manual_seed(3)
    background = torch.randn(SR * 4, generator=generator) * 0.05
    frames = BEATsFeatureExtractor.fbank_shape(background.shape[0])[0]
    mask = tone_mask(frames, low=35, high=85)
    quiet_hole = background.clone()
    quiet_hole[24000:40000] *= 0.1  # a region quieter than the background: cap leaves it, replace raises it
    replaced = ar.remove_anomaly(quiet_hole, mask, mode="replace")
    capped = ar.remove_anomaly(quiet_hole, mask, mode="cap")
    assert replaced[24000:40000].pow(2).mean() > capped[24000:40000].pow(2).mean()
    sampled = ar.remove_anomaly(quiet_hole, mask, mode="sample")
    assert sampled.shape == quiet_hole.shape and torch.isfinite(sampled).all()
    mixture, background_only, tone = make_clip()
    cleaned = ar.remove_anomaly(mixture, tone_mask(frames, low=35, high=85), mode="sample")
    assert ar.removal_metrics(cleaned, mixture, tone)["anomaly_removed_db"] > 8
    nmf = ar.remove_anomaly(quiet_hole, mask, mode="nmf")
    assert nmf.shape == quiet_hole.shape and torch.isfinite(nmf).all()
    with pytest.raises(ValueError):
        ar.remove_anomaly(quiet_hole, mask, mode="other")


# ---------------------------------------------------------------------------------------------- saved models
class _LevelExtractor:
    """Waveform [B, 32] -> a feature map [B, 6, 8, 4] whose level is the waveform (as in the PatchCore target tests)."""

    quantized = False

    def __init__(self):
        self.device = torch.device("cpu")

    def to(self, device):
        return self

    def __call__(self, batch):
        grid = batch.reshape(batch.shape[0], 1, 8, 4)
        return [grid.expand(-1, 6, -1, -1).contiguous()]


def _patchcore():
    from moviad.models.audio.patchcore.patchcore import PatchCore

    model = PatchCore(device=torch.device("cpu"), input_size=(8, 4), feature_extractor=_LevelExtractor(), memory_bank_size=64, num_neighbors=3,
                      blur=False, band_banks=True, score_standardization="band", holdout_fraction=0.25)
    model.feature_pooler = torch.nn.Identity()
    return model


def test_a_saved_patchcore_scores_exactly_like_the_one_that_was_trained(tmp_path):
    clips = torch.utils.data.DataLoader(torch.randn(40, 32) * 0.1, batch_size=4)
    trained = _patchcore()
    trained.fit(clips)
    trained.eval()
    meta = ar.checkpoint_meta("patchcore", {"backbone": "BEATs", "patchcore_memory_fraction": 0.01}, "siren", 0.0, 1, 40)
    ar.save_checkpoint("patchcore", trained, tmp_path, meta)
    assert (tmp_path / "patchcore.pt").exists() and not any(k.startswith("feature_extractor.") for k in torch.load(tmp_path / "patchcore.pt"))

    fresh = _patchcore()
    assert ar.load_checkpoint("patchcore", fresh, tmp_path, meta) is True
    fresh.eval()
    test = torch.randn(6, 32) * 0.1
    test[3] += 2.0  # an anomalous clip
    for a, b in zip(trained(test), fresh(test)):
        assert torch.allclose(a, b)


def test_a_saved_dinomaly_restores_its_trainable_part_and_a_changed_setting_means_training_again(tmp_path):
    from types import SimpleNamespace

    def model():
        return SimpleNamespace(trainable=torch.nn.ModuleList([torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)]))

    trained = model()
    meta = ar.checkpoint_meta("dinomaly", {"backbone": "BEATs", "epochs": 12}, "drilling", -6.0, 1, 500)
    ar.save_checkpoint("dinomaly", trained, tmp_path, meta)
    fresh = model()
    assert ar.load_checkpoint("dinomaly", fresh, tmp_path, meta) is True
    for a, b in zip(trained.trainable.parameters(), fresh.trainable.parameters()):
        assert torch.equal(a, b)
    other = ar.checkpoint_meta("dinomaly", {"backbone": "BEATs", "epochs": 4}, "drilling", -6.0, 1, 500)  # trained for fewer epochs
    assert ar.load_checkpoint("dinomaly", model(), tmp_path, other) is False
    assert ar.load_checkpoint("dinomaly", model(), tmp_path / "missing", meta) is False


def test_the_base_config_gets_the_defaults_of_the_benchmark(tmp_path):
    """The DCASE config has no memory_bank_size: the models are built here without the runners that add the defaults (a KeyError on the server)."""
    import json

    from run_beats_benchmark import build_config

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"device": "auto", "batch_size": 4, "num_workers": 0, "knn_beats_checkpoint": "x.pt", "knn_beats_code_dir": "beats",
                                "mimii": {"dataset_path": "m"}, "envmix": {"urban_path": "u", "esc50_path": "e", "seeds": [0]}}), encoding="utf-8")
    base = ar.load_base_config(path)
    for variant in ("patchcore_beats_std_1pct", "dinomaly_beats"):
        config = build_config(base, "envmix", variant, "out", [1], [1])
        assert config["memory_bank_size"] and config["batch_size"] == 4 and config["backbone"] == "BEATs" and config["envmix"]["esc50_path"] == "e"
    assert build_config(base, "envmix", "patchcore_beats_std_1pct", "out", [1], [1])["patchcore_memory_fraction"] == 0.01


def test_a_wav_is_written_with_the_standard_library_and_reads_back(tmp_path):
    import wave

    t = torch.arange(16000) / SR
    tone = torch.sin(2 * torch.pi * 440 * t)
    ar.save_wav(tmp_path / "sub" / "tone.wav", tone, scale=0.5)
    with wave.open(str(tmp_path / "sub" / "tone.wav"), "rb") as handle:
        assert (handle.getnchannels(), handle.getsampwidth(), handle.getframerate(), handle.getnframes()) == (1, 2, 16000, 16000)
        data = np.frombuffer(handle.readframes(16000), dtype=np.int16)
    assert abs(data.max() / 32767 - 0.5) < 0.01  # the scale is applied
    ar.save_wav(tmp_path / "loud.wav", tone * 10, scale=1.0)  # clipped, never wrapped around
    with wave.open(str(tmp_path / "loud.wav"), "rb") as handle:
        assert np.frombuffer(handle.readframes(16000), dtype=np.int16).max() == 32767


# ---------------------------------------------------------------------------------------------- the larger experiment
@pytest.mark.parametrize("mode", ["similar", "normal"])
def test_the_new_fillings_remove_the_tone_with_real_frames(mode):
    mixture, _, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    bank = ar.normal_bank([make_clip(seed=s)[1] for s in (5, 6)])
    cleaned = ar.remove_anomaly(mixture, tone_mask(frames, low=35, high=85), mode=mode, bank=bank)
    metrics = ar.removal_metrics(cleaned, mixture, tone)
    assert metrics["anomaly_removed_db"] > 10 and metrics["background_error_db"] < 0
    untouched = ar.remove_anomaly(mixture, torch.zeros(frames, 128), mode=mode, bank=bank)
    assert torch.allclose(untouched, mixture, atol=1e-4)
    if mode == "normal":
        with pytest.raises(ValueError):
            ar.remove_anomaly(mixture, tone_mask(frames), mode=mode)


def test_the_extra_localisations_and_the_moved_mask():
    mixture, _, _ = make_clip()
    detector = _toy_detector()
    plain = detector.map_and_score(mixture)[0]
    assert ar.shifted_map(detector, mixture, (0, 4)).shape == plain.shape
    occlusion = ar.occlusion_map(detector, mixture, block_frames=100, block_bins=64)
    assert occlusion.shape == plain.shape and occlusion[150, 20] > occlusion[350, 100]  # the block with the tone matters most
    mask = torch.zeros(80, 40)
    mask[10:30, 5:15] = 1
    moved = ar.shifted_mask(mask, seed=1)
    assert moved.sum() == mask.sum() and (moved * mask).sum() < mask.sum()
    weighted = ar.fuse_maps({"a": np.array([2.0]), "b": np.array([4.0])}, {"a": 1.0, "b": 1.0}, "avg", {"b": 3.0})
    assert weighted[0] == pytest.approx(3.5)


def test_a_saved_padim_judge_gets_back_its_statistics(tmp_path):
    from types import SimpleNamespace

    def model():
        return SimpleNamespace(random_dimensions=torch.nn.Parameter(torch.arange(3), requires_grad=False), gauss_mean=None, gauss_cov=None,
                               score_mean=None, score_std=None, fit_grid=None, _inference_cache={"old": 1})

    trained = model()
    trained.gauss_mean, trained.gauss_cov, trained.fit_grid = np.ones((3, 4), np.float32), np.ones((3, 3, 4), np.float32), (2, 2)
    meta = ar.checkpoint_meta("padim", {"backbone": "BEATs"}, "siren", 0.0, 1, 10)
    ar.save_checkpoint("padim", trained, tmp_path, meta)
    fresh = model()
    assert ar.load_checkpoint("padim", fresh, tmp_path, meta)
    assert np.array_equal(fresh.gauss_mean, trained.gauss_mean) and fresh.fit_grid == (2, 2) and fresh._inference_cache == {}


class _ToyModel(torch.nn.Module):
    """The energy detector with the interface of a model of the benchmark."""

    def __init__(self):
        super().__init__()
        self.inner = EnergyDetector()

    def forward(self, x):
        maps, scores, _ = self.inner(x)
        return maps, scores, scores


def test_the_whole_run_of_a_combo_with_a_judge_writes_everything(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace

    import benchmark_common
    import run_envmix

    frames = BEATsFeatureExtractor.fbank_shape(SR * 4)[0]
    samples, items = [], []
    for i in range(8):
        mixture, background, tone = make_clip(seed=i)
        anomalous = i % 2 == 0
        samples.append(SimpleNamespace(audio_clip=mixture if anomalous else background, bg_clip=background, anomaly_clip=tone if anomalous else None,
                                       anomaly_start_idx=24000, anomaly_end_idx=40000, label_clip_level=anomalous))
        items.append((samples[-1].audio_clip, int(anomalous), tone_mask(frames, low=30, high=90), 0, 0))

    class TestSet:
        img_shape = (1, frames, 128)
        dataset = SimpleNamespace(dataset=samples, anomaly_category_mapping={0: "car_horn", 2: "dog", 4: "frog", 6: "dog"})

        def __getitem__(self, i):
            return items[i]

    class Loader:
        def __iter__(self):
            for waveform, label, mask, _, _ in items:
                yield waveform[None], torch.tensor([label]), mask[None], 0, 0

    train = [make_clip(seed=20 + i)[1] for i in range(6)]
    monkeypatch.setattr(run_envmix, "build_loaders", lambda *a: (train, TestSet(), None, Loader(), None))
    monkeypatch.setattr(benchmark_common, "make_model", lambda *a, **k: _ToyModel())
    monkeypatch.setattr(benchmark_common, "fit_model", lambda *a, **k: None)
    monkeypatch.setattr(benchmark_common, "set_seed", lambda s: None)
    base = {**benchmark_common.DEFAULT_CONFIG, "device": "cpu", "knn_beats_checkpoint": "x", "knn_beats_code_dir": "y",
            "mimii": {"dataset_path": "m"}, "envmix": {"urban_path": "u", "esc50_path": "e", "seeds": [1]}}
    records = []
    rows = ar.run_combo(base, "siren", 0.0, 1, 2, tmp_path, (0.95,), modes=("sample", "normal", "inpaint"), main_quantile=0.95, main_mode="sample",
                        iterations=2, judge="padim", bank_clips=3, normals=3, normals_out=records, inpaint_steps=2)
    assert {"inpaint", "normal", "truefill"} <= {r["mode"] for r in rows}
    assert {r["example"] for r in rows} == {"siren_snr0_car_horn_0", "siren_snr0_dog_2"}
    first = rows[0]
    assert {"recovery_patchcore", "recovery_dinomaly", "recovery_padim", "anomaly_seconds", "clip_snr"} <= set(first) and first["anomaly_seconds"] == 1.0
    assert {r["mask"] for r in rows} == {"patchcore", "dinomaly", "fused", "random", "oracle", "ceiling"}
    assert all(np.isfinite(r["outside_lsd_db"]) for r in rows) and {"top20", "calsoft"} <= {r["threshold"] for r in rows}
    assert {"tta", "tta-area", "occlusion", "occlusion-area", "wavg", "avgx2", "avg+fine", "avg-d1b1"} <= {r["threshold"] for r in rows}
    folder = tmp_path / "examples" / "siren_snr0_car_horn_0"
    assert (folder / "13_after_both_iterative.wav").exists() and (folder / "figure.png").exists()
    with (tmp_path / "blind_key.csv").open() as handle:
        key = list(csv.DictReader(handle))
    assert len(key) == 12 and {k["method"] for k in key} == set(ar.BLIND_KEYS) - {"patchcore+cf"}  # the toy model is not a PatchCore: no counterfactual
    assert (tmp_path / "blind" / "siren_snr0_dog_2" / "F.wav").exists() and (tmp_path / "blind" / "scores.csv").exists()

    import anomaly_removal_report as report

    metrics = tmp_path / "metrics.csv"
    with metrics.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    with (tmp_path / "processed_normals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["combo", "mask", "threshold", "model", "scores"])
        writer.writeheader()
        writer.writerows(records)
    assert any(r["mask"] == "none" for r in records) and any(r["threshold"] == "top20" for r in records)
    assert any(np.isfinite(float(r["pctnorm_patchcore"])) for r in rows if r["mode"] == "sample")
    text = report.build_report(metrics)
    assert "Ranking" in text and "moved mask" in text and "By SNR" in text and "padim" in text
    for heading in ("Methods at the same area", "Against normal clips"):  # the toy truth mask has no pixel AUC, so no localisation table
        assert heading in text, heading
    assert ar.aggregate_table(rows, ["patchcore", "dinomaly", "padim"]) and ar.summary_table(rows, ["patchcore", "dinomaly", "padim"], "sample")


def test_the_statistics_compare_methods_example_by_example_and_choose_on_other_examples():
    import anomaly_removal_report as report

    def method(values):
        return {f"e{i}": {"recovery": v} for i, v in enumerate(values)}

    table = {("a", "t", "sample"): method([0.8, 0.9, 0.7, 0.8, 0.9, 0.8]), ("b", "t", "sample"): method([0.2, 0.3, 0.1, float("nan"), 0.2, 0.3]),
             ("oracle", "truth", "sample"): method([1, 1, 1, 1, 1, 1])}
    result = report.paired(table, ("a", "t", "sample"), ("b", "t", "sample"))
    assert result["examples"] == 5 and result["wins"] == 5 and result["low"] > 0.4
    unseen, seen, share, chosen = report.split_selection(table, splits=50)
    assert chosen == {("a", "t", "sample"): 1.0} and 0.7 < unseen < 0.9 and share == 1.0  # the oracle is not a choice
    mean, low, high = report.mean_interval([0.5, 0.5, 0.5])
    assert mean == low == high == 0.5


def test_clips_scored_in_batches_score_like_one_at_a_time():
    detector = _toy_detector()
    clips = [make_clip(seed=s)[s % 2] for s in range(7)]
    maps, scores = detector.maps_and_scores(clips, batch_size=3)
    assert maps.shape[0] == scores.shape[0] == 7
    for clip, m, score in zip(clips, maps, scores):
        single_map, single = detector.map_and_score(clip)
        assert np.allclose(single_map, m, atol=1e-4) and single == pytest.approx(score, abs=1e-4)


def test_the_similar_frames_are_the_closest_ones_on_the_unmasked_frequencies():
    generator = torch.Generator().manual_seed(0)
    spectrum = torch.randn(40, 30, dtype=torch.complex64, generator=generator)
    candidates = torch.randn(40, 12, dtype=torch.complex64, generator=generator)
    mask = torch.zeros(40, 30)
    mask[:20, 5] = 1.0  # half of one frame: compared on its other half
    mask[:, 9] = 1.0  # a whole frame: compared on its neighbours
    out = ar.similar_frames(spectrum, mask, candidates, choices=1)
    log, candidate_log = torch.log(spectrum.abs() + 1e-6), torch.log(candidates.abs() + 1e-6)
    expected = ((candidate_log[20:] - log[20:, 5:6]) ** 2).mean(dim=0).argmin()
    assert torch.equal(out[:, 5], candidates[:, expected])
    pool = torch.tensor([i for i in range(30) if i != 9])
    nearest = pool[(pool - 9).abs().argsort()[:8]]
    reference = log[:, nearest].mean(dim=1)
    assert torch.equal(out[:, 9], candidates[:, ((candidate_log - reference[:, None]) ** 2).mean(dim=0).argmin()])
    untouched = [i for i in range(30) if i not in (5, 9)]
    assert torch.equal(out[:, untouched], spectrum[:, untouched])


def test_a_batch_that_does_not_fit_in_memory_is_halved():
    toy, sizes = _toy_detector(), []

    class Tight:
        def __call__(self, x):
            sizes.append(x.shape[0])
            if x.shape[0] > 2:
                raise torch.cuda.OutOfMemoryError("full")
            return toy.model(x)

    detector = ar.Detector("tight", Tight(), torch.device("cpu"))
    clips = [make_clip(seed=s)[0] for s in range(5)]
    assert np.allclose(detector.maps_and_scores(clips, batch_size=8)[1], toy.maps_and_scores(clips)[1], atol=1e-4)
    assert sizes == [5, 4, 2, 2, 1]


# ---------------------------------------------------------------------------------------------- from the review of the procedure
def test_calibrated_maps_are_ranks_within_each_band():
    import anomaly_removal_extra as extra

    generator = np.random.default_rng(0)
    normal = [generator.normal(size=(50, 4)) * np.array([1.0, 2.0, 5.0, 10.0]) for _ in range(20)]  # louder bands have larger values
    table = extra.band_quantile_table(normal)
    assert table.shape == (101, 4)
    same_value = np.full((3, 4), 3.0)  # the same raw value is unusual in a quiet band and usual in a loud one
    ranks = extra.calibrate_map(same_value, table)
    assert ranks[0, 0] > 0.99 and ranks[0, 3] < 0.7 and np.all(np.diff(ranks[0]) < 0)
    assert extra.calibrate_map(np.full((1, 4), 1e6), table).min() == 1.0 and extra.calibrate_map(np.full((1, 4), -1e6), table).max() == 0.0
    gain = extra.soft_gain(np.array([0.5, 0.9, 0.945, 0.99, 1.0]))
    assert gain.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])


def test_aupro_gives_every_region_the_same_weight():
    import anomaly_removal_extra as extra

    truth = np.zeros((40, 40), bool)
    truth[5:25, 5:25] = True  # a big region
    truth[35:37, 35:37] = True  # a tiny one
    good = truth.astype(float) + np.random.default_rng(0).normal(scale=0.01, size=truth.shape)
    assert extra.aupro(good, truth) > 0.95
    only_big = np.zeros(truth.shape)
    only_big[5:25, 5:25] = 1.0
    assert 0.4 < extra.aupro(only_big + np.random.default_rng(1).normal(scale=0.01, size=truth.shape), truth) < 0.6  # half of the regions
    assert np.isnan(extra.aupro(good, np.zeros_like(truth)))
    assert extra.aupro(np.random.default_rng(2).random(truth.shape), truth) < 0.4


def test_the_damage_metrics_separate_where_the_background_changed():
    import anomaly_removal_extra as extra

    generator = torch.Generator().manual_seed(0)
    reference = torch.rand(30, 40, generator=generator) + 0.5
    zone = torch.zeros(30, 40, dtype=torch.bool)
    zone[:, 10:20] = True
    untouched = extra.damage_metrics(reference.clone(), reference, zone)
    assert untouched["outside_lsd_db"] < 1e-6 and untouched["inside_band_db"] < 1e-6
    changed_inside = reference.clone()
    changed_inside[:, 10:20] *= 2.0  # +6 dB in the zone only
    result = extra.damage_metrics(changed_inside, reference, zone)
    assert result["outside_lsd_db"] < 1e-6 and result["inside_band_db"] == pytest.approx(6.02, abs=0.1)
    changed_outside = reference.clone()
    changed_outside[:, :10] *= 2.0
    assert extra.damage_metrics(changed_outside, reference, zone)["outside_lsd_db"] > 1.0
    shuffled = reference.clone()
    shuffled[:, 10:20] = reference[:, 10:20].flip(1)  # the same cells in another order: the band levels do not change
    assert extra.damage_metrics(shuffled, reference, zone)["inside_band_db"] < 2.0


def test_nne_keeps_what_the_normal_dictionary_explains_and_removes_the_rest():
    mixture, _, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    bank = ar.normal_bank([make_clip(seed=s)[1] for s in (5, 6, 7)])
    cleaned = ar.remove_anomaly(mixture, tone_mask(frames, low=35, high=85), mode="nne", bank=bank)
    assert ar.removal_metrics(cleaned, mixture, tone)["anomaly_removed_db"] > 8
    untouched = ar.remove_anomaly(mixture, torch.zeros(frames, 128), mode="nne", bank=bank)
    assert torch.allclose(untouched, mixture, atol=1e-4)
    with pytest.raises(ValueError):
        ar.remove_anomaly(mixture, tone_mask(frames), mode="nne")
    assert ar.normal_dictionary(bank) is ar.normal_dictionary(bank)  # learned once


def test_the_equal_area_calibrated_and_processed_normal_methods_run_on_a_clip():
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    detector = _toy_detector()
    maps = [detector.map_and_score(make_clip(seed=s)[1])[0] for s in range(1, 8)]
    import anomaly_removal_extra as extra

    detector.calibration = extra.band_quantile_table(maps)
    normals = [make_clip(seed=s)[1] for s in (30, 31, 32)]
    kinds = ("areas", "calibrated", "random")
    processed = ar.process_normals({"energy": detector}, normals, (0.95,), 0.95, "sample", kinds, None)
    assert ("energy", "top20", "energy") in processed and ("energy", "cal0.95", "energy") in processed and processed[("energy", "top20", "energy")].shape == (3,)
    assert ("oracle", "truth", "energy") not in processed and ("energy", "area", "energy") not in processed  # they need the truth
    rows = ar.process_example({"energy": detector}, mixture, tone, tone_mask(frames, low=30, high=90).numpy(), "demo", quantiles=(0.95,),
                              modes=("sample",), extras=kinds, processed=processed)
    names = {(r["mask"], r["threshold"]) for r in rows}
    assert {("energy", f"top{a}") for a in (10, 20, 30, 40, 50)} <= names and ("random", "energy-top20-moved") in names and ("energy", "calsoft") in names
    top = {r["threshold"]: r for r in rows if r["mask"] == "energy" and r["threshold"].startswith("top")}
    assert top["top10"]["mask_fraction"] < top["top30"]["mask_fraction"] < top["top50"]["mask_fraction"]
    assert all(np.isfinite(r["outside_lsd_db"]) for r in rows) and all("loc_aupro" in r for r in rows if r["mask"] == "energy")
    assert 0.0 <= top["top20"]["pctnorm_energy"] <= 1.0
    moved = [r for r in rows if r["mask"] == "random"][0]
    assert moved["anomaly_removed_db"] < top["top20"]["anomaly_removed_db"]  # the right place removes more than the wrong one


def test_the_report_numbers_for_normals_and_groups():
    import anomaly_removal_report as report

    assert report.auroc([3, 4], [1, 2]) == 1.0 and report.auroc([1, 2], [1, 2]) == 0.5 and np.isnan(report.auroc([], [1]))
    rows = {("a", "t", "sample"): {}, ("b", "t", "sample"): {}}
    for i in range(6):
        background = "x" if i < 3 else "y"
        rows[("a", "t", "sample")][f"e{i}"] = {"recovery": 0.8, "background": background}
        rows[("b", "t", "sample")][f"e{i}"] = {"recovery": 0.2 + 0.1 * (background == "y"), "background": background}
    held = report.leave_one_group_out(rows)
    assert {h["held_out"] for h in held} == {"x", "y"} and all(h["chosen"] == ("a", "t", "sample") and h["on_held_out"] == pytest.approx(0.8) for h in held)


def test_the_ceiling_fills_the_masks_with_the_true_background():
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    detector = _toy_detector()
    reference = mixture - tone
    stft_frames = ar.stft_frames(mixture.shape[0])
    whole = ar._truefill_apply(torch.ones(ar.N_FFT // 2 + 1, stft_frames), reference)(mixture, "truefill")[0]
    assert torch.allclose(whole, reference, atol=1e-4)
    half = torch.zeros(ar.N_FFT // 2 + 1, stft_frames)
    half[:, : stft_frames // 2] = 1.0
    cleaned = ar._truefill_apply(half, reference)(mixture, "truefill")[0]
    assert torch.allclose(ar._truefill_apply(half, reference)(reference, "truefill")[0], reference, atol=1e-4)  # nothing changes on the background
    assert ar.removal_metrics(cleaned, mixture, tone)["anomaly_removed_db"] > 3  # the tone (1.5-2.5 s) is in the filled half
    rows = ar.process_example({"energy": detector}, mixture, tone, tone_mask(frames, low=30, high=90).numpy(), "demo", quantiles=(0.95,),
                              modes=("sample",), extras=("ceiling",))
    by = {(r["mask"], r["threshold"], r["mode"]): r for r in rows}
    assert by[("ceiling", "reference", "truefill")]["recovery_energy"] == pytest.approx(1.0, abs=0.02)
    assert ("oracle", "truth+truefill", "truefill") in by and ("energy", "q0.95+truefill", "truefill") in by
    assert by[("oracle", "truth+truefill", "truefill")]["recovery_energy"] >= by[("oracle", "truth", "sample")]["recovery_energy"] - 0.05


def test_the_report_shows_the_ceiling_and_the_subsets():
    import anomaly_removal_report as report

    def rows(recovery, seconds, snr):
        return {f"e{i}": {"recovery": recovery, "removed": 30.0, "area": 0.4, "seconds": seconds, "clip_snr": snr, "background": "a", "combo": "a:0",
                          "outside": 1.0, "inside": 1.0, "auc": 0.8, "aupro": 0.3, "iou": 0.4, "raw": {}} for i in range(4)}

    table = {("m", "q0.95", "sample"): rows(0.4, 1.0, 0.0), ("m", "q0.95+truefill", "truefill"): rows(0.9, 1.0, 0.0), ("ceiling", "reference", "truefill"): rows(1.0, 1.0, 0.0),
             ("oracle", "truth", "sample"): rows(0.5, 3.0, 6.0)}
    stats = {k: report.mean_interval([v["recovery"] for v in table[k].values()]) for k in table}
    text = "\n".join(report.ceiling_section(table, stats) + report.subset_section(table, ["m"]))
    assert "+0.50" in text and "must be 1" in text and "Where a removal makes sense" in text


# ---------------------------------------------------------------------------------------------- the trained inpainter
def _tiny_inpainter(steps=120):
    import anomaly_inpainter as ai

    clips = [make_clip(seed=40 + i)[1] for i in range(6)]
    logs = torch.stack([torch.log(ar._stft(c)[0].abs() + 1e-5) for c in clips])
    return ai.train_inpainter(logs, torch.device("cpu"), steps=steps, batch=4, channels=(8, 16), log=None), logs


def test_the_training_masks_have_the_expected_shapes():
    import anomaly_inpainter as ai

    rng = np.random.default_rng(0)
    masks = [ai.random_mask(257, 401, rng) for _ in range(50)]
    coverage = np.array([float(m.mean()) for m in masks])
    assert all(m.shape == (257, 401) for m in masks) and coverage.min() > 0 and coverage.max() <= 1.0
    assert any(float(m.sum(dim=0).max()) == 257 for m in masks)  # some cover all the frequencies of a stretch of time


def test_the_inpainter_fills_the_tone_with_background_and_leaves_the_rest(tmp_path):
    import anomaly_inpainter as ai

    inpainter, logs = _tiny_inpainter()
    mixture, background, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    resources = ar.FillResources(inpainter=inpainter)
    mask = tone_mask(frames, low=35, high=85)
    cleaned = ar.remove_anomaly(mixture, mask, mode="inpaint", bank=resources)
    assert cleaned.shape == mixture.shape and torch.isfinite(cleaned).all()
    assert ar.removal_metrics(cleaned, mixture, tone)["anomaly_removed_db"] > 6
    assert torch.equal(ar.remove_anomaly(mixture, torch.zeros(frames, 128), mode="inpaint", bank=resources), mixture)
    with pytest.raises(ValueError):
        ar.remove_anomaly(mixture, mask, mode="inpaint")
    meta = {"background": "noise", "snr": 0.0, "seed": 1, "train_size": 6}
    saved = ai.load_or_train(logs, torch.device("cpu"), tmp_path, meta, steps=5, log=None, channels=(8, 16))
    loaded = ai.load_or_train(logs, torch.device("cpu"), tmp_path, meta, steps=5, log=None, channels=(8, 16))
    probe = torch.log(ar._stft(mixture)[0].abs() + 1e-5)
    hard = ar.to_stft_grid(mask, ar.stft_frames(mixture.shape[0]))
    assert torch.allclose(saved.predict(probe, hard), loaded.predict(probe, hard), atol=1e-5)
    visible = hard <= 0.5
    assert torch.allclose(saved.predict(probe, hard)[visible], probe[visible])  # the visible cells are not touched


def test_the_inpaint_filling_runs_in_the_experiment():
    inpainter, _ = _tiny_inpainter(steps=20)
    mixture, _, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    detector = _toy_detector()
    rows = ar.process_example({"energy": detector}, mixture, tone, tone_mask(frames, low=30, high=90).numpy(), "demo", quantiles=(0.95,),
                              modes=("sample", "inpaint"), extras=("ceiling",), bank=ar.FillResources(inpainter=inpainter))
    assert {r["mode"] for r in rows} == {"sample", "inpaint", "truefill"}
    assert all(np.isfinite(r["anomaly_removed_db"]) for r in rows)


# ---------------------------------------------------------------------------------------------- counterfactual of PatchCore
class _FbankPatches:
    """A stand-in for BEATs: the mean log filterbank of every 16 x 16 patch, as a (B, 4, frames // 16, 8) feature map."""

    quantized = False

    def __init__(self):
        self.device = torch.device("cpu")
        self.fbank = BEATsFbank()

    def to(self, device):
        return self

    def __call__(self, batch):
        spec = self.fbank(batch)  # (B, 1, frames, 128)
        frames = spec.shape[2] // 16 * 16
        pooled = torch.nn.functional.avg_pool2d(spec[:, :, :frames], 16)  # (B, 1, frames // 16, 8)
        return [pooled.expand(-1, 4, -1, -1).contiguous()]


def _audio_patchcore():
    from moviad.models.audio.patchcore.patchcore import PatchCore

    frames = BEATsFeatureExtractor.fbank_shape(SR * 4)[0]
    model = PatchCore(device=torch.device("cpu"), input_size=(frames, 128), feature_extractor=_FbankPatches(), memory_bank_size=400,
                      num_neighbors=3, blur=False, band_banks=True, score_standardization="band", holdout_fraction=0.25)
    model.feature_pooler = torch.nn.Identity()
    clips = torch.stack([make_clip(seed=60 + i)[1] for i in range(16)])
    model.fit(torch.utils.data.DataLoader(clips, batch_size=4))
    model.eval()
    return model, clips


def test_the_counterfactual_finds_where_every_memory_entry_comes_from_and_replaces_the_anomalous_patches(tmp_path):
    import anomaly_counterfactual as cf

    model, clips = _audio_patchcore()
    provenance, distance = cf.build_provenance(model, clips)
    assert float(distance.max()) < 1e-3 and provenance.shape == (model.memory_bank.shape[0], 3)
    clip, h, w = provenance[0].tolist()
    _, _, embedding = cf.patch_scores(model, clips[clip][None])
    assert torch.allclose(embedding[0, :, h, w], model.memory_bank[0], atol=1e-4)  # the entry is that patch
    saved = cf.load_or_build_provenance(model, clips, tmp_path, {"background": "noise"}, log=None)
    assert torch.equal(cf.load_or_build_provenance(model, clips, tmp_path, {"background": "noise"}, log=None), saved)

    counterfactual = cf.PatchCoreCounterfactual(model, clips, provenance)
    taus = counterfactual.fit_thresholds([make_clip(seed=90 + i)[1] for i in range(6)], (0.95, 0.99))
    assert taus[0.95] <= taus[0.99]
    mixture, background, tone = make_clip()
    before = cf.patch_scores(model, mixture[None])[0]
    results = {}
    for source in ("train", "self"):
        cleaned, mask = counterfactual.replace(mixture, taus[0.95], source)
        results[source] = ar.removal_metrics(cleaned, mixture, tone)["anomaly_removed_db"]
        assert cleaned.shape == mixture.shape and torch.isfinite(cleaned).all() and 0 < float(mask.mean()) < 1
        after = cf.patch_scores(model, cleaned[None])[0]
        assert float(after.max()) < float(before.max())  # what PatchCore found anomalous is gone
    assert results["train"] > 6 and results["self"] > 6
    moved, _ = counterfactual.replace(mixture, taus[0.95], "train", random_patches=True)
    assert ar.removal_metrics(moved, mixture, tone)["anomaly_removed_db"] < min(results.values())
    untouched, mask = counterfactual.replace(mixture, float("inf"), "train")
    assert torch.equal(untouched, mixture.float()) and float(mask.sum()) == 0


def test_the_counterfactual_rows_of_the_experiment():
    import anomaly_counterfactual as cf

    model, clips = _audio_patchcore()
    counterfactual = cf.PatchCoreCounterfactual(model, clips, cf.build_provenance(model, clips)[0])
    normals = [make_clip(seed=90 + i)[1] for i in range(6)]
    counterfactual.fit_thresholds(normals, (0.95,))
    detector = ar.Detector("patchcore", model, torch.device("cpu"))
    maps, scores = detector.maps_and_scores(normals)
    detector.thresholds = {0.95: float(np.quantile(maps, 0.95))}
    detector.normal_scores = scores
    mixture, _, tone = make_clip()
    frames = BEATsFeatureExtractor.fbank_shape(mixture.shape[0])[0]
    saved = {}
    processed = ar.process_normals({"patchcore": detector}, normals[:2], (0.95,), 0.95, "sample", ("counterfactual",), None, iterations=2,
                                   counterfactual=counterfactual)
    assert ("patchcore-cf", "q0.95-train", "patchcore") in processed
    rows = ar.process_example({"patchcore": detector}, mixture, tone, tone_mask(frames, low=30, high=90).numpy(), "demo", quantiles=(0.95,),
                              modes=("sample",), extras=("counterfactual",), iterations=2, counterfactual=counterfactual, processed=processed,
                              save=lambda k, w: saved.update({k: w}))
    names = {(r["mask"], r["threshold"], r["mode"]) for r in rows}
    assert {("patchcore-cf", "q0.95-train", "counterfactual"), ("patchcore-cf", "q0.95-self", "counterfactual"),
            ("patchcore-cf", "q0.95-train-x2", "counterfactual"), ("random", "patchcore-cf-q0.95-moved", "counterfactual")} <= names
    assert {"patchcore+cf", "patchcore+cf-self"} <= set(saved)
    cf_row = [r for r in rows if r["threshold"] == "q0.95-train"][0]
    assert cf_row["anomaly_removed_db"] > 6 and np.isfinite(cf_row["pctnorm_patchcore"])


def test_two_variants_of_one_model_are_saved_apart(tmp_path):
    trained = _patchcore()
    trained.fit(torch.utils.data.DataLoader(torch.randn(40, 32) * 0.1, batch_size=4))
    meta = ar.checkpoint_meta("patchcore", {"memory_bank_size": 64}, "siren", 0.0, 1, 40)
    ar.save_checkpoint("patchcore", trained, tmp_path, meta, "patchcore-patchcore_beats_std")
    assert (tmp_path / "patchcore-patchcore_beats_std.pt").exists() and not (tmp_path / "patchcore.pt").exists()
    assert ar.load_checkpoint("patchcore", _patchcore(), tmp_path, meta, "patchcore-patchcore_beats_std")
    assert not ar.load_checkpoint("patchcore", _patchcore(), tmp_path, meta)
