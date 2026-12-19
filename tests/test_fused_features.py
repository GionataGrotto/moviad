import torch
from torch import nn

from moviad.utilities.audio.fused_feature_extractor import FusedFeatureExtractor


class _Grid(nn.Module):
    """A stand-in extractor: waveforms [B, T] -> maps whose time axis follows the clip length."""

    def __init__(self, channels, per_frame, bands, scale=1.0):
        super().__init__()
        self.channels, self.per_frame, self.bands, self.scale = channels, per_frame, bands, scale
        self.device = torch.device("cpu")
        self.seen = None
        self.spec_shape = torch.Size([1, 1, 10, 128])

    def to(self, device):
        return self

    def forward(self, waveforms):
        self.seen = waveforms.shape
        frames = max(1, waveforms.shape[-1] // self.per_frame)
        level = waveforms.reshape(waveforms.shape[0], -1)[:, : frames * self.per_frame].reshape(waveforms.shape[0], frames, self.per_frame).std(-1)
        return [level[:, None, :, None].expand(-1, c, -1, b) * self.scale for c, b in zip(self.channels, self.bands)]


def test_the_second_backbone_is_pooled_onto_the_grid_of_the_first_and_resampled():
    beats = _Grid([6, 6], per_frame=2560, bands=[8, 8])
    cnn = _Grid([3, 5], per_frame=1000, bands=[16, 4])
    fused = FusedFeatureExtractor(beats, cnn, sample_rate=16000, secondary_sample_rate=44100)
    maps = fused(torch.randn(2, 16000 * 2))
    assert [tuple(m.shape) for m in maps] == [(2, 6, 12, 8), (2, 6, 12, 8), (2, 3, 12, 8), (2, 5, 12, 8)]
    assert fused.block_sizes == [12, 8]
    assert cnn.seen[-1] == 44100 * 2 and beats.seen[-1] == 32000  # Cnn14 gets the clip at its own rate
    assert fused.spec_shape == beats.spec_shape


def test_the_real_cnn14_maps_fold_onto_the_beats_grid():
    from moviad.utilities.audio.audio_feature_extractor import AudioFeatureExtractor

    cnn14 = AudioFeatureExtractor("Cnn14", ["conv_block2", "conv_block3", "conv_block4"], torch.device("cpu"), pre_trained=False)
    beats = _Grid([4], per_frame=2560, bands=[8])
    maps = FusedFeatureExtractor(beats, cnn14, 16000, AudioFeatureExtractor.sample_rate_for("Cnn14"))(torch.randn(1, 16000 * 2))
    assert all(tuple(m.shape[-2:]) == (12, 8) for m in maps) and sum(m.shape[1] for m in maps) == 4 + 128 + 256 + 512


def _patchcore(extractor, **options):
    from moviad.models.audio.patchcore.patchcore import PatchCore

    model = PatchCore(device=torch.device("cpu"), input_size=(12, 8), feature_extractor=extractor, memory_bank_size=96, num_neighbors=3,
                      blur=False, **options)
    model.feature_pooler = nn.Identity()
    return model


def test_block_balance_gives_every_backbone_the_same_total_variance_and_survives_a_reload(tmp_path):
    torch.manual_seed(0)
    fused = FusedFeatureExtractor(_Grid([6], 2560, [8], scale=100.0), _Grid([2], 2560, [8], scale=0.01), 16000, 16000)
    clips = torch.utils.data.DataLoader(torch.randn(24, 16000 * 2) * torch.rand(24, 1), batch_size=4)
    model = _patchcore(fused, block_balance=True, band_banks=True)
    model.fit(clips)
    features = torch.cat([model.embed(batch) for batch in clips]).double()
    variance = features.var(dim=(0, 2, 3), unbiased=False)
    assert abs(float(variance[:6].sum()) - 1) < 1e-3 and abs(float(variance[6:].sum()) - 1) < 1e-3  # 6 large channels, 2 tiny: same weight
    model.eval()
    scores = model(torch.randn(3, 16000 * 2))[1]
    torch.save(model.state_dict(), tmp_path / "pc.pt")
    fresh = _patchcore(FusedFeatureExtractor(_Grid([6], 2560, [8], scale=100.0), _Grid([2], 2560, [8], scale=0.01), 16000, 16000),
                       block_balance=True, band_banks=True)
    fresh.load_state_dict(torch.load(tmp_path / "pc.pt"))
    fresh.eval()
    assert torch.equal(fresh.block_scale, model.block_scale)
    assert scores.shape[0] == 3


def test_without_block_balance_nothing_changes():
    model = _patchcore(_Grid([4], 2560, [8]))
    model.fit(torch.utils.data.DataLoader(torch.randn(8, 16000), batch_size=4))
    assert model.block_scale.numel() == 0


def test_block_weights_scale_each_backbone_share_of_the_distance():
    torch.manual_seed(0)
    fused = FusedFeatureExtractor(_Grid([6], 2560, [8], scale=100.0), _Grid([2], 2560, [8], scale=0.01), 16000, 16000)
    clips = torch.utils.data.DataLoader(torch.randn(24, 16000 * 2) * torch.rand(24, 1), batch_size=4)
    model = _patchcore(fused, block_balance=True, band_banks=True, block_weights=[0.75, 0.25])
    model.fit(clips)
    variance = torch.cat([model.embed(batch) for batch in clips]).double().var(dim=(0, 2, 3), unbiased=False)
    first, second = float(variance[:6].sum()), float(variance[6:].sum())
    assert abs(first / second - 3.0) < 1e-2 and abs(first + second - 2.0) < 1e-2  # 75 / 25, total as with equal weights
    import pytest

    with pytest.raises(ValueError):
        _patchcore(fused, block_balance=True, block_weights=[-1.0, 2.0])
