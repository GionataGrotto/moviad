from types import SimpleNamespace

import pytest
import torch
from torch import nn

from moviad.models.audio.dinomaly_beats import BEATsDinomaly
from moviad.models.dinomaly.dinomaly import DinomalyTrainArgs
from moviad.trainers.audio.trainer_dinomaly import TrainerDinomaly

DIM, SIDE = 16, 16


class ToyExtractor(nn.Module):
    """Waveform [B, 256] -> two (B, 16, 4, 4) maps, like the hooked blocks of BEATs; frozen."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = SimpleNamespace()
        self.convs = nn.ModuleList([nn.Conv2d(1, DIM, kernel_size=4, stride=4) for _ in range(2)])
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.spec_shape = None

    def forward(self, waveforms):
        grid = waveforms.reshape(waveforms.shape[0], 1, SIDE, SIDE)
        self.spec_shape = torch.Size([waveforms.shape[0], 1, 20, 24])  # the map is reported at the filterbank resolution
        return [conv(grid) for conv in self.convs]


def normal_clips(n=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    base = torch.randn(1, SIDE * SIDE, generator=generator)
    return base + 0.05 * torch.randn(n, SIDE * SIDE, generator=generator)


def make_model(**kwargs):
    return BEATsDinomaly(ToyExtractor(), torch.device("cpu"), dim=DIM, num_heads=2, decoder_blocks=2, **kwargs)


def test_the_frozen_encoder_is_not_trained_and_the_contract_holds():
    model = make_model()
    model.train()
    encoder, decoder = model(normal_clips(4))
    assert len(encoder) == len(decoder) == 1 and encoder[0].shape == decoder[0].shape == (4, DIM, 4, 4)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.trainable.parameters())
    model.eval()
    maps, scores, temporal = model(normal_clips(4))
    assert maps.shape == (4, 1, 20, 24) and scores.shape == (4,) and temporal.shape == (4, 20)
    assert torch.allclose(scores, maps.flatten(1).amax(dim=1))


@pytest.mark.parametrize("distance", ["cosine", "l2"])
def test_training_lowers_the_loss_and_separates_a_different_signal(distance):
    model = make_model(distance=distance)
    loader = torch.utils.data.DataLoader(normal_clips(), batch_size=8, shuffle=True)
    losses = TrainerDinomaly(model, loader, "cpu").train(epochs=12, batch_size=8)
    assert losses[-1] < losses[0]
    model.eval()
    with torch.no_grad():
        normal = model(normal_clips(8, seed=1))[1].mean()
        anomalous = model(torch.randn(8, SIDE * SIDE, generator=torch.Generator().manual_seed(5)))[1].mean()
    assert anomalous > normal


def test_unknown_distance_and_missing_size_are_rejected():
    with pytest.raises(ValueError, match="distance"):
        make_model(distance="manhattan")
    with pytest.raises(ValueError, match="embedding size"):
        BEATsDinomaly(ToyExtractor(), torch.device("cpu"))


def test_train_args_come_from_the_visual_implementation():
    args = DinomalyTrainArgs(batch_size=8, epochs=1)
    args.total_iters = 10
    model = make_model()
    model.train()
    args.init_train(model)
    assert model.train_step(normal_clips(8), args) > 0


def test_checkpointing_the_decoder_gives_the_same_gradients():
    from moviad.models.dinomaly.components import global_cosine_hm_percent

    grads = []
    for checkpoint_decoder in (False, True):
        torch.manual_seed(1)
        model = make_model(checkpoint_decoder=checkpoint_decoder)
        model.train()
        encoder, decoder = model(normal_clips(4))
        global_cosine_hm_percent(encoder, decoder, p=0.0, factor=0.1).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.trainable.parameters() if p.grad is not None]))
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_the_bottleneck_dropout_is_configurable():
    for p in (0.0, 0.35):
        model = make_model(dropout=p)
        drops = [m for m in model.bottleneck.modules() if isinstance(m, nn.Dropout)]
        assert drops and all(abs(d.p - p) < 1e-12 for d in drops) and model.dropout == p
    assert all(d.p == 0.2 for d in make_model().bottleneck.modules() if isinstance(d, nn.Dropout))  # the default is the paper's
    with pytest.raises(ValueError):
        make_model(dropout=1.0)
    model = make_model(dropout=0.0)
    model.train()  # without dropout the training forward pass is deterministic
    clips = normal_clips(2)
    first, second = model(clips)[1], model(clips)[1]
    assert all(torch.equal(a, b) for a, b in zip(first, second))
