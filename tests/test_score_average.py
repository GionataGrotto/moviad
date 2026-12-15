import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_benchmark"))

import score_average as sa  # noqa: E402
from score_eval import GT_ROOT, eval_machines, evaluate, read_ground_truth  # noqa: E402


def test_the_average_is_weighted_clip_by_clip():
    a = {"m": {"x.wav": 2.0, "y.wav": 0.0}}
    b = {"m": {"x.wav": 0.0, "y.wav": 4.0}}
    assert sa.average_scores(a, b, 0.5) == {"m": {"x.wav": 1.0, "y.wav": 2.0}}
    assert sa.average_scores(a, b, 0.75) == {"m": {"x.wav": 1.5, "y.wav": 1.0}}


def test_different_clips_are_refused():
    with pytest.raises(ValueError):
        sa.average_scores({"m": {"x.wav": 1.0}}, {"m": {"z.wav": 1.0}}, 0.5)


@pytest.mark.skipif(not (GT_ROOT / "ground_truth_data").is_dir(), reason="the evaluator's ground truth is not here")
def test_averaging_a_source_expert_and_a_target_expert_beats_both_on_the_official_score():
    """A model good on the source only and one good on the target only: their average is better on the score that needs both."""
    a, b = {}, {}
    for machine in eval_machines(GT_ROOT):
        labels, domains = read_ground_truth(machine, GT_ROOT)
        a[machine] = {f: (2.0 * labels[f] if domains[f] == 0 else 1.0 + 0.01 * i) for i, f in enumerate(sorted(labels))}  # perfect on source only
        b[machine] = {f: (2.0 * labels[f] if domains[f] == 1 else 1.0 + 0.01 * i) for i, f in enumerate(sorted(labels))}  # perfect on target only
    fused = sa.metrics(evaluate(sa.average_scores(a, b, 0.5), GT_ROOT))
    alone = [sa.metrics(evaluate(scores, GT_ROOT)) for scores in (a, b)]
    assert fused["official"] > max(m["official"] for m in alone)
    assert sa.cell([1.0, 3.0]) == "2.0 ± 1.4" and sa.cell([]) == "n/d"


@pytest.mark.skipif(not (GT_ROOT / "ground_truth_data").is_dir(), reason="the evaluator's ground truth is not here")
def test_the_report_runs_end_to_end(monkeypatch, capsys):
    fake = {}
    for machine in eval_machines(GT_ROOT):
        labels, _ = read_ground_truth(machine, GT_ROOT)
        fake[machine] = {f: float(labels[f]) + 0.01 * i for i, f in enumerate(sorted(labels))}
    monkeypatch.setattr(sa, "read_run", lambda spec, seed, machines, normalize="none": fake)
    monkeypatch.setattr(sys, "argv", ["score_average.py", "a:patchcore", "b:patchcore", "--seeds", "0", "1", "--weights", "0.25", "0.5", "--machines"])
    sa.main()
    out = capsys.readouterr().out
    assert "media, peso 0.25 a a:patchcore" in out and "solo b:patchcore" in out


def test_the_training_scores_put_two_models_on_the_same_scale(tmp_path):
    import numpy as np

    (tmp_path / "train_anomaly_score_ToyDrone_section_00_train.csv").write_text("a.wav,1.0\nb.wav,3.0\n", encoding="utf-8")
    (tmp_path / "train_anomaly_score_Sander_section_00_train.csv").write_text("a.wav,10\nb.wav,10\nc.wav,40\n", encoding="utf-8")
    train = sa.read_train_scores(tmp_path)
    assert set(train) == {"ToyDrone", "Sander"} and np.allclose(train["ToyDrone"], [1.0, 3.0])
    scaled = sa.normalise_with_train({"ToyDrone": {"x.wav": 4.0, "y.wav": 2.0}}, train)
    assert scaled == {"ToyDrone": {"x.wav": 2.0, "y.wav": 0.0}}  # mean 2, std 1
    big = {"ToyDrone": {"x.wav": 40.0, "y.wav": 20.0}}  # the same model on a scale ten times larger
    assert sa.normalise_with_train(big, {"ToyDrone": train["ToyDrone"] * 10}) == scaled
    with pytest.raises(ValueError):
        sa.normalise_with_train({"Sewing": {"x.wav": 1.0}}, train)
