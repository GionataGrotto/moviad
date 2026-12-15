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
