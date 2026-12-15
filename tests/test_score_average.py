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
    monkeypatch.setattr(sa, "read_run", lambda spec, seed, machines, normalize="none", split="eval": fake)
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


def _write_dev_run(folder, machines, seed, shift):
    """A dev run: names carry domain and label; normal scores ~ N(0, 1), anomalies shifted by ``shift`` (more on the source)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for machine in machines:
        rows, train = [], []
        for domain in ("source", "target"):
            for label in ("normal", "anomaly"):
                for i in range(50):
                    value = rng.normal() + (shift[domain] if label == "anomaly" else 0.0)
                    rows.append(f"section_00_{domain}_test_{label}_{i:04d}_x.wav,{value}")
        train = [f"section_00_source_train_normal_{i:04d}_x.wav,{rng.normal() * 3 + 5}" for i in range(100)]
        (folder / f"anomaly_score_{machine}_section_00_test.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (folder / f"train_anomaly_score_{machine}_section_00_train.csv").write_text("\n".join(train) + "\n", encoding="utf-8")


def test_the_dev_metrics_match_the_evaluator_definition_used_by_dev_domains(tmp_path):
    from dev_domains import dev_domain_metrics, official_style_aucs

    folder = tmp_path / "run"
    _write_dev_run(folder, ["fan", "ToyCar"], seed=0, shift={"source": 2.0, "target": 0.5})
    from fuse_scores import read_machine_scores

    result = sa.evaluate_dev(read_machine_scores(folder))
    reference = official_style_aucs(folder)
    for machine, (source, target) in reference.items():
        assert abs(result[machine]["auc_source_official"] - source) < 1e-9 and abs(result[machine]["auc_target_official"] - target) < 1e-9
    assert abs(sa.metrics(result)["official"] - dev_domain_metrics(folder)["official"]) < 1e-9


def test_the_dev_report_reads_the_seeded_runs(tmp_path, monkeypatch, capsys):
    for seed in (0, 1):
        suffix = "" if seed == 0 else f"_seed{seed}"
        _write_dev_run(tmp_path / f"grid_beats{suffix}" / "teams" / "moviad" / "patchcore", ["fan", "ToyCar"], seed, {"source": 2.0, "target": 0.3})
        _write_dev_run(tmp_path / f"grid_cnn{suffix}" / "teams" / "moviad" / "patchcore", ["fan", "ToyCar"], seed + 10, {"source": 0.5, "target": 2.0})
    monkeypatch.setattr(sa, "DEV_ROOT", tmp_path)
    monkeypatch.setattr(sa, "dev_folder", lambda e, m, s, root=None: tmp_path / f"grid_{e}{'' if s == 0 else f'_seed{s}'}" / "teams" / "moviad" / m)
    monkeypatch.setattr(sys, "argv", ["score_average.py", "beats:patchcore", "cnn:patchcore", "--set", "dev", "--seeds", "0", "1", "--machines"])
    sa.main()
    out = capsys.readouterr().out
    assert "Set: dev (2 macchine)" in out and "| solo beats:patchcore | 2 |" in out and "media, peso 0.5" in out
    assert "Diagnosi sull'evaluation" not in out
