"""Average, clip by clip, the anomaly scores of two models on the DCASE 2026 evaluation set, and score the result officially.

    uv run python paper_benchmark/score_average.py tgt_pc_quota10:patchcore abl_q10_cnn14:patchcore --seeds 0 1 2
    uv run python paper_benchmark/score_average.py tgt_pc_quota10:patchcore abl_q10_cnn14:patchcore --weights 0.25 0.5 0.75 --machines

The fused score of a clip is ``w * score_a + (1 - w) * score_b``: it depends only on that clip, so unlike a rank fusion it does not use
the other test clips. The average is only meaningful if the two models score on the same scale. With ``--normalize train`` (the default)
the scores of each model are first z-scored, machine by machine, with the mean and standard deviation of its own scores on the training
clips of that machine (``train_anomaly_score_<machine>_section_00_train.csv``, written by the runner next to the test scores): a statistic
of the training data only, so the fused score is admissible and no weight has to be tuned to make the scales match. The training clips
were seen while building the memory bank, so their scores are lower than those of new normal clips; the statistic is used for the scale
of each model, not as a threshold. ``--normalize none`` averages the raw scores. The script prints the median test score of each model
per machine, after the normalisation, so that a remaining difference of scale shows up.

Seed ``n`` of one model is paired with seed ``n`` of the other (seed 0 is the default run, the others carry ``_seedN`` as in
``run_dcase_final.py``). The report gives, for every weight, the source AUC, target AUC, pAUC (harmonic means over the machines) and the
official score, as mean +- standard deviation over the seeds, next to the two models alone.

This reads the evaluation results, so a weight chosen here is chosen on the test set: use it as a diagnosis of whether the two models
complement each other, and choose any setting to present on the development set.

``--set dev`` does the same on the development runs (``dcase2026_task2_evaluator/dev/grid_<experiment>[_seedN]/teams/moviad/<method>``,
made by ``run_dcase_grid.py`` with the dev config): there the domain and the label of every clip are in its file name, and the metrics are
computed with the evaluator's definitions (the AUC of a domain = its normal clips against all the anomalous clips; pAUC over all clips).

    uv run python paper_benchmark/score_average.py tgt_pc_quota10:patchcore abl_q10_cnn14:patchcore --set dev --seeds 0 1 2 --machines
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.stats import hmean  # noqa: E402

import run_eval  # noqa: E402
from fuse_scores import read_machine_scores  # noqa: E402
from run_dcase_final import pair_of  # noqa: E402
from score_eval import GT_ROOT, eval_machines, evaluate  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = HERE.parent
DEV_ROOT = ROOT / "dcase2026_task2_evaluator" / "dev"


def average_scores(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], weight: float) -> dict[str, dict[str, float]]:
    """``weight * a + (1 - weight) * b`` for every clip of every machine the two have in common; the clips of a machine must match."""
    fused = {}
    for machine in sorted(set(a) & set(b)):
        if set(a[machine]) != set(b[machine]):
            raise ValueError(f"{machine}: the two models scored different clips")
        fused[machine] = {clip: weight * a[machine][clip] + (1 - weight) * b[machine][clip] for clip in a[machine]}
    return fused


def read_train_scores(folder: Path) -> dict[str, np.ndarray]:
    """``{machine: scores of the training clips}`` from the ``train_anomaly_score_*`` files the runner writes next to the test scores."""
    machines = {}
    for path in sorted(Path(folder).glob("train_anomaly_score_*_section_*_train.csv")):
        machine = path.name[len("train_anomaly_score_"):].rsplit("_section_", 1)[0]
        with path.open(newline="", encoding="utf-8") as handle:
            machines[machine] = np.asarray([float(row[1]) for row in csv.reader(handle) if row], dtype=float)
    return machines


def normalise_with_train(scores: dict[str, dict[str, float]], train: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Z-score the test scores of every machine with the mean / std of the training scores of that machine."""
    out = {}
    for machine, clips in scores.items():
        if machine not in train or len(train[machine]) < 2:
            raise ValueError(f"{machine}: no training scores to normalise with")
        mean, std = float(train[machine].mean()), max(float(train[machine].std()), 1e-12)
        out[machine] = {clip: (value - mean) / std for clip, value in clips.items()}
    return out


def dev_folder(experiment: str, method: str, seed: int, root: Path = DEV_ROOT) -> Path:
    """The score folder of a dev run: seed 0 is the run without suffix, the others carry ``_seedN`` (``--run-suffix _seedN``)."""
    return root / f"grid_{experiment}{'' if seed == 0 else f'_seed{seed}'}" / "teams" / "moviad" / method


def clip_domain_label(name: str) -> tuple[int, int]:
    """``(1 if target, 1 if anomaly)`` from a dev clip name such as ``section_00_target_test_anomaly_0012_...wav``."""
    domain = 0 if "_source_" in name else 1 if "_target_" in name else None
    label = 1 if "_anomaly_" in name else 0 if "_normal_" in name else None
    if domain is None or label is None:
        raise ValueError(f"Cannot read domain / label from the dev clip name {name!r}")
    return domain, label


def evaluate_dev(scores: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """The evaluator's metrics of every dev machine, with the keys of ``score_eval.evaluate``."""
    result = {}
    for machine, clips in scores.items():
        names = sorted(clips)
        domain, label = map(np.asarray, zip(*(clip_domain_label(n) for n in names)))
        values = np.asarray([clips[n] for n in names])
        out = {"pauc_all": roc_auc_score(label, values, max_fpr=0.1)}
        for key, flag in (("auc_source_official", 0), ("auc_target_official", 1)):
            chosen = (domain == flag) | (label == 1)  # the normal clips of the domain against all the anomalous clips
            out[key] = roc_auc_score(label[chosen], values[chosen])
        result[machine] = out
    return result


def metrics(result: dict) -> dict[str, float]:
    harmonic = lambda key: float(hmean(np.maximum([m[key] for m in result.values()], 1e-12))) * 100  # noqa: E731
    return {"source": harmonic("auc_source_official"), "target": harmonic("auc_target_official"), "pauc": harmonic("pauc_all"),
            "official": run_eval.official_score(result)}


def cell(values: list[float]) -> str:
    if not values:
        return "n/d"
    return f"{np.mean(values):.1f}" + (f" ± {np.std(values, ddof=1):.1f}" if len(values) > 1 else "")


def read_run(spec: str, seed: int, machines: list[str] | None, normalize: str = "none", split: str = "eval") -> dict | None:
    """The test scores of a run (``None`` if it is not complete); on dev, ``machines`` is ignored and every machine found is kept."""
    experiment, _, method = spec.partition(":")
    if split == "dev":
        folder = dev_folder(experiment, method, seed)
        scores = read_machine_scores(folder) if folder.is_dir() else {}
        if not scores:
            return None
    else:
        pair = pair_of(experiment, method, seed)
        if not run_eval.is_done(pair, machines):
            return None
        folder = run_eval.run_folder(pair)
        scores = read_machine_scores(folder)
    if normalize == "train":
        scores = normalise_with_train(scores, read_train_scores(folder))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_a", help="EXPERIMENT:METHOD, e.g. tgt_pc_quota10:patchcore (weight w)")
    parser.add_argument("model_b", help="EXPERIMENT:METHOD, e.g. abl_q10_cnn14:patchcore (weight 1 - w)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--weights", nargs="+", type=float, default=[0.5], help="weights of model_a")
    parser.add_argument("--machines", action="store_true", help="also print the metrics of every machine (seed-averaged)")
    parser.add_argument("--set", dest="split", choices=("eval", "dev"), default="eval", help="evaluation set (default) or development set")
    parser.add_argument("--normalize", choices=("train", "none"), default="train",
                        help="train: z-score each model with the mean / std of its scores on the training clips (default); none: raw scores")
    args = parser.parse_args()
    machines = eval_machines(GT_ROOT) if args.split == "eval" else None
    score = evaluate_dev if args.split == "dev" else (lambda scores: evaluate(scores, GT_ROOT))

    rows = {"a": [], "b": [], **{w: [] for w in args.weights}}
    per_machine: dict = {}
    for seed in args.seeds:
        a = read_run(args.model_a, seed, machines, args.normalize, args.split)
        b = read_run(args.model_b, seed, machines, args.normalize, args.split)
        if a is None or b is None:
            print(f"seed {seed}: missing scores for {'model_a' if a is None else 'model_b'}, skipped")
            continue
        if args.split == "dev":
            if set(a) != set(b):
                print(f"seed {seed}: the two runs cover different machines ({sorted(set(a) ^ set(b))}), skipped")
                continue
            machines = sorted(a)
        print(f"seed {seed}: median score per machine (a / b): "
              + ", ".join(f"{m} {np.median(list(a[m].values())):.2f} / {np.median(list(b[m].values())):.2f}" for m in machines))
        runs = {"a": a, "b": b, **{w: average_scores(a, b, w) for w in args.weights}}
        for key, scores in runs.items():
            result = score(scores)
            rows[key].append(metrics(result))
            for machine, m in result.items():
                per_machine.setdefault((key, machine), []).append(m)

    def label(key):
        if key == "a":
            return f"solo {args.model_a}"
        if key == "b":
            return f"solo {args.model_b}"
        return f"media, peso {key:g} a {args.model_a}"

    print(f"\nSet: {args.split} ({len(machines or [])} macchine). Normalizzazione: {args.normalize}")
    print("\n| Combinazione | seed | AUC source | AUC target | pAUC | Punteggio ufficiale |\n|---|---|---|---|---|---|")
    for key, values in rows.items():
        print(f"| {label(key)} | {len(values)} | " + " | ".join(cell([v[k] for v in values]) for k in ("source", "target", "pauc", "official")) + " |")
    if args.machines:
        print("\n| Combinazione | Macchina | AUC source | AUC target | pAUC |\n|---|---|---|---|---|")
        for key in rows:
            for machine in machines or []:
                values = per_machine.get((key, machine), [])
                print(f"| {label(key)} | {machine} | " + " | ".join(cell([v[k] * 100 for v in values])
                                                                     for k in ("auc_source_official", "auc_target_official", "pauc_all")) + " |")
    if args.split == "eval":
        print("\nDiagnosi sull'evaluation: un peso scelto qui e' scelto sul test.")


if __name__ == "__main__":
    main()
