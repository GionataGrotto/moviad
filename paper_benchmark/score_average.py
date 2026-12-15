"""Average, clip by clip, the anomaly scores of two models on the DCASE 2026 evaluation set, and score the result officially.

    uv run python paper_benchmark/score_average.py tgt_pc_quota10:patchcore abl_q10_cnn14:patchcore --seeds 0 1 2
    uv run python paper_benchmark/score_average.py tgt_pc_quota10:patchcore abl_q10_cnn14:patchcore --weights 0.25 0.5 0.75 --machines

The fused score of a clip is ``w * score_a + (1 - w) * score_b``: it depends only on that clip, so unlike a rank fusion it does not use
the other test clips. The average is only meaningful if the two models score on the same scale: the PatchCore runs with per-band score
standardisation (``patchcore_score_std: band``) do, because every patch score is a z-score against held-out normal source clips of the
training set. The script prints the median score of each model per machine so that a large difference of scale shows up.

Seed ``n`` of one model is paired with seed ``n`` of the other (seed 0 is the default run, the others carry ``_seedN`` as in
``run_dcase_final.py``). The report gives, for every weight, the source AUC, target AUC, pAUC (harmonic means over the machines) and the
official score, as mean +- standard deviation over the seeds, next to the two models alone.

This reads the evaluation results, so a weight chosen here is chosen on the test set: use it as a diagnosis of whether the two models
complement each other, and choose any setting to present on the development set.
"""

from __future__ import annotations

import argparse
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


def average_scores(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], weight: float) -> dict[str, dict[str, float]]:
    """``weight * a + (1 - weight) * b`` for every clip of every machine the two have in common; the clips of a machine must match."""
    fused = {}
    for machine in sorted(set(a) & set(b)):
        if set(a[machine]) != set(b[machine]):
            raise ValueError(f"{machine}: the two models scored different clips")
        fused[machine] = {clip: weight * a[machine][clip] + (1 - weight) * b[machine][clip] for clip in a[machine]}
    return fused


def metrics(result: dict) -> dict[str, float]:
    harmonic = lambda key: float(hmean(np.maximum([m[key] for m in result.values()], 1e-12))) * 100  # noqa: E731
    return {"source": harmonic("auc_source_official"), "target": harmonic("auc_target_official"), "pauc": harmonic("pauc_all"),
            "official": run_eval.official_score(result)}


def cell(values: list[float]) -> str:
    if not values:
        return "n/d"
    return f"{np.mean(values):.1f}" + (f" ± {np.std(values, ddof=1):.1f}" if len(values) > 1 else "")


def read_run(spec: str, seed: int, machines: list[str]) -> dict | None:
    experiment, _, method = spec.partition(":")
    pair = pair_of(experiment, method, seed)
    if not run_eval.is_done(pair, machines):
        return None
    return read_machine_scores(run_eval.run_folder(pair))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_a", help="EXPERIMENT:METHOD, e.g. tgt_pc_quota10:patchcore (weight w)")
    parser.add_argument("model_b", help="EXPERIMENT:METHOD, e.g. abl_q10_cnn14:patchcore (weight 1 - w)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--weights", nargs="+", type=float, default=[0.5], help="weights of model_a")
    parser.add_argument("--machines", action="store_true", help="also print the metrics of every machine (seed-averaged)")
    args = parser.parse_args()
    machines = eval_machines(GT_ROOT)

    rows = {"a": [], "b": [], **{w: [] for w in args.weights}}
    per_machine: dict = {}
    for seed in args.seeds:
        a, b = read_run(args.model_a, seed, machines), read_run(args.model_b, seed, machines)
        if a is None or b is None:
            print(f"seed {seed}: missing scores for {'model_a' if a is None else 'model_b'}, skipped")
            continue
        print(f"seed {seed}: median score per machine (a / b): "
              + ", ".join(f"{m} {np.median(list(a[m].values())):.2f} / {np.median(list(b[m].values())):.2f}" for m in machines))
        runs = {"a": a, "b": b, **{w: average_scores(a, b, w) for w in args.weights}}
        for key, scores in runs.items():
            result = evaluate(scores, GT_ROOT)
            rows[key].append(metrics(result))
            for machine, m in result.items():
                per_machine.setdefault((key, machine), []).append(m)

    def label(key):
        if key == "a":
            return f"solo {args.model_a}"
        if key == "b":
            return f"solo {args.model_b}"
        return f"media, peso {key:g} a {args.model_a}"

    print("\n| Combinazione | seed | AUC source | AUC target | pAUC | Punteggio ufficiale |\n|---|---|---|---|---|---|")
    for key, values in rows.items():
        print(f"| {label(key)} | {len(values)} | " + " | ".join(cell([v[k] for v in values]) for k in ("source", "target", "pauc", "official")) + " |")
    if args.machines:
        print("\n| Combinazione | Macchina | AUC source | AUC target | pAUC |\n|---|---|---|---|---|")
        for key in rows:
            for machine in machines:
                values = per_machine.get((key, machine), [])
                print(f"| {label(key)} | {machine} | " + " | ".join(cell([v[k] * 100 for v in values])
                                                                     for k in ("auc_source_official", "auc_target_official", "pauc_all")) + " |")
    print("\nDiagnosi sull'evaluation: un peso scelto qui e' scelto sul test.")


if __name__ == "__main__":
    main()
