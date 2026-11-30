"""The statistics of the anomaly removal experiment, from its ``metrics.csv``.

    python paper_benchmark/anomaly_removal_report.py results/paper_benchmark/anomaly_removal/metrics.csv

The quantity compared is the recovery of an example (the share of the anomaly score that a method took away, see ``anomaly_removal``),
averaged over the models that score it; examples with nothing to recover are left out. A method is (mask, threshold, filling).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

REFERENCE = ("fused", "avg", "sample")
NOT_A_CHOICE = ("oracle", "random")  # they cannot be chosen: one uses the truth, the other is a control


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load(path: Path) -> tuple[list[str], dict[tuple, dict[str, dict]]]:
    """The models that score, and ``{method: {example: values}}``."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    models = [k[len("recovery_"):] for k in rows[0] if k.startswith("recovery_")] if rows else []
    table: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        values = [_number(row[f"recovery_{m}"]) for m in models]
        finite = [v for v in values if np.isfinite(v)]
        table.setdefault((row["mask"], row["threshold"], row["mode"]), {})[row["example"]] = {
            "recovery": float(np.mean(finite)) if finite else float("nan"),
            **{f"recovery_{m}": v for m, v in zip(models, values)},
            "removed": _number(row["anomaly_removed_db"]), "area": _number(row["mask_fraction"]),
            "background_error": _number(row["background_error_db"]),
            "clip_snr": _number(row.get("clip_snr")), "background": row.get("background", ""), "seconds": _number(row.get("anomaly_seconds")),
        }
    return models, table


def mean_interval(values, resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """The mean and its 95% bootstrap interval over the examples (NaN left out)."""
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(resamples, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired(table, method, other) -> dict:
    """The difference ``method - other`` on the examples where both have a value."""
    common = [e for e in table[method] if e in table[other]
              and np.isfinite(table[method][e]["recovery"]) and np.isfinite(table[other][e]["recovery"])]
    differences = [table[method][e]["recovery"] - table[other][e]["recovery"] for e in common]
    mean, low, high = mean_interval(differences)
    return {"examples": len(common), "difference": mean, "low": low, "high": high,
            "wins": sum(d > 1e-9 for d in differences), "losses": sum(d < -1e-9 for d in differences)}


def split_selection(table, splits: int = 500, seed: int = 0) -> tuple[float, float, float, dict]:
    """Choose the best method on a random half of the examples and measure it on the other half, many times: the mean on the unseen
    half (what the choice is really worth), on the chosen half (optimistic), the share of splits and how often each was chosen."""
    methods = [m for m in table if m[0] not in NOT_A_CHOICE]
    examples = sorted({e for m in methods for e in table[m]})
    matrix = np.array([[table[m].get(e, {}).get("recovery", np.nan) for e in examples] for m in methods])
    usable = np.flatnonzero(np.isfinite(matrix).any(axis=0))
    if len(usable) < 4 or not methods:
        return float("nan"), float("nan"), 0.0, {}
    rng = np.random.default_rng(seed)
    unseen, seen, chosen, done = [], [], {}, 0
    for _ in range(splits):
        order = rng.permutation(usable)
        first, second = order[: len(order) // 2], order[len(order) // 2:]
        with np.errstate(invalid="ignore"):
            counts = np.isfinite(matrix[:, first]).sum(axis=1)
            means = np.where(counts > 0, np.nansum(matrix[:, first], axis=1) / np.maximum(counts, 1), -np.inf)
        best = int(np.argmax(means))
        held = matrix[best, second][np.isfinite(matrix[best, second])]
        if len(held) == 0:
            continue
        unseen.append(held.mean())
        seen.append(means[best])
        chosen[methods[best]] = chosen.get(methods[best], 0) + 1
        done += 1
    return float(np.mean(unseen)), float(np.mean(seen)), done / splits, {m: n / done for m, n in chosen.items()}


def _name(method) -> str:
    return " ".join(method)


def _table(header: list[str], lines: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(l) + " |" for l in lines])


def build_report(path: Path, top: int = 25) -> str:
    models, table = load(path)
    if not table:
        return "No rows.\n"
    stats = {m: mean_interval([v["recovery"] for v in table[m].values()]) for m in table}
    ranked = sorted(table, key=lambda m: -np.nan_to_num(stats[m][0], nan=-9))
    reference = REFERENCE if REFERENCE in table else ranked[0]
    out = ["# Anomaly removal: statistics", "",
           "Recovery: the share of the anomaly score taken away (1 = the clip scores like the true background), mean over "
           f"{', '.join(models)}. Intervals: 95% bootstrap over the examples.", "", f"## Ranking (first {top})", ""]
    lines = []
    for m in ranked[:top] + [m for m in ranked[top:] if m[0] in NOT_A_CHOICE]:
        values = list(table[m].values())
        mean, low, high = stats[m]
        comparison = paired(table, m, reference)
        cells = [_name(m), str(sum(np.isfinite(v["recovery"]) for v in values)), f"{mean:.2f} [{low:.2f}, {high:.2f}]"]
        cells += [f"{mean_interval([v[f'recovery_{k}'] for v in values])[0]:.2f}" for k in models]
        cells += [f"{np.nanmedian([v['removed'] for v in values]):.1f}", f"{100 * np.nanmean([v['area'] for v in values]):.0f}%",
                  "-" if m == reference else f"{comparison['difference']:+.2f} [{comparison['low']:+.2f}, {comparison['high']:+.2f}] "
                  f"({comparison['wins']} / {comparison['losses']})"]
        lines.append(cells)
    out += [_table(["method", "examples", "recovery"] + [f"{k}" for k in models] + ["removed (dB, median)", "area",
                   f"difference from {_name(reference)} (wins / losses)"], lines), ""]
    controls = [(m, ("random", f"{m[0]}-moved", m[2])) for m in table if m[1] == "q0.95"]
    controls = [(m, c) for m, c in controls if c in table]
    if controls:
        lines = []
        for m, c in controls:
            r = paired(table, m, c)
            lines.append([_name(m), f"{stats[m][0]:.2f}", f"{stats[c][0]:.2f}", f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]",
                          f"{r['wins']} / {r['losses']}"])
        out += ["## Does the position of the mask matter?", "", "Each mask against the same mask moved to a wrong place.", "",
                _table(["method", "recovery", "moved mask", "difference", "wins / losses"], lines), ""]
    shown = [m for m in ranked if m[0] not in NOT_A_CHOICE][:6] + [m for m in ranked if m[0] == "oracle" and m[2] == "sample"]
    groups = (("SNR (dB)", lambda v: f"{v['clip_snr']:g}"), ("background", lambda v: v["background"]),
              ("anomaly length", lambda v: "shorter than 2 s" if v["seconds"] < 2 else "2 s or longer"))
    for title, key in groups:
        names = sorted({key(v) for m in shown for v in table[m].values()})
        lines = []
        for m in shown:
            cells = [_name(m)]
            for name in names:
                values = [v["recovery"] for v in table[m].values() if key(v) == name and np.isfinite(v["recovery"])]
                cells.append(f"{np.mean(values):.2f} ({len(values)})" if values else "-")
            lines.append(cells)
        out += [f"## By {title}", "", "Mean recovery (number of examples).", "", _table(["method"] + names, lines), ""]
    unseen, seen, share, chosen = split_selection(table)
    out += ["## Choosing the method on other examples", "",
            f"Best method chosen on a random half, measured on the other half ({100 * share:.0f}% of 500 splits usable): "
            f"**{unseen:.2f}** on the unseen half, {seen:.2f} on the half used to choose.", "",
            _table(["method", "chosen"], [[_name(m), f"{100 * f:.0f}%"] for m, f in sorted(chosen.items(), key=lambda kv: -kv[1])[:8]]), ""]
    return "\n".join(out)


def write_report(metrics: Path, output: Path) -> None:
    output.write_text(build_report(metrics), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, help="default: report.md next to the metrics")
    args = parser.parse_args()
    write_report(args.metrics, args.output or args.metrics.with_name("report.md"))
    print(f"written {args.output or args.metrics.with_name('report.md')}")


if __name__ == "__main__":
    main()
