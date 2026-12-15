"""The statistics of the anomaly removal experiment, from its ``metrics.csv`` (and ``processed_normals.csv`` next to it).

    python paper_benchmark/anomaly_removal_report.py results/paper_benchmark/anomaly_removal/metrics.csv

The quantity compared is the recovery of an example (the share of the anomaly score that a method took away, see ``anomaly_removal``),
averaged over the models that score it; examples with nothing to recover are left out. A method is (mask, threshold, filling). The
models that make the masks are also the ones that score the result, so the report adds measures that do not depend on them: how much
the background changed outside the true region (``outside_lsd_db``), how the clips compare with normal clips that went through the
same procedure (AUROC), and the choice of the method on examples other than the ones it is judged on.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

REFERENCE = ("fused", "avg", "sample")
NOT_A_CHOICE = ("oracle", "random")  # they cannot be chosen: one uses the truth, the other is a control
AREAS = (10, 20, 30, 40, 50)


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load(path: Path) -> tuple[list[str], dict[tuple, dict[str, dict]]]:
    """The models that score, and ``{method: {example: values}}``."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if None not in r.values()]  # a line cut off while the file was being written is dropped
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
            "outside": _number(row.get("outside_lsd_db")), "inside": _number(row.get("inside_band_db")),
            "auc": _number(row.get("loc_pixel_auc")), "aupro": _number(row.get("loc_aupro")), "iou": _number(row.get("loc_iou")),
            "clip_snr": _number(row.get("clip_snr")), "background": row.get("background", ""), "seconds": _number(row.get("anomaly_seconds")),
            "combo": row.get("combo", row.get("background", "")), "raw": row,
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


def paired(table, method, other, field: str = "recovery") -> dict:
    """The difference ``method - other`` of ``field`` on the examples where both have a value."""
    common = [e for e in table[method] if e in table[other]
              and np.isfinite(table[method][e][field]) and np.isfinite(table[other][e][field])]
    differences = [table[method][e][field] - table[other][e][field] for e in common]
    mean, low, high = mean_interval(differences)
    return {"examples": len(common), "difference": mean, "low": low, "high": high,
            "wins": sum(d > 1e-9 for d in differences), "losses": sum(d < -1e-9 for d in differences)}


def _scores_by_example(table, methods):
    examples = sorted({e for m in methods for e in table[m]})
    return examples, np.array([[table[m].get(e, {}).get("recovery", np.nan) for e in examples] for m in methods])


def split_selection(table, splits: int = 500, seed: int = 0) -> tuple[float, float, float, dict]:
    """Choose the best method on a random half of the examples and measure it on the other half, many times: the mean on the unseen
    half (what the choice is really worth), on the chosen half (optimistic), the share of splits and how often each was chosen."""
    methods = [m for m in table if m[0] not in NOT_A_CHOICE]
    examples, matrix = _scores_by_example(table, methods)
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


def leave_one_group_out(table, group: str = "background") -> list[dict]:
    """Choose the best method on the examples of every group but one and measure it on the group left out (new background sounds)."""
    methods = [m for m in table if m[0] not in NOT_A_CHOICE]
    examples, matrix = _scores_by_example(table, methods)
    groups = []
    for example in examples:
        for m in methods:
            if example in table[m]:
                groups.append(table[m][example][group])
                break
    groups = np.array(groups)
    out = []
    for held in sorted(set(groups)):
        train, test = groups != held, groups == held
        with np.errstate(invalid="ignore"):
            counts = np.isfinite(matrix[:, train]).sum(axis=1)
            means = np.where(counts >= 3, np.nansum(matrix[:, train], axis=1) / np.maximum(counts, 1), -np.inf)
            held_means = np.where(np.isfinite(matrix[:, test]).sum(axis=1) > 0, np.nanmean(np.where(np.isfinite(matrix[:, test]), matrix[:, test], np.nan), axis=1), -np.inf)
        if not np.isfinite(means).any() or not np.isfinite(held_means).any():
            continue
        best = int(np.argmax(means))
        out.append({"held_out": held, "chosen": methods[best], "on_held_out": float(held_means[best]) if np.isfinite(held_means[best]) else float("nan"),
                    "best_possible": float(held_means.max()), "examples": int(test.sum())})
    return out


def auroc(positives, negatives) -> float:
    """The probability that a random positive scores above a random negative (ties count half): 0.5 = indistinguishable."""
    positives, negatives = np.asarray(positives, float), np.asarray(negatives, float)
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    greater = (positives[:, None] > negatives[None, :]).mean()
    ties = (positives[:, None] == negatives[None, :]).mean()
    return float(greater + 0.5 * ties)


def load_processed(path: Path) -> dict[tuple, np.ndarray]:
    """``{(combo, mask, threshold, model): scores}`` of the normal clips put through the procedure (mask ``none``: the raw normal clips)."""
    if not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8") as handle:
        return {(r["combo"], r["mask"], r["threshold"], r["model"]): np.array([float(v) for v in r["scores"].split()])
                for r in csv.DictReader(handle) if None not in r.values()}


def against_processed(table, processed, models) -> dict[tuple, dict[str, float]]:
    """For every method, per model, the AUROC of its cleaned anomalous clips against the normal clips that went through the same
    procedure, averaged over the combos (the models are trained per combo, so scores are only compared within one)."""
    out: dict[tuple, dict[str, float]] = {}
    for method, examples in table.items():
        for model in models:
            per_combo = []
            for combo in sorted({v["combo"] for v in examples.values()}):
                rows = [v["raw"] for v in examples.values() if v["combo"] == combo and np.isfinite(_number(v["raw"].get(f"pctnorm_{model}")))]
                others = processed.get((combo, method[0], method[1], model))
                if len(rows) >= 2 and others is not None:
                    per_combo.append(auroc([float(r[f"score_{model}_cleaned"]) for r in rows], others))
            if per_combo:
                out.setdefault(method, {})[model] = float(np.mean(per_combo))
    return out


def baseline_auroc(table, processed, models) -> dict[str, float]:
    """The same AUROC without any removal: the clips with their anomaly against the raw normal clips."""
    out = {}
    for model in models:
        per_combo = []
        seen: dict[str, dict] = {}
        for examples in table.values():
            for example, v in examples.items():
                seen.setdefault(v["combo"], {})[example] = float(v["raw"][f"score_{model}_mixture"])
        for combo, scores in seen.items():
            raw = processed.get((combo, "none", "raw", model))
            if raw is not None and len(scores) >= 2:
                per_combo.append(auroc(list(scores.values()), raw))
        if per_combo:
            out[model] = float(np.mean(per_combo))
    return out


def _name(method) -> str:
    return " ".join(method)


def _table(header: list[str], lines: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(l) + " |" for l in lines])


def _median(values) -> float:
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else float("nan")


def _mean(values) -> float:
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def equal_area_section(table, stats) -> list[str]:
    """The three families of masks at the same area, each against its own mask moved to a wrong place."""
    lines = []
    for name in ("patchcore", "dinomaly", "fused"):
        for area in AREAS:
            method = next((m for m in table if m[0] == name and m[1] == f"top{area}"), None)
            if method is None:
                continue
            values = list(table[method].values())
            moved = next((m for m in table if m[0] == "random" and m[1] == f"{name}-top{area}-moved" and m[2] == method[2]), None)
            cells = [name, f"{area}%", f"{stats[method][0]:.2f}", f"{_median([v['removed'] for v in values]):.1f}", f"{_median([v['outside'] for v in values]):.2f}",
                     f"{_median([v['inside'] for v in values]):.2f}", f"{_mean([v['auc'] for v in values]):.2f}", f"{_mean([v['aupro'] for v in values]):.2f}"]
            if moved is not None:
                r = paired(table, method, moved)
                d = paired(table, method, moved, "removed")
                cells += [f"{stats[moved][0]:.2f}", f"{_median([v['removed'] for v in table[moved].values()]):.1f}",
                          f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]", f"{d['difference']:+.1f} [{d['low']:+.1f}, {d['high']:+.1f}]"]
            else:
                cells += ["-", "-", "-", "-"]
            lines.append(cells)
    if not lines:
        return []
    return ["## Methods at the same area", "",
            "The area of a mask decides most of what it removes, so the masks are compared here at the same share of the spectrogram (the highest "
            "pixels of the map, no dilation). `moved`: the same mask in a wrong place; the last two columns are the paired difference with it "
            "(recovery, and dB of anomaly removed): if they include 0, the position of the mask adds nothing.", "",
            _table(["map", "area", "recovery", "removed (dB)", "outside lsd (dB)", "inside band (dB)", "pixel AUC", "AUPRO", "moved: recovery",
                    "moved: removed (dB)", "recovery - moved", "removed - moved (dB)"], lines), ""]


def ceiling_section(table, stats) -> list[str]:
    """The same masks with the true background as filling (the ceiling of any filling) against ``sample``."""
    lines = []
    for method in sorted(m for m in table if m[2] == "truefill" and m[0] != "ceiling"):
        base = (method[0], method[1].replace("+truefill", ""), "sample")
        if base not in table:
            continue
        r = paired(table, method, base)
        removed = [v["removed"] for v in table[method].values()]
        lines.append([f"{method[0]} {base[1]}", f"{stats[base][0]:.2f}", f"{stats[method][0]:.2f}", f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]",
                      f"{_median([v['removed'] for v in table[base].values()]):.1f}", f"{_median(removed):.1f}"])
    check = [m for m in table if m[0] == "ceiling"]
    if not lines and not check:
        return []
    out = ["## Ceiling of the filling", "",
           "The same masks, filled with the cells of the true background (known in the test) instead of `sample`: the best any filling could do. "
           "If the recovery is much higher, the filling is the limit; if it stays low, the limit is in the mask (the anomaly outside it) or in how "
           "the models score the clips.", ""]
    if lines:
        out += [_table(["mask", "recovery with sample", "recovery with the true background", "difference", "removed (dB), sample", "removed (dB), true background"], lines), ""]
    if check:
        value = stats[check[0]][0]
        out += [f"Check of the measure: the clip entirely replaced by the true background gives a recovery of {value:.2f} (it must be 1).", ""]
    return out


def counterfactual_section(table, stats, models) -> list[str]:
    """The counterfactual of PatchCore against the mask-based removals of PatchCore and against random patches."""
    methods = sorted(m for m in table if m[0] == "patchcore-cf")
    if not methods:
        return []
    others = [m for m in (("patchcore", "q0.95", "sample"), ("patchcore", "q0.95+truefill", "truefill"), ("dinomaly", "q0.95", "sample")) if m in table]
    others += sorted(m for m in table if m[0] == "random" and m[1].startswith("patchcore-cf"))
    lines = []
    for m in methods + others:
        values = list(table[m].values())
        cells = [_name(m), f"{stats[m][0]:.2f} [{stats[m][1]:.2f}, {stats[m][2]:.2f}]"]
        cells += [f"{mean_interval([v[f'recovery_{k}'] for v in values])[0]:.2f}" for k in models]
        cells += [f"{_median([v['removed'] for v in values]):.1f}", f"{_median([v['outside'] for v in values]):.2f}", f"{100 * _mean([v['area'] for v in values]):.0f}%"]
        lines.append(cells)
    out = ["## Counterfactual of PatchCore", "",
           "The anomalous patches replaced by the normal patches PatchCore compared them with. The recovery of `patchcore` says how faithful "
           "the counterfactual is to the model; the other models and the measures without a model say whether it is also a good removal.", "",
           _table(["method", "recovery"] + models + ["removed (dB)", "outside lsd (dB)", "area"], lines), ""]
    reference = ("patchcore-cf", "q0.95-train", "counterfactual")
    pairs = [(reference, m) for m in others + [m for m in methods if m != reference] if reference in table]
    if pairs:
        rows = []
        for a, b in pairs:
            r = paired(table, a, b)
            rows.append([_name(b), f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]", f"{r['wins']} / {r['losses']}"])
        out += ["Paired with `patchcore-cf q0.95-train`:", "", _table(["against", "difference", "wins / losses"], rows), ""]
    return out


def subset_section(table, models) -> list[str]:
    """The methods where a removal makes sense: a short anomaly (under 2 s) and the anomaly not quieter than the background (SNR up to 0 dB)."""
    ranked = sorted((m for m in table if m[2] == REFERENCE[2] and m[0] not in ("random", "ceiling")),
                    key=lambda m: -np.nan_to_num(mean_interval([v["recovery"] for v in table[m].values()])[0], nan=-9))[:8]
    oracle = [m for m in table if m[0] == "oracle" and m[2] == REFERENCE[2]]
    lines = []
    subsets = (("short anomaly, SNR <= 0", lambda v: v["seconds"] < 2 and v["clip_snr"] <= 0), ("longer anomaly, SNR <= 0", lambda v: v["seconds"] >= 2 and v["clip_snr"] <= 0),
               ("SNR > 0", lambda v: v["clip_snr"] > 0))
    for m in ranked + oracle:
        cells = [_name(m)]
        for _, keep in subsets:
            values = [v["recovery"] for v in table[m].values() if keep(v) and np.isfinite(v["recovery"])]
            cells.append(f"{np.mean(values):.2f} ({len(values)})" if values else "-")
        lines.append(cells)
    return ["## Where a removal makes sense", "", "Mean recovery (number of examples) for the best methods.", "",
            _table(["method"] + [name for name, _ in subsets], lines), ""]


def build_report(path: Path, top: int = 25) -> str:
    models, table = load(path)
    if not table:
        return "No rows.\n"
    stats = {m: mean_interval([v["recovery"] for v in table[m].values()]) for m in table}
    ranked = sorted(table, key=lambda m: -np.nan_to_num(stats[m][0], nan=-9))
    reference = REFERENCE if REFERENCE in table else ranked[0]
    out = ["# Anomaly removal: statistics", "",
           "Recovery: the share of the anomaly score taken away (1 = the clip scores like the true background), mean over "
           f"{', '.join(models)}. Intervals: 95% bootstrap over the examples. The models that make the masks also score the result, and "
           "`padim` shares BEATs with them, so the measures that do not depend on a model (outside lsd, the comparison with processed normals) "
           "are given too.", "", f"## Ranking (first {top})", ""]
    lines = []
    for m in ranked[:top] + [m for m in ranked[top:] if m[0] in NOT_A_CHOICE]:
        values = list(table[m].values())
        mean, low, high = stats[m]
        comparison = paired(table, m, reference)
        cells = [_name(m), str(sum(np.isfinite(v["recovery"]) for v in values)), f"{mean:.2f} [{low:.2f}, {high:.2f}]"]
        cells += [f"{mean_interval([v[f'recovery_{k}'] for v in values])[0]:.2f}" for k in models]
        cells += [f"{_median([v['removed'] for v in values]):.1f}", f"{_median([v['outside'] for v in values]):.2f}", f"{100 * _mean([v['area'] for v in values]):.0f}%",
                  "-" if m == reference else f"{comparison['difference']:+.2f} [{comparison['low']:+.2f}, {comparison['high']:+.2f}] "
                  f"({comparison['wins']} / {comparison['losses']})"]
        lines.append(cells)
    out += [_table(["method", "examples", "recovery"] + [f"{k}" for k in models] + ["removed (dB, median)", "outside lsd (dB, median)", "area",
                   f"difference from {_name(reference)} (wins / losses)"], lines), ""]
    out += equal_area_section(table, stats)
    out += ceiling_section(table, stats)
    out += counterfactual_section(table, stats, models)
    out += subset_section(table, models)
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
    localising = [m for m in ranked if np.isfinite(_mean([v["auc"] for v in table[m].values()])) and m[2] == REFERENCE[2]][:12]
    if localising:
        out += ["## Localisation of the maps", "", "Against the true mask, mean over the examples; threshold-free (pixel AUC, AUPRO: every region "
                "counts the same) and at the threshold (IoU).", "",
                _table(["map", "pixel AUC", "AUPRO", "IoU"], [[_name(m[:2]), f"{_mean([v['auc'] for v in table[m].values()]):.2f}",
                       f"{_mean([v['aupro'] for v in table[m].values()]):.2f}", f"{_mean([v['iou'] for v in table[m].values()]):.2f}"] for m in localising]), ""]
    processed = load_processed(Path(path).with_name("processed_normals.csv"))
    if processed:
        scored = against_processed(table, processed, models)
        base = baseline_auroc(table, processed, models)
        order = sorted(scored, key=lambda m: np.nanmean(list(scored[m].values())) if scored[m] else 9)
        lines = [["no removal"] + [f"{base.get(k, float('nan')):.2f}" for k in models]]
        lines += [[_name(m)] + [f"{scored[m].get(k, float('nan')):.2f}" for k in models] for m in order[:15] + [o for o in order[15:] if o[0] == "oracle"]]
        out += ["## Against normal clips that went through the same procedure", "",
                "AUROC of the cleaned anomalous clips against normal clips treated in the same way (the artefacts of the filling are in both), "
                "mean over the combos. 0.5 = the cleaned clips cannot be told from normal ones; 1 = still recognisable as anomalous. The first "
                "row is the AUROC with no removal. Only the main filling has this measure.", "", _table(["method"] + models, lines), ""]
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
    held = leave_one_group_out(table)
    if held:
        out += ["### With a background sound left out", "", "The method is chosen on the other backgrounds and measured on the one left out.", "",
                _table(["left out", "examples", "chosen method", "recovery on it", "best method on it"],
                       [[h["held_out"], str(h["examples"]), _name(h["chosen"]), f"{h['on_held_out']:.2f}", f"{h['best_possible']:.2f}"] for h in held]), ""]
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
