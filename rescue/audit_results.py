"""Independently rejoin saved nominations to source measurements and score them.

This auditor does not call the training objective, nomination, or metric code.
It also reports the regression/ranking diagnostics omitted from the first run.
"""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

import numpy as np

from .prepare import digest


def rank(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + ends - 1) / 2)[inverse]


def correlation(first, second):
    x, y = rank(first), rank(second)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def diagnostic(target, prediction):
    variance = np.square(target - target.mean()).sum()
    return {"mae": float(np.abs(target - prediction).mean()),
            "r2": float(1 - np.square(target - prediction).sum() / variance) if variance else None,
            "spearman": correlation(target, prediction),
            "predicted_sd": float(prediction.std()), "measured_sd": float(target.std())}


def quantities(values):
    high, low, high_edit, low_edit = values.T
    return {"activity": np.concatenate((values[0, :2], values[:, 2:].ravel())),
            "high_effect": high_edit - high, "low_effect": low_edit - low,
            "interaction": low_edit - low - high_edit + high,
            "utility": high - low - np.abs(low_edit - high) - np.abs(high_edit - high)}


def sources(archive, quartets, split):
    assert digest(archive) == split["archive_md5"]
    assert digest(quartets, "sha256") == split["quartets_sha256"]
    with ZipFile(archive) as source:
        with source.open("data/satmut/OL50_K562_20230216.out.gz") as raw:
            with io.TextIOWrapper(gzip.GzipFile(fileobj=raw)) as stream:
                raw_values = {}
                for row in csv.DictReader(stream, delimiter="\t"):
                    pair = tuple(float(row[k]) if row[k] != "NA" else None
                                 for k in ("log2FoldChange", "lfcSE"))
                    if row["ID"] in raw_values:
                        assert raw_values[row["ID"]] == pair
                    raw_values[row["ID"]] = pair
    rows, checked_ids, max_error = defaultdict(dict), set(), 0.0
    all_elements, count = set(), 0
    with gzip.open(quartets, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["cell_type"] != "K562":
                continue
            count += 1
            element = row["element"]
            all_elements.add(element)
            states = ("ref", "alt", "ref_edit", "alt_edit")
            sequences = [row[f"{s}_sequence"] for s in states]
            focal = [i for i, (a, b) in enumerate(zip(*sequences[:2])) if a != b]
            assert len(focal) == 1 and all(len(s) == 200 for s in sequences)
            position, old, new = int(row["position"]), row["from_base"], row["to_base"]
            assert position != focal[0] and old != new
            for original, edited in zip(sequences[:2], sequences[2:]):
                assert original[position] == old
                assert original[:position] + new + original[position + 1:] == edited
            for s in states:
                observed = (float(row[f"{s}_log2FC"]), float(row[f"{s}_log2FC_SE"]))
                expected = raw_values[row[f"{s}_ID"]]
                assert None not in expected
                error = max(abs(a - b) for a, b in zip(observed, expected))
                assert error < 1e-10 and observed[1] > 0
                max_error = max(max_error, error)
                checked_ids.add(row[f"{s}_ID"])
            if element not in split["directions"]:
                continue
            if split["directions"][element]["high_allele"] == "A":
                states = ("alt", "ref", "alt_edit", "ref_edit")
            key = position, old, new
            assert key not in rows[element]
            rows[element][key] = ([float(row[f"{s}_log2FC"]) for s in states],
                                  [float(row[f"{s}_log2FC_SE"]) for s in states])
    tests = [e for fold in split["folds"] for e in fold["test"]]
    assert len(tests) == len(set(tests)) and set(tests) == set(rows)
    for fold in split["folds"]:
        groups = [{split["groups"][e] for e in part} for part in fold.values()]
        assert sum(map(len, groups)) == len(set.union(*groups))
        assert not set.union(*groups) & {split["groups"][e] for e in split["reserved_designs"]}
    return rows, {"raw_construct_ids_checked": len(checked_ids), "raw_max_absolute_difference": max_error,
                  "complete_k562_quartets": count, "dense_elements": len(all_elements),
                  "oriented_elements": len(rows), "out_of_fold_candidates": sum(map(len, rows.values()))}


def audit_run(directory, rows, split):
    report = json.loads((directory / "results.json").read_text())
    checked = 0
    by_arm, diagnostics, ties, metric_errors = {}, {}, {}, []
    for arm in ("activity", "aware"):
        elements = defaultdict(list)
        with gzip.open(directory / f"{arm}-predictions.tsv.gz", "rt") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                elements[row["element"]].append(row)
        assert set(elements) == set(split["folds"][report["settings"]["fold"]]["test"])
        metrics, details, tie_counts = {}, {}, []
        for element, candidates in elements.items():
            keys = [(int(r["position"]), r["from_base"], r["to_base"]) for r in candidates]
            assert len(keys) == len(set(keys)) and set(keys) == set(rows[element])
            target = np.array([rows[element][k][0] for k in keys])
            errors = np.array([rows[element][k][1] for k in keys])
            prediction = np.array([[float(r[f"pred_{state}"]) for state in
                                    ("high", "low", "high_edit", "low_edit")] for r in candidates])
            assert np.isfinite(prediction).all()
            assert (prediction[:, :2] == prediction[0, :2]).all()
            assert (target[:, :2] == target[0, :2]).all()
            predicted, measured = quantities(prediction), quantities(target)
            scores = np.array([float(r["pred_utility"]) for r in candidates])
            assert np.max(np.abs(predicted["utility"] - scores)) < 5e-6
            ranks = {int(r["nominated_rank"]): i for i, r in enumerate(candidates) if r["nominated_rank"]}
            assert set(ranks) == set(range(1, 6))
            top = np.array([ranks[k] for k in range(1, 6)])
            assert np.array_equal(np.argsort(-scores, kind="stable")[:5], top)
            details[element] = {name: diagnostic(measured[name], predicted[name]) for name in measured}
            tie_counts.append(int(np.sum(np.abs(scores - scores.max()) <= 1e-6)))
            metrics[element] = {"interaction_mae": float(np.abs(measured["interaction"] -
                                                                 predicted["interaction"]).mean())}
            gap = target[0, 0] - target[0, 1]
            eligible = gap >= 0.25 and gap > NormalDist().inv_cdf(0.975) * errors[0, :2].sum()
            predicted_gap = prediction[0, 0] - prediction[0, 1]
            details[element]["parent_gap"] = {
                "mean_prediction": float(predicted_gap), "mean_measurement": float(gap),
                "mae": float(abs(predicted_gap - gap)),
                "sign_agreement": float(predicted_gap * gap > 0),
                "eligible_positive_prediction_fraction": float(predicted_gap > 0) if eligible else None,
            }
            if eligible:
                closure = gap - np.abs(target[top, 3] - target[0, 0])
                metrics[element].update(model_restoration=float(closure.mean() / gap),
                                        model_gap_closure=float(closure.mean()),
                                        model_disturbance=float(np.abs(target[top, 2] - target[0, 0]).mean()))
            for metric, value in metrics[element].items():
                saved = report["per_element"][arm][element][metric]
                metric_errors.append(abs(value - saved))
                assert abs(value - saved) < 5e-6, (element, metric, value, saved)
            assert eligible == ("model_restoration" in report["per_element"][arm][element])
            checked += len(keys)
        by_arm[arm], diagnostics[arm], ties[arm] = metrics, details, tie_counts
    return by_arm, diagnostics, ties, checked, max(metric_errors)


def audit(archive, quartets, split_path, run_root):
    split = json.loads(split_path.read_text())
    rows, checks = sources(archive, quartets, split)
    saved = json.loads((run_root / "results.json").read_text())
    for key, value in {"split_sha256": digest(split_path, "sha256"),
                       "quartets_sha256": split["quartets_sha256"], "utility_penalty": 1.0,
                       "minimum_measured_gap": 0.25, "top_k": 5}.items():
        assert saved["matched_settings"][key] == value, (key, value)
    metrics, details, ties = {}, defaultdict(list), defaultdict(list)
    maximum_error, total = 0.0, 0
    for seed in saved["seeds"]:
        metrics[seed] = {arm: {} for arm in ("activity", "aware")}
        for fold in range(5):
            values, diagnostics, counts, n, error = audit_run(run_root / f"seed-{seed}-fold-{fold}", rows, split)
            total += n
            maximum_error = max(maximum_error, error)
            for arm in values:
                metrics[seed][arm].update(values[arm])
                details[arm].extend(diagnostics[arm].values())
                ties[arm].extend(counts[arm])
    pooled = {}
    for metric in ("model_restoration", "model_disturbance", "model_gap_closure", "interaction_mae"):
        first = metrics[saved["seeds"][0]]["activity"]
        elements = sorted(e for e in first if metric in first[e])
        values = {arm: np.array([[metrics[s][arm][e][metric] for s in saved["seeds"]]
                                 for e in elements]).mean(axis=1) for arm in ("activity", "aware")}
        difference = values["aware"] - values["activity"]
        # Fresh, higher-resolution cluster bootstrap independent of summarize().
        grouped = defaultdict(list)
        for e, d in zip(elements, difference):
            grouped[split["groups"][e]].append(d)
        sums = np.array([sum(v) for v in grouped.values()])
        sizes = np.array([len(v) for v in grouped.values()])
        rng = np.random.default_rng(89173)
        indices = rng.integers(len(sums), size=(20000, len(sums)))
        distribution = sums[indices].sum(1) / sizes[indices].sum(1)
        seed_differences = {e: np.array([metrics[s]["aware"][e][metric] -
                                         metrics[s]["activity"][e][metric] for s in saved["seeds"]])
                            for e in elements}
        cluster_seed_totals = np.array([sum((seed_differences[e] for e in elements
                                             if split["groups"][e] == group),
                                            start=np.zeros(len(saved["seeds"]))) for group in grouped])
        selected_seeds = rng.integers(len(saved["seeds"]), size=(len(indices), len(saved["seeds"])))
        selected_totals = cluster_seed_totals[indices].sum(axis=1)
        crossed = selected_totals[np.arange(len(indices))[:, None], selected_seeds].mean(axis=1)
        crossed /= sizes[indices].sum(axis=1)
        pooled[metric] = {arm: float(v.mean()) for arm, v in values.items()}
        pooled[metric].update(paired_difference=float(difference.mean()), elements=len(elements),
                             ci95_20000_replicates=np.quantile(distribution, [0.025, 0.975]).tolist(),
                             crossed_seed_locus_ci95=np.quantile(crossed, [0.025, 0.975]).tolist())
        assert abs(difference.mean() - saved["summary"][metric]["paired_difference"]) < 5e-6
    summaries = {}
    for arm, records in details.items():
        summaries[arm] = {}
        for quantity in records[0]:
            summaries[arm][quantity] = {}
            for stat in records[0][quantity]:
                selected = [r[quantity][stat] for r in records if r[quantity][stat] is not None]
                summaries[arm][quantity][stat] = float(np.mean(selected)) if selected else None
        summaries[arm]["median_candidates_tied_with_best_at_1e-6"] = float(np.median(ties[arm]))
    return {"run_root": str(run_root), "split_sha256": digest(split_path, "sha256"),
            "auditor_source_sha256": digest(Path(__file__), "sha256"),
            "checks": {**checks, "prediction_rows_checked": total,
                       "maximum_saved_metric_discrepancy": maximum_error},
            "independent_recalculation": pooled, "element_macro_diagnostics": summaries,
            "interpretation": "Locus intervals condition on fitted models. The crossed sensitivity also resamples the three fitted seeds. Neither refits models or propagates measurement error; three seeds give limited information about optimization variability."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "quartets", "split", "run_root", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = audit(args.archive, args.quartets, args.split, args.run_root)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
