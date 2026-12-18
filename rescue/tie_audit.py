"""Score the expected top-five outcome under uniform, numerically robust ties.

This is an explicitly labeled sensitivity analysis of saved predictions. Utility
is rounded to six decimal places, and exactly the remaining slots are sampled
uniformly from the tied cutoff group. Linear expected outcomes can be evaluated
exactly from the resulting inclusion probabilities, without Monte Carlo noise.
"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .audit_results import sources
from .pilot import summarize


def inclusion_probabilities(scores, k=5):
    scores = np.round(np.asarray(scores, dtype=float), 6)
    if len(scores) < k or not np.isfinite(scores).all():
        raise ValueError("Expected at least k finite scores")
    cutoff = np.sort(scores)[-k]
    above, tied = scores > cutoff, scores == cutoff
    probabilities = above.astype(float)
    probabilities[tied] = (k - above.sum()) / tied.sum()
    assert np.isclose(probabilities.sum(), k)
    return probabilities


def expected_outcomes(path, rows, references):
    grouped = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            grouped[row["element"]].append(row)
    results, boundary_sizes = {}, []
    for element, candidates in grouped.items():
        keys = [(int(r["position"]), r["from_base"], r["to_base"]) for r in candidates]
        values = np.array([rows[element][key][0] for key in keys])
        errors = np.array([rows[element][key][1] for key in keys])
        scores = np.array([float(r["pred_utility"]) for r in candidates])
        weights = inclusion_probabilities(scores) / 5
        boundary_sizes.append(int(np.sum((weights > 0) & (weights < 0.2))))
        results[element] = references[element].copy()
        gap = values[0, 0] - values[0, 1]
        eligible = gap >= 0.25 and gap > NormalDist().inv_cdf(0.975) * errors[0, :2].sum()
        assert eligible == ("model_restoration" in references[element])
        if eligible:
            closure = gap - np.abs(values[:, 3] - values[0, 0])
            results[element].update(model_gap_closure=float(weights @ closure),
                                    model_restoration=float(weights @ closure / gap),
                                    model_disturbance=float(weights @ np.abs(values[:, 2] - values[0, 0])))
    return results, boundary_sizes


def audit(cache, split_path, neural_root, output):
    split = json.loads(split_path.read_text())
    rows, _ = sources(cache / "data_satmut.zip", cache / "dense-quartets.tsv.gz", split)
    neural = json.loads((neural_root / "results.json").read_text())
    additive = json.loads((cache / "k562-additive-01/results.json").read_text())
    results, ties = {}, {}
    for arm in ("linear", "monotone"):
        results[arm], ties[arm] = {}, []
        for fold in range(5):
            values, counts = expected_outcomes(cache / f"k562-additive-01/fold-{fold}-{arm}-predictions.tsv.gz",
                                               rows, additive["per_element"][arm])
            results[arm].update(values)
            ties[arm].extend(counts)
    for arm in ("activity", "aware"):
        by_seed, ties[arm] = [], []
        for seed in neural["seeds"]:
            combined = {}
            for fold in range(5):
                reference = neural["seed_reports"][str(seed)]["per_element"][arm]
                values, counts = expected_outcomes(neural_root / f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz",
                                                   rows, reference)
                combined.update(values)
                ties[arm].extend(counts)
            by_seed.append(combined)
        results[arm] = {e: {metric: float(np.mean([r[e][metric] for r in by_seed]))
                            for metric in by_seed[0][e]} for e in by_seed[0]}
    comparisons = {f"{second}_minus_{first}": summarize(results, split["groups"], (first, second))
                   for first, second in (("activity", "aware"), ("linear", "monotone"),
                                         ("aware", "linear"), ("aware", "monotone"))}
    report = {"nomination_policy": "expected_top5_uniform_boundary_ties_after_rounding_utility_to_6_decimals",
              "interpretation": "Exploratory tie-policy sensitivity; these are expected outcomes of a randomized policy, not the observed outcome of one fixed nomination list.",
              "neural_source": str(neural_root), "comparisons": comparisons,
              "median_cutoff_tie_group": {a: float(np.median(v)) for a, v in ties.items()},
              "per_element": results}
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_element"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "split", "neural_root", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.cache, args.split, args.neural_root, args.output)
