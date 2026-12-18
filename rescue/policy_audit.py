"""Descriptive fixed-policy and reliable-reversal diagnostics of saved predictions.

Thresholds are fixed here before the clean-transfer-v1 outer evaluation.
No policy is selected based on its held-out performance.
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
from .prepare import digest


def metrics(y, ix):
    if not len(ix):
        return {"restoration_per_five_slots": 0., "disturbance_per_five_slots": 0.,
                "utility_per_five_slots": 0., "slot_coverage": 0., "any_nomination": 0.,
                "nominated_disturbance_above_025_per_slot": 0.,
                "nominated_disturbance_above_050_per_slot": 0.}
    gap = y[0, 0] - y[0, 1]
    closure = gap - np.abs(y[ix, 3] - y[0, 0])
    disturbance = np.abs(y[ix, 2] - y[0, 0])
    return {"restoration_per_five_slots": float(closure.sum() / gap / 5),
            "disturbance_per_five_slots": float(disturbance.sum() / 5),
            "utility_per_five_slots": float((closure - disturbance).sum() / 5),
            "slot_coverage": len(ix) / 5, "any_nomination": 1.,
            "nominated_disturbance_above_025_per_slot": float((disturbance > .25).sum() / 5),
            "nominated_disturbance_above_050_per_slot": float((disturbance > .5).sum() / 5)}


def summarize(values, split):
    # Average the fitted seeds within each locus, then average independent loci.
    names = list(next(iter(values.values()))[0])
    locus_means = {e: {k: float(np.mean([v[k] for v in items])) for k in names} for e, items in values.items()}
    result = {k: float(np.mean([v[k] for v in locus_means.values()])) for k in names}
    result["loci"] = len(locus_means)
    for t in ("025", "050"):
        result[f"disturbance_above_{t}_among_nominations"] = (result[f"nominated_disturbance_above_{t}_per_slot"]
            / result["slot_coverage"]) if result["slot_coverage"] else None
    grouped = defaultdict(list)
    for e, row in locus_means.items():
        grouped[split["groups"][e]].append(row["utility_per_five_slots"])
    sums = np.array([sum(v) for v in grouped.values()])
    sizes = np.array([len(v) for v in grouped.values()])
    ix = np.random.default_rng(7119).integers(len(sums), size=(20000, len(sums)))
    dist = sums[ix].sum(1) / sizes[ix].sum(1)
    result["utility_locus_ci95"] = np.quantile(dist, [.025, .975]).tolist()
    return result


def run(archive, quartets, split_path, root):
    split = json.loads(split_path.read_text())
    saved = json.loads((root / "results.json").read_text())
    raw, checks = sources(archive, quartets, split)
    values = {a: defaultdict(lambda: defaultdict(list)) for a in ("activity", "aware")}
    reversals = {a: defaultdict(list) for a in values}
    reversal_counts = {}
    for seed in saved["seeds"]:
        for fold in range(5):
            for arm in values:
                candidates = defaultdict(list)
                with gzip.open(root / f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz", "rt") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        candidates[row["element"]].append(row)
                for e, rows in candidates.items():
                    keys = [(int(r["position"]), r["from_base"], r["to_base"]) for r in rows]
                    y = np.array([raw[e][k][0] for k in keys])
                    se = np.array([raw[e][k][1] for k in keys])
                    p = np.array([[float(r[f"pred_{s}"]) for s in ("high", "low", "high_edit", "low_edit")] for r in rows])
                    scores = np.array([float(r["pred_utility"]) for r in rows])
                    dy, dp = y[:, 2:] - y[:, :2], p[:, 2:] - p[:, :2]
                    z = NormalDist().inv_cdf(1 - .05 / (2 * (2 + 2 * len(y))))
                    radius = z * (se[:, 2:] + se[:, :2])
                    positive, negative = dy - radius > 0, dy + radius < 0
                    mask = (positive[:, 0] & negative[:, 1]) | (negative[:, 0] & positive[:, 1])
                    if mask.any():
                        reversal_counts[e] = int(mask.sum())
                        reversals[arm][e].append({"both_effect_signs_correct": float(((dy[mask] * dp[mask]) > 0).all(1).mean()),
                                                "interaction_mae": float(np.abs(np.diff(dp[mask], axis=1) - np.diff(dy[mask], axis=1)).mean())})
                    gap = y[0, 0] - y[0, 1]
                    if gap < .25 or gap <= NormalDist().inv_cdf(.975) * se[0, :2].sum():
                        continue
                    top = np.argsort(-scores, kind="stable")[:5]
                    policies = {"recorded_top5": top,
                                "generic_increase_low_activity": np.argsort(-p[:, 3], kind="stable")[:5]}
                    predicted_gap = p[0, 0] - p[0, 1]
                    no_edit_score = predicted_gap - abs(predicted_gap)
                    for tau in (.25, .5):
                        eligible = ((predicted_gap > 0) & (np.abs(dp[:, 0]) <= tau)
                                    & (scores > no_edit_score + 1e-6))
                        allowed = np.flatnonzero(eligible)
                        policies[f"abstain_predicted_disturbance_le_{tau}"] = allowed[np.argsort(-scores[allowed], kind="stable")[:5]]
                    for policy, selected in policies.items():
                        values[arm][policy][e].append(metrics(y, selected))
    reversal_report = {}
    for arm, records in reversals.items():
        reversal_report[arm] = {k: float(np.mean([np.mean([x[k] for x in items]) for items in records.values()]))
                               for k in ("both_effect_signs_correct", "interaction_mae")} if records else {}
    return {"source_run": str(root), "auditor_source_sha256": digest(Path(__file__), "sha256"),
            "source_checks": checks,
            "policies": {a: {p: summarize(v, split) for p, v in policies.items()} for a, policies in values.items()},
            "reliable_reversal_subset": {"loci": len(reversal_counts), "edits": sum(reversal_counts.values()),
                "per_locus_counts": reversal_counts, "element_macro_seed_averaged": reversal_report,
                "coverage": "95% simultaneous marginal-normal activity intervals within each locus; no all-loci familywise guarantee"},
            "interpretation": "Exploratory descriptive policies, not extra tuned arms or independent replications. Abstained slots receive no-edit outcomes of zero and remain in the denominator; coverage and observed preservation violations are reported. All thresholds are fixed, not chosen by this report. No interval for the difference between policies is claimed."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "quartets", "split", "run_root", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = run(args.archive, args.quartets, args.split, args.run_root)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k not in ("source_checks",)}, indent=2))
