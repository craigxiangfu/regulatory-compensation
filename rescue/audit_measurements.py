"""Training-only checks of assay shift, measurement precision, and opportunity."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .audit_results import correlation
from .prepare import digest


def describe(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std()),
            "quantiles_0_25_50_75_100": np.quantile(x, [0, .25, .5, .75, 1]).tolist()}


def run(quartets, split_path):
    split = json.loads(split_path.read_text())
    elements = split["folds"][0]["train"]
    rows = defaultdict(list)
    with gzip.open(quartets, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["cell_type"] == "K562" and row["element"] in elements:
                rows[row["element"]].append(row)
    records = {}
    screen_values, dense_values, dense_mutant_means = [], [], []
    for e in elements:
        states = ("ref", "alt", "ref_edit", "alt_edit") if split["directions"][e]["high_allele"] == "R" else ("alt", "ref", "alt_edit", "ref_edit")
        y = np.array([[float(r[f"{s}_log2FC"]) for s in states] for r in rows[e]])
        se = np.array([[float(r[f"{s}_log2FC_SE"]) for s in states] for r in rows[e]])
        assert (y[:, :2] == y[0, :2]).all()
        d = y[:, 2:] - y[:, :2]
        gap = y[0, 0] - y[0, 1]
        eligible = gap >= .25 and gap > NormalDist().inv_cdf(.975) * se[0, :2].sum()
        screen = split["directions"][e]["screen_pairs"]
        p = np.mean([[r["ref_activity"], r["alt_activity"]] for r in screen], axis=0)
        if states[0] == "alt":
            p = p[::-1]
        screen_values.extend(p)
        dense_values.extend(y[0, :2])
        dense_mutant_means.append(y[:, 2:].mean())
        u = gap - np.abs(y[:, 3] - y[:, 0]) - np.abs(y[:, 2] - y[:, 0])
        pooled = np.array([float(rows[e][0][f"{s}_log2FC_baseline"]) for s in states[:2]])
        # Familywise control is over all marginal activities at this locus;
        # arbitrary correlation is allowed through the union bound.
        z = NormalDist().inv_cdf(1 - .05 / (2 * (2 + 2 * len(y))))
        radius = z * (se[:, :2] + se[:, 2:])
        positive, negative = d - radius > 0, d + radius < 0
        sign_reversal = (positive[:, 0] & negative[:, 1]) | (negative[:, 0] & positive[:, 1])
        # Candidate-wise descriptive counts are explicitly not multiplicity controlled.
        z_candidate = NormalDist().inv_cdf(1 - .05 / 8)
        candidate_radius = z_candidate * (se[:, :2] + se[:, 2:])
        pc, nc = d - candidate_radius > 0, d + candidate_radius < 0
        candidate_sign = (pc[:, 0] & nc[:, 1]) | (nc[:, 0] & pc[:, 1])
        record = {"eligible_gap": bool(eligible), "parent_gap": float(gap),
                  "direct_minus_original_screen_parents": (y[0, :2] - p).tolist(),
                  "direct_minus_pooled_parents": (y[0, :2] - pooled).tolist(),
                  "parent_se": se[0, :2].tolist(), "mutant_se": describe(se[:, 2:].ravel()),
                  "high_effect_sd": float(d[:, 0].std()), "low_effect_sd": float(d[:, 1].std()),
                  "interaction_sd": float((d[:, 1] - d[:, 0]).std()),
                  "cross_background_effect_spearman": correlation(d[:, 0], d[:, 1]),
                  "familywise_95_sign_reversals": int(sign_reversal.sum()),
                  "candidatewise_95_sign_reversals_descriptive": int(candidate_sign.sum())}
        if eligible:
            top = np.argsort(-u, kind="stable")[:5]
            record.update(measured_utility_oracle_top5=float(u[top].mean()),
                          measured_random_expected_utility=float(u.mean()),
                          measured_positive_utility_candidates=int((u > 0).sum()),
                          measured_utility_oracle_restoration=float((1 - np.abs(y[top, 3] - y[0, 0]) / gap).mean()),
                          measured_utility_oracle_disturbance=float(np.abs(y[top, 2] - y[0, 0]).mean()))
        records[e] = record
    x, y = np.array(screen_values), np.array(dense_values)
    a, b = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]
    usable = [r for r in records.values() if r["eligible_gap"]]
    return {"scope": "Fold-zero training loci only; opportunity is a noisy measured oracle, not verified biology",
            "auditor_sha256": digest(Path(__file__), "sha256"), "split_sha256": digest(split_path, "sha256"),
            "loci": len(elements), "eligible_loci": len(usable),
            "original_screen_parents": describe(x), "dense_direct_parents": describe(y),
            "dense_mutant_mean_per_locus": describe(dense_mutant_means),
            "assay_shift": {"paired_128_parent_pearson": float(np.corrcoef(x, y)[0, 1]),
                            "paired_128_parent_spearman": correlation(x, y),
                            "dense_minus_screen_mean": float((y - x).mean()),
                            "dense_minus_screen_mae": float(np.abs(y - x).mean()),
                            "descriptive_train_fit_slope": float(a), "descriptive_train_fit_intercept": float(b)},
            "measured_utility_oracle_top5": float(np.mean([r["measured_utility_oracle_top5"] for r in usable])),
            "measured_random_expected_utility": float(np.mean([r["measured_random_expected_utility"] for r in usable])),
            "familywise_reversal_loci": sum(r["familywise_95_sign_reversals"] > 0 for r in records.values()),
            "familywise_reversal_edits": sum(r["familywise_95_sign_reversals"] for r in records.values()),
            "interpretation": "Both releases are used in log2 units, with direct unshrunk saturation activities. Different assay distributions and measurement noise remain. Simultaneous sign bounds assume marginal normal SEs and control 95% coverage within each locus; they do not control all 64 loci jointly or establish molecular mechanism.",
            "per_element": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = run(args.quartets, args.split)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_element"}, indent=2))
