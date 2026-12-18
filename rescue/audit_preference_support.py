"""Describe what reliable preference labels distinguish, using training loci only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_sampling import independent_pairs
from .pilot import load_fold
from .prepare import digest


def run(quartets, split_path):
    torch.set_num_threads(4)
    data, parts = load_fold(quartets, json.loads(split_path.read_text()), 0)
    records = []
    for e in parts["train"]:
        y = data[e].measured.double().numpy()
        se = data[e].errors.double().numpy()
        ordered = independent_pairs(y, se)
        better, worse = np.nonzero(ordered)
        if not len(better):
            continue
        u = y[:, 0] - y[:, 1] - np.abs(y[:, 3] - y[:, 0]) - np.abs(y[:, 2] - y[:, 0])
        ranking = np.argsort(-u, kind="stable")
        top5, next20, top20 = ranking[:5], ranking[5:25], ranking[:20]
        records.append({"element": e, "reliable_pairs": len(better),
            "fraction_both_point_utilities_nonpositive": float(((u[better] <= 0) & (u[worse] <= 0)).mean()),
            "fraction_preferred_point_utility_positive": float((u[better] > 0).mean()),
            "resolved_pairs_within_point_top20": int(ordered[np.ix_(top20, top20)].sum()),
            "resolved_pairs_point_top5_over_next20": int(ordered[np.ix_(top5, next20)].sum()),
            "possible_pairs_point_top5_vs_next20": len(top5) * len(next20),
            "point_best_utility": float(u[ranking[0]])})
    return {"scope": "64 fold-zero training loci only; point-estimate rankings are descriptive, not a noiseless oracle",
            "auditor_sha256": digest(Path(__file__), "sha256"), "loci_with_reliable_pairs": len(records),
            "element_macro_fraction_both_point_utilities_nonpositive": float(np.mean([r["fraction_both_point_utilities_nonpositive"] for r in records])),
            "element_macro_fraction_preferred_point_utility_positive": float(np.mean([r["fraction_preferred_point_utility_positive"] for r in records])),
            "loci_with_any_resolved_pair_within_point_top20": sum(r["resolved_pairs_within_point_top20"] > 0 for r in records),
            "total_resolved_pairs_within_point_top20": sum(r["resolved_pairs_within_point_top20"] for r in records),
            "loci_with_any_resolved_point_top5_over_next20": sum(r["resolved_pairs_point_top5_over_next20"] > 0 for r in records),
            "element_macro_fraction_resolved_point_top5_over_next20": float(np.mean([r["resolved_pairs_point_top5_over_next20"] / r["possible_pairs_point_top5_vs_next20"] for r in records])),
            "interpretation": "Reliable pair counts alone do not show that labels distinguish the best rescue candidates. Pairs can teach avoidance of harmful edits. No reliability threshold is relaxed and no test outcomes are consulted.",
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
