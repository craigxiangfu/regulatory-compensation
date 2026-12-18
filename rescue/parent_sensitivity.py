"""Evaluate unchanged nominations with direct or author-pooled parent estimates.

Both arms and both parent estimators use the intersection of reliably oriented
loci. Mutant measurements remain unshrunk. This is an evaluation sensitivity,
not additional evidence independent of the original saturation assay.
"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np


def audit(quartets, split_path, run_root, output):
    split = json.loads(split_path.read_text())
    saved = json.loads((run_root / "results.json").read_text())
    data, eligible = defaultdict(dict), set()
    direct_count, pooled_count = set(), set()
    z = NormalDist().inv_cdf(0.975)
    with gzip.open(quartets, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            e = row["element"]
            if row["cell_type"] != "K562" or e not in split["directions"]:
                continue
            states = ("ref", "alt", "ref_edit", "alt_edit")
            if split["directions"][e]["high_allele"] == "A":
                states = ("alt", "ref", "alt_edit", "ref_edit")
            direct = np.array([float(row[f"{s}_log2FC"]) for s in states])
            pooled = direct.copy()
            pooled[:2] = [float(row[f"{s}_log2FC_baseline"]) for s in states[:2]]
            direct_se = sum(float(row[f"{s}_log2FC_SE"]) for s in states[:2])
            pooled_se = sum(float(row[f"{s}_log2FC_SE_baseline"]) for s in states[:2])
            if direct[0] - direct[1] >= 0.25 and direct[0] - direct[1] > z * direct_se:
                direct_count.add(e)
            if pooled[0] - pooled[1] >= 0.25 and pooled[0] - pooled[1] > z * pooled_se:
                pooled_count.add(e)
            data[e][int(row["position"]), row["from_base"], row["to_base"]] = direct, pooled
    eligible = direct_count & pooled_count
    values = {kind: {arm: defaultdict(list) for arm in ("activity", "aware")}
              for kind in ("direct", "pooled")}
    for seed in saved["seeds"]:
        for fold in range(5):
            for arm in ("activity", "aware"):
                selected = defaultdict(list)
                path = run_root / f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz"
                with gzip.open(path, "rt") as stream:
                    for row in csv.DictReader(stream, delimiter="\t"):
                        e = row["element"]
                        if e in eligible and row["nominated_rank"]:
                            key = int(row["position"]), row["from_base"], row["to_base"]
                            selected[e].append(data[e][key])
                for e, candidates in selected.items():
                    assert len(candidates) == 5
                    for i, kind in enumerate(("direct", "pooled")):
                        y = np.array([pair[i] for pair in candidates])
                        gap = y[0, 0] - y[0, 1]
                        values[kind][arm][e].append(float((1 - np.abs(y[:, 3] - y[:, 0]) / gap).mean()))
    summary = {}
    for kind, arms in values.items():
        mean = {a: np.array([np.mean(arms[a][e]) for e in sorted(eligible)]) for a in arms}
        differences = mean["aware"] - mean["activity"]
        groups = defaultdict(list)
        for e, d in zip(sorted(eligible), differences):
            groups[split["groups"][e]].append(d)
        totals = np.array([sum(v) for v in groups.values()])
        sizes = np.array([len(v) for v in groups.values()])
        samples = np.random.default_rng(3917).integers(len(totals), size=(20000, len(totals)))
        distribution = totals[samples].sum(1) / sizes[samples].sum(1)
        summary[kind] = {a: float(v.mean()) for a, v in mean.items()}
        summary[kind].update(paired_difference=float(differences.mean()),
                             ci95=np.quantile(distribution, [0.025, 0.975]).tolist())
    report = {"neural_source": str(run_root), "direct_eligible_loci": len(direct_count),
              "pooled_eligible_loci": len(pooled_count), "common_eligible_loci": len(eligible),
              "top5_restoration_on_common_loci": summary,
              "interpretation": "Exploratory measurement-estimator sensitivity with fixed predictions and nominations; pooled parents use information from the same assay."}
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "run_root", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.quartets, args.split, args.run_root, args.output)
