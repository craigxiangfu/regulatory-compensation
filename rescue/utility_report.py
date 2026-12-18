"""Report restoration, preservation and their combined utility after auditing."""

import argparse
import json
from pathlib import Path

import numpy as np

from .prepare import digest


def report(run_root, split_path):
    saved = json.loads((run_root / "results.json").read_text())
    checked = json.loads((run_root / "independent-audit.json").read_text())
    if checked["checks"]["maximum_saved_metric_discrepancy"] >= 5e-6:
        raise ValueError("Saved outcomes did not pass independent scoring")
    split = json.loads(split_path.read_text())
    seeds = saved["seeds"]
    seed_rows = saved["seed_reports"]
    first = seed_rows[str(seeds[0])]["per_element"]["activity"]
    elements = sorted(e for e, row in first.items() if "model_restoration" in row)
    groups = sorted({split["groups"][e] for e in elements})
    members = [np.array([i for i, e in enumerate(elements) if split["groups"][e] == g]) for g in groups]
    sizes = np.array([len(ix) for ix in members])
    rng = np.random.default_rng(89173)
    draws = rng.integers(len(groups), size=(20000, len(groups)))
    seed_draws = rng.integers(len(seeds), size=(20000, len(seeds)))
    gamma = saved["matched_settings"]["utility_penalty"]
    results = {}
    for metric in ("restoration", "disturbance", "utility"):
        matrices = {}
        for arm in ("activity", "aware"):
            rows = []
            for element in elements:
                values = []
                for seed in seeds:
                    row = seed_rows[str(seed)]["per_element"][arm][element]
                    value = (row["model_gap_closure"] - gamma * row["model_disturbance"]
                             if metric == "utility" else row[f"model_{metric}"])
                    values.append(value)
                rows.append(values)
            matrices[arm] = np.asarray(rows)
        cluster_sums = {arm: np.stack([matrix[ix].sum(axis=0) for ix in members])
                        for arm, matrix in matrices.items()}
        sampled = {arm: sums[draws].mean(axis=2).sum(axis=1) / sizes[draws].sum(axis=1)
                   for arm, sums in cluster_sums.items()}
        differences = matrices["aware"] - matrices["activity"]
        cluster_differences = cluster_sums["aware"] - cluster_sums["activity"]
        totals = cluster_differences[draws].sum(axis=1)
        crossed = totals[np.arange(len(draws))[:, None], seed_draws].mean(axis=1) / sizes[draws].sum(axis=1)
        entry = {arm: {"mean": float(matrix.mean()),
                       "locus_ci95": np.quantile(sampled[arm], [.025, .975]).tolist()}
                 for arm, matrix in matrices.items()}
        entry.update(paired_difference=float(differences.mean()),
                     paired_locus_ci95=np.quantile(sampled["aware"] - sampled["activity"], [.025, .975]).tolist(),
                     crossed_seed_locus_ci95=np.quantile(crossed, [.025, .975]).tolist(),
                     seed_paired_differences=dict(zip(seeds, differences.mean(axis=0).tolist())),
                     no_edit=0.)
        results[metric] = entry
    assert abs(results["restoration"]["paired_difference"] -
               checked["independent_recalculation"]["model_restoration"]["paired_difference"]) < 5e-6
    return {"run_root": str(run_root), "elements": len(elements), "locus_groups": len(groups),
            "seeds": seeds, "utility_definition": f"top-five gap closure minus {gamma} times disturbance",
            "results": results, "source_sha256": digest(Path(__file__), "sha256"),
            "interpretation": "Derived from independently validated per-locus outcomes. Intervals condition on the common upstream encoder and fitted task models, without refitting or assay-error propagation. Crossed intervals additionally resample the three fine-tuning seeds."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run_root", "split", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = report(args.run_root, args.split)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
