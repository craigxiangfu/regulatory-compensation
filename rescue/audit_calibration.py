"""Fold-zero train-fitted positive affine calibration of the clean initializer.

This is a diagnostic. It neither updates the initializer nor fits on validation
or test measurements, and cannot improve utility rankings mathematically.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_results import diagnostic, quantities
from .malinois import MalinoisK562
from .pilot import load_fold, nominate_element
from .prepare import digest


def run(quartets, split_path, checkpoint):
    torch.set_num_threads(4)
    split = json.loads(split_path.read_text())
    data, part = load_fold(quartets, split, 0)
    model = MalinoisK562().to("mps")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    predictions = {}
    for name in ("train", "validation"):
        for i, e in enumerate(part[name]):
            predictions[e] = nominate_element(model, data[e].parents, data[e].mutants, torch.device("mps"))[0].double().numpy()
            if i % 16 == 15:
                print(name, i + 1, "/", len(part[name]), flush=True)
    # Every unique sequence gets one contribution; each locus has total weight 1.
    a_matrix, b_vector = np.zeros((2, 2)), np.zeros(2)
    for e in part["train"]:
        x = quantities(predictions[e])["activity"]
        y = quantities(data[e].measured.double().numpy())["activity"]
        design = np.column_stack([x, np.ones(len(x))])
        a_matrix += design.T @ design / len(x)
        b_vector += design.T @ y / len(x)
    slope, offset = np.linalg.solve(a_matrix, b_vector)
    if slope <= 0:
        raise ValueError("The train-fitted readout is not a positive affine map")
    results, maximum_identity_error = {}, 0.
    for name in ("train", "validation"):
        by_locus = []
        for e in part[name]:
            p, y = predictions[e], data[e].measured.double().numpy()
            q = slope * p + offset
            pred, target, transformed = quantities(p), quantities(y), quantities(q)
            maximum_identity_error = max(maximum_identity_error,
                float(np.max(np.abs(transformed["utility"] - slope * pred["utility"]))))
            by_locus.append({"element": e, "original": {k: diagnostic(target[k], pred[k]) for k in target},
                             "calibrated": {k: diagnostic(target[k], transformed[k]) for k in target},
                             "measured_gap": float(y[0, 0] - y[0, 1]),
                             "predicted_gap": float(p[0, 0] - p[0, 1]),
                             "calibrated_gap": float(q[0, 0] - q[0, 1])})
        summary = {}
        for policy in ("original", "calibrated"):
            summary[policy] = {k: {stat: float(np.mean([r[policy][k][stat] for r in by_locus
                                         if r[policy][k][stat] is not None]))
                                  for stat in ("mae", "r2", "spearman")}
                               for k in ("activity", "high_effect", "low_effect", "interaction", "utility")}
        summary["parent_gap"] = {k: float(np.mean([r[k] for r in by_locus]))
                                 for k in ("measured_gap", "predicted_gap", "calibrated_gap")}
        results[name] = {"macro": summary, "per_element": by_locus}
    assert maximum_identity_error < 1e-10
    return {"scope": "Fold-zero training and validation only; train-fitted least-squares positive affine diagnostic",
            "checkpoint_sha256": digest(checkpoint, "sha256"), "source_sha256": digest(Path(__file__), "sha256"),
            "fitted_on": "64 training loci, all unique constructs, equal total weight per locus",
            "slope": float(slope), "offset": float(offset),
            "max_absolute_utility_affine_identity_error": maximum_identity_error,
            "interpretation": "Positive affine calibration changes magnitudes and activity fit but preserves within-locus utility rankings. It cannot explain a rescue-ranking advantage. No weights, nomination lists, or experiment settings were modified.",
            "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "checkpoint", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = run(args.quartets, args.split, args.checkpoint)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print({k: v for k, v in report.items() if k != "results"}, flush=True)
