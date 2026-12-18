"""Compare linear and isotonic readouts of a position-additive ridge model."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch import nn

from .pilot import GAMMA, MIN_GAP, TOP_K, evaluate, load_fold, summarize
from .prepare import digest


POSITIONS = 200
BASES = "ACGT"
FEATURES = POSITIONS * len(BASES)
POSITION_OFFSETS = len(BASES) * np.arange(POSITIONS)
PENALTIES = (0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
READOUTS = ("linear", "monotone")


def feature_indices(item):
    parents = POSITION_OFFSETS + item.parents.numpy()
    removed = np.array([POSITION_OFFSETS[pos] + BASES.index(ref) for pos, ref, _ in item.edits])
    added = np.array([POSITION_OFFSETS[pos] + BASES.index(alt) for pos, _, alt in item.edits])
    return parents, removed, added


def ridge_candidates(data, elements):
    """Accumulate centered one-hot normal equations using single-base deltas."""
    gram = np.zeros((FEATURES, FEATURES))
    sum_x = np.zeros(FEATURES)
    sum_xy = np.zeros(FEATURES)
    sum_y = 0.0
    for element in elements:
        item = data[element]
        parents, removed, added = feature_indices(item)
        values = item.measured.numpy().astype(np.float64)
        n = len(item.edits) + 1
        # Each locus has unit weight. Each parent appears once.
        weight = 1.0 / (2 * n)
        delta_sum = np.bincount(added, minlength=FEATURES) - np.bincount(
            removed, minlength=FEATURES
        )
        delta_sum = weight * delta_sum
        for background, parent in enumerate(parents):
            mutated = values[:, 2 + background]
            activity_sum = weight * (values[0, background] + mutated.sum())
            sum_y += activity_sum
            sum_x[parent] += n * weight
            sum_x += delta_sum
            sum_xy[parent] += activity_sum
            sum_xy += weight * (
                np.bincount(added, weights=mutated, minlength=FEATURES)
                - np.bincount(removed, weights=mutated, minlength=FEATURES)
            )

            # Each mutant one-hot vector is parent + delta, with two
            # nonzero entries in delta. Expand its outer product directly.
            gram[np.ix_(parent, parent)] += n * weight
            gram[parent, :] += delta_sum
            gram[:, parent] += delta_sum[:, None]
            np.add.at(gram, (removed, removed), weight)
            np.add.at(gram, (added, added), weight)
            np.add.at(gram, (removed, added), -weight)
            np.add.at(gram, (added, removed), -weight)

    mean_x = sum_x / len(elements)
    mean_y = sum_y / len(elements)
    covariance = gram / len(elements) - np.outer(mean_x, mean_x)
    cross_covariance = sum_xy / len(elements) - mean_x * mean_y
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    projected = eigenvectors.T @ cross_covariance
    for penalty in PENALTIES:
        coefficients = eigenvectors @ (projected / (eigenvalues.clip(min=0) + penalty))
        yield penalty, coefficients, float(mean_y - mean_x @ coefficients)


def latent_and_target(item, coefficients, intercept):
    parents, removed, added = feature_indices(item)
    parent_scores = coefficients[parents].sum(axis=1) + intercept
    changes = coefficients[added] - coefficients[removed]
    latent = np.vstack((parent_scores, parent_scores + changes[:, None])).ravel()
    measured = item.measured.numpy()
    target = np.vstack((measured[0, :2], measured[:, 2:])).ravel()
    return latent, target


def validation_loss(data, elements, coefficients, intercept, calibration=None):
    losses = []
    for element in elements:
        latent, target = latent_and_target(data[element], coefficients, intercept)
        prediction = latent if calibration is None else np.interp(latent, *calibration)
        residual = np.abs(prediction - target)
        # Same smooth-L1 activity criterion as the neural validation.
        losses.append(np.where(residual < 0.5, residual ** 2, residual - 0.25).mean())
    return fmean(losses)


def isotonic(scores, targets, weights):
    """Weighted pool-adjacent-violators fit with tied scores pooled first."""
    order = np.argsort(scores, kind="stable")
    knots, starts = np.unique(scores[order], return_index=True)
    block_weights = np.add.reduceat(weights[order], starts)
    block_totals = np.add.reduceat((targets * weights)[order], starts)
    blocks = []
    for index, (weight, total) in enumerate(zip(block_weights, block_totals)):
        blocks.append((index, index + 1, weight, total))
        while len(blocks) > 1:
            start, _, left_weight, left_total = blocks[-2]
            _, end, right_weight, right_total = blocks[-1]
            if left_total / left_weight <= right_total / right_weight:
                break
            blocks[-2:] = [(start, end, left_weight + right_weight, left_total + right_total)]
    levels = np.empty_like(knots)
    for start, end, weight, total in blocks:
        levels[start:end] = total / weight
    return knots, levels


class AdditiveReadout(nn.Module):
    def __init__(self, coefficients, intercept, calibration=None):
        super().__init__()
        self.register_buffer("coefficients", torch.from_numpy(coefficients.reshape(POSITIONS, 4)))
        self.intercept = intercept
        self.calibration = calibration

    def forward(self, codes):
        latent = self.coefficients.gather(1, codes.T.long()).sum(dim=0) + self.intercept
        if self.calibration is None:
            return latent
        return torch.from_numpy(np.interp(latent.numpy(), *self.calibration))


def fit_readouts(data, train, validation):
    candidates = []
    for penalty, coefficients, intercept in ridge_candidates(data, train):
        loss = validation_loss(data, validation, coefficients, intercept)
        candidates.append((loss, penalty, coefficients, intercept))
    loss, penalty, coefficients, intercept = min(candidates, key=lambda row: row[0])
    # Share the latent model to isolate the effect of the readout. Learn the
    # readout on training measurements, after selecting the latent penalty.
    training = [latent_and_target(data[e], coefficients, intercept) for e in train]
    calibration = isotonic(
        np.concatenate([latent for latent, _ in training]),
        np.concatenate([target for _, target in training]),
        np.concatenate([np.full(len(latent), 1 / len(latent)) for latent, _ in training]),
    )
    diagnostics = {
        "ridge_penalty": penalty,
        "linear_validation_activity_loss": loss,
        "monotone_validation_activity_loss": validation_loss(
            data, validation, coefficients, intercept, calibration
        ),
        "linear_validation_by_penalty": {p: val for val, p, _, _ in candidates},
        "training_candidates": sum(len(data[e].edits) for e in train),
        "calibration_levels": int(len(np.unique(calibration[1]))),
    }
    return coefficients, intercept, calibration, diagnostics


def compare_with_malinois(results, groups, source, split_sha256, quartets_sha256):
    prior = json.loads(source.read_text())
    settings = prior["matched_settings"]
    if any(settings[key] != value for key, value in {
        "split_sha256": split_sha256, "quartets_sha256": quartets_sha256,
        "utility_penalty": GAMMA, "minimum_measured_gap": MIN_GAP, "top_k": TOP_K,
    }.items()):
        raise ValueError("Malinois results use different inputs or nomination settings")
    combined = results.copy()
    for arm in ("activity", "aware"):
        by_seed = [run["per_element"][arm] for run in prior["seed_reports"].values()]
        combined[arm] = {}
        for element, row in results["linear"].items():
            if any(seed[element].keys() != row.keys() for seed in by_seed):
                raise ValueError(f"Endpoint eligibility differs for {element}")
            combined[arm][element] = {
                metric: fmean(seed[element][metric] for seed in by_seed) for metric in row
            }
    return {
        f"{readout}_minus_{arm}": summarize(combined, groups, (arm, readout))
        for arm in ("activity", "aware") for readout in READOUTS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "malinois_results", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    split = json.loads(args.split.read_text())
    split_sha256 = digest(args.split, "sha256")
    data, _ = load_fold(args.quartets, split, 0)
    args.output.mkdir()
    results = {readout: {} for readout in READOUTS}
    folds = {}
    for fold, partition in enumerate(split["folds"]):
        partitions = [set(partition[name]) for name in ("train", "validation", "test")]
        if set.union(*partitions) != data.keys() or sum(map(len, partitions)) != len(data):
            raise ValueError(f"Inconsistent element partitions in fold {fold}")
        clusters = [{split["groups"][e] for e in part} for part in partitions]
        if sum(map(len, clusters)) != len(set.union(*clusters)):
            raise ValueError(f"Locus cluster leakage in fold {fold}")
        weights, intercept, calibration, diagnostics = fit_readouts(
            data, partition["train"], partition["validation"]
        )
        folds[fold] = diagnostics
        print(f"Fold {fold}", diagnostics, flush=True)
        with (args.output / f"fold-{fold}-model.npz").open("xb") as stream:
            np.savez_compressed(stream, coefficients=weights.reshape(POSITIONS, 4),
                                intercept=intercept, knots=calibration[0], levels=calibration[1])
        for readout, link in zip(READOUTS, (None, calibration)):
            if results[readout].keys() & partitions[2]:
                raise ValueError(f"Repeated held-out elements in fold {fold}")
            results[readout].update(evaluate(
                AdditiveReadout(weights, intercept, link), data, partition["test"], torch.device("cpu"),
                args.output / f"fold-{fold}-{readout}-predictions.tsv.gz",
            ))
    if any(result.keys() != data.keys() for result in results.values()):
        raise ValueError("Incomplete held-out coverage")
    results = {name: dict(sorted(rows.items())) for name, rows in results.items()}
    report = {
        "settings": {
            "split_sha256": split_sha256, "quartets_sha256": split["quartets_sha256"],
            "malinois_results_sha256": digest(args.malinois_results, "sha256"),
            "ridge_penalties": PENALTIES, "utility_penalty": GAMMA,
            "minimum_measured_gap": MIN_GAP, "top_k": TOP_K,
        },
        "folds": folds,
        "summary": summarize(results, split["groups"], READOUTS),
        "vs_malinois": compare_with_malinois(
            results, split["groups"], args.malinois_results, split_sha256, split["quartets_sha256"]
        ),
        "per_element": results,
    }
    with (args.output / "results.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
