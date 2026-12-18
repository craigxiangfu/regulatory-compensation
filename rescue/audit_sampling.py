"""Audit supervision actually delivered by the frozen eight-edit sampler.

Only fold-zero training measurements are used. This diagnostic does not modify
the active trainer, its objective, or its checkpoint-selection rules.
"""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

from .objective import objective, preference_labels
from .pilot import cycle_batches, load_fold
from .prepare import digest


def independent_terms(pred, y, se, counts):
    def huber(residual, beta):
        a = np.abs(residual)
        return np.where(a < beta, a * a / (2 * beta), a - beta / 2)

    n = np.asarray(counts)
    err = huber(pred - y, .5)
    activity = ((err[:, 0, :2].mean(1) + n * err[:, :, 2:].mean((1, 2))) / (n + 1)).mean()
    dp = pred[:, :, 2:] - pred[:, :, :2]
    dy = y[:, :, 2:] - y[:, :, :2]
    ew = np.maximum(.2, .15 / (.15 + se[:, :, :2] + se[:, :, 2:]))
    iw = np.maximum(.2, .15 / (.15 + se.sum(2)))
    effect = ((ew * huber(dp - dy, .25)).sum((1, 2)) / ew.sum((1, 2))).mean()
    interaction = ((iw * huber(dp[:, :, 1] - dp[:, :, 0] - dy[:, :, 1] + dy[:, :, 0], .25)).sum(1)
                   / iw.sum(1)).mean()
    masks = np.stack([independent_pairs(a, b) for a, b in zip(y, se)])
    scores = pred[:, :, 0] - pred[:, :, 1] - np.abs(pred[:, :, 3] - pred[:, :, 0]) - np.abs(pred[:, :, 2] - pred[:, :, 0])
    margins = scores[:, :, None] - scores[:, None, :]
    pref = ((np.logaddexp(0, -margins / .5) * masks).sum((1, 2)) / np.maximum(1, masks.sum((1, 2)))).mean()
    return np.array([activity, effect, interaction, pref])


def independent_pairs(y, se):
    z = NormalDist().inv_cdf(1 - .05 / 10)
    d = np.abs(y[:, 2:] - y[:, :1])
    r = z * (se[:, 2:] + se[:, :1])
    lo = np.maximum(0, d - r).sum(1)
    hi = (d + r).sum(1)
    gap = y[0, 0] - y[0, 1]
    eligible = gap >= .25 and gap > NormalDist().inv_cdf(.975) * se[0, :2].sum()
    return (hi[:, None] < lo[None, :]) & eligible


def quantiles(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "min": float(a.min()), "q25": float(np.quantile(a, .25)),
            "median": float(np.median(a)), "q75": float(np.quantile(a, .75)), "max": float(a.max())} if len(a) else None


def run(quartets, split_path):
    torch.set_num_threads(4)
    split = json.loads(split_path.read_text())
    data, partition = load_fold(quartets, split, 0)
    elements = partition["train"]
    counts = {e: len(data[e].edits) for e in elements}
    matrices, weights, details = {}, {}, {}
    for e in elements:
        y, se = data[e].measured.double().numpy(), data[e].errors.double().numpy()
        matrices[e] = independent_pairs(y, se)
        actual = preference_labels(data[e].measured[None].double(), data[e].errors[None].double(), 1., .25)[0].numpy()
        assert np.array_equal(matrices[e], actual), e
        assert not np.diag(actual).any() and not (actual & actual.T).any()
        ew = np.maximum(.2, .15 / (.15 + se[:, :2] + se[:, 2:]))
        iw = np.maximum(.2, .15 / (.15 + se.sum(1)))
        weights[e] = (ew, iw)
        details[e] = {"candidates": counts[e], "reliable_ordered_pairs": int(actual.sum()),
                      "candidates_in_any_preference": int((actual.any(0) | actual.any(1)).sum()),
                      "mean_parent_se": float(se[0, :2].mean()),
                      "mean_mutant_se": float(se[:, 2:].mean()), "sampler_by_seed": {}}
    # Check the implemented arithmetic independently, including gradients.
    rng = np.random.default_rng(913080)
    selected = elements[:8]
    y = np.stack([data[e].measured[:8].double().numpy() for e in selected])
    se = np.stack([data[e].errors[:8].double().numpy() for e in selected])
    pred = y + rng.normal(0, .35, y.shape)
    pred[:, :, :2] = pred[:, :1, :2]
    p = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    total, _ = objective(p, torch.tensor(y), torch.tensor(se), True, 1., .25,
                         candidate_counts=[counts[e] for e in selected])
    independent = independent_terms(pred, y, se, [counts[e] for e in selected]) @ np.array([1, .5, .5, .25])
    assert abs(float(total.detach()) - independent) < 1e-12
    total.backward()
    probes = [(0, 0, 0), (0, 3, 3), (3, 2, 2), (6, 7, 1)]
    maximum_gradient_error = 0.
    for ix in probes:
        plus, minus = pred.copy(), pred.copy()
        plus[ix] += 1e-6
        minus[ix] -= 1e-6
        estimate = ((independent_terms(plus, y, se, [counts[e] for e in selected])
                    - independent_terms(minus, y, se, [counts[e] for e in selected]))
                    @ np.array([1, .5, .5, .25])) / 2e-6
        maximum_gradient_error = max(maximum_gradient_error, abs(estimate - p.grad[ix].item()))
    assert maximum_gradient_error < 1e-8
    rounds = ceil(max(counts.values()) / 8) * 4
    for seed in (4762, 4763, 4764):
        sampled = {e: [] for e in elements}
        for batch, indices in cycle_batches(counts, np.random.default_rng(seed), rounds, 8, 8):
            for e, ix in zip(batch, indices):
                assert len(ix) == len(set(ix)) == 8
                sampled[e].append(int(matrices[e][np.ix_(ix, ix)].sum()))
        for e in elements:
            x = np.asarray(sampled[e])
            details[e]["sampler_by_seed"][str(seed)] = {"visits": len(x), "nonempty_visits": int((x > 0).sum()),
                "nonempty_fraction": float((x > 0).mean()), "total_pair_presentations": int(x.sum()),
                "median_pairs_per_nonempty_visit": float(np.median(x[x > 0])) if (x > 0).any() else None}
    # Uniform independent subsets estimate the expectation of the minibatch
    # normalization, separately from the finite training realization above.
    for e in elements:
        n = counts[e]
        rng = np.random.default_rng(10522)
        sampled = np.stack([rng.choice(n, 8, replace=False) for _ in range(10000)])
        nonempty = matrices[e][sampled[:, :, None], sampled[:, None, :]].any((1, 2))
        details[e]["uniform_batch_preference_activation_probability"] = float(nonempty.mean())
        details[e]["effective_equal_score_preference_weight"] = .25 * float(nonempty.mean())
        ew, iw = weights[e]
        for label, w in (("effect", ew), ("interaction", iw[:, None])):
            v = w[sampled]
            normalized = v / v.sum((1, 2), keepdims=True)
            delivered = np.zeros_like(w)
            np.add.at(delivered, sampled.ravel(), normalized.reshape(-1, w.shape[1]) / len(sampled))
            expected = w / w.sum()
            # MC error is estimated by the analogous uniform sampling weights.
            uniform = np.bincount(sampled.ravel(), minlength=n) / sampled.size
            details[e][f"{label}_sampling_weight_l1_with_mc_error"] = float(np.abs(delivered - expected).sum())
            details[e][f"{label}_sampling_weight_max_relative_deviation_with_mc_error"] = float(np.max(np.abs(delivered / expected - 1)))
            details[e]["uniform_weight_mc_l1"] = float(np.abs(uniform - 1 / n).sum())
    usable = [r for r in details.values() if r["reliable_ordered_pairs"]]
    return {"scope": "Fold-zero training loci only; no new outer-test outcomes consulted",
            "source_sha256": digest(Path(__file__), "sha256"), "split_sha256": digest(split_path, "sha256"),
            "formula_check": {"total_absolute_error": abs(float(total.detach()) - independent),
                              "finite_difference_gradient_max_error": maximum_gradient_error,
                              "independent_preference_masks_match": True},
            "training_loci": len(elements), "loci_with_any_reliable_preference": len(usable),
            "reliable_ordered_pairs": sum(r["reliable_ordered_pairs"] for r in details.values()),
            "preference_activation_among_usable_loci": quantiles([r["uniform_batch_preference_activation_probability"] for r in usable]),
            "effective_equal_score_preference_weight_among_usable_loci": quantiles([r["effective_equal_score_preference_weight"] for r in usable]),
            "macro_preference_loss_at_equal_scores": float(np.log(2) * np.mean([r["uniform_batch_preference_activation_probability"] for r in details.values()])),
            "full_locus_macro_preference_loss_at_equal_scores": float(np.log(2) * len(usable) / len(elements)),
            "interpretation": "The current minibatch-normalized preference estimator attenuates loci in proportion to the probability that an eight-edit sample contains a resolved pair. Formula and gradient correctness do not establish that this equals the proposed normalized full-locus objective. Monte Carlo probabilities have sampling error; no efficacy claim follows from this diagnostic.",
            "per_element": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("quartets", "split", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report = run(args.quartets, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_element"}, indent=2))
