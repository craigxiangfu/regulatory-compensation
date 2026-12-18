"""Population-normalized losses with explicitly sampled reliable edit pairs.

This is a separately versioned correction; the recorded clean-transfer-v1 run
continues to use objective.py. Regression edits must be uniform within locus.
Preference pairs must be uniform among that locus's full reliable-pair set.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .objective import contrasts, preference_labels, utility


def uncertainty_weights(errors):
    return ((.15 / (.15 + errors[..., :2] + errors[..., 2:])).clamp_min(.2),
            (.15 / (.15 + errors.sum(-1))).clamp_min(.2))


def population_metadata(values, errors, gamma=1., minimum_gap=.25):
    """Build from training labels only, before sampling any minibatches."""
    ew, iw = uncertainty_weights(errors)
    pairs = torch.nonzero(preference_labels(values[None], errors[None], gamma, minimum_gap)[0],
                          as_tuple=False).cpu().numpy()
    return {"candidate_count": len(values), "effect_weight_sum": float(ew.sum()),
            "interaction_weight_sum": float(iw.sum()), "pairs": pairs}


def sample_pairs(metadata, rng, pairs_per_locus=2):
    """Return better/worse candidate indices, including a fixed shape for empty loci."""
    pairs = metadata["pairs"]
    if not len(pairs):
        return np.zeros((pairs_per_locus, 2), dtype=np.int64), False
    return pairs[rng.integers(len(pairs), size=pairs_per_locus)], True


def population_objective(predicted, measured, errors, candidate_counts,
                         effect_weight_sums, interaction_weight_sums,
                         pair_predictions, has_preferences, aware=True, gamma=1.):
    """An unbiased per-locus estimator conditional on a common dropout draw.

    Pair predictions have shape (loci, sampled_pairs, better/worse, four states).
    Pair regression is excluded: its nonuniform candidate distribution must not
    alter the uniform regression objective. Parents are counted once per locus.
    """
    device, dtype = predicted.device, predicted.dtype
    n = torch.as_tensor(candidate_counts, device=device, dtype=dtype)
    m = predicted.shape[1]
    err = F.smooth_l1_loss(predicted, measured, beta=.5, reduction="none")
    activity = ((err[:, 0, :2].mean(1) + n * err[:, :, 2:].mean((1, 2))) / (n + 1)).mean()
    if not aware:
        return activity, {"activity": activity}
    p_delta, p_i = contrasts(predicted)
    y_delta, y_i = contrasts(measured)
    ew, iw = uncertainty_weights(errors)
    effect_denominator = torch.as_tensor(effect_weight_sums, device=device, dtype=dtype)
    interaction_denominator = torch.as_tensor(interaction_weight_sums, device=device, dtype=dtype)
    effect = ((n / m) * (ew * F.smooth_l1_loss(p_delta, y_delta, beta=.25, reduction="none")).sum((1, 2))
              / effect_denominator).mean()
    interaction = ((n / m) * (iw * F.smooth_l1_loss(p_i, y_i, beta=.25, reduction="none")).sum(1)
                   / interaction_denominator).mean()
    pair_scores = utility(pair_predictions, gamma)
    mask = torch.as_tensor(has_preferences, device=device, dtype=dtype)
    preference = (F.softplus(-(pair_scores[:, :, 0] - pair_scores[:, :, 1]) / .5).mean(1) * mask).mean()
    parts = {"activity": activity, "effect": effect, "interaction": interaction, "preference": preference}
    return activity + .5 * effect + .5 * interaction + .25 * preference, parts
