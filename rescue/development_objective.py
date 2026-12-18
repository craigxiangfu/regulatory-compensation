"""Configurable, population-normalized objective for new development experiments.

The recorded v2 implementation is preserved in objective_v2.py. Defaults here
retain its operation order, loss values, and gradients. Regression edits and
reliable preference pairs must retain v2's uniform within-locus sampling.
"""

from math import isfinite

import torch
from torch.nn import functional as F

from .objective import contrasts, utility
from .objective_v2 import uncertainty_weights


def population_objective(predicted, measured, errors, candidate_counts,
                         effect_weight_sums, interaction_weight_sums,
                         pair_predictions, has_preferences, aware=True, gamma=1.,
                         *, weights=(.5, .5, .25), temperature=.5):
    """Return loss and unweighted components, with v2-compatible positional args.

    ``weights`` contains effect, interaction, and preference coefficients.
    Inactive components are detached scalar zeros and their inputs are not read:
    pair predictions may be None when preference weight is zero; uncertainty
    inputs may be None when both contrast weights are zero. ``aware=False``
    returns the original activity-only loss and component dictionary.

    Temperature must be finite and strictly positive, and weights must be finite
    and nonnegative. Use functools.partial to bind a development configuration.
    """
    device, dtype = predicted.device, predicted.dtype
    n = torch.as_tensor(candidate_counts, device=device, dtype=dtype)
    m = predicted.shape[1]
    err = F.smooth_l1_loss(predicted, measured, beta=.5, reduction="none")
    activity = ((err[:, 0, :2].mean(1) + n * err[:, :, 2:].mean((1, 2))) / (n + 1)).mean()
    if not aware:
        return activity, {"activity": activity}

    weights = tuple(float(weight) for weight in weights)
    temperature = float(temperature)
    if len(weights) != 3 or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("Expected three finite, nonnegative auxiliary weights")
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("Preference temperature must be finite and positive")
    effect_weight, interaction_weight, preference_weight = weights
    zero = activity.detach().new_zeros(())
    effect = interaction = preference = zero

    if effect_weight or interaction_weight:
        p_delta, p_i = contrasts(predicted)
        y_delta, y_i = contrasts(measured)
        ew, iw = uncertainty_weights(errors)
        if effect_weight:
            effect_denominator = torch.as_tensor(effect_weight_sums, device=device, dtype=dtype)
            effect = ((n / m) * (ew * F.smooth_l1_loss(p_delta, y_delta, beta=.25, reduction="none")).sum((1, 2))
                      / effect_denominator).mean()
        if interaction_weight:
            interaction_denominator = torch.as_tensor(interaction_weight_sums, device=device, dtype=dtype)
            interaction = ((n / m) * (iw * F.smooth_l1_loss(p_i, y_i, beta=.25, reduction="none")).sum(1)
                           / interaction_denominator).mean()
    if preference_weight:
        pair_scores = utility(pair_predictions, gamma)
        mask = torch.as_tensor(has_preferences, device=device, dtype=dtype)
        preference = (F.softplus(-(pair_scores[:, :, 0] - pair_scores[:, :, 1]) / temperature).mean(1) * mask).mean()
    parts = {"activity": activity, "effect": effect, "interaction": interaction, "preference": preference}
    total = activity
    for weight, component in zip(weights, (effect, interaction, preference)):
        if weight:
            total = total + weight * component
    return total, parts
