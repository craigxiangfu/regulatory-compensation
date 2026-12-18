"""Population-unbiased v3 transfer objectives with advisor-recommended signal filtering.

Supports four cleanly matched supervision arms sharing the exact same activity loss
and uniform within-locus regression sampling:
- ``activity``: population-normalized smooth-L1 activity loss only.
- ``aware``: exact rescue.objective_v2 baseline (heuristic clamped SE weights >= 0.2,
  uniform reliable preference pairs).
- ``aware_invvar``: true stabilized inverse measurement variance weighting
  (1 / (sigma^2 + tau^2), tau = 0.05) on effect, interaction (four-state variance
  matching Figure 2c), and reliable preference pairs (edited-state variance, mean-1
  normalized per locus), with exact full-locus Horvitz-Thompson denominators.
- ``aware_resolved15``: supervises interaction loss exclusively on the ~15.3% of
  training quartets with statistically resolved interactions (|I| > z_0.975 * four_se),
  sampled uniformly from each locus's resolved set (never altering activity regression),
  and supervises preference loss exclusively on reliable pairs where both edits have
  resolved interactions.
"""

from math import isfinite
from statistics import NormalDist

import numpy as np
import torch
from torch.nn import functional as F

from .objective import contrasts, preference_labels, utility
from .objective_v2 import uncertainty_weights as heuristic_uncertainty_weights

Z975 = NormalDist().inv_cdf(0.975)
VALID_ARMS = ("activity", "aware", "aware_invvar", "aware_resolved15")


def invvar_uncertainty_weights(errors, tau=0.05):
    """True stabilized inverse measurement variance weights for effects and interactions.

    Effect variance: se_parent^2 + se_edit^2 (shape ..., 2).
    Four-state interaction variance: sum_{s=1}^4 se_s^2 (shape ...), matching Figure 2c.
    """
    tau2 = float(tau) ** 2
    var_eff = errors[..., :2].square() + errors[..., 2:].square()
    var_int = errors.square().sum(dim=-1)
    return 1.0 / (var_eff + tau2), 1.0 / (var_int + tau2)


def resolved_interaction_mask(values, errors, z=Z975):
    """Boolean mask of quartets with statistically resolved interaction |I| > z * sqrt(sum(SE^2))."""
    _, y_i = contrasts(values)
    four_se = errors.square().sum(dim=-1).sqrt()
    return y_i.abs() > float(z) * four_se


def pair_invvar_weights(errors, pairs, tau=0.05):
    """Normalized inverse-variance weights (mean 1) for reliable preference pairs within one locus.

    Shared parent errors cancel in within-locus utility differences u(a) - u(b), so
    pair uncertainty variance is sum of the four edited-state squared SEs.
    """
    if len(pairs) == 0:
        return np.zeros(0, dtype=np.float64)
    se = errors.detach().cpu().numpy().astype(np.float64)
    a, b = pairs[:, 0], pairs[:, 1]
    var = (
        se[a, 2] ** 2 + se[a, 3] ** 2
        + se[b, 2] ** 2 + se[b, 3] ** 2
    )
    raw = 1.0 / (var + float(tau) ** 2)
    return raw / raw.mean()


def population_metadata_v3(values, errors, gamma=1.0, minimum_gap=0.25, tau=0.05):
    """Precompute all full-locus normalization constants and signal-filtered index sets from training labels only."""
    h_ew, h_iw = heuristic_uncertainty_weights(errors)
    iv_ew, iv_iw = invvar_uncertainty_weights(errors, tau=tau)

    all_pairs = torch.nonzero(
        preference_labels(values[None], errors[None], gamma, minimum_gap)[0],
        as_tuple=False,
    ).cpu().numpy()
    all_pair_ivw = pair_invvar_weights(errors, all_pairs, tau=tau)

    res_mask = resolved_interaction_mask(values, errors).cpu().numpy()
    res_indices = np.flatnonzero(res_mask)
    if len(all_pairs):
        both_res = res_mask[all_pairs[:, 0]] & res_mask[all_pairs[:, 1]]
        res_pairs = all_pairs[both_res]
    else:
        res_pairs = np.zeros((0, 2), dtype=np.int64)

    return {
        "candidate_count": int(len(values)),
        "heuristic_effect_weight_sum": float(h_ew.sum()),
        "heuristic_interaction_weight_sum": float(h_iw.sum()),
        "invvar_effect_weight_sum": float(iv_ew.sum()),
        "invvar_interaction_weight_sum": float(iv_iw.sum()),
        "pairs": all_pairs,
        "pair_invvar_weights": all_pair_ivw,
        "resolved_indices": res_indices,
        "resolved_count": int(len(res_indices)),
        "resolved_pairs": res_pairs,
    }


def sample_pairs_v3(metadata, rng, pairs_per_locus=2, resolved_only=False):
    """Uniformly sample reliable pairs (and their normalized inverse-variance weights)."""
    pairs = metadata["resolved_pairs"] if resolved_only else metadata["pairs"]
    if len(pairs) == 0:
        return (
            np.zeros((pairs_per_locus, 2), dtype=np.int64),
            np.zeros(pairs_per_locus, dtype=np.float32),
            False,
        )
    draw = rng.integers(len(pairs), size=pairs_per_locus)
    chosen = pairs[draw]
    if resolved_only:
        w = np.ones(pairs_per_locus, dtype=np.float32)
    else:
        w = metadata["pair_invvar_weights"][draw].astype(np.float32)
    return chosen, w, True


def sample_resolved_edits(metadata, rng, count=4):
    """Uniformly sample resolved-interaction edit indices within one locus."""
    res = metadata["resolved_indices"]
    if len(res) == 0:
        return np.zeros(count, dtype=np.int64), False
    return res[rng.integers(len(res), size=count)], True


def population_objective_v3(
    predicted,
    measured,
    errors,
    candidate_counts,
    effect_weight_sums,
    interaction_weight_sums,
    pair_predictions,
    pair_weights,
    has_preferences,
    resolved_predictions=None,
    resolved_measured=None,
    has_resolved=None,
    *,
    arm="aware",
    gamma=1.0,
    weights=(0.5, 0.5, 0.25),
    temperature=0.5,
    tau=0.05,
):
    """Compute population-unbiased loss and unweighted component breakdown for any of the four arms."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {VALID_ARMS}")
    device, dtype = predicted.device, predicted.dtype
    n = torch.as_tensor(candidate_counts, device=device, dtype=dtype)
    m = predicted.shape[1]
    err = F.smooth_l1_loss(predicted, measured, beta=0.5, reduction="none")
    activity = ((err[:, 0, :2].mean(1) + n * err[:, :, 2:].mean((1, 2))) / (n + 1)).mean()
    if arm == "activity":
        return activity, {"activity": activity}

    weights = tuple(float(w) for w in weights)
    temperature = float(temperature)
    if len(weights) != 3 or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("Expected three finite, nonnegative auxiliary weights")
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("Preference temperature must be finite and positive")
    effect_weight, interaction_weight, preference_weight = weights
    zero = activity.detach().new_zeros(())
    effect = interaction = preference = zero

    p_delta, p_i = contrasts(predicted)
    y_delta, y_i = contrasts(measured)

    if arm == "aware":
        ew, iw = heuristic_uncertainty_weights(errors)
    elif arm == "aware_invvar":
        ew, iw = invvar_uncertainty_weights(errors, tau=tau)
    else:  # aware_resolved15: standard heuristic weights on effect; resolved-only unweighted interaction
        ew, iw = heuristic_uncertainty_weights(errors)

    if effect_weight:
        eff_den = torch.as_tensor(effect_weight_sums, device=device, dtype=dtype)
        effect = (
            (n / m)
            * (ew * F.smooth_l1_loss(p_delta, y_delta, beta=0.25, reduction="none")).sum((1, 2))
            / eff_den
        ).mean()

    if interaction_weight:
        if arm == "aware_resolved15":
            _, rp_i = contrasts(resolved_predictions)
            _, ry_i = contrasts(resolved_measured)
            res_mask = torch.as_tensor(has_resolved, device=device, dtype=dtype)
            per_locus = F.smooth_l1_loss(rp_i, ry_i, beta=0.25, reduction="none").mean(dim=1)
            interaction = (per_locus * res_mask).mean()
        else:
            int_den = torch.as_tensor(interaction_weight_sums, device=device, dtype=dtype)
            interaction = (
                (n / m)
                * (iw * F.smooth_l1_loss(p_i, y_i, beta=0.25, reduction="none")).sum(1)
                / int_den
            ).mean()

    if preference_weight:
        pair_scores = utility(pair_predictions, gamma)
        raw_pref = F.softplus(-(pair_scores[:, :, 0] - pair_scores[:, :, 1]) / temperature)
        if arm == "aware_invvar":
            pw = torch.as_tensor(pair_weights, device=device, dtype=dtype)
            per_locus_pref = (raw_pref * pw).mean(dim=1)
        else:
            per_locus_pref = raw_pref.mean(dim=1)
        mask = torch.as_tensor(has_preferences, device=device, dtype=dtype)
        preference = (per_locus_pref * mask).mean()

    parts = {
        "activity": activity,
        "effect": effect,
        "interaction": interaction,
        "preference": preference,
    }
    total = activity
    for w, comp in zip(weights, (effect, interaction, preference)):
        if w:
            total = total + w * comp
    return total, parts
