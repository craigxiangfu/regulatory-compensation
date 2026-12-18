"""Matched activity, contrast and preference losses for batches of elements."""

from statistics import NormalDist

import torch
from torch.nn import functional as F


PARENT_GAP_Z = NormalDist().inv_cdf(0.975)


def utility(values: torch.Tensor, gamma: float) -> torch.Tensor:
    high, low, high_edit, low_edit = values.unbind(dim=-1)
    return high - low - (low_edit - high).abs() - gamma * (high_edit - high).abs()


def contrasts(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    effects = values[..., 2:] - values[..., :2]
    return effects, effects[..., 1] - effects[..., 0]


def reliable_gap(values: torch.Tensor, errors: torch.Tensor, minimum: float) -> torch.Tensor:
    gap = values[..., 0] - values[..., 1]
    return (gap >= minimum) & (gap > PARENT_GAP_Z * errors[..., :2].sum(dim=-1))


def preference_labels(
    values: torch.Tensor, errors: torch.Tensor, gamma: float, minimum_gap: float
) -> torch.Tensor:
    """Only label disjoint penalty intervals for pairs in the same element.

    The common parent gap cancels. A union bound covers the two edited states
    per candidate and the shared high parent, under marginal normal errors.
    Interval arithmetic remains conservative when errors are dependent.
    """
    z = NormalDist().inv_cdf(1 - 0.05 / (2 * 5))
    distance = (values[..., 2:] - values[..., :1]).abs()
    radius = z * (errors[..., 2:] + errors[..., :1])
    lower = (distance - radius).clamp_min(0)
    upper = distance + radius
    penalty_min = lower[..., 1] + gamma * lower[..., 0]
    penalty_max = upper[..., 1] + gamma * upper[..., 0]
    ordered = penalty_max.unsqueeze(-1) < penalty_min.unsqueeze(-2)
    return ordered & reliable_gap(values[:, 0], errors[:, 0], minimum_gap)[:, None, None]


def objective(predicted, measured, errors, aware: bool, gamma: float, minimum_gap: float,
              candidate_counts=None, element_balanced=True):
    # Estimate the mean over unique constructs at each locus. Parents appear
    # in every minibatch, so account for their sampling probability explicitly.
    residual = F.smooth_l1_loss(predicted, measured, beta=0.5, reduction="none")
    if candidate_counts is None:
        unique = torch.cat((residual[:, 0, :2], residual[..., 2:].flatten(1)), dim=1)
        activity = unique.mean()
    else:
        counts = torch.as_tensor(candidate_counts, device=predicted.device, dtype=predicted.dtype)
        parent_loss = residual[:, 0, :2].mean(dim=1)
        mutant_loss = residual[..., 2:].mean(dim=(1, 2))
        activity = ((parent_loss + counts * mutant_loss) / (counts + 1)).mean()
    if not aware:
        return activity, None

    effects, interactions = contrasts(predicted)
    target_effects, target_interactions = contrasts(measured)
    effect_errors = F.smooth_l1_loss(effects, target_effects, beta=0.25, reduction="none")
    interaction_errors = F.smooth_l1_loss(
        interactions, target_interactions, beta=0.25, reduction="none"
    )
    effect_weights = (0.15 / (0.15 + errors[..., :2] + errors[..., 2:])).clamp_min(0.2)
    interaction_weights = (0.15 / (0.15 + errors.sum(dim=-1))).clamp_min(0.2)
    if element_balanced:
        effect_loss = ((effect_weights * effect_errors).sum(dim=(1, 2))
                       / effect_weights.sum(dim=(1, 2))).mean()
        interaction_loss = ((interaction_weights * interaction_errors).sum(dim=1)
                            / interaction_weights.sum(dim=1)).mean()
    else:
        effect_loss = (effect_weights * effect_errors).sum() / effect_weights.sum()
        interaction_loss = (interaction_weights * interaction_errors).sum() / interaction_weights.sum()
    ordered = preference_labels(measured, errors, gamma, minimum_gap)
    scores = utility(predicted, gamma)
    margins = scores.unsqueeze(-1) - scores.unsqueeze(-2)
    preference_terms = F.softplus(-margins / 0.5) * ordered
    if element_balanced:
        # Loci with no resolved preferences contribute zero to this term.
        preference_loss = (preference_terms.sum(dim=(1, 2))
                           / ordered.sum(dim=(1, 2)).clamp_min(1)).mean()
    else:
        preference_loss = preference_terms.sum() / ordered.sum().clamp_min(1)
    return activity + 0.5 * effect_loss + 0.5 * interaction_loss + 0.25 * preference_loss, ordered
