"""Prediction-only ranking over the supplied, assayed candidate set."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite

from .metrics import Activities
from .quartet import Edit, ParentPair


@dataclass(frozen=True)
class Nomination:
    edit: Edit
    prediction: Activities
    score: float


def nominate(
    parents: ParentPair,
    edits: Iterable[Edit],
    predict: Callable[[str], float],
    *,
    gamma: float,
    max_disturbance: float | None = None,
) -> list[Nomination]:
    """Rank by predicted utility. A disturbance cap enables abstention."""
    if not isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")
    if max_disturbance is not None and (
        not isfinite(max_disturbance) or max_disturbance < 0
    ):
        raise ValueError("max_disturbance must be finite and nonnegative")
    high, low = predict(parents.high), predict(parents.low)
    ranked = []
    for edit in sorted(set(edits)):
        _, _, high_edit, low_edit = parents.quartet(edit)
        prediction = Activities(high, low, predict(high_edit), predict(low_edit))
        score = prediction.utility(gamma)
        if max_disturbance is None or (prediction.disturbance <= max_disturbance and score > 0):
            ranked.append(Nomination(edit, prediction, score))
    return sorted(ranked, key=lambda item: -item.score)
