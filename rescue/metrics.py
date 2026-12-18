"""Quartet contrasts and simultaneous bounds on measured rescue."""

from dataclasses import dataclass
from math import isfinite
from statistics import NormalDist


@dataclass(frozen=True)
class Activities:
    """Log2 activities in the order high, low, high edited, low edited."""

    high: float
    low: float
    high_edit: float
    low_edit: float

    def __post_init__(self):
        if not all(map(isfinite, self.values)):
            raise ValueError("Activities must be finite")

    @property
    def values(self) -> tuple[float, float, float, float]:
        return self.high, self.low, self.high_edit, self.low_edit

    @property
    def gap(self) -> float:
        return self.high - self.low

    @property
    def delta_high(self) -> float:
        return self.high_edit - self.high

    @property
    def delta_low(self) -> float:
        return self.low_edit - self.low

    @property
    def interaction(self) -> float:
        return self.delta_low - self.delta_high

    @property
    def disturbance(self) -> float:
        return abs(self.delta_high)

    @property
    def restoration(self) -> float | None:
        if self.gap <= 0:
            return None
        return 1 - abs(self.low_edit - self.high) / self.gap

    def utility(self, gamma: float) -> float:
        return self.gap - abs(self.low_edit - self.high) - gamma * self.disturbance


@dataclass(frozen=True)
class RescueCriteria:
    tau: float
    min_gap: float
    rho: float = 0.5
    alpha: float = 0.05

    def __post_init__(self):
        if not (isfinite(self.tau) and self.tau >= 0 and isfinite(self.min_gap)
                and self.min_gap >= 0 and 0 < self.rho <= 1 and 0 < self.alpha < 1):
            raise ValueError("Invalid rescue criteria")

    def classify(
        self, measured: Activities, standard_errors: tuple[float, float, float, float] | None
    ) -> str:
        """Use normal marginal SEs and allow arbitrary within-quartet dependence.

        A Bonferroni correction covers the five two-sided contrasts. The SE
        bound follows from the triangle inequality for centered random variables.
        """
        if standard_errors is None:
            return "unresolved"
        if len(standard_errors) != 4 or any(
            not isfinite(se) or se < 0 for se in standard_errors
        ):
            raise ValueError("Expected four finite, nonnegative marginal standard errors")

        # The two restoration contrasts encode both under- and overshooting.
        remaining = 1 - self.rho
        coefficients = (
            (1, -1, 0, 0),
            (remaining - 1, -remaining, 0, 1),
            (remaining + 1, -remaining, 0, -1),
            (-1, 0, 1, 0),
            (1, -1, -1, 1),
        )
        z = NormalDist().inv_cdf(1 - self.alpha / (2 * len(coefficients)))
        intervals = []
        for contrast in coefficients:
            center = sum(c * y for c, y in zip(contrast, measured.values))
            radius = z * sum(abs(c) * se for c, se in zip(contrast, standard_errors))
            intervals.append((center - radius, center + radius))
        gap, under, over, disturbance, interaction = intervals

        if gap[1] <= self.min_gap:
            return "ineligible"
        if gap[0] <= self.min_gap:
            return "unresolved"
        if under[1] < 0 or over[1] < 0 or disturbance[0] > self.tau or (
            disturbance[1] < -self.tau or interaction[1] <= 0
        ):
            return "failed"
        if under[0] >= 0 and over[0] >= 0 and disturbance[0] >= -self.tau and (
            disturbance[1] <= self.tau and interaction[0] > 0
        ):
            return "confirmed"
        return "unresolved"
