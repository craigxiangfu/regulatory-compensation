"""Exercise the decision policy on three known sequence landscapes."""

from .metrics import Activities, RescueCriteria
from .nominate import nominate
from .quartet import Edit, ParentPair


PARENTS = ParentPair("AAC", "CAC")
CANDIDATES = (Edit(1, "A", "G"), Edit(2, "C", "T"))


def additive(sequence: str) -> float:
    return 2 * (sequence[0] == "A") + 1.5 * (sequence[1] == "G") + (sequence[2] == "T")


def saturating(sequence: str) -> float:
    return min(2.1, additive(sequence))


def interacting(sequence: str) -> float:
    if sequence[0] == "A":
        return 2 - 0.1 * (sequence[1] == "G") + 0.8 * (sequence[2] == "T")
    return 1.9 * (sequence[1] == "G") + 0.7 * (sequence[2] == "T")


def run() -> dict:
    criteria = RescueCriteria(tau=0.25, min_gap=0.25)
    results = {}
    for predict in (additive, saturating, interacting):
        ranked = nominate(PARENTS, CANDIDATES, predict, gamma=1)
        constrained = nominate(
            PARENTS, CANDIDATES, predict, gamma=1, max_disturbance=criteria.tau
        )
        best = ranked[0]
        # Treat the synthetic landscape as the oracle and assign toy marginal SEs.
        measured = Activities(*(predict(seq) for seq in PARENTS.quartet(best.edit)))
        results[predict.__name__] = {
            "top_edit_position": best.edit.position,
            "restoration": measured.restoration,
            "disturbance": measured.disturbance,
            "interaction": measured.interaction,
            "label": criteria.classify(measured, (0.01,) * 4),
            "constrained_abstains": not constrained,
        }
    return results
