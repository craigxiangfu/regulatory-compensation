import unittest

from rescue.demo import CANDIDATES, PARENTS, additive, interacting, run, saturating
from rescue.metrics import Activities, RescueCriteria
from rescue.nominate import nominate
from rescue.quartet import Edit, ParentPair


class RescueTests(unittest.TestCase):
    def test_edit_reconstruction(self):
        self.assertEqual(PARENTS.quartet(Edit(1, "A", "G")), ("AAC", "CAC", "AGC", "CGC"))
        with self.assertRaises(ValueError):
            PARENTS.quartet(Edit(0, "A", "G"))
        with self.assertRaises(ValueError):
            ParentPair("AAC", "CCC")

    def test_restoration_penalizes_overshooting(self):
        partial = Activities(2, 0, 2.1, 1.5)
        overshoot = Activities(2, 0, 2.1, 2.5)
        self.assertEqual(partial.restoration, overshoot.restoration)
        self.assertEqual(partial.restoration, 0.75)
        self.assertAlmostEqual(partial.interaction, 1.4)
        self.assertAlmostEqual(partial.utility(2), 1.3)
        self.assertIsNone(Activities(0, 0, 0, 0).restoration)

    def test_uncertainty_and_equivalence(self):
        criteria = RescueCriteria(tau=0.2, min_gap=0.2)
        self.assertEqual(criteria.classify(Activities(2, 0, 2, 1.8), None), "unresolved")
        self.assertEqual(criteria.classify(Activities(2, 0, 2, 1.8), (0.1,) * 4), "unresolved")
        self.assertEqual(criteria.classify(Activities(2, 0, 2, 1.8), (0.01,) * 4), "confirmed")
        self.assertEqual(criteria.classify(Activities(2, 0, 2, 4), (0.01,) * 4), "failed")
        self.assertEqual(criteria.classify(Activities(2, 0, 1, -0.1), (0.01,) * 4), "failed")
        self.assertEqual(criteria.classify(Activities(0.1, 0, 0.1, 0.1), (0.01,) * 4), "ineligible")

    def test_conservative_se_bounds_for_shared_parents(self):
        criteria = RescueCriteria(tau=0.13, min_gap=0.2)
        # The preservation margin is wider than a naive independent-SE CI and
        # narrower than the worst-case dependence CI.
        self.assertEqual(criteria.classify(Activities(2, 0, 2, 1.8), (0.03,) * 4), "unresolved")

    def test_affine_recalibration_preserves_unconstrained_ranks(self):
        ranks = nominate(PARENTS, CANDIDATES, interacting, gamma=1)
        recalibrated = nominate(PARENTS, CANDIDATES, lambda seq: 2 * interacting(seq) + 3, gamma=1)
        self.assertEqual([r.edit for r in ranks], [r.edit for r in recalibrated])
        self.assertAlmostEqual(2 * ranks[0].score, recalibrated[0].score)

    def test_reversal_diagnostic_in_known_landscapes(self):
        for landscape in (additive, saturating, interacting):
            first, second = [Activities(*(landscape(seq) for seq in PARENTS.quartet(edit)))
                             for edit in CANDIDATES]
            sign_reversal = first.delta_high * first.delta_low < 0
            rank_reversal = (first.delta_high - second.delta_high) * (
                first.delta_low - second.delta_low
            ) < 0
            self.assertEqual(sign_reversal, landscape is interacting)
            self.assertEqual(rank_reversal, landscape is interacting)

    def test_saturating_null_can_rescue(self):
        results = run()
        self.assertTrue(results["additive"]["constrained_abstains"])
        self.assertEqual(results["saturating"]["label"], "confirmed")
        self.assertEqual(results["interacting"]["label"], "confirmed")


if __name__ == "__main__":
    unittest.main()
