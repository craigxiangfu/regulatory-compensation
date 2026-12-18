"""Unit tests for nested nomination-weight selection and equivalence testing."""

import unittest

import numpy as np

from rescue.nested_gamma_and_reserved import (
    equivalence_summary,
    paired_cluster_bootstrap,
    rank_and_score_locus,
    select_best_gamma,
)


class NestedGammaAndEquivalenceTests(unittest.TestCase):
    def test_select_best_gamma_tie_breaks_toward_one_then_smallest(self):
        self.assertEqual(select_best_gamma({0.0: 0.5, 0.25: 0.5, 1.0: 0.5, 2.0: 0.2}), 1.0)
        self.assertEqual(select_best_gamma({0.0: 0.5, 0.25: 0.5, 1.0: 0.1}), 0.0)
        self.assertEqual(select_best_gamma({0.0: 0.1, 0.25: 0.7, 1.0: 0.4}), 0.25)

    def test_equivalence_summary_boundary_logic(self):
        eq = equivalence_summary(0.0086, -0.0409, 0.0571, margin=0.10)
        self.assertTrue(eq["equivalent_within_margin"])
        self.assertFalse(eq["excludes_zero"])

        neq = equivalence_summary(0.0503, -0.0134, 0.1334, margin=0.10)
        self.assertFalse(neq["equivalent_within_margin"])
        self.assertFalse(neq["excludes_zero"])

        sup = equivalence_summary(0.18, 0.12, 0.24, margin=0.10)
        self.assertFalse(sup["equivalent_within_margin"])
        self.assertTrue(sup["excludes_zero"])
        self.assertTrue(sup["exceeds_positive_margin"])

    def test_rank_and_score_locus_gamma_zero_ignores_predicted_disturbance(self):
        # 6 edits: edit 0 has high low-activity closure (pred lm=2.0) AND high disturbance (pred hm=1.0 vs h=2.0)
        # edits 1..5 have moderate closure (pred lm=1.5) and zero disturbance (pred hm=2.0)
        pred = np.array([
            [2.0, 0.0, 1.0, 2.0],
            [2.0, 0.0, 2.0, 1.5],
            [2.0, 0.0, 2.0, 1.5],
            [2.0, 0.0, 2.0, 1.5],
            [2.0, 0.0, 2.0, 1.5],
            [2.0, 0.0, 2.0, 1.5],
        ])
        meas = pred.copy()
        r0 = rank_and_score_locus(pred, meas, gamma_nom=0.0, top_k=1)
        r1 = rank_and_score_locus(pred, meas, gamma_nom=1.0, top_k=1)
        self.assertEqual(r0["top_indices"], [0])  # ignores disturbance
        self.assertEqual(r1["top_indices"], [1])  # penalizes disturbance -> picks edit 1
        # Evaluated at gamma_eval=1.0: edit 0 utility = 2 - 0 - 1 = 1.0; edit 1 utility = 2 - 0.5 - 0 = 1.5
        self.assertAlmostEqual(r0["utility"], 1.0, places=6)
        self.assertAlmostEqual(r1["utility"], 1.5, places=6)

    def test_paired_cluster_bootstrap_structure(self):
        elems = [f"e{i}" for i in range(10)]
        groups = {e: e for e in elems}
        a = np.zeros((10, 3))
        b = np.full((10, 3), 0.02)
        lv, con = paired_cluster_bootstrap({"a": a, "b": b}, elems, groups, (1, 2, 3), draws=1000, margin=0.10)
        self.assertAlmostEqual(lv["b"]["mean"], 0.02, places=6)
        self.assertTrue(con["b_minus_a"]["equivalent_within_margin"])
        self.assertTrue(con["b_minus_a"]["excludes_zero"])


if __name__ == "__main__":
    unittest.main()
