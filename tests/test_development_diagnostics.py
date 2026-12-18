"""Check diagnostic aggregation and undefined-baseline handling."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from rescue.development_diagnostics import evaluate
from rescue.pilot import Element


class DevelopmentDiagnosticTests(unittest.TestCase):
    @staticmethod
    def item(rows):
        measured = torch.tensor(rows, dtype=torch.float64)
        return Element(parents=torch.zeros(2, 200, dtype=torch.uint8),
                       mutants=torch.zeros(len(rows), 2, 200, dtype=torch.uint8),
                       measured=measured, errors=torch.full_like(measured, .01),
                       edits=[(i, "A", "C") for i in range(len(rows))])

    def test_macro_weights_loci_equally_and_keeps_ineligible_diagnostics(self):
        small = self.item([[2., 0., 2.2, .5]] * 5)
        large = self.item([[.1, 0., .1, 0.]] * 10)
        # Different candidate counts must not weight the larger locus twice.
        predictions = (small.measured + 1., large.measured + 3.)
        with patch("rescue.development_diagnostics.nominate_element", side_effect=[
                (p, torch.zeros(len(p)), torch.arange(5)) for p in predictions]):
            report = evaluate(None, {"small": small, "large": large}, ["small", "large"], "cpu")
        self.assertAlmostEqual(report["macro"]["activity_mae"], 2.)
        self.assertAlmostEqual(report["macro"]["activity_loss"], 1.75)
        self.assertAlmostEqual(report["macro"]["activity_mse"], 5.)
        self.assertEqual(report["eligible_loci"], 1)
        self.assertEqual(report["defined_loci"]["activity_loss"], 2)
        self.assertEqual(report["defined_loci"]["top5_utility"], 1)
        self.assertEqual(report["defined_loci"]["interaction_spearman"], 0)
        self.assertEqual(report["defined_loci"]["interaction_zero_mse_skill"], 1)
        self.assertAlmostEqual(report["macro"]["top5_utility"], .3)
        self.assertAlmostEqual(report["macro"]["top5_restoration"], .25)
        self.assertAlmostEqual(report["macro"]["top5_disturbance"], .2)
        self.assertAlmostEqual(report["per_element"][0]["interaction_zero_mse_skill"], 1.)
        self.assertIsNone(report["per_element"][1]["interaction_zero_mse_skill"])
        self.assertIsNone(report["per_element"][1]["top5_utility"])
        self.assertTrue(all(v is None or np.isfinite(v) for v in report["macro"].values()))

    def test_no_eligible_and_empty_inputs_have_explicit_none_outcomes(self):
        item = self.item([[.1, 0., .1, 0.]] * 5)
        with patch("rescue.development_diagnostics.nominate_element",
                   return_value=(item.measured, torch.zeros(5), torch.arange(5))):
            report = evaluate(None, {"small": item}, ["small"], "cpu")
        self.assertEqual(report["eligible_loci"], 0)
        self.assertEqual(report["macro"]["activity_mae"], 0.)
        self.assertIsNone(report["macro"]["top5_utility"])
        empty = evaluate(None, {}, [], "cpu")
        self.assertEqual(empty["eligible_loci"], 0)
        self.assertEqual(empty["per_element"], [])
        self.assertTrue(all(value is None for value in empty["macro"].values()))
        self.assertTrue(all(value == 0 for value in empty["defined_loci"].values()))


if __name__ == "__main__":
    unittest.main()
