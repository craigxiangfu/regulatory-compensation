import unittest

import torch

from rescue.learning_controls import synthetic_data
from rescue.transfer import validate


class Oracle(torch.nn.Module):
    def forward(self, codes):
        high = (codes[..., 100] == 0).float()
        rescue = (codes[..., 108] == 2).float()
        return 2 * high + 1.8 * rescue - 1.85 * high * rescue + .3 * (codes[..., 104] == 3).float()


class TransferValidationTests(unittest.TestCase):
    def test_preservation_utility_matches_known_top_five_outcomes(self):
        data, partition = synthetic_data()
        report = validate(Oracle(), data, partition["holdout"], torch.device("cpu"))
        # One rescuing edit and four no-change edits: average restoration .9/5,
        # average disturbance .05/5, and utility (2*.9 - .05)/5.
        self.assertEqual(report["eligible_loci"], 8)
        self.assertAlmostEqual(report["macro"]["activity_loss"], 0, places=7)
        self.assertAlmostEqual(report["macro"]["top5_restoration"], .18, places=6)
        self.assertAlmostEqual(report["macro"]["top5_disturbance"], .01, places=6)
        self.assertAlmostEqual(report["macro"]["top5_utility"], .35, places=6)


if __name__ == "__main__":
    unittest.main()
