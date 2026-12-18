"""Statistical regression checks for the corrected frozen-prediction analysis."""
import unittest
import numpy as np
from rescue.reanalysis import (interaction_noise_diagnostic, neutral_utility_closed_form,
                               neutral_utility_monte_carlo)


class ReanalysisTests(unittest.TestCase):
    def test_shared_parent_noise_does_not_attenuate_within_locus_correlation(self):
        y = np.array([[1, 0, 1, v] for v in (-1, 0, 1, 2)], dtype=float)
        se = np.full(y.shape, .1)
        base = interaction_noise_diagnostic(y, se)
        se[:, :2] = 10
        noisy = interaction_noise_diagnostic(y, se)
        self.assertEqual(base['pearson_attenuation_ceiling'], noisy['pearson_attenuation_ceiling'])
        self.assertGreater(noisy['mean_absolute_interaction_se'], base['mean_absolute_interaction_se'])
        y[:, :2] += [40, -20]
        shifted = interaction_noise_diagnostic(y, se)
        self.assertAlmostEqual(base['pearson_attenuation_ceiling'], shifted['pearson_attenuation_ceiling'])

    def test_varying_parents_are_rejected(self):
        y = np.array([[1, 0, 1, 0], [2, 0, 1, 1]], dtype=float)
        with self.assertRaises(ValueError):
            interaction_noise_diagnostic(y, np.full(y.shape, .1))

    def test_neutral_reference_matches_independent_four_state_simulation(self):
        for gap in (.1, 1.0):
            y = np.tile([gap, 0, gap, 0], (3,1))
            se = np.array([[.2,.3,.1,.4],[.2,.3,.3,.1],[.2,.3,.2,.2]])
            closed = neutral_utility_closed_form(y,se)
            sim = neutral_utility_monte_carlo(y,se,np.random.default_rng(429),draws=300000)
            for key in closed:
                self.assertAlmostEqual(closed[key],sim[key],delta=.005)
            conditional = neutral_utility_closed_form(y,se,parent_errors=False)
            self.assertLess(closed['utility'],conditional['utility'])

    def test_neutral_zero_error_is_zero_utility(self):
        y = np.tile([1,0,1,0],(2,1))
        result = neutral_utility_closed_form(y,np.zeros((2,4)))
        self.assertAlmostEqual(result['utility'],0,places=10)
        self.assertNotIn('restoration',result)


if __name__ == '__main__':
    unittest.main()
