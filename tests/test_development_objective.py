"""Contract tests for the separately versioned development objective."""

import math
import unittest

import torch

from rescue.development_objective import population_objective
from rescue.objective_v2 import population_objective as original_objective
from rescue.objective_v2 import uncertainty_weights


class DevelopmentObjectiveTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(381)
        self.predicted = torch.randn(3, 4, 4, dtype=torch.float64, generator=generator,
                                     requires_grad=True)
        self.measured = torch.randn(3, 4, 4, dtype=torch.float64, generator=generator)
        self.errors = .05 + torch.rand(3, 4, 4, dtype=torch.float64, generator=generator)
        self.pairs = torch.randn(3, 2, 2, 4, dtype=torch.float64, generator=generator,
                                 requires_grad=True)
        ew, iw = uncertainty_weights(self.errors)
        self.arguments = (self.predicted, self.measured, self.errors, [4, 4, 4],
                          ew.sum((1, 2)), iw.sum(1), self.pairs, [True, False, True])

    def test_defaults_exactly_match_v2_values_and_gradients(self):
        old, old_parts = original_objective(*self.arguments)
        new, new_parts = population_objective(*self.arguments)
        torch.testing.assert_close(new, old, rtol=0, atol=0)
        self.assertEqual(old_parts.keys(), new_parts.keys())
        for name in old_parts:
            torch.testing.assert_close(new_parts[name], old_parts[name], rtol=0, atol=0)
        old_gradients = torch.autograd.grad(old, (self.predicted, self.pairs), retain_graph=True)
        new_gradients = torch.autograd.grad(new, (self.predicted, self.pairs))
        for old_gradient, new_gradient in zip(old_gradients, new_gradients):
            torch.testing.assert_close(new_gradient, old_gradient, rtol=0, atol=0)

    def test_zero_weights_skip_auxiliary_inputs_and_isolate_gradients(self):
        activity, activity_parts = original_objective(*self.arguments, aware=False)
        # Invalid auxiliary tensors would contaminate 0 * NaN if evaluated.
        inactive_pairs = torch.full_like(self.pairs, float("nan"), requires_grad=True)
        loss, parts = population_objective(self.predicted, self.measured, None, [4, 4, 4],
            None, None, inactive_pairs, None, weights=(0., 0., 0.))
        torch.testing.assert_close(loss, activity, rtol=0, atol=0)
        expected = torch.autograd.grad(activity, self.predicted, retain_graph=True)[0]
        actual, pair_gradient = torch.autograd.grad(loss, (self.predicted, inactive_pairs), allow_unused=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIsNone(pair_gradient)
        for name in ("effect", "interaction", "preference"):
            self.assertEqual(parts[name].item(), 0.)
            self.assertFalse(parts[name].requires_grad)
        self.assertEqual(activity_parts.keys(), {"activity"})

    def test_effect_only_does_not_require_pairs_or_interaction_denominator(self):
        _, old_parts = original_objective(*self.arguments)
        loss, parts = population_objective(self.predicted, self.measured, self.errors,
            [4, 4, 4], self.arguments[4], None, None, None, weights=(.3, 0., 0.))
        torch.testing.assert_close(loss, old_parts["activity"] + .3 * old_parts["effect"], rtol=0, atol=0)
        self.assertEqual(parts["interaction"].item(), 0.)
        self.assertEqual(parts["preference"].item(), 0.)

    def test_temperature_and_gradient_favor_known_better_edit(self):
        # H=2,L=0; first candidate closes more of the low-background gap,
        # while both edited high backgrounds preserve H exactly.
        pair = torch.tensor([[[[2., 0., 2., 1.5], [2., 0., 2., .5]]]],
                            dtype=torch.float64, requires_grad=True)
        predicted = torch.zeros(1, 1, 4, dtype=torch.float64, requires_grad=True)
        values = []
        for temperature in (.25, 1.):
            loss, parts = population_objective(predicted, predicted.detach(), None, [1],
                None, None, pair, [True], weights=(0., 0., 1.), temperature=temperature)
            expected = math.log1p(math.exp(-1. / temperature))
            self.assertAlmostEqual(parts["preference"].item(), expected, places=14)
            gradient = torch.autograd.grad(loss, pair, retain_graph=True)[0]
            self.assertLess(gradient[0, 0, 0, 3].item(), 0.)
            self.assertGreater(gradient[0, 0, 1, 3].item(), 0.)
            values.append(parts["preference"].item())
        self.assertLess(values[0], values[1])

    def test_invalid_hyperparameters_fail_explicitly(self):
        for weights in ((1., 2.), (-1., 0., 0.), (float("nan"), 0., 0.)):
            with self.assertRaises(ValueError):
                population_objective(*self.arguments, weights=weights)
        for temperature in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                population_objective(*self.arguments, temperature=temperature)


if __name__ == "__main__":
    unittest.main()
