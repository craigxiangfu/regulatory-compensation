"""Enumerate every minibatch to verify its expected loss AND gradient."""

import itertools
import unittest

import numpy as np
import torch

from rescue.objective import objective
from rescue.objective_v2 import population_metadata, population_objective, sample_pairs
from rescue.malinois import MalinoisK562
from rescue.pilot import predict_batch


class PopulationObjectiveTests(unittest.TestCase):
    def test_augmented_pairs_do_not_change_regression_forward_or_gradient(self):
        torch.set_num_threads(4)
        torch.manual_seed(10)
        model = MalinoisK562()
        model.train()
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
        codes = torch.randint(0, 4, (2, 18, 200), dtype=torch.uint8)
        expanded = torch.cat([codes, codes[:, 2:10]], dim=1)
        torch.manual_seed(81)
        first = predict_batch(model, codes, True)
        first.sum().backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        torch.manual_seed(81)
        second = predict_batch(model, expanded, True)[:, :8]
        second.sum().backward()
        torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-7)
        for expected, p in zip(gradients, model.parameters()):
            torch.testing.assert_close(expected, p.grad, rtol=1e-5, atol=1e-6)

    def test_exact_minibatch_expectation_matches_full_locus_and_gradient(self):
        # Different uncertainties and a sparse preference graph expose both
        # ratio-of-sampled-weights bias and empty-pair attenuation.
        y = torch.tensor([[[2., 0., 2., 1.8], [2., 0., 2., 0.],
                           [2., 0., 1.5, -.2], [2., 0., 3., 0.]]], dtype=torch.float64)
        se = torch.tensor([[[.02, .02, .02, .02], [.02, .02, .15, .15],
                            [.02, .02, .3, .3], [.02, .02, .7, .7]]], dtype=torch.float64)
        p = torch.tensor([[[1.7, .1, 1.65, .5], [1.7, .1, 1.5, .15],
                           [1.7, .1, 1.6, -.1], [1.7, .1, 2., .4]]], dtype=torch.float64,
                         requires_grad=True)
        meta = population_metadata(y[0], se[0])
        self.assertGreater(len(meta["pairs"]), 0)
        full, _ = objective(p, y, se, True, 1., .25, candidate_counts=[4])
        full_gradient = torch.autograd.grad(full, p, retain_graph=True)[0]
        losses, old_losses = [], []
        # Average uniformly over every regression subset and every reliable
        # preference pair. Linearity is the finite-population unbiasedness test.
        for subset in itertools.combinations(range(4), 2):
            ix = list(subset)
            for pair in meta["pairs"]:
                pair_pred = p[:, pair.tolist()].reshape(1, 1, 2, 4)
                loss, _ = population_objective(p[:, ix], y[:, ix], se[:, ix], [4],
                    [meta["effect_weight_sum"]], [meta["interaction_weight_sum"]],
                    pair_pred, [True])
                losses.append(loss)
            old_losses.append(objective(p[:, ix], y[:, ix], se[:, ix], True, 1., .25,
                                        candidate_counts=[4])[0])
        expected = torch.stack(losses).mean()
        expected_gradient = torch.autograd.grad(expected, p)[0]
        self.assertAlmostEqual(full.item(), expected.item(), places=12)
        # Parents are shared in a real forward pass. Compare sums of their
        # repeated-coordinate derivatives, and each unique mutant derivative.
        self.assertTrue(torch.allclose(full_gradient[:, :, :2].sum(1),
                                       expected_gradient[:, :, :2].sum(1), atol=1e-12, rtol=0))
        self.assertTrue(torch.allclose(full_gradient[:, :, 2:], expected_gradient[:, :, 2:],
                                       atol=1e-12, rtol=0))
        self.assertGreater(abs(torch.stack(old_losses).mean().item() - full.item()), .001)

    def test_no_preference_locus_contributes_regression_only(self):
        y = torch.zeros((1, 4, 4), dtype=torch.float64)
        se = torch.ones_like(y)
        p = torch.ones_like(y, requires_grad=True)
        meta = population_metadata(y[0], se[0])
        indices, usable = sample_pairs(meta, np.random.default_rng(1), 2)
        self.assertFalse(usable)
        self.assertEqual(indices.shape, (2, 2))
        result, parts = population_objective(p, y, se, [4], [meta["effect_weight_sum"]],
            [meta["interaction_weight_sum"]], p[:, indices].reshape(1, 2, 2, 4), [usable])
        self.assertEqual(parts["preference"].item(), 0.)
        self.assertTrue(torch.isfinite(result))


if __name__ == "__main__":
    unittest.main()
