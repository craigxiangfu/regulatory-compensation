import unittest

import numpy as np
import torch

from rescue.malinois import MalinoisK562
from rescue.objective import contrasts, objective
from rescue.pilot import cycle_batches, predict_batch
from rescue.tie_audit import inclusion_probabilities


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_identical_sequences_have_zero_training_contrasts(self):
        torch.manual_seed(101)
        model = MalinoisK562().train()
        # Different loci; all quartet members within each locus are identical.
        codes = torch.randint(4, (3, 1, 200), dtype=torch.uint8).expand(-1, 10, -1)
        prediction = predict_batch(model, codes, shared_dropout=True)
        effects, interactions = contrasts(prediction)
        torch.testing.assert_close(effects, torch.zeros_like(effects), atol=1e-7, rtol=0)
        torch.testing.assert_close(interactions, torch.zeros_like(interactions), atol=1e-7, rtol=0)

    def test_sampler_covers_every_edit_and_balances_loci(self):
        counts = {str(i): 29 + i for i in range(4)}
        visited = {e: [] for e in counts}
        for elements, indices in cycle_batches(counts, np.random.default_rng(2), 8, 2, 4):
            for e, idx in zip(elements, indices):
                self.assertEqual(len(set(idx)), 4)
                visited[e].extend(idx)
        for e, n in counts.items():
            self.assertEqual(len(visited[e]), 32)
            self.assertEqual(set(visited[e][:n]), set(range(n)))

    def test_parent_weight_does_not_depend_on_mutant_batch_size(self):
        for sample_size in (1, 4, 16):
            pred = torch.ones(2, sample_size, 4)
            pred[..., 2:] = 0
            target = torch.zeros_like(pred)
            loss, _ = objective(pred, target, torch.ones_like(pred), False, 1, 0.25,
                                candidate_counts=[99, 199])
            # smooth-L1(1, 0; beta=.5) = .75 for each parent.
            self.assertAlmostEqual(loss.item(), (0.75 / 100 + 0.75 / 200) / 2, places=7)

    def test_aware_loss_is_mean_of_individual_locus_losses(self):
        torch.manual_seed(4)
        measured = torch.randn(3, 8, 4)
        measured[..., 0] = 3
        measured[..., 1] = 0
        predicted = measured + torch.randn_like(measured) * 0.5
        errors = torch.tensor([0.001, 0.05, 0.5])[:, None, None].expand_as(measured)
        whole, pairs = objective(predicted, measured, errors, True, 1, 0.25,
                                  candidate_counts=[597] * 3)
        pieces = [objective(predicted[i:i+1], measured[i:i+1], errors[i:i+1], True, 1, 0.25,
                             candidate_counts=[597])[0] for i in range(3)]
        self.assertGreater(pairs.sum().item(), 0)
        torch.testing.assert_close(whole, torch.stack(pieces).mean())

    def test_preference_gradient_favors_known_better_edit(self):
        measured = torch.tensor([[[2., 0., 2., 1.8], [2., 0., 3., -1.]]])
        predicted = torch.tensor([[[2., 0., 2.1, 0.5], [2., 0., 2.1, 0.5]]], requires_grad=True)
        loss, pairs = objective(predicted, measured, torch.full_like(measured, 0.001), True, 1, 0.25)
        self.assertTrue(pairs[0, 0, 1])
        self.assertFalse(pairs[0, 1, 0])
        loss.backward()
        self.assertLess(predicted.grad[0, 0, 3].item(), 0)
        self.assertGreater(predicted.grad[0, 1, 3].item(), 0)

    def test_cutoff_ties_ignore_roundoff_and_candidate_order(self):
        scores = np.array([2., 1., 1. + 1e-14, 1. - 1e-14, 0.])
        expected = np.array([1., 2/3, 2/3, 2/3, 0.])
        np.testing.assert_allclose(inclusion_probabilities(scores, k=3), expected)
        np.testing.assert_allclose(inclusion_probabilities(scores[::-1], k=3), expected[::-1])


if __name__ == "__main__":
    unittest.main()
