"""Analytic penalty checks and actual optimizer-path parity for anchoring."""
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4
import torch
from torch import nn

from rescue.anchoring import StartingPointPenalty
from rescue.anchored_experiment import fit_trial
from rescue.development_model import DevelopmentMalinoisK562
from rescue.restricted_experiment import fit_trial as original_fit
from test_restricted_integration import synthetic_element


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.activity = nn.ModuleList([nn.Identity() for _ in range(11)] + [nn.Linear(2, 1)])
        self.register_buffer("running", torch.ones(2))


class AnchoringTests(unittest.TestCase):
    def test_penalty_and_gradient_match_analytic_formula_and_exclude_readout_buffers(self):
        model = Tiny()
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        anchor = StartingPointPenalty(model, initial, .1)
        self.assertEqual(float(anchor()), 0.)
        with torch.no_grad():
            model.encoder.weight.add_(.2)
            model.encoder.bias.sub_(.3)
            model.activity[11].weight.add_(10.)
            model.activity[11].bias.add_(10.)
            model.running.add_(100.)
        expected = .05 * (4 * .2**2 + 2 * .3**2)
        self.assertAlmostEqual(float(anchor()), expected, places=7)
        anchor().backward()
        torch.testing.assert_close(model.encoder.weight.grad, torch.full_like(model.encoder.weight, .02))
        torch.testing.assert_close(model.encoder.bias.grad, torch.full_like(model.encoder.bias, -.03))
        self.assertIsNone(model.activity[11].weight.grad)
        self.assertIsNone(model.activity[11].bias.grad)
        self.assertTrue(all(not v.requires_grad for v in anchor.reference.values()))
        before = float(anchor())
        torch.optim.SGD(model.parameters(), lr=.1).step()
        self.assertLess(float(anchor()), before)
        with torch.no_grad():
            initial["encoder.weight"].add_(100.)
        self.assertLess(float(anchor()), before)  # Detached cloned reference.

    def test_zero_and_invalid_strengths(self):
        model = Tiny()
        zero = StartingPointPenalty(model, model.state_dict(), 0.)()
        self.assertEqual(float(zero), 0.)
        self.assertFalse(zero.requires_grad)
        for strength in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                StartingPointPenalty(model, model.state_dict(), strength)

    def test_actual_two_step_training_zero_parity_anchor_gradient_and_resume(self):
        torch.set_num_threads(4)
        torch.manual_seed(78)
        model = DevelopmentMalinoisK562(0., "rc_mean")
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        gen = torch.Generator().manual_seed(658)
        fitting = {f"locus-{i}": synthetic_element(i, 8, gen) for i in range(8)}
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        folder = Path.home() / "Library/Caches/coms-w4762-rescue" / ("test-anchoring-" + uuid4().hex)
        folder.mkdir()
        report = {"macro": {"interaction_spearman": 0., "top5_utility": 0., "activity_mae": 0.}}
        panels = {key: report for key in ("fitting_probe", "unused_positions", "validation")}
        baseline = {"reports": panels, "objectives": {"aware": {"loss": 1.}}}
        config = {"learning_rate": 1e-4, "weights": [.5, .5, .25], "temperature": .5,
                  "dropout_scale": 0., "weight_decay": 0., "anchor_strength": 0.}
        protocol = {"training_seed": 4762, "steps": 2, "checks": [0, 1, 2]}
        # Only expensive reporting is mocked; model, batches, joint loss,
        # regularizer, gradients, AdamW, state writing and resume are real.
        with patch("rescue.restricted_experiment.reports", return_value=panels), \
             patch("rescue.restricted_experiment.evaluate", return_value=report), \
             patch("rescue.restricted_experiment.deterministic_objective", return_value={"loss": 1.}):
            old = original_fit(fitting, None, fitting, fitting, fitting, initial, config,
                               "aware", "full", 0, protocol, folder / "original", device, baseline)
        with patch("rescue.anchored_experiment.reports", return_value=panels), \
             patch("rescue.anchored_experiment.evaluate", return_value=report), \
             patch("rescue.anchored_experiment.deterministic_objective", return_value={"loss": 1.}):
            new = fit_trial(fitting, fitting, fitting, fitting, initial, config, "aware", 0,
                            protocol, folder / "zero", device, baseline)
            anchored = fit_trial(fitting, fitting, fitting, fitting, initial,
                                {**config, "anchor_strength": .1}, "aware", 0,
                                protocol, folder / "anchored", device, baseline)
        def state(name):
            return torch.load(folder / name / "final.pt", map_location="cpu", weights_only=True)
        a, b, c = state("original"), state("zero"), state("anchored")
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertTrue(any(not torch.equal(b[k], c[k]) for k in b))
        self.assertEqual(old["exposure_sha256"], new["exposure_sha256"])
        self.assertEqual(new["exposure_sha256"], anchored["exposure_sha256"])
        self.assertEqual(anchored["uniform_regression_visits_per_candidate"], 2)
        self.assertGreater(anchored["history"][-1]["anchor_loss"], 0.)
        self.assertAlmostEqual(anchored["history"][-1]["training_loss"],
                               anchored["history"][-1]["data_loss"] + anchored["history"][-1]["anchor_loss"], places=5)
        with patch("rescue.anchored_experiment.make_model", side_effect=AssertionError("Refit on resume")):
            resumed = fit_trial(fitting, fitting, fitting, fitting, initial, config, "aware", 0,
                                protocol, folder / "zero", device, baseline)
        self.assertEqual(resumed, new)
        print("ANCHOR_TEST_ARTIFACTS", folder, flush=True)


if __name__ == "__main__":
    unittest.main()
