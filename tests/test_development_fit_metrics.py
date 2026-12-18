import unittest

import torch
from torch.nn import functional as F

from rescue.development_fit_metrics import deterministic_objective
from rescue.objective import utility
from rescue.pilot import Element


class Lookup(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("values", torch.tensor([1.8, .1, 1.9, .2, 1.7, .3,
                                                    2.1, 1.2, 2.2, .6, 2., 1.9]))

    def forward(self, codes):
        return self.values[codes[..., 0].long() * 4 + codes[..., 1].long()]


def example(n=5, preferences=True):
    codes = torch.zeros(2 + 2 * n, 200, dtype=torch.uint8)
    index = torch.arange(len(codes))
    codes[:, 0], codes[:, 1] = index // 4, index % 4
    measured = torch.tensor([[2., 0., 2., .5 * j] for j in range(n)])
    if not preferences:
        measured[:, 1] = 1.9
    errors = torch.full_like(measured, .001 if preferences else .1)
    return Element(codes[:2], codes[2:].reshape(n, 2, 200), measured,
                   errors, [(j, "A", "C") for j in range(n)])


class DevelopmentFitMetricTests(unittest.TestCase):
    def test_matches_explicit_population_formula_with_all_pairs_and_equal_locus_weight(self):
        model = Lookup()
        data = {"five": example(), "three-no-pairs": example(3, False)}
        weights, temperature = (.3, .7, .2), .8
        config = {"weights": weights, "temperature": temperature}
        report = deterministic_objective(model, data, config, "aware", "cpu")
        expected_rows = []
        for name, item in data.items():
            parent = model(item.parents)
            pred = torch.cat((parent.expand(len(item.edits), -1), model(item.mutants)), dim=-1)
            target = item.measured
            unique_errors = torch.cat((F.smooth_l1_loss(parent, target[0, :2], beta=.5, reduction="none"),
                                       F.smooth_l1_loss(pred[:, 2:], target[:, 2:], beta=.5,
                                                       reduction="none").flatten()))
            activity = unique_errors.mean()
            p_delta, y_delta = pred[:, 2:] - pred[:, :2], target[:, 2:] - target[:, :2]
            # Every error is constant within a locus, so normalized uncertainty
            # weights cancel and leave the ordinary full-population means.
            effect = F.smooth_l1_loss(p_delta, y_delta, beta=.25)
            interaction = F.smooth_l1_loss(p_delta[:, 1] - p_delta[:, 0],
                                           y_delta[:, 1] - y_delta[:, 0], beta=.25)
            score = utility(pred, 1.)
            preference = (torch.stack([F.softplus(-(score[j] - score[i]) / temperature)
                                       for i in range(5) for j in range(i + 1, 5)]).mean()
                          if name == "five" else torch.tensor(0.))
            components = {"activity": activity, "effect": effect,
                          "interaction": interaction, "preference": preference}
            total = activity + weights[0] * effect + weights[1] * interaction + weights[2] * preference
            expected_rows.append(float(total))
            row = next(row for row in report["per_element"] if row["element"] == name)
            self.assertAlmostEqual(row["loss"], float(total), places=6)
            for key, value in components.items():
                self.assertAlmostEqual(row["components"][key], float(value), places=6)
        self.assertAlmostEqual(report["loss"], sum(expected_rows) / 2, places=6)
        self.assertEqual(report["per_element"][0]["reliable_preference_pairs"], 10)
        self.assertFalse(report["per_element"][1]["has_preferences"])
        self.assertFalse(report["per_element"][1]["active_components"]["preference"])
        self.assertFalse(model.training)

    def test_inactive_components_and_activity_arm_are_preserved(self):
        data = {"five": example()}
        config = {"weights": [0., 0., 0.], "temperature": .5}
        activity = deterministic_objective(Lookup(), data, config, "activity", "cpu")
        aware = deterministic_objective(Lookup(), data, config, "aware", "cpu")
        self.assertEqual(activity["loss"], aware["loss"])
        self.assertEqual(set(activity["components"]), {"activity"})
        for key in ("effect", "interaction", "preference"):
            self.assertEqual(aware["components"][key], 0.)
            self.assertFalse(aware["per_element"][0]["active_components"][key])
        self.assertTrue(aware["per_element"][0]["has_preferences"])


if __name__ == "__main__":
    unittest.main()
