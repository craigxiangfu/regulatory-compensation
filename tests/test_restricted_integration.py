"""Cross-module checks for restricted/full matched training and saved models.

Integration artifacts are retained under the task cache. No temporary-directory
cleanup permanently removes files on this Mac.
"""

from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from rescue.development_diagnostics import evaluate
from rescue.development_experiment import subset
from rescue.development_model import DevelopmentMalinoisK562
from rescue.development_objective import population_objective
from rescue.objective_v2 import population_metadata
from rescue.pilot import Element, predict_batch
from rescue.restricted_experiment import HEAD_KEYS, cached_fitting, fit_trial
from rescue.restricted_features import FeatureReadout, extract_features, freeze_for_readout
from rescue.transfer_v2 import augmented_batch


def synthetic_element(index, count, generator):
    high = torch.randint(0, 4, (200,), dtype=torch.uint8, generator=generator)
    low = high.clone()
    low[0] = (int(high[0]) + 1) % 4
    parents = torch.stack((high, low))
    mutants, values, edits = [], [], []
    for edit in range(count):
        position = edit + 2
        pair = parents.clone()
        new = (int(high[position]) + 1) % 4
        pair[:, position] = new
        mutants.append(pair)
        values.append([2. + .01 * index, 0., 2. + .01 * index + .1 * np.sin(edit),
                       .5 + .4 * np.sin(.7 * edit)])
        edits.append((position, "ACGT"[int(high[position])], "ACGT"[new]))
    measured = torch.tensor(values, dtype=torch.float32)
    return Element(parents, torch.stack(mutants), measured,
                   torch.full_like(measured, .005), edits)


class RestrictedIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_cached_objective_gradients_and_adam_update_match_direct(self):
        torch.manual_seed(191)
        model = freeze_for_readout(DevelopmentMalinoisK562(0., "rc_mean"))
        source = {name: value.clone() for name, value in model.state_dict().items()}
        generator = torch.Generator().manual_seed(338)
        data = {str(i): synthetic_element(i, 8, generator) for i in range(2)}
        metadata = {e: population_metadata(item.measured, item.errors) for e, item in data.items()}
        elements = list(data)
        codes, target, errors, flags = augmented_batch(data, elements, [np.arange(8)] * 2,
            metadata, np.random.default_rng(83), torch.device("cpu"))
        with torch.inference_mode():
            features = extract_features(model, codes, batch_size=16)
        self.assertFalse(features.is_inference())
        self.assertFalse(features.requires_grad)
        head = FeatureReadout.from_model(model)
        direct_prediction = predict_batch(model, codes, shared_dropout=True)
        cached_prediction = predict_batch(head, features, shared_dropout=True)
        torch.testing.assert_close(cached_prediction, direct_prediction, rtol=2e-5, atol=1e-6)

        def loss(prediction):
            return population_objective(prediction[:, :8], target, errors, [8, 8],
                [metadata[e]["effect_weight_sum"] for e in elements],
                [metadata[e]["interaction_weight_sum"] for e in elements],
                prediction[:, 8:].reshape(2, 2, 2, 4), flags)[0]

        direct_loss, cached_loss = loss(direct_prediction), loss(cached_prediction)
        torch.testing.assert_close(cached_loss, direct_loss, rtol=2e-5, atol=1e-6)
        direct_loss.backward()
        cached_loss.backward()
        for expected, actual in ((model.activity[11].weight, head.weight),
                                 (model.activity[11].bias, head.bias)):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=3e-5, atol=3e-6)
        self.assertTrue(all(p.grad is None for name, p in model.named_parameters() if name not in HEAD_KEYS))
        torch.optim.AdamW(model.activity[11].parameters(), lr=1e-4, weight_decay=0.).step()
        torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.).step()
        torch.testing.assert_close(head.weight, model.activity[11].weight, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(head.bias, model.activity[11].bias, rtol=1e-5, atol=1e-6)
        head.copy_to_model(model)
        self.assertTrue(all(torch.equal(value, source[name]) for name, value in model.state_dict().items()
                            if name not in HEAD_KEYS))

    def test_two_by_two_stream_state_reload_and_resume(self):
        torch.manual_seed(74)
        model = DevelopmentMalinoisK562(0., "rc_mean").eval()
        initial = {name: value.clone() for name, value in model.state_dict().items()}
        buffer_names = {name for name, _ in model.named_buffers()}
        full_parameter_count = sum(p.numel() for p in model.parameters())
        generator = torch.Generator().manual_seed(641)
        all_fitting = {f"fit-{i}": synthetic_element(i, 12, generator) for i in range(8)}
        fitting = {e: subset(item, range(8)) for e, item in all_fitting.items()}
        probe = {e: subset(item, range(5)) for e, item in all_fitting.items()}
        unused = {e: subset(item, range(8, 12)) for e, item in all_fitting.items()}
        validation = {f"validation-{i}": synthetic_element(8 + i, 8, generator) for i in range(2)}
        work = Path.home() / "Library/Caches/coms-w4762-rescue" / ("test-restricted-integration-" + uuid4().hex)
        work.mkdir(parents=True)
        provenance = {"fixture": "synthetic-eight-loci", "orientation_policy": "rc_mean"}
        features = cached_fitting(fitting, model, work / "features.pt", provenance)
        loaded = cached_fitting(fitting, model, work / "features.pt", provenance)
        for element in fitting:
            self.assertTrue(torch.equal(features[element].parents, loaded[element].parents))
            self.assertTrue(torch.equal(features[element].mutants, loaded[element].mutants))
            self.assertTrue(torch.equal(features[element].measured, fitting[element].measured))
        self.assertTrue(all(torch.equal(value, initial[name]) for name, value in model.state_dict().items()))
        config = {"learning_rate": 1e-4, "weights": [.5, .5, .25], "temperature": .5,
                  "dropout_scale": 0., "weight_decay": 0.}
        protocol = {"training_seed": 4762, "steps": 1, "checks": [0, 1]}
        completed = []
        for scope in ("full", "readout"):
            for arm in ("activity", "aware"):
                destination = work / f"{scope}-{arm}"
                result = fit_trial(fitting, features, probe, unused, validation, initial,
                                   config, arm, scope, 0, protocol, destination, "cpu")
                self.assertEqual(result["total_steps"], 1)
                self.assertEqual(result["candidate_coverage"], 64)
                self.assertEqual(result["uniform_regression_visits_per_candidate"], 1)
                self.assertEqual(result["trainable_parameters"], 141 if scope == "readout" else full_parameter_count)
                self.assertEqual([row["step"] for row in result["history"]], [0, 1])
                self.assertNotIn("selection", result)  # Fixed endpoint, no checkpoint selection.
                state = torch.load(destination / "final.pt", map_location="cpu", weights_only=True)
                self.assertEqual(state.keys(), initial.keys())
                changed = {name for name in state if not torch.equal(state[name], initial[name])}
                self.assertTrue(changed)
                self.assertEqual(changed, set(result["changed_state_keys"]))
                self.assertTrue(all(torch.equal(state[name], initial[name]) for name in buffer_names))
                if scope == "readout":
                    self.assertLessEqual(changed, HEAD_KEYS)
                else:
                    self.assertTrue(changed - HEAD_KEYS)
                reloaded = DevelopmentMalinoisK562(0., "rc_mean")
                reloaded.load_state_dict(state)
                self.assertEqual(evaluate(reloaded, validation, list(validation), "cpu"),
                                 result["history"][-1]["reports"]["validation"])
                with patch("rescue.restricted_experiment.make_model", side_effect=AssertionError("Resume started a new fit")):
                    resumed = fit_trial(fitting, features, probe, unused, validation, initial,
                                        config, arm, scope, 0, protocol, destination, "cpu")
                self.assertEqual(resumed, result)
                completed.append(result)
        self.assertEqual(len({r["exposure_sha256"] for r in completed}), 1)
        self.assertEqual(len({r["reliable_pair_presentations"] for r in completed}), 1)
        self.assertTrue(all(r["initial_fitting_objective"]["loss"] > 0 for r in completed))
        print("RESTRICTED_INTEGRATION_ARTIFACTS", work, flush=True)

    def test_supplied_baseline_is_reused_without_recomputing(self):
        # Exercise the efficiency branch with an actual cached-head update;
        # expensive diagnostic inference is mocked and call counts audited.
        torch.manual_seed(712)
        model = DevelopmentMalinoisK562(0., "rc_mean").eval()
        initial = {name: value.clone() for name, value in model.state_dict().items()}
        generator = torch.Generator().manual_seed(14)
        fitting = {str(i): synthetic_element(i, 8, generator) for i in range(8)}
        features = {e: Element(torch.randn(2, 140, generator=generator),
                               torch.randn(8, 2, 140, generator=generator),
                               item.measured, item.errors, item.edits)
                    for e, item in fitting.items()}
        initial_reports = {"baseline_marker": "common-initializer"}
        baseline = {"reports": initial_reports,
                    "objectives": {"activity": {"loss": 1.}, "aware": {"loss": 2.}}}
        final_reports = {"validation": {"macro": {"interaction_spearman": None,
                                                  "top5_utility": 0., "activity_mae": 1.}}}
        work = Path.home() / "Library/Caches/coms-w4762-rescue" / ("test-restricted-baseline-" + uuid4().hex)
        work.mkdir(parents=True)
        config = {"learning_rate": 1e-4, "weights": [.5, .5, .25], "temperature": .5}
        protocol = {"training_seed": 4762, "steps": 1, "checks": [0, 1]}
        with patch("rescue.restricted_experiment.reports", return_value=final_reports) as report_mock, \
             patch("rescue.restricted_experiment.deterministic_objective", return_value={"loss": .5}) as objective_mock, \
             patch("rescue.restricted_experiment.evaluate", return_value={"final_marker": True}) as evaluate_mock:
            result = fit_trial(fitting, features, {}, {}, {}, initial, config, "aware", "readout",
                               0, protocol, work / "trial", "cpu", baseline)
        self.assertEqual(result["history"][0]["reports"], initial_reports)
        self.assertEqual(result["initial_fitting_objective"], baseline["objectives"]["aware"])
        self.assertEqual(result["final_fitting_objective"], {"loss": .5})
        self.assertEqual(report_mock.call_count, 1)
        self.assertEqual(objective_mock.call_count, 1)
        self.assertEqual(evaluate_mock.call_count, 1)
        self.assertEqual(result["candidate_coverage"], 64)
        self.assertTrue(set(result["changed_state_keys"]) <= HEAD_KEYS)


if __name__ == "__main__":
    unittest.main()
