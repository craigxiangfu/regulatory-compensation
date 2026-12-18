import unittest

import torch
from torch.nn import functional as F

from rescue.development_model import DevelopmentMalinoisK562
from rescue.restricted_features import FeatureReadout, extract_features, freeze_for_readout


class RestrictedFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_model(self):
        torch.manual_seed(278)
        return freeze_for_readout(DevelopmentMalinoisK562(dropout_scale=0, orientation_policy="rc_mean"))

    def test_cached_predictions_gradients_and_parameter_copy_match_direct_model(self):
        model = self.make_model()
        codes = torch.randint(4, (2, 3, 200), dtype=torch.uint8)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with torch.inference_mode():
            features = extract_features(model, codes, batch_size=2)
        freeze_for_readout(model)
        head = FeatureReadout.from_model(model)
        self.assertEqual(tuple(features.shape), (2, 3, 140))
        self.assertFalse(features.requires_grad)
        self.assertFalse(torch.is_inference(features))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 141)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 141)
        self.assertEqual([name for name, p in model.named_parameters() if p.requires_grad],
                         ["activity.11.weight", "activity.11.bias"])
        direct, cached = model(codes), head(features)
        torch.testing.assert_close(cached, direct, atol=2e-7, rtol=1e-5)
        target = torch.tensor([[.4, -.3, .1], [.6, .2, -.5]])
        direct_loss = F.smooth_l1_loss(direct, target, beta=.5)
        cached_loss = F.smooth_l1_loss(cached, target, beta=.5)
        direct_loss.backward()
        cached_loss.backward()
        torch.testing.assert_close(cached_loss, direct_loss, atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(head.weight.grad, model.activity[11].weight.grad, atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(head.bias.grad, model.activity[11].bias.grad, atol=2e-7, rtol=1e-5)
        frozen_before = {name: value.clone() for name, value in model.state_dict().items()
                         if not name.startswith("activity.11.")}
        with torch.no_grad():
            head.weight.add_(.05)
            head.bias.sub_(.02)
        head.copy_to_model(model)
        torch.testing.assert_close(head(features), model(codes), atol=2e-7, rtol=1e-5)
        for name, value in frozen_before.items():
            torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)

    def test_full_reporter_rc_symmetry_chunking_and_hook_cleanup(self):
        model = self.make_model()
        codes = torch.randint(4, (2, 3, 200), dtype=torch.uint8)
        before_hooks = len(model.activity[11]._forward_pre_hooks)
        forward = extract_features(model, codes, batch_size=2)
        reverse = extract_features(model, codes, batch_size=6, reverse=True)
        mixed = extract_features(model, codes, batch_size=3,
                                 reverse=torch.tensor([[False, True, True], [True, False, True]]))
        flattened = extract_features(model, codes.flatten(0, 1), batch_size=4).reshape_as(forward)
        for result in (reverse, mixed, flattened):
            torch.testing.assert_close(result, forward, atol=2e-7, rtol=1e-5)
        self.assertEqual(len(model.activity[11]._forward_pre_hooks), before_hooks)
        self.assertFalse(model.training)
        # A failed model call must also release this helper's temporary hook.
        invalid = codes.clone()
        invalid[..., 0] = 5
        with self.assertRaises(RuntimeError):
            extract_features(model, invalid)
        self.assertEqual(len(model.activity[11]._forward_pre_hooks), before_hooks)

    def test_active_training_mode_is_rejected(self):
        model = self.make_model().train()
        with self.assertRaises(ValueError):
            extract_features(model, torch.zeros(2, 200, dtype=torch.uint8))


if __name__ == "__main__":
    unittest.main()
