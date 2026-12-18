import unittest

import torch
from torch import nn

from rescue.development_model import DevelopmentMalinoisK562
from rescue.malinois import MalinoisK562
from rescue.objective import contrasts
from rescue.pilot import predict_batch


class DevelopmentModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_forward_is_exactly_compatible_with_clean_state_and_dropout(self):
        torch.manual_seed(841)
        original = MalinoisK562()
        developed = DevelopmentMalinoisK562(dropout_scale=1, orientation_policy="forward")
        developed.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(list(original.state_dict()), list(developed.state_dict()))
        codes = torch.randint(4, (2, 3, 200), dtype=torch.uint8)
        for training in (False, True):
            original.train(training)
            developed.train(training)
            for model in (original, developed):
                for layer in model.modules():
                    if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                        layer.eval()
            for shape in (codes, codes.flatten(0, 1)):
                torch.manual_seed(17)
                expected = original(shape)
                torch.manual_seed(17)
                actual = developed(shape)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_eval_average_matches_separate_forward_rc_and_orientation_symmetry(self):
        torch.manual_seed(842)
        original = MalinoisK562().eval()
        developed = DevelopmentMalinoisK562(orientation_policy="rc_mean").eval()
        developed.load_state_dict(original.state_dict(), strict=True)
        codes = torch.randint(4, (2, 3, 200), dtype=torch.uint8)
        for shape in (codes, codes.flatten(0, 1)):
            expected = (original(shape) + original(shape, reverse=True)) * 0.5
            actual = developed(shape)
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)
            torch.testing.assert_close(actual, developed(shape, reverse=True), atol=2e-7, rtol=1e-5)
            flags = torch.arange(shape.numel() // 200).reshape(shape.shape[:-1]) % 2 == 1
            torch.testing.assert_close(actual, developed(shape, reverse=flags), atol=2e-7, rtol=1e-5)

    def test_training_shares_dropout_across_orientations_and_identical_edits(self):
        torch.manual_seed(843)
        original = DevelopmentMalinoisK562().train().freeze_batchnorm_stats()
        developed = DevelopmentMalinoisK562(orientation_policy="rc_mean").train().freeze_batchnorm_stats()
        developed.load_state_dict(original.state_dict(), strict=True)
        codes = torch.randint(4, (2, 3, 200), dtype=torch.uint8)
        torch.manual_seed(23)
        forward = original(codes)
        torch.manual_seed(23)
        reverse = original(codes, reverse=True)
        torch.manual_seed(23)
        actual = developed(codes)
        torch.testing.assert_close(actual, (forward + reverse) * 0.5, atol=2e-7, rtol=1e-5)
        identical = codes[:, :1].expand(-1, 8, -1)
        predictions = predict_batch(developed, identical, shared_dropout=True)
        effects, interaction = contrasts(predictions)
        torch.testing.assert_close(effects, torch.zeros_like(effects), atol=1e-7, rtol=0)
        torch.testing.assert_close(interaction, torch.zeros_like(interaction), atol=1e-7, rtol=0)

    def test_zero_dropout_is_deterministic_and_bn_statistics_stay_frozen(self):
        model = DevelopmentMalinoisK562(dropout_scale=0, orientation_policy="rc_mean")
        model.train().freeze_batchnorm_stats()
        before = {k: v.clone() for k, v in model.state_dict().items()
                  if "running_" in k or "num_batches_tracked" in k}
        codes = torch.randint(4, (2, 3, 200), dtype=torch.uint8)
        torch.manual_seed(24)
        first = model(codes)
        torch.manual_seed(25)
        second = model(codes)
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        for key, value in before.items():
            torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                self.assertTrue(layer.weight.requires_grad)
                self.assertTrue(layer.bias.requires_grad)
        for scale in (-1, float("nan"), 2):
            with self.assertRaises(ValueError):
                DevelopmentMalinoisK562(dropout_scale=scale)
        with self.assertRaises(ValueError):
            DevelopmentMalinoisK562(orientation_policy="unsupported")


if __name__ == "__main__":
    unittest.main()
