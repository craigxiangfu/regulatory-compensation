"""Unit tests for rescue.transfer_v3 clean transfer trainer."""

import unittest

import torch

from rescue.transfer_v3 import build_model, cosine_lr


class TransferV3Tests(unittest.TestCase):
    def test_rc_mean_zero_dropout_is_strictly_deterministic_and_rc_symmetric(self):
        torch.manual_seed(11)
        model = build_model(dropout_scale=0.0, orientation_policy="rc_mean")
        model.train().freeze_batchnorm_stats()
        codes = torch.randint(0, 4, (2, 4, 200), dtype=torch.uint8)
        out1 = model(codes, reverse=False)
        out2 = model(codes, reverse=False)
        out_rc = model(codes, reverse=True)
        self.assertLess(float((out1 - out2).detach().abs().max()), 1e-6)
        self.assertLess(float((out1 - out_rc).detach().abs().max()), 1e-5)

        # Verify eval() matches train().freeze_batchnorm_stats() identically (zero Jensen shift!)
        model.eval()
        with torch.inference_mode():
            out_eval = model(codes, reverse=False)
        self.assertLess(float((out1.detach() - out_eval).abs().max()), 1e-5)

    def test_cosine_lr_bounds(self):
        self.assertAlmostEqual(cosine_lr(1e-4, 1, 100, min_ratio=0.1), 1e-4, places=10)
        self.assertAlmostEqual(cosine_lr(1e-4, 100, 100, min_ratio=0.1), 1e-5, places=10)
        mid = cosine_lr(1e-4, 50, 99, min_ratio=0.1)
        self.assertAlmostEqual(mid, 5.5e-5, places=10)

    def test_zero_dropout_frozen_bn_slicing_matches_full_batch(self):
        torch.manual_seed(23)
        model = build_model(dropout_scale=0.0, orientation_policy="rc_mean")
        model.train().freeze_batchnorm_stats()
        full_codes = torch.randint(0, 4, (2, 16, 200), dtype=torch.uint8)
        out_full = model(full_codes)[:, :8]
        out_sliced = model(full_codes[:, :8])
        self.assertLess(float((out_full - out_sliced).detach().abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
