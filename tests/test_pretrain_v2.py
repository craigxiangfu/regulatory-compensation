"""Tests for multi-task Malinois v2 pretraining, K562 branch extraction, and NearIndex dynamic width."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from rescue.malinois import MalinoisK562
from rescue.pretrain_v2 import MalinoisMultiTask, dropout_jensen_diagnostic, masked_l1_kl_loss
from rescue.upstream_data import NearIndex


class PretrainV2Tests(unittest.TestCase):
    def test_extracted_k562_branch_matches_multitask_branch_zero(self):
        torch.manual_seed(123)
        mt = MalinoisMultiTask(n_outputs=3).eval()
        k562 = MalinoisK562(profile="published").eval()
        k562.load_state_dict(mt.extract_k562_state_dict())
        codes = torch.randint(0, 4, (8, 200), dtype=torch.uint8)
        with torch.inference_mode():
            for reverse in (False, True):
                expected = mt(codes, reverse=reverse)[:, 0]
                actual = k562(codes, reverse=reverse)
                self.assertLess(float((expected - actual).abs().max()), 1e-5)

    def test_masked_l1_kl_matches_exact_boda2_and_handles_missing_aux(self):
        torch.manual_seed(7)
        preds = torch.randn(6, 3, requires_grad=True)
        targets = torch.randn(6, 3)
        valid_all = torch.ones(6, 3, dtype=torch.bool)
        loss, l1_v, kl_v = masked_l1_kl_loss(preds, targets, valid_all, alpha=1.0, beta=5.0)
        p_lp = preds - torch.logsumexp(preds, dim=-1, keepdim=True)
        t_lp = targets - torch.logsumexp(targets, dim=-1, keepdim=True)
        ref_l1 = F.l1_loss(preds, targets)
        ref_kl = F.kl_div(p_lp, t_lp, reduction="batchmean", log_target=True) / preds.shape[-1]
        ref = (ref_l1 + 5.0 * ref_kl) / 6.0
        self.assertAlmostEqual(float(loss.detach()), float(ref.detach()), places=6)
        self.assertAlmostEqual(l1_v, float(ref_l1.detach()), places=6)
        self.assertAlmostEqual(kl_v, float(ref_kl.detach()), places=6)

        # Now mask one auxiliary cell with NaN and verify finite loss & gradients
        targets_nan = targets.clone()
        targets_nan[2, 1] = float("nan")
        valid_partial = valid_all.clone()
        valid_partial[2, 1] = False
        preds2 = preds.detach().clone().requires_grad_(True)
        loss2, _, _ = masked_l1_kl_loss(preds2, targets_nan, valid_partial, alpha=1.0, beta=5.0)
        loss2.backward()
        self.assertTrue(torch.isfinite(loss2))
        self.assertTrue(torch.isfinite(preds2.grad).all())

    def test_jensen_diagnostic_finite(self):
        torch.manual_seed(9)
        mt = MalinoisMultiTask(n_outputs=3)
        probe = torch.randint(0, 4, (16, 200), dtype=torch.uint8)
        diag = dropout_jensen_diagnostic(mt, probe, torch.device("cpu"), draws=4)
        for key in ("eval_mean", "train_dropout_mean", "mean_jensen_shift", "expected_contrast_rms_ratio"):
            self.assertTrue(np.isfinite(diag[key]), key)

    def test_near_index_handles_target_longer_than_200bp(self):
        rng = np.random.default_rng(42)
        bases = np.array(list("ACGT"))
        long_target = "".join(rng.choice(bases, 212))
        idx = NearIndex([long_target])
        query = np.array([["ACGT".index(b) for b in long_target[:200]]], dtype=np.uint8)
        found, _ = idx.search(query)
        self.assertTrue(bool(found[0]))


if __name__ == "__main__":
    unittest.main()
