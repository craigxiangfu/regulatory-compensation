"""Exact expectation, parity, and isolation tests for rescue.objective_v3."""

from itertools import combinations
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from rescue.objective import contrasts, utility
from rescue.objective_v2 import population_metadata, population_objective
from rescue.objective_v3 import (
    invvar_uncertainty_weights,
    population_metadata_v3,
    population_objective_v3,
    resolved_interaction_mask,
)


class ObjectiveV3Tests(unittest.TestCase):
    def _synthetic_locus(self, seed=17, n=12):
        g = torch.Generator().manual_seed(seed)
        # Shared parents with large positive gap (2.5 vs 0.2) + strong clear rescues vs bad edits
        parents = torch.tensor([2.5, 0.2]).expand(n, 2)
        edits = torch.zeros((n, 2))
        # First 3 edits: strong genuine rescues with large positive interaction & low SE
        edits[:3, 0] = 2.45
        edits[:3, 1] = 2.30
        # Next 3 edits: strong negative/damaging edits with low SE so pairs are conservatively resolved
        edits[3:min(6, n), 0] = 0.4
        edits[3:min(6, n), 1] = 0.2
        if n > 6:
            # Remaining edits: near-additive / noisy unresolved interactions
            edits[6:, 0] = 2.45 + torch.randn(n - 6, generator=g) * 0.05
            edits[6:, 1] = 0.15 + torch.randn(n - 6, generator=g) * 0.05
        measured = torch.cat([parents, edits], dim=1)
        se_p = torch.tensor([0.04, 0.04]).expand(n, 2)
        se_e = torch.full((n, 2), 0.04)
        if n > 6:
            se_e[6:] = torch.linspace(0.18, 0.45, n - 6).unsqueeze(1).expand(n - 6, 2)
        else:
            se_e = torch.linspace(0.03, 0.07, n).unsqueeze(1).expand(n, 2).clone()
        errors = torch.cat([se_p, se_e], dim=1)
        pred = measured + torch.randn((n, 4), generator=g) * 0.25
        pred[:, :2] = pred[0, :2]
        return pred, measured, errors

    def test_aware_mode_matches_objective_v2_exactly(self):
        pred, y, se = self._synthetic_locus(seed=1)
        m2 = population_metadata(y, se)
        m3 = population_metadata_v3(y, se)
        self.assertEqual(m2["candidate_count"], m3["candidate_count"])
        self.assertAlmostEqual(m2["effect_weight_sum"], m3["heuristic_effect_weight_sum"], places=6)
        self.assertAlmostEqual(m2["interaction_weight_sum"], m3["heuristic_interaction_weight_sum"], places=6)
        self.assertTrue(np.array_equal(m2["pairs"], m3["pairs"]))

        ix = torch.tensor([0, 2, 4, 6])
        pair_ix = torch.tensor(m2["pairs"][:2])
        p2 = pred.clone().requires_grad_(True)
        p3 = pred.clone().requires_grad_(True)
        l2, parts2 = population_objective(
            p2[ix][None], y[ix][None], se[ix][None],
            [m2["candidate_count"]], [m2["effect_weight_sum"]], [m2["interaction_weight_sum"]],
            p2[pair_ix][None], [True], aware=True,
        )
        l3, parts3 = population_objective_v3(
            p3[ix][None], y[ix][None], se[ix][None],
            [m3["candidate_count"]], [m3["heuristic_effect_weight_sum"]], [m3["heuristic_interaction_weight_sum"]],
            p3[pair_ix][None], np.ones((1, 2), dtype=np.float32), [True],
            arm="aware",
        )
        l2.backward()
        l3.backward()
        self.assertAlmostEqual(float(l2.detach()), float(l3.detach()), places=6)
        for k in parts2:
            self.assertAlmostEqual(float(parts2[k].detach()), float(parts3[k].detach()), places=6)
        self.assertLess(float((p2.grad - p3.grad).abs().max()), 1e-6)

    def test_invvar_minibatch_expectation_matches_exact_full_locus_loss_and_gradient(self):
        pred_base, y, se = self._synthetic_locus(seed=2, n=6)
        meta = population_metadata_v3(y, se, tau=0.05)
        self.assertGreater(len(meta["pairs"]), 0)

        def build_shared(p_par, p_mut):
            return torch.cat([p_par.expand(len(p_mut), 2), p_mut], dim=1)

        # Exact full-locus invvar loss and gradient with shared parent parameters
        par_full = pred_base[0, :2].clone().requires_grad_(True)
        mut_full = pred_base[:, 2:].clone().requires_grad_(True)
        p_full = build_shared(par_full, mut_full)
        err = F.smooth_l1_loss(p_full, y, beta=0.5, reduction="none")
        act = (err[0, :2].mean() + 6.0 * err[:, 2:].mean()) / 7.0
        p_d, p_i = contrasts(p_full[None])
        y_d, y_i = contrasts(y[None])
        ew, iw = invvar_uncertainty_weights(se[None], tau=0.05)
        eff = (ew * F.smooth_l1_loss(p_d, y_d, beta=0.25, reduction="none")).sum() / ew.sum()
        inter = (iw * F.smooth_l1_loss(p_i, y_i, beta=0.25, reduction="none")).sum() / iw.sum()
        pairs = meta["pairs"]
        pw = torch.tensor(meta["pair_invvar_weights"], dtype=pred_base.dtype)
        ps = utility(p_full[pairs][None], 1.0)[0]
        pref = (F.softplus(-(ps[:, 0] - ps[:, 1]) / 0.5) * pw).mean()
        full_loss = act + 0.5 * eff + 0.5 * inter + 0.25 * pref
        full_loss.backward()

        # Enumerate all C(6, 3) edit subsets and compare exact expected loss & gradients
        combos = list(combinations(range(6), 3))
        acc_loss = 0.0
        acc_par_grad = torch.zeros_like(par_full)
        acc_mut_grad = torch.zeros_like(mut_full)
        pair_t = torch.tensor(pairs)
        for sub in combos:
            sub_t = torch.tensor(sub)
            par_b = pred_base[0, :2].clone().requires_grad_(True)
            mut_b = pred_base[:, 2:].clone().requires_grad_(True)
            p_b = build_shared(par_b, mut_b)
            loss_b, _ = population_objective_v3(
                p_b[sub_t][None], y[sub_t][None], se[sub_t][None],
                [meta["candidate_count"]],
                [meta["invvar_effect_weight_sum"]],
                [meta["invvar_interaction_weight_sum"]],
                p_b[pair_t][None],
                meta["pair_invvar_weights"][None],
                [True],
                arm="aware_invvar",
                tau=0.05,
            )
            loss_b.backward()
            acc_loss += float(loss_b.detach()) / len(combos)
            acc_par_grad += par_b.grad / len(combos)
            acc_mut_grad += mut_b.grad / len(combos)

        self.assertAlmostEqual(acc_loss, float(full_loss.detach()), places=5)
        self.assertLess(float((acc_par_grad - par_full.grad).abs().max()), 1e-5)
        self.assertLess(float((acc_mut_grad - mut_full.grad).abs().max()), 1e-5)

    def test_resolved15_supervises_only_resolved_interactions_and_resolved_pairs(self):
        pred, y, se = self._synthetic_locus(seed=3, n=10)
        meta = population_metadata_v3(y, se)
        res_idx = meta["resolved_indices"]
        self.assertGreater(len(res_idx), 0)
        self.assertLess(len(res_idx), 10)
        res_mask = resolved_interaction_mask(y, se).numpy()
        self.assertTrue(np.array_equal(np.flatnonzero(res_mask), res_idx))
        for a, b in meta["resolved_pairs"]:
            self.assertTrue(res_mask[a] and res_mask[b])

        # Verify unresolved edit receives ZERO interaction gradient when not in resolved_predictions
        unres_idx = np.flatnonzero(~res_mask)
        p = pred.clone().requires_grad_(True)
        # Set activity & effect & preference weights to zero; keep ONLY interaction weight!
        loss, parts = population_objective_v3(
            p[unres_idx[:4]][None], y[unres_idx[:4]][None], se[unres_idx[:4]][None],
            [meta["candidate_count"]],
            [meta["heuristic_effect_weight_sum"]],
            [meta["heuristic_interaction_weight_sum"]],
            p[meta["resolved_pairs"][:2]][None],
            np.ones((1, 2), dtype=np.float32),
            [True],
            resolved_predictions=p[res_idx[:2]][None],
            resolved_measured=y[res_idx[:2]][None],
            has_resolved=[True],
            arm="aware_resolved15",
            weights=(0.0, 1.0, 0.0),
        )
        # Subtract activity loss so only interaction remains
        inter_only = parts["interaction"]
        inter_only.backward()
        # Unresolved mutant states (cols 2,3) MUST have strictly zero gradient!
        self.assertEqual(float(p.grad[unres_idx, 2:].abs().max()), 0.0)
        # Resolved mutant states included in batch MUST have nonzero gradient!
        self.assertGreater(float(p.grad[res_idx[:2], 2:].abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
