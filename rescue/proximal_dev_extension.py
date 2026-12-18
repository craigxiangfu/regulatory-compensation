"""T1: Strictly development-only proximal-focused & wider-weight loss extension (folds 0 & 1).

Tests whether focusing interaction supervision exclusively on proximal edits (<=10 bp from the
focal variant, where clean Malinois v2 learns I_rho = 0.42) or increasing interaction/preference
loss weights (2x-10x, directly addressing the advisor's note "before tuning the other weights")
improves validation utility over the locked development baselines on folds 0 & 1 (seed 4762).

STRICT LOCK DISCIPLINE:
- Evaluates ONLY validation partitions of folds 0 and 1.
- ZERO outer-test scoring and ZERO reserved-element access.
- Does not mutate any historical archive or existing sealed bundle.
"""

from collections import defaultdict
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .mechanistic_v2 import load_dense_data, read_json, write_json
from .objective import contrasts, utility
from .objective_v2 import uncertainty_weights as heuristic_uncertainty_weights
from .objective_v3 import population_metadata_v3, sample_pairs_v3, sample_resolved_edits
from .pilot import cycle_batches, load_fold, predict_batch, sample_batch
from .transfer import keys, snapshot
from .transfer_v3 import build_model, cosine_lr, validate

# Extension arms: (name, mode, weights=(eff, int, pref))
EXTENSION_ARMS = [
    ("aware_prox10", "prox10", (0.5, 0.5, 0.25)),
    ("aware_strong2", "all", (0.5, 2.0, 1.0)),
    ("aware_strong5", "all", (0.5, 5.0, 2.0)),
    ("aware_prox10_strong2", "prox10", (0.5, 2.0, 1.0)),
    ("aware_resolved15_strong2", "resolved15", (0.5, 2.0, 1.0)),
]


def sample_subset_edits(indices_pool, rng, count=4):
    if len(indices_pool) == 0:
        return np.zeros(count, dtype=np.int64), False
    return indices_pool[rng.integers(len(indices_pool), size=count)], True


def run_single_dev_arm(data, partition, prox_indices_by_elem, mode, weights, initial, device, seed=4762, lrs=(3e-5, 1e-4)):
    metadata = {
        e: population_metadata_v3(data[e].measured, data[e].errors, tau=0.05)
        for e in partition["train"]
    }
    counts = {e: m["candidate_count"] for e, m in metadata.items()}
    rounds_per_sweep = ceil(max(counts.values()) / 8)
    steps_per_sweep = rounds_per_sweep * (len(counts) // 8)
    total_steps = steps_per_sweep  # 1 sweep, matching clean v2 dev study
    check_every = max(1, ceil(steps_per_sweep / 4))
    check_steps = {50, 150, total_steps} | set(range(check_every, total_steps + 1, check_every))

    w_eff, w_int, w_pref = weights
    temperature = 0.5
    gamma = 1.0

    chosen = {}
    for lr in lrs:
        torch.manual_seed(seed)
        model = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device)
        model.load_state_dict(initial)
        reg_rng = np.random.default_rng(seed)
        pair_rng = np.random.default_rng(seed + 509)
        sub_rng = np.random.default_rng(seed + 1019)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        baseline = validate(model, data, partition["validation"], device)
        best_keys = keys(baseline)
        best_steps = {k: 0 for k in best_keys}
        best_reports = {k: baseline for k in best_keys}

        batches = cycle_batches(counts, reg_rng, rounds_per_sweep, 8, 8)
        for step, (elements, indices) in enumerate(batches, 1):
            cur_lr = cosine_lr(lr, step, total_steps, min_ratio=0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            model.train().freeze_batchnorm_stats()

            pair_list, _, pair_flags = zip(*(
                sample_pairs_v3(metadata[e], pair_rng, 2, resolved_only=(mode == "resolved15"))
                for e in elements
            ))
            if mode == "prox10":
                sub_list, sub_flags = zip(*(sample_subset_edits(prox_indices_by_elem[e], sub_rng, 4) for e in elements))
                combined = [np.concatenate([ix, pair.ravel(), sub]) for ix, pair, sub in zip(indices, pair_list, sub_list)]
            elif mode == "resolved15":
                sub_list, sub_flags = zip(*(sample_resolved_edits(metadata[e], sub_rng, 4) for e in elements))
                combined = [np.concatenate([ix, pair.ravel(), sub]) for ix, pair, sub in zip(indices, pair_list, sub_list)]
            else:
                sub_flags = None
                combined = [np.concatenate([ix, pair.ravel()]) for ix, pair in zip(indices, pair_list)]

            codes, measured, errors = sample_batch(data, elements, combined, device)
            p = predict_batch(model, codes, shared_dropout=True)
            p_reg, y_reg, se_reg = p[:, :8], measured[:, :8], errors[:, :8]
            n_t = torch.as_tensor([counts[e] for e in elements], device=device, dtype=p.dtype)
            err = F.smooth_l1_loss(p_reg, y_reg, beta=0.5, reduction="none")
            activity_loss = ((err[:, 0, :2].mean(1) + n_t * err[:, :, 2:].mean((1, 2))) / (n_t + 1)).mean()

            p_delta, p_i = contrasts(p_reg)
            y_delta, y_i = contrasts(y_reg)
            ew, iw = heuristic_uncertainty_weights(se_reg)

            eff_den = torch.as_tensor([metadata[e]["heuristic_effect_weight_sum"] for e in elements], device=device, dtype=p.dtype)
            effect_loss = ((n_t / 8.0) * (ew * F.smooth_l1_loss(p_delta, y_delta, beta=0.25, reduction="none")).sum((1, 2)) / eff_den).mean()

            if mode in ("prox10", "resolved15"):
                _, sp_i = contrasts(p[:, 12:16])
                _, sy_i = contrasts(measured[:, 12:16])
                smask = torch.as_tensor(sub_flags, device=device, dtype=p.dtype)
                int_loss = (F.smooth_l1_loss(sp_i, sy_i, beta=0.25, reduction="none").mean(dim=1) * smask).mean()
            else:
                int_den = torch.as_tensor([metadata[e]["heuristic_interaction_weight_sum"] for e in elements], device=device, dtype=p.dtype)
                int_loss = ((n_t / 8.0) * (iw * F.smooth_l1_loss(p_i, y_i, beta=0.25, reduction="none")).sum(1) / int_den).mean()

            pair_p = p[:, 8:12].reshape(len(elements), 2, 2, 4)
            pair_scores = utility(pair_p, gamma)
            raw_pref = F.softplus(-(pair_scores[:, :, 0] - pair_scores[:, :, 1]) / temperature).mean(dim=1)
            pmask = torch.as_tensor(pair_flags, device=device, dtype=p.dtype)
            pref_loss = (raw_pref * pmask).mean()

            loss = activity_loss + w_eff * effect_loss + w_int * int_loss + w_pref * pref_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if step in check_steps:
                val = validate(model, data, partition["validation"], device)
                for policy, key in keys(val).items():
                    if key > best_keys[policy]:
                        best_keys[policy] = key
                        best_steps[policy] = step
                        best_reports[policy] = val

        for policy, key in best_keys.items():
            if policy not in chosen or key > chosen[policy]["key"]:
                chosen[policy] = {
                    "key": key,
                    "learning_rate": lr,
                    "selected_step": best_steps[policy],
                    "macro": best_reports[policy]["macro"],
                }
    return chosen


def main():
    project_root = Path(".").resolve()
    cache_dir = Path.home() / "Library/Caches/coms-w4762-rescue"
    out_dir = project_root / "results/mechanistic-and-extensions-2026-12-05"
    splits = read_json(project_root / "k562-splits.json")
    quartets = cache_dir / "dense-quartets.tsv.gz"
    v2_ckpt = cache_dir / "clean-pretrain-v2-2026-12-05/k562-epoch-26.pt"
    initial = torch.load(v2_ckpt, map_location="cpu", weights_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Compute exact proximal (<=10 bp) index pool matching load_fold ordering!
    elements_meta = load_dense_data(cache_dir, project_root / "k562-splits.json")
    data0, _ = load_fold(quartets, splits, 0)
    prox_indices_by_elem = {}
    for eid, item in data0.items():
        focal = elements_meta[eid]["focal_pos"]  # 1-based
        # item.edits has (position_0based, from_base, to_base)
        pos1 = np.array([int(p) + 1 for p, _, _ in item.edits], dtype=np.int64)
        prox_indices_by_elem[eid] = np.flatnonzero(np.abs(pos1 - focal) <= 10)
        assert len(prox_indices_by_elem[eid]) > 0, f"No proximal edits in {eid}"

    rows = []
    agg = {sel: {name: defaultdict(list) for name, _, _ in EXTENSION_ARMS} for sel in ("activity", "utility")}

    t_all = time.monotonic()
    for fold in (0, 1):
        data, partition = load_fold(quartets, splits, fold)
        for name, mode, weights in EXTENSION_ARMS:
            t0 = time.monotonic()
            res = run_single_dev_arm(data, partition, prox_indices_by_elem, mode, weights, initial, device)
            dt = time.monotonic() - t0
            for sel in ("activity", "utility"):
                m = res[sel]["macro"]
                rows.append({
                    "fold": fold,
                    "arm": name,
                    "mode": mode,
                    "weights": list(weights),
                    "selection": sel,
                    "lr": res[sel]["learning_rate"],
                    "step": res[sel]["selected_step"],
                    "activity_loss": m["activity_loss"],
                    "interaction_spearman": m["interaction_spearman"],
                    "top5_utility": m["top5_utility"],
                    "top5_restoration": m["top5_restoration"],
                    "top5_disturbance": m["top5_disturbance"],
                })
                for k in ("activity_loss", "interaction_spearman", "top5_utility", "top5_restoration", "top5_disturbance"):
                    agg[sel][name][k].append(m[k])
            print(
                f"[T1] fold={fold} arm={name:26s} ({dt:4.1f}s) | "
                f"act-sel: u={res['activity']['macro']['top5_utility']:+.3f} i_rho={res['activity']['macro']['interaction_spearman']:.3f} step={res['activity']['selected_step']} | "
                f"util-sel: u={res['utility']['macro']['top5_utility']:+.3f} i_rho={res['utility']['macro']['interaction_spearman']:.3f} step={res['utility']['selected_step']}",
                flush=True,
            )

    # Load existing locked dev study baselines for direct side-by-side comparison
    ref_dev = read_json(project_root / "results/clean-encoder-v2-2026-12-05/dev-loss-study.json")
    ref_util = defaultdict(lambda: defaultdict(list))
    for r in ref_dev["per_fold_selection"]:
        if r["selection"] == "utility":
            for k in ("activity_loss", "interaction_spearman", "top5_utility", "top5_restoration", "top5_disturbance"):
                ref_util[r["arm"]][k].append(r[k])

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "folds": [0, 1],
        "seed": 4762,
        "sweeps": 1,
        "lrs": [3e-5, 1e-4],
        "outer_test_evaluated": False,
        "reserved_evaluated": False,
        "elapsed_seconds": time.monotonic() - t_all,
        "reference_locked_dev_activity_selected": ref_dev["macro_activity_selected_validation"],
        "reference_locked_dev_utility_selected": {
            arm: {k: float(np.mean(vs)) for k, vs in d.items()} for arm, d in ref_util.items()
        },
        "extension_activity_selected": {
            name: {k: float(np.mean(vs)) for k, vs in d.items()} for name, d in agg["activity"].items()
        },
        "extension_utility_selected": {
            name: {k: float(np.mean(vs)) for k, vs in d.items()} for name, d in agg["utility"].items()
        },
        "per_fold_selection": rows,
    }
    write_json(out_dir / "proximal-and-weight-dev-study.json", report)

    print("\n=== T1 SUMMARY (FOLDS 0-1 VALIDATION ONLY, ZERO OUTER-TEST/RESERVED ACCESS) ===")
    for sel, ref_blk, ext_blk in (
        ("activity-selected", report["reference_locked_dev_activity_selected"], report["extension_activity_selected"]),
        ("utility-selected", report["reference_locked_dev_utility_selected"], report["extension_utility_selected"]),
    ):
        print(f"  -- {sel} --")
        for arm, m in list(ref_blk.items()) + list(ext_blk.items()):
            print(
                f"    {arm:26s}: act_loss={m['activity_loss']:.3f} I_rho={m['interaction_spearman']:.3f} "
                f"U={m['top5_utility']:+.3f} R={100*m['top5_restoration']:5.1f}% C={m['top5_disturbance']:.3f}"
            )


if __name__ == "__main__":
    main()
