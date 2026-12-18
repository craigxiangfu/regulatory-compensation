"""Clean v3 downstream transfer trainer built on the multi-task Malinois v2 encoder.

Supports all four matched supervision arms (via rescue.objective_v3):
- ``activity``: population-normalized activity smooth-L1 only.
- ``aware``: heuristic SE-weighted effect/interaction + uniform reliable pairs (exact v2).
- ``aware_invvar``: true stabilized inverse measurement variance weighting (1 / (sigma^2 + tau^2))
  on effect, interaction (four-state variance), and preference pairs (edited-state variance).
- ``aware_resolved15``: interaction loss trained exclusively on the ~15.3% of training quartets
  with statistically resolved interactions (|I| > z_0.975 * four_se), and preference loss trained
  exclusively on reliable pairs where both edits have resolved interactions.

Key design fixes over transfer_v2.py:
- Uses DevelopmentMalinoisK562(dropout_scale=0.0, orientation_policy="rc_mean"), eliminating
  pre-ReLU Dropout Jensen shift and stochastic contrast noise while matching RC-mean inference.
- Replaces activity-loss-only ReduceLROnPlateau + asymmetric early stopping with a matched
  cosine learning-rate schedule and equal fixed update exposure across all arms.
- Saves locked validation predictions for both activity-selected (primary) and utility-selected
  (sensitivity) checkpoints so nested nomination-weight selection (Component 1) runs strictly
  on validation partitions before outer-test scoring.
"""

import argparse
from datetime import datetime, timezone
import json
from math import ceil, cos, pi
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .audit_results import correlation, quantities
from .development_model import DevelopmentMalinoisK562
from .objective import reliable_gap, utility
from .objective_v3 import (
    VALID_ARMS,
    population_metadata_v3,
    population_objective_v3,
    sample_pairs_v3,
    sample_resolved_edits,
)
from .pilot import (
    GAMMA,
    MIN_GAP,
    TOP_K,
    cycle_batches,
    evaluate,
    load_fold,
    nominate_element,
    predict_batch,
    sample_batch,
    summarize,
)
from .prepare import digest
from .transfer import keys, snapshot


def build_model(dropout_scale=0.0, orientation_policy="rc_mean"):
    return DevelopmentMalinoisK562(dropout_scale=dropout_scale, orientation_policy=orientation_policy)


def augmented_batch_v3(data, elements, indices, metadata, pair_rng, res_rng, device, *, arm="aware"):
    """Assemble matched minibatch with identical RNG draws across all arms.

    With dropout_scale=0.0 and frozen BatchNorm statistics, unused candidates have zero effect on
    other sequences' activations or gradients; slicing unused tail candidates for activity/aware
    preserves exact mathematical equivalence while accelerating MPS throughput.
    """
    resolved_pairs = arm == "aware_resolved15"
    pair_list, pw_list, pair_flags = zip(*(
        sample_pairs_v3(metadata[e], pair_rng, 2, resolved_only=resolved_pairs)
        for e in elements
    ))
    res_list, res_flags = zip(*(
        sample_resolved_edits(metadata[e], res_rng, 4)
        for e in elements
    ))
    if arm == "activity":
        combined = [np.asarray(ix, dtype=np.int64) for ix in indices]
    elif arm in ("aware", "aware_invvar"):
        combined = [np.concatenate([ix, pair.ravel()]) for ix, pair in zip(indices, pair_list)]
    else:
        combined = [
            np.concatenate([ix, pair.ravel(), res])
            for ix, pair, res in zip(indices, pair_list, res_list)
        ]
    codes, measured, errors = sample_batch(data, elements, combined, device)
    ry = measured[:, 12:16] if arm == "aware_resolved15" else None
    return (
        codes,
        measured[:, :8],
        errors[:, :8],
        np.asarray(pw_list, dtype=np.float32),
        pair_flags,
        ry,
        res_flags,
    )


@torch.inference_mode()
def validate(model, data, elements, device):
    """Evaluate validation loci in eval mode using the model's exact orientation policy."""
    model.eval()
    rows = []
    for e in elements:
        item = data[e]
        pred, _, top = nominate_element(model, item.parents, item.mutants, device)
        target = item.measured
        p, y = quantities(pred.numpy()), quantities(target.numpy())
        row = {
            "element": e,
            "activity_loss": float(F.smooth_l1_loss(
                torch.from_numpy(p["activity"]), torch.from_numpy(y["activity"]), beta=0.5,
            )),
            "activity_mae": float(np.abs(p["activity"] - y["activity"]).mean()),
            "high_effect_spearman": correlation(p["high_effect"], y["high_effect"]),
            "low_effect_spearman": correlation(p["low_effect"], y["low_effect"]),
            "interaction_spearman": correlation(p["interaction"], y["interaction"]),
            "interaction_mae": float(np.abs(p["interaction"] - y["interaction"]).mean()),
            "predicted_gap": float(pred[0, 0] - pred[0, 1]),
            "measured_gap": float(target[0, 0] - target[0, 1]),
        }
        if reliable_gap(target[0], item.errors[0], MIN_GAP):
            chosen = target[top]
            row["top5_utility"] = float(utility(chosen, GAMMA).mean())
            gap = float(target[0, 0] - target[0, 1])
            row["top5_restoration"] = float(1.0 - (chosen[:, 3] - target[0, 0]).abs().mean() / gap)
            row["top5_disturbance"] = float((chosen[:, 2] - target[0, 0]).abs().mean())
        rows.append(row)
    eligible = [r for r in rows if "top5_utility" in r]
    if not eligible:
        raise ValueError("No validation loci support utility selection")
    means = {
        key: float(np.mean([r[key] for r in rows if r.get(key) is not None]))
        for key in rows[0]
        if key != "element" and any(r.get(key) is not None for r in rows)
    }
    for key in ("top5_utility", "top5_restoration", "top5_disturbance"):
        means[key] = float(np.mean([r[key] for r in eligible]))
    return {"macro": means, "eligible_loci": len(eligible), "per_element": rows}


def cosine_lr(base_lr, step, total_steps, min_ratio=0.1):
    if total_steps <= 1:
        return base_lr
    progress = min(max((step - 1) / (total_steps - 1), 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + cos(pi * progress)))


def fit_trials(data, partition, arm, args, device, initial, directory):
    metadata = {
        e: population_metadata_v3(data[e].measured, data[e].errors, tau=args.tau)
        for e in partition["train"]
    }
    counts = {e: m["candidate_count"] for e, m in metadata.items()}
    if len(counts) % 8 or min(counts.values()) < 8:
        raise ValueError("Expected batches of eight loci with at least eight edits each")
    rounds_per_sweep = ceil(max(counts.values()) / 8)
    steps_per_sweep = rounds_per_sweep * (len(counts) // 8)
    total_steps = args.sweeps * steps_per_sweep
    check_every = max(1, ceil(steps_per_sweep / 4))
    check_steps = {50, 150, total_steps} | set(range(check_every, total_steps + 1, check_every))
    use_invvar = arm == "aware_invvar"
    use_res_pairs = arm == "aware_resolved15"

    chosen, trials = {}, []
    for lr in args.lrs:
        torch.manual_seed(args.seed)
        model = build_model(args.dropout_scale, args.orientation_policy).to(device)
        model.load_state_dict(initial)
        initial_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
        regression_rng = np.random.default_rng(args.seed)
        pair_rng = np.random.default_rng(args.seed + 509)
        res_rng = np.random.default_rng(args.seed + 1019)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

        baseline = validate(model, data, partition["validation"], device)
        best_keys = keys(baseline)
        best_states = {k: snapshot(model) for k in best_keys}
        best_steps = {k: 0 for k in best_keys}
        best_reports = {k: baseline for k in best_keys}
        history = [{"step": 0, "candidate_sweeps": 0.0, "validation": baseline}]

        visited = {e: set() for e in counts}
        pair_presentations = 0
        start = time.monotonic()
        batches = cycle_batches(counts, regression_rng, rounds_per_sweep * args.sweeps, 8, 8)
        for step, (elements, indices) in enumerate(batches, 1):
            cur_lr = cosine_lr(lr, step, total_steps, min_ratio=0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            model.train().freeze_batchnorm_stats()
            for e, ix in zip(elements, indices):
                visited[e].update(ix)
            codes, y, se, pw, pflags, ry, rflags = augmented_batch_v3(
                data, elements, indices, metadata, pair_rng, res_rng, device,
                arm=arm,
            )
            p = predict_batch(model, codes, shared_dropout=True)
            eff_key = "invvar_effect_weight_sum" if use_invvar else "heuristic_effect_weight_sum"
            int_key = "invvar_interaction_weight_sum" if use_invvar else "heuristic_interaction_weight_sum"
            pair_p = p[:, 8:12].reshape(len(elements), 2, 2, 4) if arm != "activity" else None
            res_p = p[:, 12:16] if arm == "aware_resolved15" else None
            loss, parts = population_objective_v3(
                p[:, :8], y, se,
                [counts[e] for e in elements],
                [metadata[e][eff_key] for e in elements],
                [metadata[e][int_key] for e in elements],
                pair_p,
                pw,
                pflags,
                resolved_predictions=res_p,
                resolved_measured=ry,
                has_resolved=rflags,
                arm=arm,
                weights=tuple(args.aware_weights),
                temperature=args.temperature,
                tau=args.tau,
            )
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite transfer_v3 loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            pair_presentations += 2 * sum(pflags)

            if step not in check_steps:
                continue
            validation = validate(model, data, partition["validation"], device)
            row = {
                "step": step,
                "candidate_sweeps": step / steps_per_sweep,
                "validation": validation,
                "last_training_loss": float(loss.detach()),
                "last_loss_components": {k: float(v.detach()) for k, v in parts.items()},
                "last_preclip_gradient_norm": float(grad_norm),
                "reliable_pairs_presented": pair_presentations,
                "learning_rate": cur_lr,
            }
            history.append(row)
            for policy, key in keys(validation).items():
                if key > best_keys[policy]:
                    best_keys[policy] = key
                    best_states[policy] = snapshot(model)
                    best_steps[policy] = step
                    best_reports[policy] = validation
            print(
                f"fold={args.fold} seed={args.seed} arm={arm} lr={lr:.1e} step={step}/{total_steps} "
                f"act_loss={validation['macro']['activity_loss']:.4f} "
                f"hi_rho={validation['macro']['high_effect_spearman']:.4f} "
                f"i_rho={validation['macro']['interaction_spearman']:.4f} "
                f"u={validation['macro']['top5_utility']:+.4f}",
                flush=True,
            )

        assert all(len(visited[e]) == n for e, n in counts.items())
        assert all(torch.equal(initial_buffers[k], v) for k, v in model.named_buffers())
        for policy, key in best_keys.items():
            if policy not in chosen or key > chosen[policy]["key"]:
                chosen[policy] = {
                    "key": key,
                    "state": best_states[policy],
                    "learning_rate": lr,
                    "selected_step": best_steps[policy],
                    "selected_validation": best_reports[policy],
                }
        trials.append({
            "learning_rate": lr,
            "history": history,
            "selected_steps": best_steps,
            "total_steps": total_steps,
            "candidate_coverage": sum(map(len, visited.values())),
            "reliable_pairs_presented": pair_presentations,
            "frozen_buffers_verified": True,
            "wall_seconds": time.monotonic() - start,
        })

    selections = {}
    for policy, entry in chosen.items():
        path = directory / f"{arm}-{policy}.pt"
        with path.open("xb") as f:
            torch.save(entry["state"], f)
        # Save locked validation predictions immediately (strictly validation partition, zero test access!)
        val_pred_path = directory / f"{arm}-{policy}-val-predictions.tsv.gz"
        val_model = build_model(args.dropout_scale, args.orientation_policy).to(device)
        val_model.load_state_dict(entry["state"])
        val_model.eval()
        evaluate(val_model, data, partition["validation"], device, val_pred_path)
        selections[policy] = {
            **{k: v for k, v in entry.items() if k != "state"},
            "checkpoint_sha256": digest(path, "sha256"),
            "val_predictions_sha256": digest(val_pred_path, "sha256"),
        }
    return {
        "trials": trials,
        "selection": selections,
        "training_loci_with_reliable_preferences": sum(
            len(m["resolved_pairs" if use_res_pairs else "pairs"]) > 0 for m in metadata.values()
        ),
        "training_loci_with_resolved_interactions": sum(m["resolved_count"] > 0 for m in metadata.values()),
    }


def evaluate_run(directory, data, partition, split, device):
    """Score locked checkpoints on the outer test fold for both selection policies."""
    settings = json.loads((directory / "settings.json").read_text())
    training = json.loads((directory / "training.json").read_text())
    dropout_scale = settings["dropout_scale"]
    orientation_policy = settings["orientation_policy"]
    arms = tuple(settings["arms"])

    for selection in ("utility", "activity"):
        destination = directory if selection == "utility" else directory / "activity-selection"
        if selection != "utility":
            destination.mkdir(exist_ok=True)
            with (destination / "settings.json").open("w") as f:
                json.dump(settings, f, indent=2)
        results = {}
        for arm in arms:
            ckpt = directory / f"{arm}-{selection}.pt"
            assert digest(ckpt, "sha256") == training[arm]["selection"][selection]["checkpoint_sha256"]
            model = build_model(dropout_scale, orientation_policy).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.eval()
            results[arm] = evaluate(model, data, partition["test"], device, destination / f"{arm}-predictions.tsv.gz")
        # Summary dict compatible with rescue.aggregate (uses activity vs aware if both present)
        pair_results = {k: results[k] for k in ("activity", "aware") if k in results}
        summary = summarize(pair_results, split["groups"]) if len(pair_results) == 2 else {}
        report = {
            "settings": settings,
            "training": training,
            "per_element": results,
            "checkpoint_selection": selection,
            "summary": summary,
        }
        with (destination / "results.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(f"TEST fold={settings['fold']} seed={settings['training_seed']} sel={selection} arms={arms}", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "pretraining_directory", "run_directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=4762)
    parser.add_argument("--arms", nargs="+", choices=VALID_ARMS, default=["activity", "aware"])
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--lrs", type=float, nargs="+", default=[3e-5, 1e-4])
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout-scale", type=float, default=0.0)
    parser.add_argument("--orientation-policy", choices=("forward", "rc_mean"), default="rc_mean")
    parser.add_argument("--aware-weights", type=float, nargs=3, default=[0.5, 0.5, 0.25])
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(6)
    device = torch.device(args.device)
    split = json.loads(args.split.read_text())
    data, partition = load_fold(args.quartets, split, args.fold)

    if args.eval_only:
        evaluate_run(args.run_directory, data, partition, split, device)
        return

    upstream = json.loads((args.pretraining_directory / "results.json").read_text())
    if not upstream["competence_gate_pass"]:
        raise ValueError("Upstream competence gate failed")
    checkpoint = args.pretraining_directory / upstream["selected_checkpoint"]
    assert digest(checkpoint, "sha256") == upstream["checkpoint_sha256"]

    args.run_directory.mkdir(parents=True, exist_ok=False)
    settings = {
        "protocol": "clean-transfer-v3-multitask-encoder-rc-mean",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fold": args.fold,
        "training_seed": args.seed,
        "arms": list(args.arms),
        "split_sha256": digest(args.split, "sha256"),
        "partitions": {name: len(elements) for name, elements in partition.items()},
        "quartets_sha256": split["quartets_sha256"],
        "initializer_checkpoint": str(checkpoint),
        "initializer_sha256": upstream["checkpoint_sha256"],
        "upstream_dataset_sha256": upstream["protocol"]["dataset_sha256"],
        "sweeps_per_trial": args.sweeps,
        "learning_rate_trials": list(args.lrs),
        "lr_schedule": "matched_cosine_decay_to_10pct_no_early_stopping",
        "weight_decay": args.weight_decay,
        "dropout_scale": args.dropout_scale,
        "orientation_policy": args.orientation_policy,
        "uniform_regression_edits_per_locus": 8,
        "uniform_reliable_pairs_per_locus": 2,
        "uniform_resolved_edits_per_locus": 4,
        "matched_arm_inputs": True,
        "loci_per_batch": 8,
        "sequences_per_locus": 34,
        "primary_selection": "maximum validation top-five utility; activity loss breaks ties",
        "sensitivity_selection": "minimum validation smooth-L1 activity loss",
        "zero_step_checkpoint": True,
        "batchnorm": "running statistics frozen; affine trainable",
        "aware_weights": list(args.aware_weights),
        "preference_temperature": args.temperature,
        "invvar_tau": args.tau,
        "utility_penalty": GAMMA,
        "minimum_measured_gap": MIN_GAP,
        "top_k": TOP_K,
        "interpretation": "Exploratory follow-up using decontaminated multi-task Malinois v2 encoder on previously examined outer K562 folds",
        "source_sha256": {
            n: digest(Path(__file__).with_name(n), "sha256")
            for n in ("transfer_v3.py", "objective_v3.py", "development_model.py",
                      "objective_v2.py", "objective.py", "malinois.py", "pilot.py", "pretrain_v2.py")
        },
    }
    with (args.run_directory / "settings.json").open("x") as f:
        json.dump(settings, f, indent=2)
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    training = {
        arm: fit_trials(data, partition, arm, args, device, initial, args.run_directory)
        for arm in args.arms
    }
    with (args.run_directory / "training.json").open("x") as f:
        json.dump(training, f, indent=2, allow_nan=False)
    if not args.train_only:
        evaluate_run(args.run_directory, data, partition, split, device)


if __name__ == "__main__":
    main()
