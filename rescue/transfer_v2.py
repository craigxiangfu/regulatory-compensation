"""Isolated transfer trainer correcting finite-population loss sampling.

Eight uniform regression edits plus two uniform reliable pairs per locus.
Both arms see the same sequences, initialization, dropout, and tuning budget.
The earlier recorded experiment continues to use rescue.transfer unchanged.
"""

import argparse
import json
import time
from math import ceil
from pathlib import Path

import numpy as np
import torch

from .malinois import MalinoisK562
from .objective_v2 import population_metadata, population_objective, sample_pairs
from .pilot import cycle_batches, load_fold, predict_batch, sample_batch
from .prepare import digest
from .transfer import evaluate_run, keys, snapshot, validate


def augmented_batch(data, elements, indices, metadata, rng, device):
    pairs, flags = zip(*(sample_pairs(metadata[e], rng, 2) for e in elements))
    combined = [np.concatenate([ix, pair.ravel()]) for ix, pair in zip(indices, pairs)]
    codes, measured, errors = sample_batch(data, elements, combined, device)
    return codes, measured[:, :8], errors[:, :8], flags


def fit_trials(data, partition, arm, args, device, initial, directory, *, loss_function=population_objective):
    metadata = {e: population_metadata(data[e].measured, data[e].errors) for e in partition["train"]}
    counts = {e: m["candidate_count"] for e, m in metadata.items()}
    if len(counts) % 8 or min(counts.values()) < 8:
        raise ValueError("Expected batches of eight loci with at least eight edits each")
    rounds_per_sweep = ceil(max(counts.values()) / 8)
    steps_per_sweep = rounds_per_sweep * (len(counts) // 8)
    check_every = ceil(steps_per_sweep / 2)
    chosen, trials = {}, []
    for lr in (.00003, .0001):
        torch.manual_seed(args.seed)
        model = MalinoisK562().to(device)
        model.load_state_dict(initial)
        regression_rng = np.random.default_rng(args.seed)
        pair_rng = np.random.default_rng(args.seed + 509)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2)
        baseline = validate(model, data, partition["validation"], device)
        best_keys = keys(baseline)
        best_states = {k: snapshot(model) for k in best_keys}
        best_steps = {k: 0 for k in best_keys}
        best_reports = {k: baseline for k in best_keys}
        history = [{"step": 0, "candidate_sweeps": 0., "validation": baseline}]
        visited = {e: set() for e in counts}
        stale, pair_presentations, start = 0, 0, time.monotonic()
        batches = cycle_batches(counts, regression_rng, rounds_per_sweep * args.sweeps, 8, 8)
        for step, (elements, indices) in enumerate(batches, 1):
            model.train()
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()
            for e, ix in zip(elements, indices):
                visited[e].update(ix)
            codes, y, se, flags = augmented_batch(data, elements, indices, metadata, pair_rng, device)
            p = predict_batch(model, codes, shared_dropout=True)
            loss, parts = loss_function(p[:, :8], y, se,
                [counts[e] for e in elements], [metadata[e]["effect_weight_sum"] for e in elements],
                [metadata[e]["interaction_weight_sum"] for e in elements],
                p[:, 8:].reshape(len(elements), 2, 2, 4), flags, aware=arm == "aware")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite corrected transfer loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            pair_presentations += 2 * sum(flags)
            if step not in (50, 150) and step % check_every and step != args.sweeps * steps_per_sweep:
                continue
            validation = validate(model, data, partition["validation"], device)
            row = {"step": step, "candidate_sweeps": step / steps_per_sweep, "validation": validation,
                   "last_training_loss": float(loss.detach()),
                   "last_loss_components": {k: float(v.detach()) for k, v in parts.items()},
                   "last_preclip_gradient_norm": float(gradient_norm),
                   "reliable_pairs_presented": pair_presentations,
                   "learning_rate": optimizer.param_groups[0]["lr"]}
            history.append(row)
            updated = False
            for policy, key in keys(validation).items():
                if key > best_keys[policy]:
                    best_keys[policy] = key
                    best_states[policy], best_steps[policy], best_reports[policy] = snapshot(model), step, validation
                    updated = True
            stale = 0 if updated else stale + 1
            scheduler.step(validation["macro"]["activity_loss"])
            print(args.fold, args.seed, arm, lr, step, validation["macro"], flush=True)
            if step >= steps_per_sweep and stale >= 3:
                break
        assert all(len(visited[e]) == n for e, n in counts.items())
        for policy, key in best_keys.items():
            if policy not in chosen or key > chosen[policy]["key"]:
                chosen[policy] = {"key": key, "state": best_states[policy], "learning_rate": lr,
                                  "selected_step": best_steps[policy], "selected_validation": best_reports[policy]}
        trials.append({"learning_rate": lr, "history": history, "selected_steps": best_steps,
                       "total_steps": step, "candidate_coverage": sum(map(len, visited.values())),
                       "reliable_pairs_presented": pair_presentations,
                       "wall_seconds": time.monotonic() - start})
    selections = {}
    for policy, entry in chosen.items():
        with (directory / f"{arm}-{policy}.pt").open("xb") as f:
            torch.save(entry["state"], f)
        selections[policy] = {k: v for k, v in entry.items() if k != "state"}
    return {"trials": trials, "selection": selections,
            "training_loci_with_reliable_preferences": sum(len(m["pairs"]) > 0 for m in metadata.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "pretraining_directory", "run_directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=4762)
    parser.add_argument("--sweeps", type=int, default=4)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if args.sweeps < 1:
        parser.error("At least one complete candidate sweep is required")
    torch.set_num_threads(6)
    upstream = json.loads((args.pretraining_directory / "results.json").read_text())
    if not upstream["competence_gate_pass"]:
        raise ValueError("Upstream competence gate failed")
    checkpoint = args.pretraining_directory / upstream["selected_checkpoint"]
    assert digest(checkpoint, "sha256") == upstream["checkpoint_sha256"]
    split = json.loads(args.split.read_text())
    data, partition = load_fold(args.quartets, split, args.fold)
    args.run_directory.mkdir()
    settings = {"protocol": "clean-transfer-v2-population-sampling", "fold": args.fold,
                "training_seed": args.seed, "split_sha256": digest(args.split, "sha256"),
                "partitions": {name: len(elements) for name, elements in partition.items()},
                "quartets_sha256": split["quartets_sha256"], "initializer_sha256": upstream["checkpoint_sha256"],
                "upstream_dataset_sha256": upstream["protocol"]["dataset_sha256"],
                "max_sweeps_per_trial": args.sweeps, "learning_rate_trials": [.00003, .0001],
                "uniform_regression_edits_per_locus": 8, "uniform_reliable_pairs_per_locus": 2,
                "regression_weight_normalization": "full locus population; inverse inclusion probability",
                "preference_normalization": "uniform reliable pairs within locus; no-pair loci contribute zero",
                "pair_regression": "excluded to preserve uniform regression target",
                "matched_arm_inputs": True, "loci_per_batch": 8, "sequences_per_locus": 26,
                "primary_selection": "maximum validation top-five utility; activity loss breaks ties",
                "sensitivity_selection": "minimum validation activity loss", "zero_step_checkpoint": True,
                "batchnorm": "running statistics frozen; affine trainable", "dropout": "shared within locus",
                "aware_weights": [.5, .5, .25], "preference_temperature": .5,
                "utility_penalty": 1., "minimum_measured_gap": .25, "top_k": 5,
                "validation_checks": "50, 150, then half sweeps",
                "early_stopping": "3 checks without either criterion improving, after >=1 sweep",
                "interpretation": "Exploratory correction motivated by a training-only sampling audit",
                "source_sha256": {n: digest(Path(__file__).with_name(n), "sha256") for n in
                    ("transfer_v2.py", "objective_v2.py", "transfer.py", "objective.py", "malinois.py", "pilot.py")}}
    with (args.run_directory / "settings.json").open("x") as f:
        json.dump(settings, f, indent=2)
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("mps")
    training = {arm: fit_trials(data, partition, arm, args, device, initial, args.run_directory)
                for arm in ("activity", "aware")}
    with (args.run_directory / "training.json").open("x") as f:
        json.dump(training, f, indent=2, allow_nan=False)
    if not args.train_only:
        evaluate_run(args.run_directory, data, partition, split, device)


if __name__ == "__main__":
    main()
