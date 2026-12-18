"""Paired task fine-tuning from the same uncontaminated upstream checkpoint.

Two learning rates per arm, selected inside each outer fold. The primary
checkpoint rule uses preservation-penalized measured utility at predicted top
five edits. Activity selection is retained as a separate sensitivity analysis.
"""

import argparse
import json
import time
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .audit_results import correlation, quantities
from .malinois import MalinoisK562
from .objective import objective, reliable_gap, utility
from .pilot import (GAMMA, MIN_GAP, TOP_K, cycle_batches, evaluate, load_fold,
                    nominate_element, predict_batch, sample_batch, summarize)
from .prepare import digest


@torch.inference_mode()
def validate(model, data, elements, device):
    rows = []
    for e in elements:
        item = data[e]
        pred, _, top = nominate_element(model, item.parents, item.mutants, device)
        target = item.measured
        p, y = quantities(pred.numpy()), quantities(target.numpy())
        row = {"element": e,
               "activity_loss": float(F.smooth_l1_loss(torch.from_numpy(p["activity"]),
                                                       torch.from_numpy(y["activity"]), beta=.5)),
               "high_effect_spearman": correlation(p["high_effect"], y["high_effect"]),
               "low_effect_spearman": correlation(p["low_effect"], y["low_effect"]),
               "interaction_spearman": correlation(p["interaction"], y["interaction"]),
               "predicted_gap": float(pred[0, 0] - pred[0, 1]),
               "measured_gap": float(target[0, 0] - target[0, 1])}
        if reliable_gap(target[0], item.errors[0], MIN_GAP):
            chosen = target[top]
            row["top5_utility"] = float(utility(chosen, GAMMA).mean())
            gap = float(target[0, 0] - target[0, 1])
            row["top5_restoration"] = float(1 - (chosen[:, 3] - target[0, 0]).abs().mean() / gap)
            row["top5_disturbance"] = float((chosen[:, 2] - target[0, 0]).abs().mean())
        rows.append(row)
    eligible = [r for r in rows if "top5_utility" in r]
    if not eligible:
        raise ValueError("No validation loci support the frozen utility selection rule")
    means = {key: float(np.mean([r[key] for r in rows if r.get(key) is not None]))
             for key in rows[0] if key != "element" and any(r.get(key) is not None for r in rows)}
    for key in ("top5_utility", "top5_restoration", "top5_disturbance"):
        means[key] = float(np.mean([r[key] for r in eligible]))
    return {"macro": means, "eligible_loci": len(eligible), "per_element": rows}


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def keys(report):
    m = report["macro"]
    return {"utility": (m["top5_utility"], -m["activity_loss"]),
            "activity": (-m["activity_loss"],)}


def fit_trials(data, partition, arm, args, device, initial, directory):
    chosen = {}
    trial_reports = []
    counts = {e: len(data[e].edits) for e in partition["train"]}
    rounds_per_sweep = ceil(max(counts.values()) / 8)
    steps_per_sweep = rounds_per_sweep * ceil(len(counts) / 8)
    check_every = ceil(steps_per_sweep / 2)
    for lr in (.00003, .0001):
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = MalinoisK562().to(device)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2)
        baseline = validate(model, data, partition["validation"], device)
        best_keys = keys(baseline)
        best_states = {selection: snapshot(model) for selection in best_keys}
        best_steps = {selection: 0 for selection in best_keys}
        best_reports = {selection: baseline for selection in best_keys}
        history = [{"step": 0, "candidate_sweeps": 0., "validation": baseline}]
        stale, visited = 0, {e: set() for e in counts}
        start = time.monotonic()
        batches = cycle_batches(counts, rng, rounds_per_sweep * args.sweeps, 8, 8)
        for step, (elements, indices) in enumerate(batches, 1):
            model.train()
            # Small, locus-structured batches would replace population BN
            # statistics with a few nearly identical sequence neighborhoods.
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()
            for e, ix in zip(elements, indices):
                visited[e].update(ix)
            codes, measured, errors = sample_batch(data, elements, indices, device)
            predicted = predict_batch(model, codes, shared_dropout=True)
            loss, _ = objective(predicted, measured, errors, arm == "aware", GAMMA, MIN_GAP,
                                candidate_counts=[counts[e] for e in elements])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite transfer loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            if step not in (50, 150) and step % check_every and step != args.sweeps * steps_per_sweep:
                continue
            report = validate(model, data, partition["validation"], device)
            row = {"step": step, "candidate_sweeps": step / steps_per_sweep,
                   "last_training_loss": float(loss.detach()), "validation": report,
                   "learning_rate": optimizer.param_groups[0]["lr"]}
            history.append(row)
            updated = False
            for selection, key in keys(report).items():
                if key > best_keys[selection]:
                    best_keys[selection] = key
                    best_states[selection], best_steps[selection], best_reports[selection] = snapshot(model), step, report
                    updated = True
            stale = 0 if updated else stale + 1
            scheduler.step(report["macro"]["activity_loss"])
            print(args.fold, args.seed, arm, lr, step, report["macro"], flush=True)
            if step >= steps_per_sweep and stale >= 3:
                break
        if any(len(visited[e]) != n for e, n in counts.items()):
            raise ValueError("Incomplete fine-tuning candidate coverage")
        for selection, key in best_keys.items():
            if selection not in chosen or key > chosen[selection]["key"]:
                chosen[selection] = {"key": key, "state": best_states[selection],
                                      "learning_rate": lr, "selected_step": best_steps[selection],
                                      "selected_validation": best_reports[selection]}
        trial_reports.append({"learning_rate": lr, "history": history,
                              "selected_steps": best_steps, "total_steps": step,
                              "candidate_coverage": sum(map(len, visited.values())),
                              "wall_seconds": time.monotonic() - start})
    selection_reports = {}
    for selection, entry in chosen.items():
        path = directory / f"{arm}-{selection}.pt"
        with path.open("xb") as f:
            torch.save(entry["state"], f)
        selection_reports[selection] = {k: v for k, v in entry.items() if k != "state"}
    return {"trials": trial_reports, "selection": selection_reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "pretraining_directory", "run_directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=4762)
    parser.add_argument("--sweeps", type=int, default=4)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    upstream = json.loads((args.pretraining_directory / "results.json").read_text())
    if not upstream["competence_gate_pass"]:
        raise ValueError("Upstream validation competence gate did not pass")
    checkpoint = args.pretraining_directory / upstream["selected_checkpoint"]
    if digest(checkpoint, "sha256") != upstream["checkpoint_sha256"]:
        raise ValueError("Upstream checkpoint provenance mismatch")
    torch.set_num_threads(6)
    device = torch.device("mps")
    split = json.loads(args.split.read_text())
    data, partition = load_fold(args.quartets, split, args.fold)
    args.run_directory.mkdir()
    settings = {"protocol": "clean-transfer-v1", "fold": args.fold, "training_seed": args.seed,
                "split_sha256": digest(args.split, "sha256"), "quartets_sha256": split["quartets_sha256"],
                "initializer_sha256": upstream["checkpoint_sha256"],
                "upstream_dataset_sha256": upstream["protocol"]["dataset_sha256"],
                "partitions": {k: len(v) for k, v in partition.items()}, "max_sweeps_per_trial": args.sweeps,
                "minimum_sweeps": 1, "learning_rate_trials": [.00003, .0001],
                "loci_per_batch": 8, "edits_per_locus": 8, "dropout": "shared within locus",
                "batchnorm": "upstream running statistics frozen; affine parameters trainable",
                "primary_selection": "maximum validation top-five utility, activity loss breaks ties",
                "sensitivity_selection": "minimum validation activity loss",
                "zero_step_checkpoint": "eligible for both selection rules",
                "validation_checks": "updates 50 and 150, then every half candidate sweep",
                "utility_penalty": GAMMA, "minimum_measured_gap": MIN_GAP, "top_k": TOP_K,
                "aware_weights": [.5, .5, .25], "preference_temperature": .5,
                "early_stopping": "3 checks without improvement of either criterion, after >=1 sweep",
                "interpretation": "exploratory follow-up after previous outer-fold outcomes were inspected",
                "source_sha256": {n: digest(Path(__file__).with_name(n), "sha256") for n in
                                  ("transfer.py", "malinois.py", "objective.py", "pilot.py")}}
    with (args.run_directory / "settings.json").open("x") as f:
        json.dump(settings, f, indent=2)
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    training = {arm: fit_trials(data, partition, arm, args, device, initial, args.run_directory)
                for arm in ("activity", "aware")}
    with (args.run_directory / "training.json").open("x") as f:
        json.dump(training, f, indent=2, allow_nan=False)
    if args.train_only:
        return
    evaluate_run(args.run_directory, data, partition, split, device)


def evaluate_run(directory, data, partition, split, device):
    settings = json.loads((directory / "settings.json").read_text())
    training = json.loads((directory / "training.json").read_text())
    for selection in ("utility", "activity"):
        destination = directory if selection == "utility" else directory / "activity-selection"
        if selection != "utility":
            destination.mkdir()
            with (destination / "settings.json").open("x") as f:
                json.dump(settings, f, indent=2)
        results = {}
        for arm in ("activity", "aware"):
            model = MalinoisK562().to(device)
            model.load_state_dict(torch.load(directory / f"{arm}-{selection}.pt", map_location="cpu", weights_only=True))
            results[arm] = evaluate(model, data, partition["test"], device, destination / f"{arm}-predictions.tsv.gz")
        report = {"settings": settings, "training": training, "per_element": results,
                  "checkpoint_selection": selection, "summary": summarize(results, split["groups"])}
        with (destination / "results.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print("TEST", settings["fold"], settings["training_seed"], selection, report["summary"], flush=True)


if __name__ == "__main__":
    main()
