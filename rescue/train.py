"""Audited, paired random-initialization experiment on the frozen K562 folds.

An epoch is a complete candidate sweep. Test data do not enter optimization,
checkpoint selection, learning-rate reduction, or early stopping.
"""

import argparse
import json
import time
from math import ceil
from pathlib import Path

import numpy as np
import torch

from .malinois import MalinoisK562, PUBLISHED_BRANCH_DROPOUT, PUBLISHED_LINEAR_DROPOUT
from .objective import objective
from .pilot import (GAMMA, MIN_GAP, TOP_K, PILOT_ARMS, cycle_batches, evaluate,
                    load_fold, predict_batch, sample_batch, summarize)
from .prepare import digest


@torch.inference_mode()
def full_activity_loss(model, data, elements, device):
    model.eval()
    losses = []
    for element in elements:
        item = data[element]
        predictions = [model(item.parents.to(device)).cpu()]
        predictions.extend(model(chunk.flatten(0, 1).to(device)).cpu()
                           for chunk in item.mutants.split(64))
        target = torch.cat((item.measured[0, :2], item.measured[:, 2:].flatten()))
        losses.append(torch.nn.functional.smooth_l1_loss(torch.cat(predictions), target, beta=0.5))
    return torch.stack(losses).mean().item()


def fit(data, partition, arm, args, device, directory):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = MalinoisK562(profile="published").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    counts = {e: len(data[e].edits) for e in partition["train"]}
    rounds_per_epoch = ceil(max(counts.values()) / args.edits_per_locus)
    steps_per_epoch = rounds_per_epoch * ceil(len(counts) / args.loci_per_batch)
    check_every = ceil(steps_per_epoch / 4)
    batches = cycle_batches(counts, rng, rounds_per_epoch * args.epochs,
                            args.loci_per_batch, args.edits_per_locus)
    best_loss, best_state, best_step = float("inf"), None, 0
    history, visited, usable = [], {e: set() for e in counts}, set()
    pairs, stale, stopped = 0, 0, False
    elapsed_start = time.monotonic()
    block_losses = []
    for step, (elements, indices) in enumerate(batches, 1):
        model.train()
        for e, edits in zip(elements, indices):
            visited[e].update(edits)
        codes, measured, errors = sample_batch(data, elements, indices, device)
        prediction = predict_batch(model, codes, shared_dropout=True)
        loss, ordered = objective(prediction, measured, errors, arm == "aware", GAMMA, MIN_GAP,
                                  candidate_counts=[counts[e] for e in elements],
                                  element_balanced=True)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss for {arm} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        block_losses.append(loss.detach())
        if ordered is not None:
            by_locus = ordered.sum(dim=(1, 2)).tolist()
            pairs += sum(by_locus)
            usable.update(e for e, n in zip(elements, by_locus) if n)
        if step % check_every and step != args.epochs * steps_per_epoch:
            continue
        val = full_activity_loss(model, data, partition["validation"], device)
        row = {"step": step, "candidate_sweeps": step / steps_per_epoch,
               "train_loss": torch.stack(block_losses).mean().item(),
               "validation_activity_loss": val,
               "distinct_training_candidates": sum(map(len, visited.values())),
               "learning_rate": optimizer.param_groups[0]["lr"],
               "loci_with_sampled_preferences": len(usable), "sampled_preference_pairs": pairs}
        history.append(row)
        print(arm, row, flush=True)
        block_losses = []
        if val < best_loss:
            best_loss, best_step, stale = val, step, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        scheduler.step(val)
        if step >= 2 * steps_per_epoch and stale >= args.patience_checks:
            stopped = True
            break
    if best_state is None or any(len(visited[e]) != n for e, n in counts.items()):
        raise ValueError("No usable checkpoint or incomplete training coverage")
    with (directory / f"{arm}.pt").open("xb") as stream:
        torch.save(best_state, stream)
    model.load_state_dict(best_state)
    selected = next(row for row in history if row["step"] == best_step)
    return model, {"history": history, "selected_step": best_step,
                   "selected_candidate_sweeps": selected["candidate_sweeps"],
                   "selected_checkpoint_distinct_candidates": selected["distinct_training_candidates"],
                   "available_training_candidates": sum(counts.values()),
                   "total_candidate_sweeps": step / steps_per_epoch, "early_stopped": stopped,
                   "loci_with_sampled_preferences": len(usable), "sampled_preference_pairs": pairs,
                   "selected_training_activity_loss": full_activity_loss(
                       model, data, partition["train"], device),
                   "wall_seconds": time.monotonic() - elapsed_start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "run_directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=4762)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--loci-per-batch", type=int, default=8)
    parser.add_argument("--edits-per-locus", type=int, default=8)
    parser.add_argument("--patience-checks", type=int, default=8)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if min(args.epochs, args.loci_per_batch, args.edits_per_locus, args.patience_checks) < 1:
        parser.error("Training counts must be positive")
    if args.epochs < 2:
        parser.error("Run at least two complete candidate sweeps")
    torch.set_num_threads(6)
    device = torch.device(args.device)
    split = json.loads(args.split.read_text())
    data, partition = load_fold(args.quartets, split, args.fold)
    if len(partition["train"]) % args.loci_per_batch:
        parser.error("Loci per batch must divide the training locus count")
    if min(len(data[e].edits) for e in partition["train"]) < args.edits_per_locus:
        parser.error("Too many sampled edits per locus")
    args.run_directory.mkdir()
    settings = {"protocol": "audit-v2", "fold": args.fold, "epochs": args.epochs,
                "training_seed": args.seed, "device": args.device, "torch_version": torch.__version__,
                "split_sha256": digest(args.split, "sha256"),
                "quartets_sha256": split["quartets_sha256"], "utility_penalty": GAMMA,
                "minimum_measured_gap": MIN_GAP, "top_k": TOP_K,
                "partitions": {name: len(elements) for name, elements in partition.items()},
                "architecture": "released_Malinois_K562_branch_random_initialization",
                "linear_dropout": PUBLISHED_LINEAR_DROPOUT, "branch_dropout": PUBLISHED_BRANCH_DROPOUT,
                "dropout_masks": "shared_within_locus", "loss_weighting": "element_macro",
                "parent_weighting": "unique_construct_population",
                "sampling": "complete_candidate_sweeps", "validation": "all_unique_constructs",
                "checkpoint_selection": "minimum_validation_activity_loss",
                "loci_per_batch": args.loci_per_batch, "edits_per_locus": args.edits_per_locus,
                "patience_checks": args.patience_checks, "minimum_candidate_sweeps": 2,
                "validation_checks_per_sweep": 4, "optimizer": "AdamW",
                "initial_learning_rate": 0.0003, "weight_decay": 0.01,
                "scheduler": "ReduceLROnPlateau_factor0.5_patience3",
                "source_sha256": {name: digest(Path(__file__).with_name(name), "sha256")
                                  for name in ("malinois.py", "objective.py", "pilot.py", "train.py")},
                "interpretation": "exploratory_correction_after_inspecting_prior_test_results"}
    with (args.run_directory / "settings.json").open("x") as stream:
        json.dump(settings, stream, indent=2)
    models, training = {}, {}
    for arm in PILOT_ARMS:
        models[arm], training[arm] = fit(data, partition, arm, args, device, args.run_directory)
    results = {arm: evaluate(models[arm], data, partition["test"], device,
                            args.run_directory / f"{arm}-predictions.tsv.gz") for arm in PILOT_ARMS}
    report = {"settings": settings, "training": training, "per_element": results,
              "summary": summarize(results, split["groups"])}
    with (args.run_directory / "results.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
