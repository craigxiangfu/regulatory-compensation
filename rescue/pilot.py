"""Train and evaluate the paired Malinois K562 arms on one frozen outer fold."""

import argparse
import csv
import gzip
import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import torch

from .malinois import MalinoisK562, encode_inserts
from .objective import contrasts, objective, reliable_gap, utility
from .prepare import digest
from .siraj import STATES


GAMMA = 1.0
MIN_GAP = 0.25
TRAIN_SEED = 4762
TOP_K = 5
PILOT_ARMS = ("activity", "aware")
LOCI_PER_BATCH = 4
FULL_EDITS_PER_LOCUS = 16


@dataclass
class Element:
    parents: torch.Tensor
    mutants: torch.Tensor
    measured: torch.Tensor
    errors: torch.Tensor
    edits: list[tuple]


def load_fold(quartets: Path, split: dict, fold: int) -> tuple[dict, dict]:
    if digest(quartets, "sha256") != split["quartets_sha256"]:
        raise ValueError("Quartet export differs from the frozen split input")
    partition = split["folds"][fold]
    grouped = [{split["groups"][el] for el in elements} for elements in partition.values()]
    if len(set.union(*grouped)) != sum(map(len, grouped)):
        raise ValueError("A locus cluster appears in multiple partitions")
    targets = set().union(*partition.values())
    rows = {element: [] for element in targets}
    with gzip.open(quartets, "rt", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            element = row["element"]
            if row["cell_type"] == "K562" and element in targets:
                rows[element].append(row)
    data = {}
    for element, records in rows.items():
        if len(records) < TOP_K:
            raise ValueError(f"Too few candidate edits for {element}")
        order = STATES if split["directions"][element]["high_allele"] == "R" else (
            "alt", "ref", "alt_edit", "ref_edit"
        )
        mutant_sequences = (r[f"{key}_sequence"] for r in records for key in order[2:])
        data[element] = Element(
            parents=encode_inserts(records[0][f"{key}_sequence"] for key in order[:2]),
            mutants=encode_inserts(mutant_sequences).unflatten(0, (-1, 2)),
            measured=torch.tensor([[float(r[f"{key}_log2FC"]) for key in order] for r in records]),
            errors=torch.tensor([[float(r[f"{key}_log2FC_SE"]) for key in order] for r in records]),
            edits=[(int(r["position"]), r["from_base"], r["to_base"]) for r in records],
        )
    return data, partition


def sample_batch(data, elements, indices, device):
    codes = torch.stack([
        torch.cat((data[e].parents, data[e].mutants[i].flatten(0, 1))) for e, i in zip(elements, indices)
    ])
    measured = torch.stack([data[e].measured[i] for e, i in zip(elements, indices)])
    errors = torch.stack([data[e].errors[i] for e, i in zip(elements, indices)])
    return codes.to(device), measured.to(device), errors.to(device)


def predict_batch(model, codes, shared_dropout=False):
    predictions = model(codes if shared_dropout else codes.flatten(0, 1)).reshape(codes.shape[:2])
    edits = predictions[:, 2:].unflatten(1, (-1, 2))
    parents = predictions[:, None, :2].expand_as(edits)
    return torch.cat((parents, edits), dim=-1)


def cycle_batches(counts, rng, rounds, loci_per_batch=LOCI_PER_BATCH,
                  edits_per_locus=FULL_EDITS_PER_LOCUS):
    """Visit each locus every round and exhaust each shuffle before repeating edits."""
    remaining = {element: rng.permutation(count) for element, count in counts.items()}
    for _ in range(rounds):
        loci = rng.permutation(list(counts))
        for start in range(0, len(loci), loci_per_batch):
            elements = loci[start:start + loci_per_batch]
            indices = []
            for element in elements:
                candidates = remaining[element]
                if len(candidates) < edits_per_locus:
                    next_cycle = rng.permutation(counts[element])
                    repeated = np.isin(next_cycle, candidates)
                    # Put the tail of the previous cycle last in the new cycle
                    # so a batch spanning the boundary has distinct edits.
                    candidates = np.concatenate((candidates, next_cycle[~repeated], next_cycle[repeated]))
                indices.append(candidates[:edits_per_locus])
                remaining[element] = candidates[edits_per_locus:]
            yield elements, indices


@torch.inference_mode()
def validation_loss(model, data, elements, device, sample_size):
    rng = np.random.default_rng(TRAIN_SEED + 1)
    model.eval()
    losses = []
    for element in elements:
        selected = rng.choice(len(data[element].edits), min(sample_size, len(data[element].edits)),
                              replace=False)
        codes, measured, errors = sample_batch(data, [element], [selected], device)
        loss, _ = objective(predict_batch(model, codes), measured, errors, False, GAMMA, MIN_GAP)
        losses.append(loss)
    return torch.stack(losses).mean().item()


def fit(data, partition, arm, args, device, directory, rounds_per_epoch):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    # This command reproduces the historical adaptation. Corrected runs use
    # rescue.train and the released architecture configuration.
    model = MalinoisK562(profile="legacy").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    best_loss, best_state = float("inf"), None
    history, usable_elements = [], set()
    total_pairs = 0
    counts_by_locus = {element: len(data[element].edits) for element in partition["train"]}
    if args.cycle_candidates and min(counts_by_locus.values()) < FULL_EDITS_PER_LOCUS:
        raise ValueError("At least 16 candidates per training locus are required")
    cyclic = cycle_batches(counts_by_locus, rng, rounds_per_epoch * args.epochs)
    visited = {element: set() for element in counts_by_locus}
    for epoch in range(args.epochs):
        model.train()
        step_losses = []
        for _ in range(args.steps):
            if args.cycle_candidates:
                elements, indices = next(cyclic)
                for element, edits in zip(elements, indices):
                    visited[element].update(edits)
            else:
                elements = rng.choice(partition["train"], LOCI_PER_BATCH, replace=False)
                indices = [rng.choice(len(data[e].edits), 8, replace=False) for e in elements]
            codes, measured, errors = sample_batch(data, elements, indices, device)
            loss, ordered = objective(
                predict_batch(model, codes), measured, errors, arm == "aware", GAMMA, MIN_GAP,
                element_balanced=False,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            step_losses.append(loss.detach())
            if ordered is not None:
                counts = ordered.sum(dim=(1, 2)).tolist()
                total_pairs += sum(counts)
                usable_elements.update(e for e, count in zip(elements, counts) if count)

        val = validation_loss(model, data, partition["validation"], device,
                              sample_size=64 if args.cycle_candidates else 24)
        row = {"epoch": epoch + 1, "train_loss": torch.stack(step_losses).mean().item(),
               "validation_activity_loss": val}
        if args.cycle_candidates:
            row["distinct_training_candidates"] = sum(map(len, visited.values()))
            row["loci_with_sampled_preferences"] = len(usable_elements)
            row["sampled_preference_pairs"] = total_pairs
        print(arm, row, flush=True)
        history.append(row)
        if val < best_loss:
            best_loss = val
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError(f"No finite validation checkpoint for {arm}")
    if args.cycle_candidates and any(len(edits) != counts_by_locus[e] for e, edits in visited.items()):
        raise ValueError(f"Incomplete training candidate coverage for {arm}")
    with (directory / f"{arm}.pt").open("xb") as stream:
        torch.save(best_state, stream)
    model.load_state_dict(best_state)
    diagnostics = {"history": history, "loci_with_sampled_preferences": len(usable_elements),
                   "sampled_preference_pairs": total_pairs}
    if args.cycle_candidates:
        selected = min(history, key=lambda row: row["validation_activity_loss"])
        diagnostics["selected_epoch"] = selected["epoch"]
        diagnostics["selected_checkpoint_distinct_candidates"] = selected["distinct_training_candidates"]
        diagnostics["available_training_candidates"] = sum(counts_by_locus.values())
    return model, diagnostics


@torch.inference_mode()
def nominate_element(model, parents, mutants, device):
    """Score sequences without access to the measured activities or SEs."""
    model.eval()
    parent_preds = model(parents.to(device)).cpu()
    mutant_preds = torch.cat([
        model(chunk.flatten(0, 1).to(device)).cpu().reshape(-1, 2)
        for chunk in mutants.split(64)
    ])
    preds = torch.cat((parent_preds.expand(len(mutants), -1), mutant_preds), dim=-1)
    scores = utility(preds, GAMMA)
    return preds, scores, torch.argsort(scores, descending=True, stable=True)[:TOP_K]


def evaluate(model, data, test, device, path):
    rng = np.random.default_rng(TRAIN_SEED + 2)
    results = {}
    with gzip.open(path, "xt", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("element", "position", "from_base", "to_base", "nominated_rank",
                         "pred_high", "pred_low", "pred_high_edit", "pred_low_edit", "pred_utility"))
        for element in test:
            item = data[element]
            preds, scores, top = nominate_element(model, item.parents, item.mutants, device)
            ranks = {index: rank for rank, index in enumerate(top.tolist(), 1)}
            writer.writerows((element, *edit, ranks.get(i, ""), *values, score)
                             for i, (edit, values, score) in
                             enumerate(zip(item.edits, preds.tolist(), scores.tolist())))

            # Eligibility and outcomes enter only after predictions and ranks.
            _, interaction = contrasts(item.measured)
            _, predicted_i = contrasts(preds)
            row = {"interaction_mae": (interaction - predicted_i).abs().mean().item()}
            high, low = item.measured[0, :2]
            gap = (high - low).item()
            if reliable_gap(item.measured[0], item.errors[0], MIN_GAP).item():
                for label, indices in (("model", top), ("random", rng.choice(len(item.edits), TOP_K,
                                                                            replace=False))):
                    measured = item.measured[indices]
                    closure = gap - (measured[:, 3] - high).abs()
                    row[f"{label}_gap_closure"] = closure.mean().item()
                    row[f"{label}_restoration"] = closure.mean().item() / gap
                    row[f"{label}_disturbance"] = (measured[:, 2] - high).abs().mean().item()
            results[element] = row
    return results


def summarize(results, groups, arms=PILOT_ARMS):
    rng = np.random.default_rng(TRAIN_SEED + 3)
    summary = {}
    first_name, second_name = arms
    first, second = results[first_name], results[second_name]
    for metric in ("model_restoration", "model_disturbance", "model_gap_closure", "interaction_mae"):
        by_cluster = {}
        elements = [element for element in first if metric in first[element]]
        for element in elements:
            by_cluster.setdefault(groups[element], []).append(second[element][metric] - first[element][metric])
        if not elements:
            summary[metric] = {"elements": 0, "clusters": 0}
            continue
        totals = np.array([sum(values) for values in by_cluster.values()])
        sizes = np.array([len(values) for values in by_cluster.values()])
        sampled = rng.integers(0, len(totals), size=(2000, len(totals)))
        distribution = totals[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
        summary[metric] = {
            "elements": len(elements), "clusters": len(by_cluster),
            first_name: float(np.mean([first[e][metric] for e in elements])),
            second_name: float(np.mean([second[e][metric] for e in elements])),
            "paired_difference": float(totals.sum() / sizes.sum()),
            "cluster_bootstrap_ci95": np.quantile(distribution, [0.025, 0.975]).tolist(),
        }
        if metric.startswith("model_"):
            reference = metric.replace("model_", "random_", 1)
            summary[metric]["random"] = float(np.mean([first[e][reference] for e in elements]))
            summary[metric]["no_edit"] = 0.0
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "run_directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=128, help="minibatches per arm per epoch")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--cycle-candidates", action="store_true",
                        help="set the number of steps to visit every training edit within the budget")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    if args.epochs < 1 or args.steps < 1:
        parser.error("--epochs and --steps must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Pass --device cpu to use CPU.")
    torch.set_num_threads(6)
    device = torch.device(args.device)
    split = json.loads(args.split.read_text())
    data, partition = load_fold(args.quartets, split, args.fold)
    rounds_per_epoch = 0
    if args.cycle_candidates:
        maximum = max(len(data[e].edits) for e in partition["train"])
        rounds_per_epoch = ceil(maximum / (args.epochs * FULL_EDITS_PER_LOCUS))
        args.steps = rounds_per_epoch * ceil(len(partition["train"]) / LOCI_PER_BATCH)
    args.run_directory.mkdir()
    settings = {
        "fold": args.fold, "epochs": args.epochs, "steps_per_epoch": args.steps,
        "device": args.device, "torch_version": torch.__version__, "training_seed": args.seed,
        "split_sha256": digest(args.split, "sha256"), "quartets_sha256": split["quartets_sha256"],
        "utility_penalty": GAMMA, "minimum_measured_gap": MIN_GAP, "top_k": TOP_K,
        "partitions": {name: len(elements) for name, elements in partition.items()},
    }
    if args.cycle_candidates:
        settings.update(sampling="shuffled_locus_cycles", edits_per_locus_batch=FULL_EDITS_PER_LOCUS,
                        validation_edits_per_locus=64)
    with (args.run_directory / "settings.json").open("x") as stream:
        json.dump(settings, stream, indent=2)
    print("run settings", settings, flush=True)
    models, training = {}, {}
    for arm in PILOT_ARMS:
        models[arm], training[arm] = fit(
            data, partition, arm, args, device, args.run_directory, rounds_per_epoch
        )
    results = {
        arm: evaluate(models[arm], data, partition["test"], device,
                      args.run_directory / f"{arm}-predictions.tsv.gz")
        for arm in PILOT_ARMS
    }
    report = {"settings": settings, "training": training, "summary": summarize(results, split["groups"]),
              "per_element": results}
    with (args.run_directory / "results.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
