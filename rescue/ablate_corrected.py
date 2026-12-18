"""Run the predeclared, validation-only supervision ladder if triggered."""

import argparse
import fcntl
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch

from .corrected_experiment import block_name, read_json, sha, verify_fit, write_json
from .objective_v2 import population_objective
from .pilot import load_fold
from .transfer_v2 import fit_trials
from .utility_report import report as utility_report


TERMS = ("effect", "interaction", "preference")


def weighted_objective(*args, weights, **kwargs):
    _, parts = population_objective(*args, **kwargs)
    loss = parts["activity"]
    for term, weight in zip(TERMS, weights):
        if weight:
            loss = loss + weight * parts[term]
    return loss, parts


def prepare(work):
    if (work / "evaluated").exists():
        raise ValueError("Lock ablation sources before any outer evaluation")
    source = Path(__file__).parent
    frozen = work / "source/rescue"
    expected = (frozen / "transfer_v2.py").read_text().replace(
        "def fit_trials(data, partition, arm, args, device, initial, directory):",
        "def fit_trials(data, partition, arm, args, device, initial, directory, *, loss_function=population_objective):",
    ).replace(
        "loss, parts = population_objective(p[:, :8], y, se,",
        "loss, parts = loss_function(p[:, :8], y, se,",
    ).replace(
        '                "quartets_sha256": split["quartets_sha256"]',
        '                "partitions": {name: len(elements) for name, elements in partition.items()},\n'
        '                "quartets_sha256": split["quartets_sha256"]',
    )
    if (source / "transfer_v2.py").read_text() != expected:
        raise ValueError("Ablation trainer may only add the objective argument and partition metadata")
    destination = work / "ablation-source/rescue"
    destination.mkdir(parents=True)
    for path in frozen.glob("*.py"):
        shutil.copy2(source / path.name if path.name == "transfer_v2.py" else path, destination / path.name)
    shutil.copy2(Path(__file__), destination / Path(__file__).name)
    protocol = read_json(work / "protocol.json")
    write_json(work / "ablation-protocol.json", {
        **protocol["conditional_ablation"],
        "parent_protocol_sha256": sha(work / "protocol.json"),
        "source_sha256": {path.name: sha(path) for path in sorted(destination.glob("*.py"))},
        "trainer_difference": "Same fit loop and sampler. The two new arms inject an objective with selected auxiliary coefficients set to zero.",
        "selection": "Same two learning rates, checkpoint budget and validation utility criterion as the full comparison.",
    })
    print("ABLATION PROTOCOL LOCKED", sha(work / "ablation-protocol.json"), flush=True)


def run(work):
    frozen = work / "ablation-source/rescue"
    protocol_path = work / "ablation-protocol.json"
    protocol = read_json(protocol_path)
    if (
        Path(__file__).resolve().parent != frozen.resolve()
        or sha(work / "protocol.json") != protocol["parent_protocol_sha256"]
        or any(sha(frozen / name) != expected for name, expected in protocol["source_sha256"].items())
    ):
        raise ValueError("Use the locked ablation sources and parent protocol")
    scored = work / "evaluated"
    if not (scored / "events.jsonl").is_file():
        raise ValueError("The full held-out comparison must finish before applying the ablation trigger")
    root = work / "ablation"
    root.mkdir(exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(work, root, scored, protocol, protocol_path)


def execute(work, root, scored, protocol, protocol_path):
    if (root / "results.json").exists():
        print("ABLATION ALREADY COMPLETE", root / "results.json", flush=True)
        return
    split_path = work / "k562-splits.json"
    utility_path = scored / "utility-report.json"
    summary = read_json(utility_path) if utility_path.is_file() else utility_report(scored, split_path)
    lower = {metric: summary["results"][metric]["crossed_seed_locus_ci95"][0]
             for metric in ("restoration", "utility")}
    triggered = any(value <= 0 for value in lower.values())
    if not (root / "protocol.json").exists():
        shutil.copy2(protocol_path, root / "protocol.json")
    decision = {"triggered": triggered, "crossed_ci95_lower_bounds": lower,
                "protocol_sha256": sha(protocol_path)}
    print("ABLATION DECISION", decision, flush=True)
    if not triggered:
        write_json(root / "results.json", decision)
        return

    parent = read_json(work / "protocol.json")
    split = read_json(split_path)
    dev_split = {**split, "folds": [{**fold, "test": []} for fold in split["folds"]]}
    quartets = Path(parent["cache"]) / "dense-quartets.tsv.gz"
    fit_root = work / "fits"
    upstream = read_json(fit_root / "pretraining/results.json")
    checkpoint = fit_root / "pretraining" / upstream["selected_checkpoint"]
    if sha(checkpoint) != parent["fit_settings"]["initializer_sha256"]:
        raise ValueError("The shared initializer changed")
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.set_num_threads(6)
    device = torch.device("mps")
    frozen_fits = read_json(work / "locked-fits.json")["blocks"]
    results = {}
    for fold in protocol["folds"]:
        seed = protocol["seed"]
        name = block_name(seed, fold)
        reused = fit_root / name
        if verify_fit(reused) != frozen_fits[name]:
            raise ValueError(f"Shared activity and aware controls changed: {name}")
        controls = read_json(reused / "training.json")
        data, partition = load_fold(quartets, dev_split, fold)
        args = SimpleNamespace(seed=seed, fold=fold, sweeps=parent["fit_settings"]["max_sweeps_per_trial"])
        fold_dir = root / name
        fold_dir.mkdir(exist_ok=True)
        selections = {}
        for recipe in protocol["steps"]:
            arm = recipe["name"]
            if arm in controls:
                history = controls[arm]
            else:
                destination = fold_dir / arm
                if not destination.exists():
                    print("ABLATION FIT", name, arm, flush=True)
                    stage = fold_dir / f"{arm}-attempt-{uuid4().hex[:8]}"
                    stage.mkdir()
                    history = fit_trials(data, partition, "aware", args, device, initial, stage,
                                         loss_function=partial(weighted_objective, weights=recipe["weights"]))
                    write_json(stage / "training.json", history)
                    stage.rename(destination)
                else:
                    history = read_json(destination / "training.json")
            choice = history["selection"]["utility"]
            selections[arm] = {"weights": recipe["weights"], "learning_rate": choice["learning_rate"],
                               "selected_step": choice["selected_step"],
                               "validation": choice["selected_validation"]}
        increments = {}
        names = list(selections)
        for earlier, later in zip(names, names[1:]):
            first = selections[earlier]["validation"]["macro"]
            second = selections[later]["validation"]["macro"]
            increments[f"{later}_minus_{earlier}"] = {
                key: second[key] - first[key] for key in
                ("top5_restoration", "top5_disturbance", "top5_utility", "interaction_spearman")
            }
        results[name] = {"selections": selections, "increments": increments}
        print("ABLATION FOLD COMPLETE", name, increments, flush=True)
    write_json(root / "results.json", {
        **decision,
        "folds": results,
        "interpretation": "Exploratory diagnostics on the validation data used for checkpoint selection. The two validation panels may overlap. No ablation test predictions were produced.",
    })
    print("ABLATION COMPLETE", root / "results.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work.resolve())
    else:
        run(args.work.resolve())


if __name__ == "__main__":
    main()
