"""Run the frozen clean-encoder follow-up, stopping if competence gates fail."""

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .aggregate import aggregate_seeds
from .audit_results import audit
from .learning_controls import diagnostics
from .malinois import MalinoisK562
from .pilot import Element, load_fold
from .prepare import digest
from .transfer import evaluate_run


def write_json(path, report):
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    args.run_directory.mkdir()
    plan = json.loads(args.plan.read_text())
    dataset_dir = args.cache / "clean-upstream-2026-11-08"
    controls = json.loads((args.cache / "learning-controls-2026-11-08/results.json").read_text())
    if not controls["synthetic_pass"] or not controls["real_fitting_pass"]:
        raise ValueError("End-to-end learning controls did not pass")
    if not (dataset_dir / "audit.json").is_file():
        raise ValueError("Complete upstream exclusion audit is required")
    provenance = {"plan": plan, "plan_sha256": digest(args.plan, "sha256"),
                  "controls_sha256": digest(args.cache / "learning-controls-2026-11-08/results.json", "sha256"),
                  "upstream_audit_sha256": digest(dataset_dir / "audit.json", "sha256"),
                  "source_sha256": {p.name: digest(p, "sha256") for p in Path(__file__).parent.glob("*.py")},
                  "outer_evaluation": "deferred until every fold/seed has finished tuning"}
    write_json(args.run_directory / "protocol.json", provenance)
    started = time.monotonic()
    events = (args.run_directory / "events.jsonl").open("x")

    def event(stage, **fields):
        row = {"stage": stage, "elapsed_seconds": time.monotonic() - started, **fields}
        events.write(json.dumps(row) + "\n")
        events.flush()
        print(json.dumps(row), flush=True)

    def run(module, arguments, log):
        with log.open("x") as stream:
            subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)

    upstream_dir = args.run_directory / "pretraining"
    event("pretraining_started")
    budget = plan["upstream_budget"]
    run("rescue.pretrain", [dataset_dir, upstream_dir, "--epochs", budget["max_epochs"],
                            "--batch-size", budget["batch_size"]], args.run_directory / "pretraining.log")
    upstream = json.loads((upstream_dir / "results.json").read_text())
    event("pretraining_finished", selected_epoch=upstream["selected_epoch"],
          competence_gate_pass=upstream["competence_gate_pass"])
    if not upstream["competence_gate_pass"]:
        event("stopped_at_upstream_gate")
        return
    torch.set_num_threads(6)
    split = json.loads(args.split.read_text())
    quartets = args.cache / "dense-quartets.tsv.gz"
    data, partition = load_fold(quartets, split, 0)
    rng = np.random.default_rng(104)
    panel = {}
    for name in ("train", "validation"):
        for e in partition[name]:
            item = data[e]
            ix = rng.choice(len(item.edits), 64, replace=False)
            panel[e] = Element(item.parents, item.mutants[ix], item.measured[ix], item.errors[ix],
                               [item.edits[i] for i in ix])
    device = torch.device("mps")
    model = MalinoisK562().to(device)
    model.load_state_dict(torch.load(upstream_dir / upstream["selected_checkpoint"], map_location="cpu", weights_only=True))
    development = {name: diagnostics(model, panel, partition[name], device) for name in ("train", "validation")}
    m = development["train"]["macro"]
    effects = [m.get(f"{side}_effect_spearman") for side in ("high", "low")]
    effect_mean = sum(effects) / 2 if all(v is not None for v in effects) else None
    development["gate_pass"] = effect_mean is not None and effect_mean > .15
    development["gate_mean_effect_spearman"] = effect_mean
    development["scope"] = "fixed fold-0 development panel only; no outer-test inference"
    development["checkpoint_sha256"] = upstream["checkpoint_sha256"]
    write_json(args.run_directory / "clean-encoder-development.json", development)
    event("task_transfer_gate", mean_effect_spearman=effect_mean, passed=development["gate_pass"])
    del model, data, panel
    gc.collect()
    torch.mps.empty_cache()
    if not development["gate_pass"]:
        event("stopped_at_task_transfer_gate")
        return
    seeds = plan["follow_up_if_gates_pass"]["seeds"]
    run_paths = []
    for seed in seeds:
        for fold in range(5):
            directory = args.run_directory / f"seed-{seed}-fold-{fold}"
            event("task_fit_started", seed=seed, fold=fold)
            run("rescue.transfer", [quartets, args.split, upstream_dir, directory, "--fold", fold,
                                     "--seed", seed, "--sweeps", 4, "--train-only"],
                args.run_directory / f"seed-{seed}-fold-{fold}.log")
            run_paths.append(directory)
            event("task_fit_finished", seed=seed, fold=fold)
    event("all_tuning_complete_outer_evaluation_started")
    data, _ = load_fold(quartets, split, 0)
    sensitivity = args.run_directory / "activity-selection"
    sensitivity.mkdir()
    for directory in run_paths:
        settings = json.loads((directory / "settings.json").read_text())
        evaluate_run(directory, data, split["folds"][settings["fold"]], split, device)
        (sensitivity / directory.name).symlink_to(directory / "activity-selection", target_is_directory=True)
    for root, paths in ((args.run_directory, run_paths),
                        (sensitivity, [sensitivity / p.name for p in run_paths])):
        report = aggregate_seeds(args.split, paths, seeds)
        write_json(root / "results.json", report)
        independent = audit(args.cache / "data_satmut.zip", quartets, args.split, root)
        write_json(root / "independent-audit.json", independent)
    event("completed", independent_prediction_rows_per_selection=361602)
    events.close()


if __name__ == "__main__":
    main()
