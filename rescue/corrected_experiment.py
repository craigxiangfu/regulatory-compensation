"""Train and score the locked corrected-sampler K562 comparison."""

import argparse
import fcntl
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .aggregate import aggregate_seeds
from .audit_checkpoints import run as audit_checkpoints
from .audit_results import audit
from .pilot import load_fold
from .prepare import digest
from .siraj import ARCHIVE_MD5
from .transfer import evaluate_run


SEEDS = (4762, 4763, 4764)
REUSED_BLOCK = (4762, 0)
BLOCKS = tuple((seed, fold) for seed in SEEDS for fold in range(5))
MODELS = tuple(f"{arm}-{policy}.pt" for arm in ("activity", "aware")
               for policy in ("utility", "activity"))
FIT_FILES = ("fit-settings.json", "settings.json", "training.json", "training.log", *MODELS)
ABLATION = {
    "trigger": "Run if either primary crossed seed/locus 95% lower bound for aware minus activity restoration or utility is at most zero.",
    "folds": [0, 1],
    "seed": 4762,
    "steps": [
        {"name": "activity", "weights": [0., 0., 0.]},
        {"name": "effect", "weights": [.5, 0., 0.]},
        {"name": "effect-interaction", "weights": [.5, .5, 0.]},
        {"name": "aware", "weights": [.5, .5, .25]},
    ],
    "scope": "Validation only. Reuse the matched activity and aware fits; two learning rates per new arm.",
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    return digest(path, "sha256")


def event(work, stage, **details):
    row = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), **details}
    with (work / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def block_name(seed, fold):
    return f"seed-{seed}-fold-{fold}"


def lock_fit(stage, destination, protocol, split, seed, fold, origin):
    original = stage / "settings.json"
    settings = read_json(original)
    expected = {**protocol["fit_settings"], "training_seed": seed, "fold": fold}
    if settings != expected:
        raise ValueError(f"Fit settings differ from the locked protocol for {destination.name}")
    training = read_json(stage / "training.json")
    if set(training) != {"activity", "aware"} or any(
        [trial["learning_rate"] for trial in arm["trials"]] != settings["learning_rate_trials"]
        for arm in training.values()
    ):
        raise ValueError(f"Incomplete training block: {destination.name}")
    original.rename(stage / "fit-settings.json")
    partitions = {name: len(elements) for name, elements in split["folds"][fold].items()}
    write_json(original, {**settings, "partitions": partitions})
    write_json(stage / "fit-lock.json", {
        "origin": origin,
        "metadata_change": "Added partition counts from the frozen split. Original settings are in fit-settings.json.",
        "files": {name: sha(stage / name) for name in FIT_FILES},
    })
    if destination.exists():
        raise FileExistsError(destination)
    stage.rename(destination)


def verify_fit(folder):
    locked = read_json(folder / "fit-lock.json")
    if set(locked["files"]) != set(FIT_FILES) or any(
        sha(folder / name) != expected for name, expected in locked["files"].items()
    ):
        raise ValueError(f"Locked fit artifacts differ: {folder}")
    return sha(folder / "fit-lock.json")


def prepare(cache, split_path, pretraining, reuse, work):
    split = read_json(split_path)
    settings = read_json(reuse / "settings.json")
    upstream = read_json(pretraining / "results.json")
    initializer = pretraining / upstream["selected_checkpoint"]
    quartets, raw = cache / "dense-quartets.tsv.gz", cache / "data_satmut.zip"
    dev_check = reuse.parent / "corrected-development-check.json"
    check = read_json(dev_check)
    if (
        len(split["folds"]) != 5
        or any(len(fold["train"]) % 8 for fold in split["folds"])
        or (settings["training_seed"], settings["fold"]) != REUSED_BLOCK
        or settings["protocol"] != "clean-transfer-v2-population-sampling"
        or settings["split_sha256"] != sha(split_path)
        or settings["quartets_sha256"] != split["quartets_sha256"]
        or sha(quartets) != split["quartets_sha256"]
        or digest(raw) != ARCHIVE_MD5
        or not upstream["competence_gate_pass"]
        or sha(initializer) != upstream["checkpoint_sha256"]
        or settings["initializer_sha256"] != upstream["checkpoint_sha256"]
        or settings["upstream_dataset_sha256"] != upstream["protocol"]["dataset_sha256"]
        or not check["saved_checkpoints_match_recorded_selection_and_validation"]
        or (reuse / "results.json").exists()
        or any(reuse.glob("*predictions*"))
        or not torch.backends.mps.is_available()
    ):
        raise ValueError("The approved inputs or archived validation block failed preflight")
    reuse_manifest = reuse / "manifest.json"
    for row in read_json(reuse_manifest)["files"]:
        path = reuse / row["path"]
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError(f"Archived development artifact differs: {path}")
    current_sources = Path(__file__).parent
    original_trainer = reuse / "source/transfer_v2.py"
    addendum = reuse.parent / "corrected-metadata-addendum.json"
    if sha(original_trainer) != read_json(addendum)["old_source_sha256"]:
        raise ValueError("Archived trainer differs from the documented metadata addendum")
    for name, expected in settings["source_sha256"].items():
        path = original_trainer if name == original_trainer.name else current_sources / name
        if sha(path) != expected or sha(reuse / "source" / name) != expected:
            raise ValueError(f"Fit source differs: {name}")

    work.mkdir()
    source_dir = work / "source/rescue"
    source_dir.mkdir(parents=True)
    for path in current_sources.glob("*.py"):
        shutil.copy2(original_trainer if path.name == original_trainer.name else path, source_dir / path.name)
    split_copy = work / "k562-splits.json"
    shutil.copy2(split_path, split_copy)
    fit_root = work / "fits"
    upstream_copy = fit_root / "pretraining"
    upstream_copy.mkdir(parents=True)
    for path in (*pretraining.glob("*.json"), *pretraining.glob("*.jsonl"), initializer):
        shutil.copy2(path, upstream_copy / path.name)
    for path in (reuse_manifest, dev_check, addendum):
        name = "reused-development-manifest.json" if path == reuse_manifest else path.name
        shutil.copy2(path, work / name)
    protocol = {
        "comparison": "K562 corrected population sampler; two matched arms",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache": str(cache),
        "raw_archive_md5": ARCHIVE_MD5,
        "fit_settings": settings,
        "folds": list(range(5)),
        "seeds": list(SEEDS),
        "reused_block": {"seed": REUSED_BLOCK[0], "fold": REUSED_BLOCK[1], "archive": str(reuse),
                         "archive_manifest_sha256": sha(reuse_manifest)},
        "source_sha256": {p.name: sha(p) for p in sorted(source_dir.glob("*.py"))},
        "source_verification": "All fits use the exact trainer source from the verified development block. Partition counts are added to a separate aggregation copy of settings.",
        "outer_evaluation": "All 15 block manifests and checkpoint selections verified and locked before any outer-test prediction.",
        "endpoints": "Top-five normalized restoration, original-background disturbance, gap closure minus disturbance, and interaction error. Paired locus intervals and a crossed seed/locus sensitivity.",
        "selection_sensitivity": "Activity-selected checkpoints from the same trials.",
        "interpretation": "Exploratory follow-up on previously examined K562 folds.",
        "conditional_ablation": ABLATION,
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "numpy": np.__version__, "torch": str(torch.__version__), "device": "mps"},
    }
    write_json(work / "protocol.json", protocol)
    stage = work / "reused-fit-stage"
    stage.mkdir()
    for row in read_json(reuse_manifest)["files"]:
        shutil.copy2(reuse / row["path"], stage / row["path"])
    seed, fold = REUSED_BLOCK
    lock_fit(stage, fit_root / block_name(seed, fold), protocol, split, seed, fold, "archived training/validation fit")
    event(work, "protocol_locked", new_blocks=len(BLOCKS) - 1, reused_block=block_name(seed, fold),
          protocol_sha256=sha(work / "protocol.json"))


def verify_sources(work, protocol):
    source_dir = work / "source/rescue"
    if Path(__file__).resolve().parent != source_dir.resolve():
        raise ValueError(f"Run from the frozen source directory: {source_dir.parent}")
    for name, expected in protocol["source_sha256"].items():
        if sha(source_dir / name) != expected:
            raise ValueError(f"Frozen source differs: {name}")


def train(work, protocol, split, quartets, split_path):
    fit_root = work / "fits"
    upstream_dir = fit_root / "pretraining"
    locked = {}
    for seed, fold in BLOCKS:
        folder = fit_root / block_name(seed, fold)
        if not folder.exists():
            started = time.monotonic()
            attempt = work / "attempts" / f"{folder.name}-{uuid4().hex[:8]}"
            attempt.mkdir(parents=True)
            stage = attempt / "fit"
            log = attempt / "training.log"
            event(work, "fit_started", seed=seed, fold=fold, log=str(log))
            with log.open("x") as stream:
                subprocess.run(
                    [sys.executable, "-B", "-m", "rescue.transfer_v2", str(quartets), str(split_path),
                     str(upstream_dir), str(stage), "--fold", str(fold), "--seed", str(seed),
                     "--sweeps", str(protocol["fit_settings"]["max_sweeps_per_trial"]), "--train-only"],
                    cwd=work / "source", stdout=stream, stderr=subprocess.STDOUT, check=True,
                )
            shutil.copy2(log, stage / "training.log")
            lock_fit(stage, folder, protocol, split, seed, fold, "new corrected-sampler fit")
            event(work, "fit_finished", seed=seed, fold=fold, seconds=round(time.monotonic() - started, 1))
        locked[folder.name] = verify_fit(folder)
    lock_path = work / "locked-fits.json"
    if lock_path.exists():
        if read_json(lock_path)["blocks"] != locked:
            raise ValueError("Fit hashes differ from the outer-evaluation lock")
        return locked
    checked = audit_checkpoints(fit_root, quartets, split_path)
    if checked["completed_blocks_checked"] != len(BLOCKS) or checked["checkpoints_checked"] != 4 * len(BLOCKS):
        raise ValueError("Every fit and selected checkpoint must pass the pre-evaluation audit")
    write_json(work / "pre-evaluation-checkpoints.json", checked)
    write_json(lock_path, {"protocol_sha256": sha(work / "protocol.json"), "blocks": locked})
    event(work, "all_fits_locked", blocks=len(locked), checkpoints=checked["checkpoints_checked"],
          lock_sha256=sha(lock_path))
    return locked


def score(work, protocol, split, quartets, split_path, locked):
    fit_root = work / "fits"
    scored = work / "evaluated"
    scored.mkdir(exist_ok=True)
    sensitivity = scored / "activity-selection"
    sensitivity.mkdir(exist_ok=True)
    for name in ("protocol.json", "locked-fits.json", "pre-evaluation-checkpoints.json", "k562-splits.json",
                 "reused-development-manifest.json", "corrected-development-check.json", "corrected-metadata-addendum.json"):
        if not (scored / name).exists():
            shutil.copy2(work / name, scored / name)
    if not (scored / "pretraining").exists():
        shutil.copytree(fit_root / "pretraining", scored / "pretraining")
    if not (scored / "source").exists():
        shutil.copytree(work / "source", scored / "source")
    missing = [name for name in locked if not (scored / name).exists()]
    if missing:
        event(work, "outer_evaluation_started", remaining_blocks=len(missing))
        torch.set_num_threads(6)
        data, _ = load_fold(quartets, split, 0)
        device = torch.device("mps")
        for name in missing:
            fitted = fit_root / name
            if verify_fit(fitted) != locked[name]:
                raise ValueError(f"Fit changed before inference: {name}")
            stage = work / "attempts" / f"score-{name}-{uuid4().hex[:8]}"
            stage.mkdir()
            for file in (*FIT_FILES, "fit-lock.json"):
                os.link(fitted / file, stage / file)
            fold = read_json(stage / "settings.json")["fold"]
            evaluate_run(stage, data, split["folds"][fold], split, device)
            stage.rename(scored / name)
            event(work, "outer_block_scored", block=name)
    for name in locked:
        link = sensitivity / name
        if not link.is_symlink():
            link.symlink_to(Path("..") / name / "activity-selection", target_is_directory=True)
    for root in (scored, sensitivity):
        if not (root / "results.json").exists():
            write_json(root / "results.json", aggregate_seeds(split_path, [root / name for name in locked], list(SEEDS)))
        if not (root / "independent-audit.json").exists():
            independent = audit(Path(protocol["cache"]) / "data_satmut.zip", quartets, split_path, root)
            checks = independent["checks"]
            if checks["prediction_rows_checked"] != 361602 or checks["maximum_saved_metric_discrepancy"] >= 5e-6:
                raise ValueError(f"Independent scoring failed: {root}")
            write_json(root / "independent-audit.json", independent)
    if not (scored / "events.jsonl").exists():
        event(work, "completed", independent_prediction_rows_per_selection=361602)
        shutil.copy2(work / "events.jsonl", scored / "events.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare")
    for name in ("cache", "split", "pretraining", "reused_block", "work"):
        setup.add_argument(name, type=Path)
    sub.add_parser("run").add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.command == "prepare":
        prepare(args.cache.resolve(), args.split.resolve(), args.pretraining.resolve(), args.reused_block.resolve(), work)
        return
    with (work / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = read_json(work / "protocol.json")
        verify_sources(work, protocol)
        split_path = work / "k562-splits.json"
        split = read_json(split_path)
        quartets = Path(protocol["cache"]) / "dense-quartets.tsv.gz"
        if sha(split_path) != protocol["fit_settings"]["split_sha256"] or sha(quartets) != split["quartets_sha256"]:
            raise ValueError("Locked inputs changed")
        locked = train(work, protocol, split, quartets, split_path)
        score(work, protocol, split, quartets, split_path, locked)


if __name__ == "__main__":
    main()
