"""Prospective development-only full versus final-readout adaptation control."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
import torch

from .development_diagnostics import evaluate
from .development_experiment import read, write, subset, reports
from .development_fit_metrics import deterministic_objective
from .development_model import DevelopmentMalinoisK562
from .development_objective import population_objective
from .objective_v2 import population_metadata
from .pilot import Element, cycle_batches, load_fold, predict_batch
from .prepare import digest
from .restricted_features import extract_features, FeatureReadout, freeze_for_readout
from .transfer import snapshot
from .transfer_v2 import augmented_batch


HEAD_KEYS = {"activity.11.weight", "activity.11.bias"}


def panel_for(element, item):
    seed = int.from_bytes(hashlib.sha256(element.encode()).digest()[:8], "little") + 20261109
    rng = np.random.default_rng(seed)
    positions = sorted({edit[0] for edit in item.edits})
    withheld = set(rng.choice(positions, 24, replace=False).tolist())
    unused = [i for i, edit in enumerate(item.edits) if edit[0] in withheld]
    available = [i for i, edit in enumerate(item.edits) if edit[0] not in withheld]
    fitting = rng.choice(available, 256, replace=False).tolist()
    return {"fitting": fitting, "unused": unused, "unused_positions": sorted(withheld),
            "probe": fitting[:64]}


def prepare(work, parent, previous_panels):
    work.mkdir()
    source = work / "source/rescue"
    source.mkdir(parents=True)
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copy2(path, source / path.name)
    tests = work / "source/tests"
    tests.mkdir()
    for path in (Path(__file__).resolve().parent.parent / "tests").glob("*.py"):
        shutil.copy2(path, tests / path.name)
    split_path = parent / "k562-splits.json"
    quartets = parent.parent / "dense-quartets.tsv.gz"
    upstream = parent / "fits/pretraining"
    pretraining = read(upstream / "results.json")
    checkpoint = upstream / pretraining["selected_checkpoint"]
    assert digest(checkpoint, "sha256") == pretraining["checkpoint_sha256"]
    assert digest(checkpoint, "sha256") == "06b5949c61d0b2a6bac8a20147755ca9db96f8c33d29a84ab65fd79db3620f03"
    split = read(split_path)
    assert digest(quartets, "sha256") == split["quartets_sha256"]
    development = {**split, "folds": [{**f, "test": []} for f in split["folds"]]}
    previous = read(previous_panels)
    panels, partitions = {}, {}
    for fold in (0, 1):
        data, partition = load_fold(quartets, development, fold)
        assert set(data) == set(partition["train"]) | set(partition["validation"])
        panel = {e: panel_for(e, data[e]) for e in sorted(partition["train"])}
        for e in set(panel) & set(previous):
            assert panel[e] == previous[e], "Prior panel mismatch"
        if fold == 0:
            assert panel == previous
            panel = previous
        panels[str(fold)] = panel
        partitions[str(fold)] = partition
    shutil.copy2(previous_panels, work / "previous-fold0-panels.json")
    write(work / "panels.json", panels)
    write(work / "development-splits.json", development)
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study": "restricted-adaptation-01", "folds": [0, 1], "training_seed": 4762,
        "input_paths": {"quartets": str(quartets), "initializer": str(checkpoint)},
        "input_sha256": {"quartets": digest(quartets, "sha256"), "initializer": digest(checkpoint, "sha256")},
        "split_sha256": digest(work / "development-splits.json", "sha256"),
        "original_split_sha256": digest(split_path, "sha256"),
        "panels_sha256": digest(work / "panels.json", "sha256"),
        "previous_fold0_panels_sha256": digest(previous_panels, "sha256"),
        "source_sha256": {p.name: digest(p, "sha256") for p in sorted(source.glob("*.py"))},
        "tests_sha256": {p.name: digest(p, "sha256") for p in sorted(tests.glob("*.py"))},
        "partitions": partitions,
        "validation_overlap": sorted(set(partitions['0']['validation']) & set(partitions['1']['validation'])),
        "scopes": ["full", "readout"], "arms": ["activity", "aware"],
        "learning_rates": [1e-4, 3e-5, 1e-3], "primary_learning_rate": 1e-4,
        "weights": [.5, .5, .25], "temperature": .5, "weight_decay": 0.,
        "dropout_scale": 0., "orientation_policy": "rc_mean",
        "batchnorm": "running statistics frozen in both; affine trainable only in full",
        "trainable_readout": sorted(HEAD_KEYS),
        "steps": 512, "checks": [0, 50, 150, 256, 512],
        "selection": "fixed final update 512; no selection by development outcomes",
        "training": "64 loci per fold; 256 fixed edits each; two uniform regression visits each; two reliable pairs sampled per locus presentation; identical streams across arms/scopes/rates",
        "feature_cache": "float32 RC-mean features from common unchanged initializer; only fitting inputs cached; final head affine; all reported prediction diagnostics use direct materialized sequence model",
        "fitting_objective": "exact full fitting population and all reliable pairs, initial/final; convergence diagnostic, not arm-comparable loss",
        "primary_diagnostic": "validation macro interaction Spearman at fixed final step, change from initializer, frozen minus full within each objective",
        "other_contrasts": ["aware minus activity within each scope", "difference in differences (readout aware-activity minus full aware-activity)"],
        "sensitivity": "3e-5 and 1e-3 reported separately and exhaustively; no best-rate selection",
        "outer_evaluation": "none; each fold test IDs removed before loading arrays",
        "interpretation": "Exploratory on previously inspected development folds. Two overlapping validation panels are reported separately, one seed. Restricted adaptation benefit under fixed exposure does not by itself establish catastrophic forgetting or aware superiority. Optimization may remain incomplete. No measured parent nomination inputs or measurement-bias subtraction.",
    }
    write(work / "protocol.json", protocol)
    print("PROTOCOL_LOCKED", digest(work / "protocol.json", "sha256"), flush=True)


def make_model(initial, device):
    model = DevelopmentMalinoisK562(0., "rc_mean").to(device)
    model.load_state_dict(initial)
    return model.eval()


def cached_fitting(fitting, model, path, provenance):
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["provenance"] == provenance
    else:
        saved = {"provenance": provenance, "features": {}}
        for e, item in fitting.items():
            codes = torch.cat((item.parents, item.mutants.flatten(0, 1)))
            features = extract_features(model, codes)
            saved["features"][e] = {"parents": features[:2], "mutants": features[2:].reshape(-1, 2, 140)}
        with path.open("xb") as stream:
            torch.save(saved, stream)
    assert set(saved["features"]) == set(fitting)
    return {e: Element(saved["features"][e]["parents"], saved["features"][e]["mutants"],
                       item.measured, item.errors, item.edits) for e, item in fitting.items()}


def fit_trial(fitting, features, probe, unused, validation, initial, config, arm, scope,
              fold, protocol, destination, device=None, baseline=None):
    if destination.exists():
        result = read(destination / "result.json")
        for name, expected in result["checkpoint_sha256"].items():
            assert digest(destination / name, "sha256") == expected
        return result
    attempt = destination.with_name(destination.name + "-attempt-" + uuid4().hex[:8])
    attempt.mkdir()
    device = torch.device("mps") if device is None else torch.device(device)
    seed = protocol["training_seed"]
    torch.manual_seed(seed)
    rng, pair_rng = np.random.default_rng(seed), np.random.default_rng(seed + 509)
    model = make_model(initial, device)
    initial_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    if scope == "readout":
        freeze_for_readout(model)
        train_model, train_data = FeatureReadout.from_model(model), features
    elif scope == "full":
        train_model, train_data = model, fitting
    else:
        raise ValueError("Unknown trainable scope")
    parameters = [p for p in train_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.)
    metadata = {e: population_metadata(item.measured, item.errors) for e, item in fitting.items()}
    counts = {e: len(item.edits) for e, item in fitting.items()}
    assert len(counts) % 8 == 0 and len(set(counts.values())) == 1
    total_steps = protocol["steps"]
    rounds = (total_steps + len(counts) // 8 - 1) // (len(counts) // 8)
    visited = {e: np.zeros(n, dtype=np.int64) for e, n in counts.items()}
    exposure = hashlib.sha256()
    start = time.monotonic()
    initial_report = reports(model, probe, unused, validation, device) if baseline is None else baseline["reports"]
    initial_objective = (deterministic_objective(model, fitting, config, arm, device)
                         if baseline is None else baseline["objectives"][arm])
    history = [{"step": 0, "reports": initial_report}]
    pair_presentations = 0
    loss_window = []
    for step, (elements, indices) in enumerate(cycle_batches(counts, rng, rounds, 8, 8), 1):
        if scope == "full":
            train_model.train().freeze_batchnorm_stats()
        else:
            train_model.train()
        for e, ix in zip(elements, indices):
            visited[e][ix] += 1
        # Hash RNG state before augmentation, which determines exactly the same pairs.
        exposure.update(json.dumps({"elements": list(map(str, elements)), "indices": [ix.tolist() for ix in indices],
                                    "pair_rng": pair_rng.bit_generator.state}, sort_keys=True).encode())
        codes, target, errors, flags = augmented_batch(train_data, elements, indices, metadata, pair_rng, device)
        pair_presentations += 2 * sum(flags)
        predicted = predict_batch(train_model, codes, shared_dropout=True)
        loss, parts = population_objective(
            predicted[:, :8], target, errors, [counts[e] for e in elements],
            [metadata[e]["effect_weight_sum"] for e in elements],
            [metadata[e]["interaction_weight_sum"] for e in elements],
            predicted[:, 8:].reshape(len(elements), 2, 2, 4), flags,
            aware=arm == "aware", weights=config["weights"], temperature=config["temperature"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite restricted-adaptation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 5.)
        optimizer.step()
        loss_window.append(float(loss.detach()))
        if step in protocol["checks"]:
            if scope == "readout":
                train_model.copy_to_model(model)
            evaluated = reports(model, probe, unused, validation, device)
            history.append({"step": step, "reports": evaluated, "training_loss": float(loss.detach()),
                            "components": {k: float(v.detach()) for k, v in parts.items()},
                            "preclip_gradient_norm": float(norm),
                            "mean_last_50_training_loss": float(np.mean(loss_window[-50:]))})
            print(destination.name, "CHECK", step, {k: evaluated["validation"]["macro"][k]
                  for k in ("interaction_spearman", "top5_utility", "activity_mae")}, flush=True)
        if step == total_steps:
            break
    if scope == "readout":
        train_model.copy_to_model(model)
    visits, remainder = divmod(total_steps * 64, sum(counts.values()))
    assert remainder == 0 and all(np.all(v == visits) for v in visited.values())
    assert all(torch.equal(initial_buffers[k], v) for k, v in model.named_buffers())
    final_state = snapshot(model)
    changed = sorted(k for k, value in final_state.items() if not torch.equal(value, initial[k]))
    if scope == "readout":
        assert set(changed) <= HEAD_KEYS
    final_objective = deterministic_objective(model, fitting, config, arm, device)
    final_fitting = evaluate(model, fitting, list(fitting), device)
    with (attempt / "final.pt").open("xb") as stream:
        torch.save(final_state, stream)
    result = {"trial_name": destination.name, "fold": fold, "scope": scope, "arm": arm,
              "config": config, "history": history, "total_steps": total_steps,
              "trainable_parameters": sum(p.numel() for p in parameters),
              "fitting_candidates": sum(counts.values()), "candidate_coverage": sum(int(np.count_nonzero(v)) for v in visited.values()),
              "uniform_regression_visits_per_candidate": visits, "exposure_sha256": exposure.hexdigest(),
              "reliable_pair_presentations": pair_presentations,
              "reliable_preference_pairs_by_locus": {e: len(m["pairs"]) for e, m in metadata.items()},
              "frozen_buffers_verified": True, "changed_state_keys": changed,
              "initial_fitting_objective": initial_objective, "final_fitting_objective": final_objective,
              "final_full_fitting": final_fitting,
              "checkpoint_sha256": {"final.pt": digest(attempt / "final.pt", "sha256")},
              "wall_seconds": time.monotonic() - start}
    write(attempt / "result.json", result)
    attempt.rename(destination)
    print("TRIAL_COMPLETE", destination.name, round(result["wall_seconds"], 1), flush=True)
    return result


def execute(work):
    protocol = read(work / "protocol.json")
    assert Path(__file__).parent.resolve() == (work / "source/rescue").resolve()
    for name, expected in protocol["source_sha256"].items():
        assert digest(Path(__file__).with_name(name), "sha256") == expected
    for name, path in protocol["input_paths"].items():
        assert digest(Path(path), "sha256") == protocol["input_sha256"][name]
    for name, key in (("panels.json", "panels_sha256"), ("development-splits.json", "split_sha256")):
        assert digest(work / name, "sha256") == protocol[key]
    if (work / "results.json").exists():
        print("ALREADY_COMPLETE", flush=True)
        return
    torch.set_num_threads(6)
    device = torch.device("mps")
    split, panels = read(work / "development-splits.json"), read(work / "panels.json")
    initial = torch.load(protocol["input_paths"]["initializer"], map_location="cpu", weights_only=True)
    trials, caches = [], {}
    for fold in protocol["folds"]:
        data, partition = load_fold(Path(protocol["input_paths"]["quartets"]), split, fold)
        assert not partition["test"] and set(data) == set(partition["train"]) | set(partition["validation"])
        panel = panels[str(fold)]
        fitting = {e: subset(data[e], p["fitting"]) for e, p in panel.items()}
        probe = {e: subset(data[e], p["probe"]) for e, p in panel.items()}
        unused = {e: subset(data[e], p["unused"]) for e, p in panel.items()}
        validation = {e: data[e] for e in partition["validation"]}
        path = work / f"features-fold-{fold}.pt"
        provenance = {"fold": fold, "input_sha256": protocol["input_sha256"],
                      "panels_sha256": protocol["panels_sha256"], "source_sha256": protocol["source_sha256"],
                      "orientation_policy": "rc_mean", "dtype": "float32"}
        initial_model = make_model(initial, device)
        features = cached_fitting(fitting, initial_model, path, provenance)
        caches[path.name] = digest(path, "sha256")
        # Dropout is zero and all trial initializers are identical. Reuse these
        # deterministic reports instead of repeating the same inference 12 times.
        baseline = {"reports": reports(initial_model, probe, unused, validation, device),
                    "objectives": {arm: deterministic_objective(initial_model, fitting, protocol, arm, device)
                                   for arm in protocol["arms"]}}
        for lr in protocol["learning_rates"]:
            config = {"learning_rate": lr, "weights": protocol["weights"], "temperature": protocol["temperature"],
                      "dropout_scale": 0., "weight_decay": 0.}
            for scope in protocol["scopes"]:
                for arm in protocol["arms"]:
                    name = f"fold-{fold}-lr-{lr:g}-{scope}-{arm}"
                    trials.append(fit_trial(fitting, features, probe, unused, validation, initial, config,
                                            arm, scope, fold, protocol, work / name, device, baseline))
    write(work / "results.json", {"protocol_sha256": digest(work / "protocol.json", "sha256"),
                                  "trials": trials, "feature_cache_sha256": caches,
                                  "outer_test_predictions": 0, "interpretation": protocol["interpretation"]})
    print("STUDY_COMPLETE", len(trials), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--previous-panels", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.parent is None or args.previous_panels is None:
            parser.error("prepare requires --parent and --previous-panels")
        prepare(args.work.resolve(), args.parent.resolve(), args.previous_panels.resolve())
    else:
        with (args.work / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args.work.resolve())


if __name__ == "__main__":
    main()
