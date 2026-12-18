"""Matched development test of starting-point regularization for new loci.

The training loop is versioned from restricted_experiment.fit_trial. The only
optimization intervention is an explicit non-readout L2 starting-point penalty.
"""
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
from .anchoring import StartingPointPenalty, drift
from .development_diagnostics import evaluate
from .development_experiment import read, write, subset, reports
from .development_fit_metrics import deterministic_objective
from .development_objective import population_objective
from .objective_v2 import population_metadata
from .pilot import cycle_batches, load_fold, predict_batch
from .prepare import digest
from .restricted_experiment import make_model
from .transfer import snapshot
from .transfer_v2 import augmented_batch

def fit_trial(fitting, probe, unused, validation, initial, config, arm, fold,
              protocol, destination, device=None, baseline=None):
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
    train_model, train_data = model, fitting
    strength = config["anchor_strength"]
    anchor = StartingPointPenalty(model, initial, strength)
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
        train_model.train().freeze_batchnorm_stats()
        for e, ix in zip(elements, indices):
            visited[e][ix] += 1
        # Hash RNG state before augmentation, which determines exactly the same pairs.
        exposure.update(json.dumps({"elements": list(map(str, elements)), "indices": [ix.tolist() for ix in indices],
                                    "pair_rng": pair_rng.bit_generator.state}, sort_keys=True).encode())
        codes, target, errors, flags = augmented_batch(train_data, elements, indices, metadata, pair_rng, device)
        pair_presentations += 2 * sum(flags)
        predicted = predict_batch(train_model, codes, shared_dropout=True)
        data_loss, parts = population_objective(
            predicted[:, :8], target, errors, [counts[e] for e in elements],
            [metadata[e]["effect_weight_sum"] for e in elements],
            [metadata[e]["interaction_weight_sum"] for e in elements],
            predicted[:, 8:].reshape(len(elements), 2, 2, 4), flags,
            aware=arm == "aware", weights=config["weights"], temperature=config["temperature"])
        anchor_loss = anchor()
        loss = data_loss if not strength else data_loss + anchor_loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite restricted-adaptation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 5.)
        optimizer.step()
        loss_window.append(float(loss.detach()))
        if step in protocol["checks"]:
            evaluated = reports(model, probe, unused, validation, device)
            history.append({"step": step, "reports": evaluated, "training_loss": float(loss.detach()),
                            "components": {k: float(v.detach()) for k, v in parts.items()},
                            "data_loss": float(data_loss.detach()), "anchor_loss": float(anchor_loss.detach()),
                            "preclip_gradient_norm": float(norm),
                            "mean_last_50_training_loss": float(np.mean(loss_window[-50:]))})
            print(destination.name, "CHECK", step, {k: evaluated["validation"]["macro"][k]
                  for k in ("interaction_spearman", "top5_utility", "activity_mae")}, flush=True)
        if step == total_steps:
            break
    visits, remainder = divmod(total_steps * 64, sum(counts.values()))
    assert remainder == 0 and all(np.all(v == visits) for v in visited.values())
    assert all(torch.equal(initial_buffers[k], v) for k, v in model.named_buffers())
    final_state = snapshot(model)
    changed = sorted(k for k, value in final_state.items() if not torch.equal(value, initial[k]))
    final_objective = deterministic_objective(model, fitting, config, arm, device)
    final_fitting = evaluate(model, fitting, list(fitting), device)
    with (attempt / "final.pt").open("xb") as stream:
        torch.save(final_state, stream)
    result = {"trial_name": destination.name, "fold": fold, "seed": seed, "anchor_strength": strength, "arm": arm,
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
              "wall_seconds": time.monotonic() - start, "state_drift": drift(final_state, initial),
              "reused": False, "final_anchor_loss": .5 * strength * drift(final_state, initial)["feature_squared_distance"]}
    write(attempt / "result.json", result)
    attempt.rename(destination)
    print("TRIAL_COMPLETE", destination.name, round(result["wall_seconds"], 1), flush=True)
    return result


def trial_name(fold, seed, strength, arm):
    return f"fold-{fold}-seed-{seed}-anchor-{strength:g}-{arm}"


def prepare(work, previous):
    previous_protocol = read(previous / "protocol.json")
    previous_results = read(previous / "results.json")
    assert previous_results["protocol_sha256"] == digest(previous / "protocol.json", "sha256")
    for key, path in previous_protocol["input_paths"].items():
        assert digest(Path(path), "sha256") == previous_protocol["input_sha256"][key]
    work.mkdir()
    (work / "source").mkdir()
    repo_root = Path(__file__).resolve().parent.parent
    for directory in ("rescue", "tests"):
        target = work / "source" / directory
        target.mkdir()
        for path in (repo_root / directory).glob("*.py"):
            shutil.copy2(path, target / path.name)
    analysis_source = Path("results/anchored-transfer-2026-11-10/analyze.py")
    shutil.copy2(analysis_source, work / "source/analysis.py")
    for name, key in (("panels.json", "panels_sha256"), ("development-splits.json", "split_sha256")):
        assert digest(previous / name, "sha256") == previous_protocol[key]
        shutil.copy2(previous / name, work / name)
    reuse = {}
    for trial in previous_results["trials"]:
        if trial["scope"] != "full" or trial["config"]["learning_rate"] != 1e-4:
            continue
        folder = previous / trial["trial_name"]
        name = trial_name(trial["fold"], 4762, 0., trial["arm"])
        assert digest(folder / "final.pt", "sha256") == trial["checkpoint_sha256"]["final.pt"]
        reuse[name] = {"directory": str(folder), "checkpoint_sha256": trial["checkpoint_sha256"]["final.pt"],
                       "result_sha256": digest(folder / "result.json", "sha256")}
    assert len(reuse) == 4
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "study": "anchored-transfer-01",
        "method_reference": "https://proceedings.mlr.press/v80/li18a.html",
        "hypothesis": "Allowing adaptation while penalizing departure from pretrained features may improve transfer to unseen validation loci compared with unrestricted fitting.",
        "input_paths": previous_protocol["input_paths"], "input_sha256": previous_protocol["input_sha256"],
        "split_sha256": previous_protocol["split_sha256"], "panels_sha256": previous_protocol["panels_sha256"],
        "original_split_sha256": previous_protocol["original_split_sha256"],
        "partitions": previous_protocol["partitions"], "validation_overlap": previous_protocol["validation_overlap"],
        "previous_protocol_sha256": digest(previous / "protocol.json", "sha256"),
        "previous_results_sha256": digest(previous / "results.json", "sha256"), "reused_controls": reuse,
        "source_sha256": {p.name: digest(p, "sha256") for p in sorted((work / "source/rescue").glob("*.py"))},
        "tests_sha256": {p.name: digest(p, "sha256") for p in sorted((work / "source/tests").glob("*.py"))},
        "analysis_source_sha256": digest(analysis_source, "sha256"),
        "folds": [0, 1], "seeds": [4762, 4763], "arms": ["activity", "aware"],
        "anchor_strengths": [0., .01, .1], "primary_anchor_strength": .01,
        "penalty": "lambda/2 * sum squared parameter displacement from common initializer, excluding activity.11 weight and bias. Buffers excluded; final readout unpenalized. Explicit loss before gradient clipping, not optimizer weight decay.",
        "strength_rationale": "Earlier unpenalized primary checkpoints have non-readout squared displacement 30.42 to 34.98. Lambda .01 would contribute .152 to .175 at those fixed states, comparable to final activity fitting loss; .1 is a prespecified stronger sensitivity. Chosen from prior training-state displacement, not new validation outcomes.",
        "learning_rate": 1e-4, "weight_decay": 0., "dropout_scale": 0., "orientation_policy": "rc_mean",
        "batchnorm": "running statistics frozen; affine parameters trainable and anchored",
        "weights": [.5, .5, .25], "temperature": .5,
        "steps": 512, "checks": [0, 50, 150, 256, 512], "selection": "fixed final update; no winner selection",
        "sampling": "identical prior panels, 256 fitting edits and 24 unused positions per training locus; paired streams across strengths and arms within fold/seed; two complete regression visits each",
        "primary_outcomes": ["top5_restoration", "top5_utility"],
        "supporting_outcomes": ["top5_disturbance", "interaction_spearman", "interaction_mae", "effect_spearman", "interaction_zero_mse_skill", "activity_mae"],
        "contrasts": ["anchored minus unanchored within each objective", "aware minus activity within each strength", "difference in differences"],
        "analysis": "Average paired differences across the two seeds within locus, then equally across loci. Report each fold separately; 10000 paired-locus bootstrap draws, seed 20261110, percentile 95% descriptive intervals conditional on fitted models. Do not pool overlapping folds or treat seeds/edits as independent loci. Report per-seed contrasts and all strengths.",
        "advance_rule": "A candidate generalization improvement requires primary-anchor aware-minus-unanchored-aware restoration and utility point differences both positive in both folds; an incremental aware advantage separately requires aware-minus-activity restoration and utility both positive within the primary anchor in both folds. Interval inclusion of zero limits evidence; sensitivity-only success does not satisfy the primary rule.",
        "zero_control_audit": "Retrain fold0 seed4762 activity lambda0 for 512 updates and compare final predictions/state/history against reused control; abort further fits on non-reproduction.",
        "outer_evaluation": "Each fold's own test IDs excluded before loading its data. No outer-test predictions; cross-fold locus roles can differ.",
        "interpretation": "Exploratory on repeatedly examined development folds and one upstream initializer. Two seeds only partially probe optimization variability. No change to measured-parent information, gamma, eligibility or utility; no measurement-noise subtraction. Restricted weight drift does not itself establish preserved biological information or convergence.",
    }
    write(work / "protocol.json", protocol)
    print("PROTOCOL_LOCKED", digest(work / "protocol.json", "sha256"), flush=True)


def reused_control(work, name, reference, initial):
    destination = work / name
    if destination.exists():
        result = read(destination / "result.json")
        assert digest(destination / "final.pt", "sha256") == reference["checkpoint_sha256"]
        return result
    source = Path(reference["directory"])
    assert digest(source / "result.json", "sha256") == reference["result_sha256"]
    assert digest(source / "final.pt", "sha256") == reference["checkpoint_sha256"]
    original = read(source / "result.json")
    assert original["scope"] == "full" and original["total_steps"] == 512
    destination.mkdir()
    shutil.copy2(source / "final.pt", destination / "final.pt")
    state = torch.load(destination / "final.pt", map_location="cpu", weights_only=True)
    result = {**original, "trial_name": name, "seed": 4762, "anchor_strength": 0.,
              "config": {**original["config"], "anchor_strength": 0.}, "reused": True,
              "reuse_provenance": reference, "state_drift": drift(state, initial), "final_anchor_loss": 0.}
    write(destination / "result.json", result)
    return result


def audit_zero_control(work, arguments, reference):
    result = fit_trial(**arguments, destination=work / "zero-control-reproduction")
    expected = torch.load(work / reference["trial_name"] / "final.pt", map_location="cpu", weights_only=True)
    actual = torch.load(work / "zero-control-reproduction/final.pt", map_location="cpu", weights_only=True)
    maximum = max(float((actual[k].double() - expected[k].double()).abs().max()) for k in actual)
    assert maximum == 0., maximum
    assert result["exposure_sha256"] == reference["exposure_sha256"]
    assert result["final_fitting_objective"] == reference["final_fitting_objective"]
    assert all(a["reports"] == b["reports"] for a, b in zip(result["history"], reference["history"]))
    audit = {"state_maximum_absolute_difference": maximum, "all_diagnostic_reports_exactly_equal": True,
             "exposure_equal": True, "reference_trial": reference["trial_name"],
             "reproduction_checkpoint_sha256": result["checkpoint_sha256"]["final.pt"],
             "wall_seconds": result["wall_seconds"]}
    if (work / "zero-control-audit.json").exists():
        assert read(work / "zero-control-audit.json") == audit
    else:
        write(work / "zero-control-audit.json", audit)
    print("ZERO_CONTROL_REPRODUCED", maximum, flush=True)


def execute(work):
    protocol = read(work / "protocol.json")
    assert Path(__file__).parent.resolve() == (work / "source/rescue").resolve()
    for name, value in protocol["source_sha256"].items():
        assert digest(Path(__file__).with_name(name), "sha256") == value
    for name, path in protocol["input_paths"].items():
        assert digest(Path(path), "sha256") == protocol["input_sha256"][name]
    for name, key in (("panels.json", "panels_sha256"), ("development-splits.json", "split_sha256")):
        assert digest(work / name, "sha256") == protocol[key]
    if (work / "results.json").exists():
        print("ALREADY_COMPLETE", flush=True)
        return
    torch.set_num_threads(6)
    device = torch.device("mps")
    initial = torch.load(protocol["input_paths"]["initializer"], map_location="cpu", weights_only=True)
    split, panels = read(work / "development-splits.json"), read(work / "panels.json")
    trials = []
    for fold in protocol["folds"]:
        data, partition = load_fold(Path(protocol["input_paths"]["quartets"]), split, fold)
        assert not partition["test"] and set(data) == set(partition["train"]) | set(partition["validation"])
        panel = panels[str(fold)]
        fitting = {e: subset(data[e], p["fitting"]) for e, p in panel.items()}
        probe = {e: subset(data[e], p["probe"]) for e, p in panel.items()}
        unused = {e: subset(data[e], p["unused"]) for e, p in panel.items()}
        validation = {e: data[e] for e in partition["validation"]}
        # The common initial reports are reused from independently verified prior controls.
        controls = {arm: reused_control(work, trial_name(fold, 4762, 0., arm),
                     protocol["reused_controls"][trial_name(fold, 4762, 0., arm)], initial) for arm in protocol["arms"]}
        baseline = {"reports": controls["activity"]["history"][0]["reports"],
                    "objectives": {a: c["initial_fitting_objective"] for a, c in controls.items()}}
        for seed in protocol["seeds"]:
            for strength in protocol["anchor_strengths"]:
                config = {"learning_rate": protocol["learning_rate"], "weights": protocol["weights"],
                          "temperature": protocol["temperature"], "dropout_scale": 0., "weight_decay": 0.,
                          "anchor_strength": strength}
                for arm in protocol["arms"]:
                    name = trial_name(fold, seed, strength, arm)
                    arguments = dict(fitting=fitting, probe=probe, unused=unused, validation=validation,
                                     initial=initial, config=config, arm=arm, fold=fold,
                                     protocol={**protocol, "training_seed": seed}, device=device, baseline=baseline)
                    if seed == 4762 and strength == 0.:
                        trial = controls[arm]
                        if fold == 0 and arm == "activity":
                            audit_zero_control(work, arguments, trial)
                    else:
                        trial = fit_trial(**arguments, destination=work / name)
                    trials.append(trial)
    write(work / "results.json", {"protocol_sha256": digest(work / "protocol.json", "sha256"),
                                  "trials": trials, "reused_controls": 4, "new_study_fits": 20,
                                  "additional_zero_control_fit": 1, "outer_test_predictions": 0,
                                  "interpretation": protocol["interpretation"]})
    print("STUDY_COMPLETE", len(trials), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.previous is None:
            parser.error("prepare requires --previous")
        prepare(args.work.resolve(), args.previous.resolve())
    else:
        with (args.work / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args.work.resolve())


if __name__ == "__main__":
    main()

