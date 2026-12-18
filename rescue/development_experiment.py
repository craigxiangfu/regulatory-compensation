"""Locked development-only study of conditional learning and bounded tuning."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
import torch

from .development_diagnostics import evaluate
from .development_fit_metrics import deterministic_objective
from .development_model import DevelopmentMalinoisK562
from .development_objective import population_objective
from .objective_v2 import population_metadata
from .pilot import Element, cycle_batches, load_fold, predict_batch
from .prepare import digest
from .transfer import snapshot
from .transfer_v2 import augmented_batch


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def subset(item, indices):
    ix = np.asarray(indices, dtype=np.int64)
    return Element(item.parents, item.mutants[ix], item.measured[ix], item.errors[ix],
                   [item.edits[i] for i in ix])


def configurations():
    slots = []
    for a, lr in ((-1, 3e-5), (1, 1e-4)):
        for b, dropout in ((-1, .25), (1, 1.)):
            for c, decay in ((-1, 0.), (1, .01)):
                level = lambda sign, low, high: low if sign == -1 else high
                slots.append({"slot": len(slots), "learning_rate": lr,
                              "dropout_scale": dropout, "weight_decay": decay,
                              "weights": [level(a*b, .25, 1.), level(a*c, .25, 1.),
                                          level(b*c, .125, .5)],
                              "temperature": level(a*b*c, .25, 1.)})
    return slots


def prepare(work, parent):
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
    split = read(split_path)
    assert digest(quartets, "sha256") == split["quartets_sha256"]
    assert digest(checkpoint, "sha256") == pretraining["checkpoint_sha256"]
    dev_split = {**split, "folds": [{**f, "test": []} for f in split["folds"]]}
    data, partition = load_fold(quartets, dev_split, 0)
    assert set(data) == set(partition["train"]) | set(partition["validation"])
    panels = {}
    for element in sorted(partition["train"]):
        item = data[element]
        assert len({tuple(edit) for edit in item.edits}) == len(item.edits)
        seed = int.from_bytes(hashlib.sha256(element.encode()).digest()[:8], "little") + 20261109
        rng = np.random.default_rng(seed)
        positions = sorted({edit[0] for edit in item.edits})
        withheld = set(rng.choice(positions, 24, replace=False).tolist())
        unused = [i for i, edit in enumerate(item.edits) if edit[0] in withheld]
        available = [i for i, edit in enumerate(item.edits) if edit[0] not in withheld]
        fitting = rng.choice(available, 256, replace=False).tolist()
        assert set(fitting).isdisjoint(unused)
        assert {item.edits[i][0] for i in fitting}.isdisjoint(withheld)
        panels[element] = {"fitting": fitting, "unused": unused,
                           "unused_positions": sorted(withheld), "probe": fitting[:64]}
    write(work / "panels.json", panels)
    write(work / "development-splits.json", dev_split)
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study": "development-repair-01", "fold": 0, "training_seed": 4762,
        "input_paths": {"quartets": str(quartets), "initializer": str(checkpoint)},
        "input_sha256": {"quartets": digest(quartets, "sha256"),
                         "initializer": digest(checkpoint, "sha256")},
        "split_sha256": digest(work / "development-splits.json", "sha256"),
        "original_split_sha256": digest(split_path, "sha256"),
        "panels_sha256": digest(work / "panels.json", "sha256"),
        "source_sha256": {p.name: digest(p, "sha256") for p in sorted(source.glob("*.py"))},
        "data": "64 fitting loci, 256 fixed fitting edits each; 24 other mutation positions/locus never enter fitting or preference labels. All 16 validation loci/candidates. No test arrays.",
        "orientation_policy": "rc_mean", "batchnorm": "running statistics frozen; affine trainable",
        "dropout": "shared across all candidates and both orientations within each locus",
        "controls": {"loci": sorted(partition["train"])[:8], "fitting_edits": 64,
                     "steps": 200, "dropout_scales": [.25, 1.], "learning_rate": 1e-4,
                     "weights": [.5, .5, .25], "temperature": .5,
                     "selection": "fixed final update; fitting diagnostic only"},
        "trials": configurations(), "sweeps": 2,
        "selection": "maximum validation observed top-five utility; lower smooth-L1 activity loss (beta 0.5) breaks ties; step zero eligible",
        "checks": "0,50,150,one full fitting-pool sweep,two full sweeps",
        "scheduler": "none; constant learning rate, equal fixed exposure and checks for all trials",
        "tuning_budget": "eight unique common optimizer/dropout settings per arm; aware adds fractional-factorial weights and temperature. Same candidate pool and 512 updates each. Not a factorial attribution study.",
        "competence_gate": {
            "purpose": "heuristic decision about further compute, not efficacy evidence or a significance test",
            "rule": "at least one utility-selected arm has interaction rho >=0.15 and mean effect rho >=0.30 on BOTH unused positions and validation loci, with positive effect and interaction MSE skill against zero on unused positions; every required metric must be defined at >=90% of loci",
            "requires_aware_advantage": False, "requires_positive_utility": False},
        "outer_evaluation": "none in this study, regardless of gate; any later full comparison requires a separately frozen protocol",
        "interpretation": "Exploratory development on previously examined folds; validation selects checkpoints and recipes. No independent efficacy claim. Common parents are shared by fitting and unused edits; unused position generalization is not unseen-locus generalization. No measurement-bias subtraction.",
    }
    write(work / "protocol.json", protocol)
    print("PROTOCOL_LOCKED", digest(work / "protocol.json", "sha256"), flush=True)


def validation_key(report):
    m = report["macro"]
    if m["top5_utility"] is None:
        raise ValueError("No eligible validation loci")
    return m["top5_utility"], -m["activity_loss"]


def passes_competence(selection):
    panels = {p: selection["reports"][p]["macro"] for p in ("unused_positions", "validation")}
    for name in panels:
        report = selection["reports"][name]
        required_names = ["interaction_spearman", "high_effect_spearman", "low_effect_spearman"]
        if name == "unused_positions":
            required_names += ["effect_zero_mse_skill", "interaction_zero_mse_skill"]
        if any(report["defined_loci"][metric] < .9 * len(report["per_element"]) for metric in required_names):
            return False
    for metrics in panels.values():
        required = [metrics[k] for k in ("interaction_spearman", "high_effect_spearman", "low_effect_spearman")]
        if any(value is None or not isfinite(value) for value in required):
            return False
        interaction, high, low = required
        if interaction < .15 or (high + low) / 2 < .30:
            return False
    skills = [panels["unused_positions"][key] for key in ("effect_zero_mse_skill", "interaction_zero_mse_skill")]
    return all(value is not None and isfinite(value) and value > 0 for value in skills)


def reports(model, fit_probe, unused, validation, device):
    return {name: evaluate(model, data, list(data), device)
            for name, data in (("fitting_probe", fit_probe), ("unused_positions", unused),
                               ("validation", validation))}


def constant_reference(fitting, panels):
    def activities(item):
        return np.concatenate((item.measured[0, :2].numpy(), item.measured[:, 2:].numpy().ravel()))
    constant = float(np.mean([activities(item).mean() for item in fitting.values()]))
    output = {"training_only_constant": constant, "panels": {}}
    for name, data in panels.items():
        rows = [{"element": e, "activity_mae": float(np.abs(activities(item) - constant).mean()),
                 "activity_mse": float(np.square(activities(item) - constant).mean())}
                for e, item in data.items()]
        output["panels"][name] = {"per_element": rows,
                                  "macro": {key: float(np.mean([row[key] for row in rows]))
                                            for key in ("activity_mae", "activity_mse")}}
    return output


def fit_trial(fitting, probe, unused, validation, initial, config, arm, protocol, destination,
              fixed_steps=None):
    if destination.exists():
        report = read(destination / "result.json")
        for name, expected in report["checkpoint_sha256"].items():
            assert digest(destination / name, "sha256") == expected
        return report
    attempt = destination.with_name(destination.name + "-attempt-" + uuid4().hex[:8])
    attempt.mkdir()
    seed = protocol["training_seed"]
    torch.manual_seed(seed)
    rng, pair_rng = np.random.default_rng(seed), np.random.default_rng(seed + 509)
    device = torch.device("mps")
    model = DevelopmentMalinoisK562(config["dropout_scale"], protocol["orientation_policy"]).to(device)
    model.load_state_dict(initial)
    initial_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    metadata = {e: population_metadata(item.measured, item.errors) for e, item in fitting.items()}
    counts = {e: len(item.edits) for e, item in fitting.items()}
    assert len(counts) % 8 == 0 and len(set(counts.values())) == 1
    steps_per_sweep = ceil(max(counts.values()) / 8) * (len(counts) // 8)
    total_steps = fixed_steps or protocol["sweeps"] * steps_per_sweep
    rounds = ceil(total_steps / (len(counts) // 8))
    checks = {0, total_steps} if fixed_steps else {0, 50, 150, steps_per_sweep, total_steps}
    start = time.monotonic()
    initial_reports = reports(model, probe, unused, validation, device)
    initial_fitting_objective = deterministic_objective(model, fitting, config, arm, device) if fixed_steps else None
    history = [{"step": 0, "reports": initial_reports}]
    selected = {policy: {"step": 0, "reports": initial_reports, "state": snapshot(model)}
                for policy in ("utility", "activity")}
    best = {"utility": validation_key(initial_reports["validation"]),
            "activity": (-initial_reports["validation"]["macro"]["activity_loss"],)}
    visited = {e: np.zeros(n, dtype=np.int64) for e, n in counts.items()}
    pair_presentations = 0
    for step, (elements, indices) in enumerate(cycle_batches(counts, rng, rounds, 8, 8), 1):
        model.train().freeze_batchnorm_stats()
        for e, ix in zip(elements, indices):
            visited[e][ix] += 1
        codes, target, errors, flags = augmented_batch(fitting, elements, indices, metadata, pair_rng, device)
        pair_presentations += 2 * sum(flags)
        predicted = predict_batch(model, codes, shared_dropout=True)
        loss, parts = population_objective(
            predicted[:, :8], target, errors, [counts[e] for e in elements],
            [metadata[e]["effect_weight_sum"] for e in elements],
            [metadata[e]["interaction_weight_sum"] for e in elements],
            predicted[:, 8:].reshape(len(elements), 2, 2, 4), flags,
            aware=arm == "aware", weights=config["weights"], temperature=config["temperature"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite development loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step in checks:
            evaluated = reports(model, probe, unused, validation, device)
            history.append({"step": step, "reports": evaluated,
                            "training_loss": float(loss.detach()),
                            "components": {k: float(v.detach()) for k, v in parts.items()},
                            "preclip_gradient_norm": float(norm)})
            keys = {"utility": validation_key(evaluated["validation"]),
                    "activity": (-evaluated["validation"]["macro"]["activity_loss"],)}
            for policy, key in keys.items():
                if key > best[policy]:
                    selected[policy] = {"step": step, "reports": evaluated, "state": snapshot(model)}
                    best[policy] = key
            print(destination.name, "CHECK", step,
                  {k: evaluated["validation"]["macro"][k] for k in
                   ("top5_utility", "interaction_spearman", "activity_mae")}, flush=True)
        if step == total_steps:
            break
    expected_visits, remainder = divmod(total_steps * 8 * 8, sum(counts.values()))
    assert remainder == 0 and all(np.all(visits == expected_visits) for visits in visited.values())
    assert all(torch.equal(initial_buffers[k], v) for k, v in model.named_buffers())
    final_report = evaluate(model, fitting, list(fitting), device)
    final_fitting_objective = deterministic_objective(model, fitting, config, arm, device) if fixed_steps else None
    states = {"final": snapshot(model), **{policy: value.pop("state") for policy, value in selected.items()}}
    hashes = {}
    for name, state in states.items():
        path = attempt / (name + ".pt")
        with path.open("xb") as stream:
            torch.save(state, stream)
        hashes[path.name] = digest(path, "sha256")
    result = {"arm": arm, "config": config, "history": history, "selection": selected,
              "final_full_fitting": final_report, "total_steps": total_steps,
              "candidate_coverage": sum(int(np.count_nonzero(v)) for v in visited.values()),
              "fitting_candidates": sum(counts.values()), "frozen_buffers_verified": True,
              "uniform_regression_visits_per_candidate": expected_visits,
              "reliable_preference_pairs_by_locus": {e: len(m["pairs"]) for e, m in metadata.items()},
              "reliable_pair_presentations": pair_presentations,
              "initial_fitting_objective": initial_fitting_objective,
              "final_fitting_objective": final_fitting_objective,
              "checkpoint_sha256": hashes, "wall_seconds": time.monotonic() - start}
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
        print("ALREADY_COMPLETE", work / "results.json", flush=True)
        return
    torch.set_num_threads(6)
    split, panels = read(work / "development-splits.json"), read(work / "panels.json")
    data, partition = load_fold(Path(protocol["input_paths"]["quartets"]), split, 0)
    assert not partition["test"] and set(data) == set(partition["train"]) | set(partition["validation"])
    fitting = {e: subset(data[e], panel["fitting"]) for e, panel in panels.items()}
    probe = {e: subset(data[e], panel["probe"]) for e, panel in panels.items()}
    unused = {e: subset(data[e], panel["unused"]) for e, panel in panels.items()}
    validation = {e: data[e] for e in partition["validation"]}
    constant = constant_reference(fitting, {"fitting": fitting, "unused_positions": unused,
                                            "validation": validation})
    initial = torch.load(protocol["input_paths"]["initializer"], map_location="cpu", weights_only=True)
    controls = {}
    control = protocol["controls"]
    for dropout in control["dropout_scales"]:
        config = {"learning_rate": control["learning_rate"], "dropout_scale": dropout,
                  "weight_decay": .01, "weights": control["weights"], "temperature": control["temperature"]}
        small = {e: subset(fitting[e], np.arange(control["fitting_edits"])) for e in control["loci"]}
        other = {e: unused[e] for e in small}
        for arm in ("activity", "aware"):
            name = f"control-dropout-{dropout}-{arm}"
            controls[name] = fit_trial(small, small, other, validation, initial, config, arm,
                                       protocol, work / name, fixed_steps=control["steps"])
    trials = {arm: [] for arm in ("activity", "aware")}
    for config in protocol["trials"]:
        for arm in ("activity", "aware"):
            trials[arm].append(fit_trial(fitting, probe, unused, validation, initial, config, arm,
                                        protocol, work / f"slot-{config['slot']:02}-{arm}"))
    selections = {}
    for arm, candidates in trials.items():
        index = max(range(len(candidates)), key=lambda i: validation_key(candidates[i]["selection"]["utility"]["reports"]["validation"]))
        choice = candidates[index]
        selections[arm] = {"slot": index, "config": choice["config"],
                           **choice["selection"]["utility"]}
    gate = {arm: passes_competence(selection) for arm, selection in selections.items()}
    write(work / "results.json", {"protocol_sha256": digest(work / "protocol.json", "sha256"),
                                  "controls": controls, "trials": trials, "selection": selections,
                                  "constant_reference": constant,
                                  "competence_gate": gate, "any_arm_pass": any(gate.values()),
                                  "outer_test_predictions": 0, "interpretation": protocol["interpretation"]})
    print("STUDY_COMPLETE", gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.command == "prepare":
        if args.parent is None:
            parser.error("prepare requires --parent")
        prepare(work, args.parent.resolve())
    else:
        with (work / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(work)


if __name__ == "__main__":
    main()
