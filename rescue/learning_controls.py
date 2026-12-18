"""Small, explicitly diagnostic end-to-end learning controls on the real network."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .audit_results import correlation, quantities
from .malinois import MalinoisK562
from .objective import objective
from .pilot import Element, load_fold, predict_batch, sample_batch
from .prepare import digest


def synthetic_data(seed=1108):
    """One focal change and shared SNVs, with a known background-specific rescue.

    Flanking DNA differs between loci. The common central context contains a
    two-base interaction: A at 100 gives activity 2, G at 108 gives 1.8,
    and their joint contribution is -1.85. Thus the G edit restores the low
    background to 1.8 while changing the high background from 2 to 1.95.
    This toy distribution tests learning, not biological generalization.
    """
    rng = np.random.default_rng(seed)
    central = rng.integers(0, 4, 64, dtype=np.uint8)
    central[100 - 68] = 0
    central[108 - 68] = 0

    def oracle(codes):
        high = (codes[..., 100] == 0).float()
        rescue = (codes[..., 108] == 2).float()
        nuisance = 0.3 * (codes[..., 104] == 3).float()
        return 2 * high + 1.8 * rescue - 1.85 * high * rescue + nuisance

    data = {}
    for i in range(24):
        parents = torch.from_numpy(rng.integers(0, 4, (2, 200), dtype=np.uint8))
        parents[0, 68:132] = torch.from_numpy(central.copy())
        parents[1] = parents[0].clone()
        parents[1, 100] = 1
        edits = [(p, int(parents[0, p]), b) for p in range(96, 112) if p != 100
                 for b in range(4) if b != parents[0, p]]
        mutants = parents.expand(len(edits), -1, -1).clone()
        for j, (pos, _, new) in enumerate(edits):
            mutants[j, :, pos] = new
        measured = torch.cat((oracle(parents).expand(len(edits), -1), oracle(mutants)), dim=1)
        data[f"synthetic-{i:02}"] = Element(
            parents, mutants, measured, torch.full_like(measured, 0.005), edits)
    return data, {"train": list(data)[:16], "holdout": list(data)[16:]}


@torch.inference_mode()
def diagnostics(model, data, elements, device):
    model.eval()
    rows = {}
    for e in elements:
        item = data[e]
        codes, measured, _ = sample_batch(data, [e], [np.arange(len(item.edits))], device)
        pred = predict_batch(model, codes, shared_dropout=True)[0].cpu().numpy()
        target = measured[0].cpu().numpy()
        p, y = quantities(pred), quantities(target)
        top = int(np.argmax(p["utility"]))
        h, l, hm, lm = target[top]
        rows[e] = {"activity_rmse": float(np.sqrt(np.mean((p["activity"] - y["activity"]) ** 2))),
                   "high_effect_spearman": correlation(p["high_effect"], y["high_effect"]),
                   "low_effect_spearman": correlation(p["low_effect"], y["low_effect"]),
                   "interaction_spearman": correlation(p["interaction"], y["interaction"]),
                   "utility_spearman": correlation(p["utility"], y["utility"]),
                   "top1_utility": float(y["utility"][top]),
                   "top1_restoration": float(1 - abs(lm - h) / (h - l)) if h - l >= 0.25 else None,
                   "top1_disturbance": float(abs(hm - h)),
                   "top1_position": int(item.edits[top][0])}
    means = {key: float(np.mean([r[key] for r in rows.values() if r[key] is not None]))
             for key in next(iter(rows.values())) if key != "top1_position"
             and any(r[key] is not None for r in rows.values())}
    return {"macro": means, "per_element": rows}


def fit_control(data, train, arm, steps, seed, device, directory, name):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MalinoisK562().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    initial = diagnostics(model, data, train, device)
    history, best, state = [], float("inf"), None
    start = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        elements = rng.choice(train, 4, replace=False)
        indices = [rng.choice(len(data[e].edits), min(16, len(data[e].edits)), replace=False)
                   for e in elements]
        codes, values, errors = sample_batch(data, elements, indices, device)
        predicted = predict_batch(model, codes, shared_dropout=True)
        loss, _ = objective(predicted, values, errors, arm == "aware", 1., .25,
                            candidate_counts=[len(data[e].edits) for e in elements])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite learning-control loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % 200 == 0 or step == steps:
            check = diagnostics(model, data, train, device)["macro"]
            row = {"step": step, "loss": float(loss.detach()), **check}
            history.append(row)
            print(name, arm, json.dumps(row), flush=True)
            if check["activity_rmse"] < best:
                best = check["activity_rmse"]
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    with (directory / f"{name}-{arm}.pt").open("xb") as f:
        torch.save(state, f)
    return model, {"initial_fit": initial, "selected_fit": diagnostics(model, data, train, device),
                   "history": history, "selection": "minimum fitting-set activity RMSE; diagnostic only",
                   "wall_seconds": time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    args = parser.parse_args()
    args.directory.mkdir()
    torch.set_num_threads(6)
    device = torch.device("mps")
    protocol = {"seed": 1108, "steps_per_arm_per_control": args.steps,
                "architecture": "published Malinois K562 branch, random initialization",
                "controls": ["known two-base synthetic rescue, 16 fitting and 8 new DNA contexts",
                             "8 fold-0 training loci, 24 randomly chosen fitting edits and 24 other edits each"],
                "real_locus_choice": "first 8 sorted training locus identifiers; no outcome selection",
                "synthetic_gate": "each arm: new-context RMSE < 0.4 and top1 restoration > 0.7",
                "real_gate": "at least one arm: fitting RMSE falls by > 50% and mean effect rank > 0.3",
                "gate_purpose": "basic learnability only; no required aware advantage or held-out real improvement",
                "split_sha256": digest(args.split, "sha256"),
                "source_sha256": {n: digest(Path(__file__).with_name(n), "sha256")
                                  for n in ("learning_controls.py", "malinois.py", "objective.py", "pilot.py")}}
    (args.directory / "protocol.json").write_text(json.dumps(protocol, indent=2))
    synthetic, partition = synthetic_data()
    split = json.loads(args.split.read_text())
    real, real_partition = load_fold(args.quartets, split, 0)
    rng = np.random.default_rng(1108)
    real_fit, real_other = {}, {}
    for e in real_partition["train"][:8]:
        item = real[e]
        selected = rng.choice(len(item.edits), 48, replace=False)
        for target, ix in ((real_fit, selected[:24]), (real_other, selected[24:])):
            target[e] = Element(item.parents, item.mutants[ix], item.measured[ix], item.errors[ix],
                                [item.edits[i] for i in ix])
    reports = {"protocol": protocol, "synthetic": {}, "real_development": {}}
    for name, data, train, holdout_data, holdout in (
            ("synthetic", synthetic, partition["train"], synthetic, partition["holdout"]),
            ("real_development", real_fit, list(real_fit), real_other, list(real_other))):
        for arm in ("activity", "aware"):
            model, report = fit_control(data, train, arm, args.steps, 1108, device, args.directory, name)
            report["holdout"] = diagnostics(model, holdout_data, holdout, device)
            reports[name][arm] = report
            with (args.directory / f"{name}-{arm}.json").open("x") as f:
                json.dump(report, f, indent=2, allow_nan=False)
            print(name, arm, "HOLDOUT", report["holdout"]["macro"], flush=True)
    reports["synthetic_pass"] = all(r["holdout"]["macro"]["activity_rmse"] < .4
                                    and r["holdout"]["macro"]["top1_restoration"] > .7
                                    for r in reports["synthetic"].values())
    reports["real_fitting_pass"] = any(
        r["selected_fit"]["macro"]["activity_rmse"] < .5 * r["initial_fit"]["macro"]["activity_rmse"]
        and np.mean([r["selected_fit"]["macro"][f"{a}_effect_spearman"] for a in ("high", "low")]) > .3
        for r in reports["real_development"].values())
    with (args.directory / "results.json").open("x") as f:
        json.dump(reports, f, indent=2, allow_nan=False)
    print("GATES", reports["synthetic_pass"], reports["real_fitting_pass"], flush=True)


if __name__ == "__main__":
    main()
