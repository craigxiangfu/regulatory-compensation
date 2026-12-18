"""Verify the bounded corrected K562 fit and preserve its validation-only scope."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_sampling import independent_pairs
from .malinois import MalinoisK562
from .pilot import cycle_batches, load_fold
from .prepare import digest
from .transfer import validate


def run(root, upstream, quartets, split_path):
    torch.set_num_threads(4)
    split = json.loads(split_path.read_text())
    data, partition = load_fold(quartets, split, 0)
    training = json.loads((root / "training.json").read_text())
    settings = json.loads((root / "settings.json").read_text())
    assert settings["fold"] == 0 and settings["training_seed"] == 4762
    assert not (root / "results.json").exists()
    assert not list(root.glob("*predictions*"))
    original = json.loads((upstream / "results.json").read_text())
    checkpoint = upstream / original["selected_checkpoint"]
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert digest(checkpoint, "sha256") == settings["initializer_sha256"]
    source_directory = root / "source" if (root / "source").is_dir() else Path(__file__).parent
    for name, sha in settings["source_sha256"].items():
        assert digest(source_directory / name, "sha256") == sha
    frozen = [k for k in initial if "running_" in k or "num_batches_tracked" in k or k in ("left", "right")]
    counts = {e: len(data[e].edits) for e in partition["train"]}
    usable = {e: independent_pairs(data[e].measured.double().numpy(), data[e].errors.double().numpy()).any()
              for e in counts}
    selected = {}
    for arm, arm_report in training.items():
        for trial in arm_report["trials"]:
            visited, pair_count = {e: set() for e in counts}, 0
            batches = cycle_batches(counts, np.random.default_rng(4762), 300, 8, 8)
            for step, (elements, indices) in enumerate(batches, 1):
                for e, ix in zip(elements, indices):
                    visited[e].update(ix)
                    pair_count += 2 * int(usable[e])
                if step == trial["total_steps"]:
                    break
            assert all(len(visited[e]) == n for e, n in counts.items())
            assert trial["candidate_coverage"] == sum(counts.values())
            assert pair_count == trial["reliable_pairs_presented"]
        selected[arm] = {}
        for policy, item in arm_report["selection"].items():
            candidates = []
            for trial in arm_report["trials"]:
                for row in trial["history"]:
                    m = row["validation"]["macro"]
                    key = (m["top5_utility"], -m["activity_loss"]) if policy == "utility" else (-m["activity_loss"],)
                    candidates.append((key, trial["learning_rate"], row["step"]))
            best = max(candidates, key=lambda r: r[0])
            assert (tuple(item["key"]), item["learning_rate"], item["selected_step"]) == best
            saved = torch.load(root / f"{arm}-{policy}.pt", map_location="cpu", weights_only=True)
            assert all(torch.equal(saved[k], initial[k]) for k in frozen)
            assert all(torch.isfinite(v).all() for v in saved.values())
            model = MalinoisK562().to("mps")
            model.load_state_dict(saved)
            report = validate(model, data, partition["validation"], torch.device("mps"))
            max_error = max(abs(v - item["selected_validation"]["macro"][k]) for k, v in report["macro"].items())
            assert max_error < 1e-5
            selected[arm][policy] = {"step": item["selected_step"], "learning_rate": item["learning_rate"],
                                      "eligible_validation_loci": report["eligible_loci"],
                                      "macro": report["macro"], "reloaded_validation_max_error": max_error}
    return {"source_run": str(root), "scope": "One seed, one training/validation fold; no outer-test evaluation",
            "auditor_sha256": digest(Path(__file__), "sha256"),
            "both_arms_two_learning_rates_pass": True,
            "all_uniform_regression_candidates_visited_per_trial": sum(counts.values()),
            "reliable_pair_presentations_match_independent_sampler_replay": True,
            "saved_checkpoints_match_recorded_selection_and_validation": True,
            "frozen_buffers_unchanged": True, "selections": selected,
            "interpretation": "Validation outcomes selected the models. Their differences are not unbiased treatment-effect estimates or held-out confirmation of the hypothesis. The corrected full five-fold three-seed comparison has not been run."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "upstream", "quartets", "split", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = run(args.run, args.upstream, args.quartets, args.split)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
