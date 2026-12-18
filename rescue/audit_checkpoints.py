"""Verify completed transfer fits without consulting their outer-test results."""

import argparse
import json
from pathlib import Path

import torch

from .malinois import MalinoisK562
from .pilot import load_fold
from .prepare import digest
from .transfer import validate


def run(root, quartets, split_path, reload_fold_zero=False):
    torch.set_num_threads(4)
    split = json.loads(split_path.read_text())
    upstream = json.loads((root / "pretraining/results.json").read_text())
    checkpoint = root / "pretraining" / upstream["selected_checkpoint"]
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    initial_hash = digest(checkpoint, "sha256")
    frozen_names = [k for k in initial if any(s in k for s in ("running_mean", "running_var", "num_batches_tracked")) or k in ("left", "right")]
    records = []
    for path in sorted(root.glob("seed-*/training.json")):
        folder = path.parent
        settings = json.loads((folder / "settings.json").read_text())
        assert settings["initializer_sha256"] == upstream["checkpoint_sha256"] == initial_hash
        assert settings["split_sha256"] == digest(split_path, "sha256")
        assert settings["upstream_dataset_sha256"] == upstream["protocol"]["dataset_sha256"]
        assert settings["quartets_sha256"] == split["quartets_sha256"]
        for name, expected in settings["source_sha256"].items():
            assert digest(Path(__file__).with_name(name), "sha256") == expected, (folder, name)
        history = json.loads(path.read_text())
        row = {"directory": folder.name, "fold": settings["fold"], "seed": settings["training_seed"], "selections": {}}
        for arm in ("activity", "aware"):
            assert [r["learning_rate"] for r in history[arm]["trials"]] == [.00003, .0001]
            for trial in history[arm]["trials"]:
                assert trial["history"][-1]["candidate_sweeps"] >= 1
                assert trial["history"][-1]["candidate_sweeps"] <= settings["max_sweeps_per_trial"]
                assert trial["candidate_coverage"] > 38000
                assert [h["step"] for h in trial["history"][:3]] == [0, 50, 150]
            for policy in ("utility", "activity"):
                candidates = []
                for trial in history[arm]["trials"]:
                    for entry in trial["history"]:
                        m = entry["validation"]["macro"]
                        k = (m["top5_utility"], -m["activity_loss"]) if policy == "utility" else (-m["activity_loss"],)
                        candidates.append((k, trial["learning_rate"], entry))
                best = max(candidates, key=lambda x: x[0])
                chosen = history[arm]["selection"][policy]
                assert tuple(chosen["key"]) == best[0]
                assert chosen["learning_rate"] == best[1]
                assert chosen["selected_step"] == best[2]["step"]
                assert chosen["selected_validation"] == best[2]["validation"]
                model_path = folder / f"{arm}-{policy}.pt"
                state = torch.load(model_path, map_location="cpu", weights_only=True)
                assert set(state) == set(initial)
                assert all(torch.isfinite(v).all() for v in state.values())
                assert all(torch.equal(state[k], initial[k]) for k in frozen_names)
                unchanged = all(torch.equal(state[k], initial[k]) for k in state)
                assert unchanged == (chosen["selected_step"] == 0)
                info = {"step": chosen["selected_step"], "learning_rate": chosen["learning_rate"],
                        "checkpoint_sha256": digest(model_path, "sha256"),
                        "selection_matches_all_logged_candidates": True,
                        "batchnorm_and_reporter_buffers_unchanged": True,
                        "initializer_retained": unchanged}
                if reload_fold_zero and settings["fold"] == 0 and settings["training_seed"] == 4762:
                    data, partition = load_fold(quartets, split, 0)
                    model = MalinoisK562().to("mps")
                    model.load_state_dict(state)
                    validation = validate(model, data, partition["validation"], torch.device("mps"))
                    errors = {k: abs(v - chosen["selected_validation"]["macro"][k])
                              for k, v in validation["macro"].items()}
                    assert max(errors.values()) < 1e-5, errors
                    info["reloaded_validation_max_metric_error"] = max(errors.values())
                row["selections"][f"{arm}-{policy}"] = info
        records.append(row)
    return {"scope": "All completed fit metadata and weights; optional fold-zero validation reload; no test metrics read",
            "auditor_sha256": digest(Path(__file__), "sha256"), "completed_blocks_checked": len(records),
            "checkpoints_checked": 4 * len(records), "initializer_sha256": initial_hash,
            "records": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "quartets", "split", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--reload-fold-zero", action="store_true")
    args = p.parse_args()
    result = run(args.root, args.quartets, args.split, args.reload_fold_zero)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
