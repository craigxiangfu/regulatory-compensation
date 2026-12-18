"""Exercise the full transfer/tuning loop on the already verified toy task."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import transfer
from .learning_controls import synthetic_data
from .malinois import MalinoisK562
from .prepare import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initializer", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir()
    torch.set_num_threads(6)
    initial = torch.load(args.initializer, map_location="cpu", weights_only=True)
    data, parts = synthetic_data()
    partition = {"train": parts["train"][:8], "validation": parts["holdout"][:2]}
    models = []

    class ObservedModel(MalinoisK562):
        def __init__(self):
            super().__init__()
            models.append(self)

    transfer.MalinoisK562 = ObservedModel
    settings = SimpleNamespace(seed=1108, fold=0, sweeps=1)
    reports = {}
    for arm in ("activity", "aware"):
        reports[arm] = transfer.fit_trials(data, partition, arm, settings, torch.device("mps"), initial, args.directory)
        for selection in ("utility", "activity"):
            entries = [row for trial in reports[arm]["trials"] for row in trial["history"]]
            best = max(transfer.keys(row["validation"])[selection] for row in entries)
            assert reports[arm]["selection"][selection]["key"] == best
        assert all(trial["candidate_coverage"] == 8 * 45 for trial in reports[arm]["trials"])
    for model in models:
        state = model.state_dict()
        for key in state:
            if "running_" in key or "num_batches_tracked" in key:
                torch.testing.assert_close(state[key].cpu(), initial[key], rtol=0, atol=0)
        assert any(not torch.equal(value.detach().cpu(), initial[name]) for name, value in model.named_parameters())
    report = {"scope": "synthetic integration check only, no experimental K562 outcome claims",
              "initializer_sha256": digest(args.initializer, "sha256"),
              "both_objectives_and_both_learning_rates_exercised": True,
              "selected_checkpoints_maximize_their_recorded_validation_criteria": True,
              "every_fitting_edit_visited": True, "batchnorm_running_statistics_unchanged": True,
              "model_parameters_actually_updated": True, "trials": reports,
              "transfer_source_sha256": digest(Path(transfer.__file__), "sha256")}
    with (args.directory / "results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("TRANSFER INTEGRATION CHECK PASSED", flush=True)


if __name__ == "__main__":
    main()
