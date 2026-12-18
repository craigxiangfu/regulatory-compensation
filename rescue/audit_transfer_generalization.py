"""Inspect fitted versus validation behavior of locked fold-zero checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_results import diagnostic, quantities
from .malinois import MalinoisK562
from .pilot import load_fold, nominate_element
from .prepare import digest
from .transfer import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("quartets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    split = json.loads((args.run / "k562-splits.json").read_text())
    split["folds"] = [{**fold, "test": []} for fold in split["folds"]]
    data, partition = load_fold(args.quartets, split, 0)
    assert set(data) == set(partition["train"]) | set(partition["validation"])
    fit = args.run / "fits/seed-4762-fold-0"
    settings = json.loads((fit / "settings.json").read_text())
    for name in ("malinois.py", "pilot.py", "transfer.py", "objective.py"):
        assert digest(Path(__file__).with_name(name), "sha256") == settings["source_sha256"][name]
    upstream = args.run / "fits/pretraining"
    initial = json.loads((upstream / "results.json").read_text())
    paths = {"initializer": upstream / initial["selected_checkpoint"]}
    paths.update({f"{arm}-{policy}": fit / f"{arm}-{policy}.pt"
                  for arm in ("activity", "aware") for policy in ("utility", "activity")})
    torch.set_num_threads(6)
    results = {}
    for name, path in paths.items():
        model = MalinoisK562().to("mps")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        results[name] = {"checkpoint_sha256": digest(path, "sha256"), "partitions": {}}
        for part in ("train", "validation"):
            decision = validate(model, data, partition[part], torch.device("mps"))
            records = []
            with torch.inference_mode():
                for e in partition[part]:
                    item = data[e]
                    prediction, _, _ = nominate_element(model, item.parents, item.mutants, "mps")
                    predicted = quantities(prediction.numpy())
                    measured = quantities(item.measured.numpy())
                    records.append({"element": e, "metrics": {
                        key: diagnostic(measured[key], predicted[key]) for key in measured}})
            macro = {key: {stat: float(np.mean([r["metrics"][key][stat] for r in records
                                               if r["metrics"][key][stat] is not None]))
                           for stat in records[0]["metrics"][key]} for key in records[0]["metrics"]}
            results[name]["partitions"][part] = {"loci": len(records), "macro": macro,
                                                 "decision": decision, "per_element": records}
        print(name, {part: {key: round(value["spearman"], 4) for key, value in rec["macro"].items()}
                     for part, rec in results[name]["partitions"].items()}, flush=True)
    report = {"scope": "Fold-zero train and validation only, using already selected checkpoints.",
              "interpretation": "Fitting diagnostics and validation outcomes used for selection; they do not independently estimate a treatment effect.",
              "source_sha256": digest(Path(__file__), "sha256"), "results": results}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
