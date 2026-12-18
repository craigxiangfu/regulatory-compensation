"""Validation-only inference sensitivity for already locked checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_results import diagnostic, quantities
from .malinois import MalinoisK562
from .objective import reliable_gap, utility
from .pilot import GAMMA, MIN_GAP, TOP_K, load_fold
from .prepare import digest


@torch.inference_mode()
def predictions(model, item, reverse):
    parent = model(item.parents.to("mps"), reverse=reverse).cpu()
    edited = torch.cat([
        model(chunk.flatten(0, 1).to("mps"), reverse=reverse).cpu().reshape(-1, 2)
        for chunk in item.mutants.split(64)
    ])
    return torch.cat((parent.expand(len(edited), -1), edited), dim=1)


def summarize(rows):
    metrics = {
        key: {stat: float(np.mean([row["metrics"][key][stat] for row in rows
                                  if row["metrics"][key][stat] is not None]))
              for stat in rows[0]["metrics"][key]}
        for key in rows[0]["metrics"]
    }
    eligible = [row for row in rows if row["decision"] is not None]
    return {"loci": len(rows), "eligible_loci": len(eligible), "macro": metrics,
            "decision": {key: float(np.mean([row["decision"][key] for row in eligible]))
                         for key in eligible[0]["decision"]}, "per_element": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("quartets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    split = json.loads((args.run / "k562-splits.json").read_text())
    split["folds"] = [{**fold, "train": [], "test": []} for fold in split["folds"]]
    data, partition = load_fold(args.quartets, split, 0)
    assert set(data) == set(partition["validation"])
    upstream = args.run / "fits/pretraining"
    initial = json.loads((upstream / "results.json").read_text())
    paths = {"initializer": upstream / initial["selected_checkpoint"]}
    paths.update({arm: args.run / f"fits/seed-4762-fold-0/{arm}-utility.pt"
                  for arm in ("activity", "aware")})
    torch.set_num_threads(6)
    result = {}
    for name, path in paths.items():
        model = MalinoisK562().to("mps")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        rows = {mode: [] for mode in ("forward", "reverse", "mean")}
        for element in partition["validation"]:
            item = data[element]
            forward, reverse = predictions(model, item, False), predictions(model, item, True)
            observed = quantities(item.measured.numpy())
            eligible = bool(reliable_gap(item.measured[0], item.errors[0], MIN_GAP))
            for mode, predicted in (("forward", forward), ("reverse", reverse),
                                    ("mean", (forward + reverse) / 2)):
                inferred = quantities(predicted.numpy())
                metrics = {key: diagnostic(observed[key], inferred[key]) for key in observed}
                selected = torch.argsort(utility(predicted, GAMMA), descending=True,
                                         stable=True)[:TOP_K]
                decision = None
                if eligible:
                    y = item.measured[selected]
                    high, low = item.measured[0, :2]
                    decision = {
                        "top5_restoration": float(1 - (y[:, 3] - high).abs().mean() / (high - low)),
                        "top5_disturbance": float((y[:, 2] - high).abs().mean()),
                        "top5_utility": float(utility(y, GAMMA).mean()),
                    }
                rows[mode].append({"element": element, "metrics": metrics,
                                   "decision": decision, "selected_indices": selected.tolist()})
        result[name] = {"checkpoint_sha256": digest(path, "sha256"),
                        "modes": {mode: summarize(items) for mode, items in rows.items()}}
        print(name, {mode: result[name]["modes"][mode]["decision"] for mode in rows}, flush=True)
    report = {
        "scope": "Fold0 validation only;16 loci; all candidates; unchanged locked initializer and utility-selected checkpoints.",
        "method": "Forward and whole padded reporter reverse-complement; mean averages scalar sequence predictions before constructing contrasts, utility and rankings.",
        "interpretation": "Post-hoc inference-protocol sensitivity; no test predictions, retraining, checkpoint selection or ranking-rule changes. This cannot establish an aware-arm advantage.",
        "published_reference": "https://github.com/sjgosai/boda2/blob/d74deca7a754f98f5dfefc1fd3f4506fed764947/tutorials/load_malinois_model.ipynb",
        "source_sha256": digest(Path(__file__), "sha256"), "results": result,
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
