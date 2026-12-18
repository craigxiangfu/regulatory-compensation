"""Summarize locked task histories without fitting or reading test outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .prepare import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted((args.run / "fits").glob("seed-*-fold-*/training.json"))
    assert len(paths) == 15
    inputs = [{"block": p.parent.name, "sha256": digest(p, "sha256"),
               "training": json.loads(p.read_text())} for p in paths]
    summaries = {}
    for arm in ("activity", "aware"):
        fits = [item["training"][arm] for item in inputs]
        trials = [trial for fit in fits for trial in fit["trials"]]
        metrics = ("activity_loss", "high_effect_spearman", "low_effect_spearman",
                   "interaction_spearman", "top5_utility")
        summaries[arm] = {
            "fit_blocks": len(fits), "trials": len(trials),
            "selected_steps": {policy: dict(Counter(fit["selection"][policy]["selected_step"]
                                                     for fit in fits))
                               for policy in ("utility", "activity")},
            "completed_sweeps": dict(Counter(trial["history"][-1]["candidate_sweeps"]
                                             for trial in trials)),
            "mean_validation": {
                phase: {metric: mean(row[metric] for row in rows) for metric in metrics}
                for phase, rows in {
                    "initial_over_30_trials": [t["history"][0]["validation"]["macro"] for t in trials],
                    "last_over_30_trials": [t["history"][-1]["validation"]["macro"] for t in trials],
                    "utility_selected_over_15_fits": [f["selection"]["utility"]["selected_validation"]["macro"] for f in fits]
                }.items()}}
    report = {"scope": "Existing training histories; no test outcomes or refitting.",
              "interpretation": "Descriptive summaries of overlapping validation panels; not independent replicates or causal training effects.",
              "source_sha256": digest(Path(__file__), "sha256"),
              "inputs": [{k: v for k, v in item.items() if k != "training"} for item in inputs],
              "summary": summaries}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
