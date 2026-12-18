"""Pool complete K562 folds and separate locus uncertainty from seed variability."""

import argparse
import json
from pathlib import Path
from statistics import fmean, stdev

from .pilot import PILOT_ARMS, summarize
from .prepare import digest


def aggregate(split_path: Path, runs: list[Path]) -> dict:
    split = json.loads(split_path.read_text())
    split_sha256 = digest(split_path, "sha256")
    expected_folds = {index: set(fold["test"]) for index, fold in enumerate(split["folds"])}
    combined = {arm: {} for arm in PILOT_ARMS}
    diagnostics = {}
    matched = None

    for run in runs:
        report = json.loads((run / "results.json").read_text())
        settings = report["settings"]
        fold = settings["fold"]
        if fold not in expected_folds or fold in diagnostics:
            raise ValueError(f"Unexpected or repeated fold {fold}")
        if settings["split_sha256"] != split_sha256 or (
            settings["quartets_sha256"] != split["quartets_sha256"]
        ):
            raise ValueError(f"Input provenance mismatch for fold {fold}")
        comparable = {key: value for key, value in settings.items()
                      if key not in {"fold", "partitions", "created_utc"}}
        if matched is None:
            matched = comparable
        elif matched != comparable:
            raise ValueError(f"Training or evaluation settings differ for fold {fold}")

        for arm in PILOT_ARMS:
            rows = report["per_element"][arm]
            if set(rows) != expected_folds[fold] or set(rows) & combined[arm].keys():
                raise ValueError(f"Unexpected or repeated held-out elements for {arm} in fold {fold}")
            combined[arm].update(rows)

        diagnostics[fold] = {
            "partitions": settings["partitions"],
            "training": report["training"],
            "summary": report["summary"],
        }

    if diagnostics.keys() != expected_folds.keys():
        raise ValueError("Every outer fold is required")
    for element, first in combined["activity"].items():
        if first.keys() != combined["aware"][element].keys():
            raise ValueError(f"The two arms disagree on endpoint eligibility for {element}")
    combined = {arm: dict(sorted(elements.items())) for arm, elements in combined.items()}
    return {
        "matched_settings": matched,
        "folds": dict(sorted(diagnostics.items())),
        "summary": summarize(combined, split["groups"]),
        "per_element": combined,
    }


def aggregate_seeds(split_path: Path, runs: list[Path], seeds: list[int]) -> dict:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected at least two distinct training seeds")
    by_seed = {seed: [] for seed in sorted(seeds)}
    for run in runs:
        seed = json.loads((run / "settings.json").read_text())["training_seed"]
        if seed not in by_seed:
            raise ValueError(f"Unexpected training seed {seed}")
        by_seed[seed].append(run)
    reports = {seed: aggregate(split_path, paths) for seed, paths in by_seed.items()}
    shared_settings = None
    for seed, report in reports.items():
        settings = report["matched_settings"].copy()
        if settings.pop("training_seed") != seed:
            raise ValueError(f"Run metadata disagrees with training seed {seed}")
        if shared_settings is None:
            shared_settings = settings
        elif settings != shared_settings:
            raise ValueError(f"Training or evaluation settings differ for seed {seed}")

    first = next(iter(reports.values()))["per_element"]
    averaged = {}
    for arm, elements in first.items():
        averaged[arm] = {}
        for element, reference in elements.items():
            rows = [report["per_element"][arm][element] for report in reports.values()]
            if any(row.keys() != reference.keys() for row in rows):
                raise ValueError(f"Endpoint eligibility varies across seeds for {element}")
            averaged[arm][element] = {
                metric: fmean(row[metric] for row in rows) for metric in reference
            }
    groups = json.loads(split_path.read_text())["groups"]
    summary = summarize(averaged, groups)
    for metric, row in summary.items():
        if row["elements"]:
            differences = {seed: report["summary"][metric]["paired_difference"]
                           for seed, report in reports.items()}
            row["seed_paired_differences"] = differences
            row["seed_paired_difference_sd"] = stdev(differences.values())
    return {
        "matched_settings": shared_settings,
        "seeds": sorted(seeds),
        "summary": summary,
        "seed_reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="require complete fold results for each specified seed")
    args = parser.parse_args()
    if args.seeds:
        report = aggregate_seeds(args.split, args.runs, args.seeds)
    else:
        report = aggregate(args.split, args.runs)
    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
