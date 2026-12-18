"""Prepare a task-excluded, chromosome-separated 3-cell-type (K562, HepG2, SKNSH) upstream dataset.

Applies the exact genomic-neighborhood and bidirectional 95% ungapped homology
exclusions of upstream_data.py across all 128 task/reserved loci, while
retaining all three cell-type MPRA activity targets so clean multi-task Malinois
pretraining matches Gosai et al.'s three-cell objective without touching any
task locus or public pretrained weights.
"""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .malinois import encode_inserts
from .prepare import SCREEN_MD5, digest, load_parents
from .upstream_data import NearIndex, reverse_complement


CELLS = ("K562", "HepG2", "SKNSH")


def prepare_multitask(screen: Path, archive: Path, directory: Path,
                      reference_k562_dataset: Path | None = None) -> dict:
    directory.mkdir()
    if digest(screen) != SCREEN_MD5:
        raise ValueError("Original screen checksum differs from pinned release")
    parents, dense, reserved = load_parents(archive)
    target_sequences = [p["sequence"] for entries in parents.values() for p in entries]
    regions = defaultdict(list)
    for element, entries in parents.items():
        for p in entries:
            regions[p["chrom"]].append((p["start"] - 100200, p["end"] + 100200, element))

    rules = {
        "all_task_loci": len(parents),
        "dense_loci": len(dense),
        "reserved_loci": len(reserved),
        "genomic_exclusion": "within 100 kb of task intervals, plus 200 bp window margin",
        "sequence_exclusion": "95% identity over >=180 bases, shifts <=20, either orientation",
        "validation_chromosomes": ["7", "13"],
        "unused_chromosomes": ["9", "21", "X", "Y"],
        "cells": list(CELLS),
        "primary_quality": "exactly 200 ACGT bases, finite K562 activity and 0 < K562_lfcSE < 1",
        "auxiliary_quality": "finite cell log2FC and 0 < cell_lfcSE < 1; invalid auxiliary entries masked",
        "duplicate_labels": "mean of distinct (library, value, SE) observations per exact DNA sequence per cell",
        "cross_split_homology": "remove training sequences near validation sequences using same rule",
        "screen_md5": digest(screen),
        "archive_md5": digest(archive),
        "source_sha256": digest(Path(__file__), "sha256"),
    }
    (directory / "protocol.json").write_text(json.dumps(rules, indent=2) + "\n")

    excluded = Counter()
    grouped = {}
    exact_targets = defaultdict(list)
    for e, entries in parents.items():
        for p in entries:
            exact_targets[p["sequence"]].append((e, p))
    coordinate_checks = []

    with gzip.open(directory / "excluded-rows.tsv.gz", "xt") as out, screen.open() as stream:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["source_row", "ID", "reason"])
        for number, row in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            seq = row["sequence"].upper()
            fields = row["IDs"].split(":")
            chrom = row["chr"].removeprefix("chr")
            try:
                position = int(fields[1])
                k_val, k_se = float(row["K562_log2FC"]), float(row["K562_lfcSE"])
            except (ValueError, IndexError):
                reason = "unusable_coordinate_or_label"
            else:
                if seq in exact_targets:
                    for e, p in exact_targets[seq]:
                        coordinate_checks.append({
                            "element": e,
                            "ID": row["IDs"],
                            "same_chromosome": chrom == p["chrom"],
                            "position_distance_from_interval": max(
                                p["start"] - position, position - p["end"], 0
                            ),
                        })
                if len(seq) != 200 or set(seq) - set("ACGT"):
                    reason = "non_200bp_or_ambiguous"
                elif not np.isfinite([k_val, k_se]).all() or not 0 < k_se < 1:
                    reason = "unusable_label_or_se"
                elif any(a <= position <= b for a, b, _ in regions[chrom]):
                    reason = "task_genomic_neighborhood"
                elif row["OL"] in ("50", "OL50"):
                    reason = "saturation_library"
                elif chrom in rules["unused_chromosomes"]:
                    reason = "unused_chromosome"
                else:
                    reason = None
            if reason:
                excluded[reason] += 1
                writer.writerow([number, row["IDs"], reason])
                continue
            item = grouped.setdefault(seq, {
                "measurements": {cell: set() for cell in CELLS},
                "chroms": set(),
                "rows": [],
            })
            item["measurements"]["K562"].add((row["OL"], k_val, k_se))
            for cell in ("HepG2", "SKNSH"):
                try:
                    val, se = float(row[f"{cell}_log2FC"]), float(row[f"{cell}_lfcSE"])
                except ValueError:
                    continue
                if np.isfinite([val, se]).all() and 0 < se < 1:
                    item["measurements"][cell].add((row["OL"], val, se))
            item["chroms"].add(chrom)
            item["rows"].append(number)

    if not coordinate_checks or any(
        not x["same_chromosome"] or x["position_distance_from_interval"] > 200
        for x in coordinate_checks
    ):
        raise ValueError("Task/source coordinate conventions need manual reconciliation")

    sequences = sorted(grouped)
    codes = encode_inserts(sequences).numpy()
    partition = np.array(
        [1 if grouped[s]["chroms"] <= set(rules["validation_chromosomes"]) else 0 for s in sequences],
        dtype=np.uint8,
    )
    mixed = np.array([
        bool(grouped[s]["chroms"] & set(rules["validation_chromosomes"]))
        and bool(grouped[s]["chroms"] - set(rules["validation_chromosomes"]))
        for s in sequences
    ])
    lookup = {s: i for i, s in enumerate(sequences)}
    for i, s in enumerate(sequences):
        j = lookup.get(reverse_complement(s))
        if j is not None and (partition[i] != partition[j] or mixed[i] or mixed[j]):
            mixed[i] = mixed[j] = True

    near, witness = NearIndex(target_sequences).search(codes)
    keep = ~(near | mixed)
    validation = np.flatnonzero(keep & (partition == 1))
    train_candidates = np.flatnonzero(keep & (partition == 0))
    validation_index = NearIndex([sequences[i] for i in validation])
    related_validation, val_witness = validation_index.search(codes[train_candidates])
    keep[train_candidates[related_validation]] = False
    training = np.flatnonzero(keep & (partition == 0))
    if len(training) < 100000 or len(validation) < 10000:
        raise ValueError("Unexpectedly small clean upstream dataset")

    kept_idx = np.flatnonzero(keep)
    values = np.full((len(kept_idx), len(CELLS)), np.nan, dtype=np.float32)
    valid = np.zeros((len(kept_idx), len(CELLS)), dtype=bool)
    for out_i, orig_i in enumerate(kept_idx):
        meas = grouped[sequences[orig_i]]["measurements"]
        for c_i, cell in enumerate(CELLS):
            if meas[cell]:
                values[out_i, c_i] = float(np.mean([m[1] for m in meas[cell]]))
                valid[out_i, c_i] = True
    assert valid[:, 0].all(), "All retained sequences must have valid K562 labels"

    kept_codes = codes[keep]
    kept_partition = partition[keep]
    ref_match = None
    if reference_k562_dataset is not None:
        ref = np.load(reference_k562_dataset)
        same_codes = np.array_equal(kept_codes, ref["codes"])
        same_part = np.array_equal(kept_partition, ref["partition"])
        max_k562_diff = float(np.max(np.abs(values[:, 0] - ref["values"])))
        if not (same_codes and same_part and max_k562_diff < 1e-6):
            raise ValueError(
                f"Reference K562 dataset mismatch: codes={same_codes}, part={same_part}, diff={max_k562_diff}"
            )
        ref_match = {
            "reference_path": str(reference_k562_dataset),
            "reference_sha256": digest(reference_k562_dataset, "sha256"),
            "exact_sequence_and_partition_match": True,
            "max_k562_label_diff": max_k562_diff,
        }

    with (directory / "dataset.npz").open("xb") as f:
        np.savez_compressed(
            f,
            codes=kept_codes,
            values=values,
            valid=valid,
            partition=kept_partition,
            cells=np.array(CELLS),
        )

    with gzip.open(directory / "retained-provenance.tsv.gz", "xt") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["array_index", "partition", "chromosomes", "source_rows",
                         "k562_obs", "hepg2_obs", "sknsh_obs"])
        for index, original in enumerate(kept_idx):
            item = grouped[sequences[original]]
            writer.writerow([
                index,
                "validation" if partition[original] else "train",
                ",".join(sorted(item["chroms"])),
                ",".join(map(str, item["rows"])),
                len(item["measurements"]["K562"]),
                len(item["measurements"]["HepG2"]),
                len(item["measurements"]["SKNSH"]),
            ])

    tr_mask = kept_partition == 0
    va_mask = kept_partition == 1
    audit = {
        "protocol": rules,
        "source_rows": number,
        "row_exclusions": dict(excluded),
        "unique_sequences_before_homology": len(sequences),
        "task_homology_exclusions": int(near.sum()),
        "mixed_chromosome_sequence_exclusions": int(mixed.sum()),
        "training_validation_homology_exclusions": int(related_validation.sum()),
        "train_sequences": int(tr_mask.sum()),
        "validation_sequences": int(va_mask.sum()),
        "train_valid_counts": {c: int(valid[tr_mask, i].sum()) for i, c in enumerate(CELLS)},
        "train_all3_valid": int(valid[tr_mask].all(axis=1).sum()),
        "validation_valid_counts": {c: int(valid[va_mask, i].sum()) for i, c in enumerate(CELLS)},
        "validation_all3_valid": int(valid[va_mask].all(axis=1).sum()),
        "training_label_stats": {
            c: {
                "mean": float(values[tr_mask & valid[:, i], i].mean()),
                "sd": float(values[tr_mask & valid[:, i], i].std()),
            }
            for i, c in enumerate(CELLS)
        },
        "reference_k562_verification": ref_match,
        "task_coordinate_checks_count": len(coordinate_checks),
        "dataset_sha256": digest(directory / "dataset.npz", "sha256"),
    }
    with (directory / "audit.json").open("x") as f:
        json.dump(audit, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in audit.items() if k != "protocol"}, indent=2), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("screen", "archive", "directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference-k562", type=Path, default=None)
    args = parser.parse_args()
    prepare_multitask(args.screen, args.archive, args.directory, args.reference_k562)


if __name__ == "__main__":
    main()
