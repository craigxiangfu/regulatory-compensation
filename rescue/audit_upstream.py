"""Independently rejoin every prepared upstream row to the pinned source table."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .prepare import digest, load_parents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "dataset_directory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    parents, _, _ = load_parents(args.cache / "data_satmut.zip")
    regions = {}
    for entries in parents.values():
        for p in entries:
            regions.setdefault(p["chrom"], []).append((p["start"] - 100200, p["end"] + 100200))
    with np.load(args.dataset_directory / "dataset.npz") as source:
        codes, values, partition = (source[k] for k in ("codes", "values", "partition"))
    mapping = {}
    with gzip.open(args.dataset_directory / "retained-provenance.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            for row in r["source_rows"].split(","):
                mapping[int(row)] = int(r["array_index"])
    seen, exact = set(), 0
    translation = bytes("ACGT".index(chr(b)) if chr(b) in "ACGT" else 255 for b in range(256))
    with (args.cache / "Table_S2__MPRA_dataset.txt").open() as f:
        for row, r in enumerate(csv.DictReader(f, delimiter="\t"), 1):
            if row not in mapping:
                continue
            i = mapping[row]
            seen.add(i)
            chrom, pos = r["chr"], int(r["IDs"].split(":")[1])
            assert not any(low <= pos <= high for low, high in regions.get(chrom, []))
            assert r["OL"] not in ("50", "OL50")
            assert (partition[i] == 1) == (chrom in ("7", "13"))
            assert chrom not in ("9", "21", "X", "Y")
            expected = np.frombuffer(r["sequence"].upper().encode().translate(translation), dtype=np.uint8)
            assert np.array_equal(codes[i], expected)
            # This pinned table has unique retained DNA sequences; if that
            # changes, independently reconstruct the duplicate aggregation.
            assert float(values[i]) == float(np.float32(float(r["K562_log2FC"])))
            exact += 1
    assert len(seen) == len(codes) == exact
    report = {"retained_sequences_rejoined": len(seen), "retained_source_rows_checked": exact,
              "all_sequences_and_labels_match_source": True,
              "all_genomic_task_exclusions_hold": True, "all_chromosome_assignments_hold": True,
              "note": "Independent row rejoin. Homology search separately checked against exhaustive search in tests.",
              "dataset_sha256": digest(args.dataset_directory / "dataset.npz", "sha256"),
              "auditor_sha256": digest(Path(__file__), "sha256")}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
