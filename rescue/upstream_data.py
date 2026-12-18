"""Prepare a task-excluded, chromosome-separated K562 pretraining dataset."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .malinois import encode_inserts
from .prepare import COMPLEMENT, SCREEN_MD5, digest, load_parents


def reverse_complement(sequence):
    return sequence.translate(COMPLEMENT)[::-1]


class NearIndex:
    """Exact seed-and-verify search for >=95% identity over >=180 ungapped bp.

    All query 16-mers are compared with disjoint target 16-mers. Any aligned
    interval of length 180..200 contains at least 10 complete target blocks,
    more than the allowed number of mismatches, so at least one must match.
    Every candidate is verified over offsets -20..20, in both orientations.
    This is a bounded ungapped homology rule, not an all-purpose aligner.
    """

    def __init__(self, sequences):
        targets = list(dict.fromkeys(s for seq in sequences for s in (seq, reverse_complement(seq))))
        self.targets = targets
        max_len = max((len(s) for s in targets), default=200)
        self.codes = np.full((len(targets), max(200, max_len)), 255, dtype=np.uint8)
        self.lengths = np.array([len(s) for s in targets])
        table = defaultdict(list)
        for i, sequence in enumerate(targets):
            self.codes[i, :len(sequence)] = ["ACGT".index(b) for b in sequence]
            for pos in range(0, len(sequence) - 15, 16):
                value = 0
                for b in self.codes[i, pos:pos + 16]:
                    value = (value << 2) | int(b)
                table[value].append(i)
        self.keys = np.array(sorted(table), dtype=np.uint32)
        self.lookup = {k: np.array(sorted(set(v)), dtype=np.int64) for k, v in table.items()}

    def search(self, queries, batch_size=4096):
        found = np.zeros(len(queries), dtype=bool)
        witnesses = {}
        for begin in range(0, len(queries), batch_size):
            q = queries[begin:begin + batch_size]
            code = np.zeros(len(q), dtype=np.uint32)
            candidates = defaultdict(set)
            for pos in range(200):
                code = (code << np.uint32(2)) | q[:, pos].astype(np.uint32)
                if pos < 15:
                    continue
                ix = np.searchsorted(self.keys, code)
                valid = ix < len(self.keys)
                matched = np.flatnonzero(valid & (self.keys[np.minimum(ix, len(self.keys) - 1)] == code))
                for j in matched:
                    candidates[int(j)].update(self.lookup[int(code[j])])
            for j, indices in candidates.items():
                ix = np.array(sorted(indices))
                for length in np.unique(self.lengths[ix]):
                    selected = ix[self.lengths[ix] == length]
                    target = self.codes[selected]
                    for offset in range(-20, 21):
                        a, b = max(offset, 0), max(-offset, 0)
                        n = min(200 - a, int(length) - b)
                        if n < 180:
                            continue
                        same = (target[:, b:b + n] == q[j, a:a + n]).sum(axis=1)
                        hits = np.flatnonzero(same * 100 >= 95 * n)
                        if len(hits):
                            found[begin + j] = True
                            witnesses[begin + j] = {"target_index": int(selected[hits[0]]),
                                                    "offset": offset, "aligned_bases": n,
                                                    "identical_bases": int(same[hits[0]])}
                            break
                    if found[begin + j]:
                        break
            if begin % 32768 == 0:
                print("homology", min(begin + len(q), len(queries)), "/", len(queries),
                      "excluded", int(found.sum()), flush=True)
        return found, witnesses


def prepare(screen, archive, directory):
    directory.mkdir()
    if digest(screen) != SCREEN_MD5:
        raise ValueError("Original screen checksum differs from pinned release")
    parents, dense, reserved = load_parents(archive)
    target_sequences = [p["sequence"] for entries in parents.values() for p in entries]
    regions = defaultdict(list)
    for element, entries in parents.items():
        for p in entries:
            # A 100 kb neighborhood plus 200 bp for unknown window offsets.
            regions[p["chrom"]].append((p["start"] - 100200, p["end"] + 100200, element))
    rules = {"all_task_loci": len(parents), "dense_loci": len(dense), "reserved_loci": len(reserved),
             "genomic_exclusion": "within 100 kb of task intervals, plus 200 bp window margin",
             "sequence_exclusion": "95% identity over >=180 bases, shifts <=20, either orientation",
             "validation_chromosomes": ["7", "13"], "unused_chromosomes": ["9", "21", "X", "Y"],
             "label": "K562_log2FC, raw units; no normalization or activity-based clipping",
             "quality": "exactly 200 ACGT bases, finite K562 activity and 0 < SE < 1",
             "duplicate_labels": "mean of distinct (library, value, SE) observations per exact DNA sequence",
             "cross_split_homology": "remove training sequences near validation sequences using same rule",
             "coordinate_evidence": "shared release variant IDs; exact sequence and position cross-check below",
             "screen_md5": digest(screen), "archive_md5": digest(archive),
             "source_sha256": digest(Path(__file__), "sha256")}
    (directory / "protocol.json").write_text(json.dumps(rules, indent=2))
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
                value, se = float(row["K562_log2FC"]), float(row["K562_lfcSE"])
            except (ValueError, IndexError):
                reason = "unusable_coordinate_or_label"
            else:
                if seq in exact_targets:
                    for e, p in exact_targets[seq]:
                        coordinate_checks.append({"element": e, "ID": row["IDs"],
                                                  "same_chromosome": chrom == p["chrom"],
                                                  "position_distance_from_interval": max(p["start"] - position,
                                                                                         position - p["end"], 0)})
                if len(seq) != 200 or set(seq) - set("ACGT"):
                    reason = "non_200bp_or_ambiguous"
                elif not np.isfinite([value, se]).all() or not 0 < se < 1:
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
            item = grouped.setdefault(seq, {"measurements": set(), "chroms": set(), "rows": []})
            item["measurements"].add((row["OL"], value, se))
            item["chroms"].add(chrom)
            item["rows"].append(number)
    if not coordinate_checks or any(not x["same_chromosome"] or x["position_distance_from_interval"] > 200
                                    for x in coordinate_checks):
        raise ValueError("Task/source coordinate conventions need manual reconciliation")
    sequences = sorted(grouped)
    codes = encode_inserts(sequences).numpy()
    partition = np.array([1 if grouped[s]["chroms"] <= set(rules["validation_chromosomes"])
                          else 0 for s in sequences], dtype=np.uint8)
    mixed = np.array([bool(grouped[s]["chroms"] & set(rules["validation_chromosomes"]))
                      and bool(grouped[s]["chroms"] - set(rules["validation_chromosomes"])) for s in sequences])
    # Exact reverse complements are grouped before any split-dependent label use.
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
    values = np.array([np.mean([m[1] for m in grouped[s]["measurements"]]) for s in sequences], dtype=np.float32)
    with (directory / "dataset.npz").open("xb") as f:
        np.savez_compressed(f, codes=codes[keep], values=values[keep], partition=partition[keep])
    with gzip.open(directory / "retained-provenance.tsv.gz", "xt") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["array_index", "partition", "chromosomes", "source_rows", "distinct_observations"])
        for index, original in enumerate(np.flatnonzero(keep)):
            item = grouped[sequences[original]]
            writer.writerow([index, "validation" if partition[original] else "train", ",".join(sorted(item["chroms"])),
                             ",".join(map(str, item["rows"])), len(item["measurements"])])
    audit = {"protocol": rules, "source_rows": number, "row_exclusions": dict(excluded),
             "unique_sequences_before_homology": len(sequences), "task_homology_exclusions": int(near.sum()),
             "mixed_chromosome_sequence_exclusions": int(mixed.sum()),
             "training_validation_homology_exclusions": int(related_validation.sum()),
             "train_sequences": len(training), "validation_sequences": len(validation),
             "training_label_mean": float(values[training].mean()),
             "training_label_sd": float(values[training].std()),
             "task_coordinate_checks": coordinate_checks,
             "task_sequence_witnesses": witness,
             "validation_homology_witnesses": {int(train_candidates[i]): w for i, w in val_witness.items()},
             "dataset_sha256": digest(directory / "dataset.npz", "sha256")}
    with (directory / "audit.json").open("x") as f:
        json.dump(audit, f, indent=2, allow_nan=False)
    print({k: v for k, v in audit.items() if k not in
           ("protocol", "task_coordinate_checks", "task_sequence_witnesses", "validation_homology_witnesses")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("screen", "archive", "directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.screen, args.archive, args.directory)


if __name__ == "__main__":
    main()
