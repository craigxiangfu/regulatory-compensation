"""Orient K562 parents from the original MPRA and freeze grouped folds."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np

from .siraj import ARCHIVE_MD5, finite_number, load_designs, load_sequences, sequence_id, table


SCREEN_MD5 = "a1b36bb5e270b6414e74f2a83ea47e5d"
SPLIT_SEED = 4762
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def digest(path: Path, algorithm: str = "md5") -> str:
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def load_parents(archive: Path) -> tuple[dict, set, set]:
    if digest(archive) != ARCHIVE_MD5:
        raise ValueError("Unexpected saturation archive MD5")
    with ZipFile(archive) as source:
        dense, reserved = load_designs(source)
        sequences, conflicts = load_sequences(source)
        parents = defaultdict(list)
        with table(source, "satmut.txt.gz") as rows:
            for row in rows:
                element = row["sat_ref_parent"]
                if row["cell_type"] != "K562" or row["oligomut"] != "m0" or element not in dense | reserved:
                    continue
                identifier = sequence_id(row["ID"])
                if identifier in conflicts:
                    raise ValueError(f"Conflicting parent sequences for {identifier}")
                sequence = sequences[identifier]
                start = int(row["pos1"]) - (int(row["mut_pos"]) - 1)
                # Pad indel designs by the sequence-length difference to cover
                # uncertainty in mapping the reporter offset to the genome.
                padding = abs(200 - len(sequence))
                parents[element].append({
                    "chrom": row["chr"], "start": start - padding, "end": start + 200 + padding,
                    "sequence": sequence, "allele": row["allele"],
                })
    if set(parents) != dense | reserved:
        raise ValueError("At least one manifest element has no parent available for overlap audit")
    return parents, dense, reserved


def locus_groups(parents: dict) -> tuple[dict, list]:
    components = {element: element for element in parents}

    def root(element):
        while element != components[element]:
            element = components[element]
        return element

    def union(first, second, reason):
        group_a, group_b = sorted((root(first), root(second)))
        components[group_b] = group_a
        links.add((min(first, second), max(first, second), reason))

    links = set()
    flat = [(element, parent) for element, entries in sorted(parents.items()) for parent in entries]
    for (first, a), (second, b) in combinations(flat, 2):
        if first != second and a["chrom"] == b["chrom"] and max(a["start"], b["start"]) < min(a["end"], b["end"]):
            union(first, second, "interval")

    # Compare in both orientations with up to 20 bases of end shift. Require
    # at least 180 aligned bases and 95% ungapped identity in the overlap.
    all_seqs = [(element, entry["sequence"]) for element, entry in flat]
    for length in sorted({len(seq) for _, seq in all_seqs}):
        query = [(element, seq) for element, seq in all_seqs if len(seq) == length]
        query_codes = np.array([list(seq.encode("ascii")) for _, seq in query], dtype=np.uint8)
        for target_length in sorted({len(seq) for _, seq in all_seqs if len(seq) >= length}):
            target = [(element, seq) for element, seq in all_seqs if len(seq) == target_length]
            for reverse in (False, True):
                target_codes = np.array([
                    list((seq.translate(COMPLEMENT)[::-1] if reverse else seq).encode("ascii"))
                    for _, seq in target
                ], dtype=np.uint8)
                for offset in range(-20, 21):
                    start_q, start_t = max(offset, 0), max(-offset, 0)
                    overlap = min(length - start_q, target_length - start_t)
                    if overlap < 180:
                        continue
                    matches = (query_codes[:, None, start_q:start_q + overlap] ==
                               target_codes[None, :, start_t:start_t + overlap]).sum(axis=2)
                    for i, j in np.argwhere(matches * 100 >= overlap * 95):
                        first, second = query[i][0], target[j][0]
                        if first != second:
                            union(first, second, "reverse_complement" if reverse else "sequence")
    return {element: root(element) for element in components}, sorted(links)


def original_directions(screen: Path, parents: dict, dense: set) -> tuple[dict, dict]:
    if digest(screen) != SCREEN_MD5:
        raise ValueError("Unexpected original-screen Table S2 MD5")
    targets = defaultdict(list)
    for element in dense:
        variant, _ = element.rsplit(":", 1)
        for parent in parents[element]:
            targets[variant, parent["allele"], parent["sequence"]].append(element)

    observed = defaultdict(dict)
    with screen.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            identifier = row["IDs"].rsplit(":", 2)
            if len(identifier) != 3 or row["OL"] in ("50", "OL50"):
                continue
            variant, allele, window = identifier
            value, se = row["K562_log2FC"], row["K562_lfcSE"]
            if not finite_number(value) or not finite_number(se) or float(se) <= 0:
                continue
            for element in targets.get((variant, allele, row["sequence"]), ()):
                # Pair measurements made on the same original library/window.
                group = observed[element, row["OL"], window]
                record = float(value), float(se)
                if group.setdefault(allele, record) != record:
                    group[allele] = None

    candidates = defaultdict(list)
    for (element, library, window), pair in observed.items():
        if pair.get("R") is not None and pair.get("A") is not None:
            ref, alt = pair["R"], pair["A"]
            gap = alt[0] - ref[0]
            if gap:
                candidates[element].append({
                    "library": library, "window": window, "alt_minus_ref": gap,
                    "ref_activity": ref[0], "alt_activity": alt[0], "se_bound": ref[1] + alt[1],
                })

    directions, exclusions = {}, {}
    for element in sorted(dense):
        pairs = candidates[element]
        signs = {entry["alt_minus_ref"] > 0 for entry in pairs}
        if len(signs) == 1:
            directions[element] = {
                "high_allele": "A" if signs.pop() else "R",
                "screen_pairs": sorted(pairs, key=lambda row: (row["library"], row["window"])),
            }
        else:
            exclusions[element] = "discordant_screen_signs" if pairs else "no_nonzero_matched_screen_pair"
    return directions, exclusions


def make_splits(groups: dict, directions: dict, reserved: set) -> tuple[list, list]:
    reserved_groups = {groups[element] for element in reserved}
    excluded = sorted(element for element in directions if groups[element] in reserved_groups)
    eligible_groups = sorted({groups[element] for element in directions if element not in excluded})
    if len(eligible_groups) < 15:
        raise ValueError(f"Only {len(eligible_groups)} independently oriented clusters")
    Random(SPLIT_SEED).shuffle(eligible_groups)
    folds = []
    for index in range(5):
        test = set(eligible_groups[index::5])
        development = [group for group in eligible_groups if group not in test]
        Random(SPLIT_SEED + index).shuffle(development)
        validation = set(development[::5])
        partitions = {"test": test, "validation": validation, "train": set(development) - validation}
        folds.append({
            name: sorted(element for element in directions if groups[element] in clusters)
            for name, clusters in partitions.items()
        })
    return folds, excluded


def prepare(archive: Path, quartets: Path, screen: Path, output: Path) -> dict:
    parents, dense, reserved = load_parents(archive)
    groups, links = locus_groups(parents)
    directions, direction_exclusions = original_directions(screen, parents, dense)
    folds, reserved_exclusions = make_splits(groups, directions, reserved)
    with gzip.open(quartets, "rt", newline="") as stream:
        quartet_elements = {row["element"] for row in csv.DictReader(stream, delimiter="\t")
                            if row["cell_type"] == "K562"}
    if quartet_elements != dense:
        raise ValueError("Quartet export does not match the dense archive manifest")
    plan = {
        "cell_type": "K562", "seed": SPLIT_SEED, "archive_md5": ARCHIVE_MD5,
        "quartets_sha256": digest(quartets, "sha256"), "screen_md5": SCREEN_MD5,
        "groups": groups, "overlap_links": links, "directions": directions,
        "direction_exclusions": direction_exclusions, "reserved_exclusions": reserved_exclusions,
        "reserved_designs": sorted(reserved), "folds": folds,
    }
    with output.open("x") as stream:
        json.dump(plan, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return {
        "dense_elements": len(dense),
        "original_screen_oriented": len(directions),
        "reserved_overlap_exclusions": len(reserved_exclusions),
        "eligible_clusters": len({groups[element] for fold in folds for element in fold["test"]}),
        "fold_elements": [{name: len(elements) for name, elements in fold.items()} for fold in folds],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "quartets", "screen", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.quartets, args.screen, args.output), indent=2))


if __name__ == "__main__":
    main()
