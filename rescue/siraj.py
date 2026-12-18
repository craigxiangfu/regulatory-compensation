"""Build allele-ordered dense quartets from the pinned Siraj release."""

import csv
import gzip
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
from io import TextIOWrapper
from math import isfinite
from pathlib import Path
from statistics import NormalDist, median
from zipfile import ZipFile

from .quartet import Edit, ParentPair


ARCHIVE_MD5 = "0043848d7658ac5cf402634b9685102e"
BATCH = "OL50"
CELLS = ("K562", "HEPG2")
ESTIMATES = (
    "log2FC", "log2FC_SE", "log2FC_baseline", "log2FC_SE_baseline",
    "post_log2FC", "post_log2Skew", "DNA_mean", "padj",
)
STATES = ("ref", "alt", "ref_edit", "alt_edit")
COLUMNS = (
    "element", "cell_type", "batch", "position", "from_base", "to_base",
    *(f"{state}_{field}" for state in STATES for field in ("ID", "sequence", *ESTIMATES)),
)


@contextmanager
def table(archive: ZipFile, member: str) -> Iterator[csv.DictReader]:
    with archive.open(f"data/satmut/{member}") as stream:
        binary = gzip.GzipFile(fileobj=stream) if member.endswith(".gz") else stream
        with TextIOWrapper(binary, encoding="utf-8") as decoded:
            yield csv.DictReader(decoded, delimiter="\t")


def sequence_id(identifier: str) -> str:
    """Apply the aliases in the authors' satmut.R sequence join."""
    return (identifier.replace("4763691", "4763491").replace("ALT", "Alt")
            .replace("6:41924998:C:G:A:wC", "6:41924998:C:G:A:wX")
            .replace("6:41924998:C:G:R:wC", "6:41924998:C:G:R:wX"))


def finite_number(value: str) -> bool:
    try:
        return isfinite(float(value))
    except ValueError:
        return False


def load_designs(archive: ZipFile) -> tuple[set[str], set[str]]:
    with table(archive, "satmut_final_128elements.txt") as rows:
        elements = [row["sat_ref_parent"] for row in rows]
    dense = {element for element in elements if ":Alt_" not in element}
    reserved = set(elements) - dense
    if len(elements) != 128 or len(dense) != 114 or len(reserved) != 14:
        raise ValueError("Unexpected design manifest in Siraj archive")
    return dense, reserved


def load_sequences(archive: ZipFile) -> tuple[dict[str, str], set[str]]:
    sequences = {}
    conflicts = set()
    with table(archive, "satmut_sequences.txt.gz") as rows:
        for row in rows:
            identifier, sequence = sequence_id(row["final_id"]), row["sequence"]
            if sequences.setdefault(identifier, sequence) != sequence:
                conflicts.add(identifier)
    return sequences, conflicts


def load_measurements(
    archive: ZipFile, dense: set[str]
) -> tuple[dict, dict]:
    groups = defaultdict(dict)
    counts = {cell: Counter() for cell in CELLS}
    with table(archive, "satmut.txt.gz") as rows:
        for row in rows:
            cell, element = row["cell_type"], row["sat_ref_parent"]
            if cell not in counts or element not in dense:
                continue
            if row["allele"] not in ("R", "A"):
                counts[cell]["unexpected_allele_rows"] += 1
                continue
            key = row["allele"], row["oligomut"]
            group = groups[cell, element]
            fields = ("ID", "mut_pos", "mut_base", "indel", *ESTIMATES)
            payload = {name: row[name] for name in fields}
            if key in group:
                if group[key] == payload:
                    counts[cell]["duplicate_measurements"] += 1
                else:
                    counts[cell]["conflicting_measurements"] += 1
                    group[key] = None
            else:
                group[key] = payload
    return groups, counts


def element_quartets(
    element: str, cell: str, rows: dict, sequences: dict[str, str], counts: Counter
) -> Iterator[dict]:
    ref, alt = rows.get(("R", "m0")), rows.get(("A", "m0"))
    if not ref or not alt:
        counts["missing_or_conflicting_parents"] += 1
        return
    if any(row["indel"] not in ("", "NA") for row in (ref, alt)):
        counts["indel_designs"] += 1
        return
    ref_seq, alt_seq = (sequences.get(sequence_id(row["ID"]), "") for row in (ref, alt))
    if len(ref_seq) != 200 or len(alt_seq) != 200:
        counts["invalid_parent_sequence_length"] += 1
        return
    _, _, reference, alternate, _ = element.split(":")
    try:
        parents = ParentPair(ref_seq, alt_seq)
    except ValueError:
        counts["invalid_parent_pair"] += 1
        return
    focal = next(i for i, (r, a) in enumerate(zip(ref_seq, alt_seq)) if r != a)
    if (ref_seq[focal], alt_seq[focal]) != (reference, alternate):
        counts["focal_allele_mismatch"] += 1
        return
    if not all(finite_number(row["log2FC"]) for row in (ref, alt)):
        counts["missing_parent_activity"] += 1
        return

    candidates = {"R": set(), "A": set()}
    for (allele, mutation), row in rows.items():
        if mutation == "m0":
            continue
        if row and row["mut_pos"] == str(focal + 1):
            counts["excluded_focal_rows"] += 1
            continue
        candidates[allele].add(mutation)
    shared = candidates["R"] & candidates["A"]
    counts["unmatched_nonfocal_mutant_keys"] += len(candidates["R"] ^ candidates["A"])
    before = counts["complete_quartets"]
    for mutation in sorted(shared):
        ref_edit, alt_edit = rows["R", mutation], rows["A", mutation]
        if not ref_edit or not alt_edit:
            counts["conflicting_quartets"] += 1
            continue
        if (ref_edit["mut_pos"], ref_edit["mut_base"]) != (alt_edit["mut_pos"], alt_edit["mut_base"]):
            counts["inconsistent_edit_metadata"] += 1
            continue
        try:
            position = int(ref_edit["mut_pos"]) - 1
            edit = Edit(position, ref_seq[position], ref_edit["mut_base"])
            quartet = parents.quartet(edit)
        except (ValueError, IndexError):
            counts["invalid_substitution"] += 1
            continue
        if mutation != f"m{edit.reference}{position + 1}{edit.alternate}" or quartet[2:] != tuple(
            sequences.get(sequence_id(row["ID"])) for row in (ref_edit, alt_edit)
        ):
            counts["edit_sequence_or_id_mismatch"] += 1
            continue
        measurements = (ref, alt, ref_edit, alt_edit)
        if not all(finite_number(row["log2FC"]) for row in measurements):
            counts["missing_mutant_activity"] += 1
            continue

        counts["complete_quartets"] += 1
        if all(finite_number(row["log2FC_SE"]) and float(row["log2FC_SE"]) > 0
               for row in measurements):
            counts["quartets_with_positive_marginal_se"] += 1
        yield {
            "element": element, "cell_type": cell, "batch": BATCH,
            "position": position, "from_base": edit.reference, "to_base": edit.alternate,
            **{f"{state}_sequence": seq for state, seq in zip(STATES, quartet)},
            **{f"{state}_{field}": row[field] for state, row in zip(STATES, measurements)
               for field in ("ID", *ESTIMATES)},
        }
    if counts["complete_quartets"] > before:
        counts["elements_with_complete_quartets"] += 1


def precision_summary(quartets: list[dict]) -> dict:
    """Describe measurement precision without choosing rescue thresholds."""
    normal = NormalDist()
    gap_z = normal.inv_cdf(0.975)
    rescue_z = normal.inv_cdf(1 - 0.05 / (2 * 5))
    by_cell = {cell: {} for cell in CELLS}
    widths = {cell: [] for cell in CELLS}
    for row in quartets:
        cell = row["cell_type"]
        by_cell[cell].setdefault(row["element"], row)
        for allele in ("ref", "alt"):
            errors = row[f"{allele}_log2FC_SE"], row[f"{allele}_edit_log2FC_SE"]
            if all(finite_number(se) and float(se) > 0 for se in errors):
                widths[cell].append(rescue_z * sum(map(float, errors)))

    result = {}
    for cell, elements in by_cell.items():
        direct_gaps, pooled_gaps = [], []
        discordant = resolved = checked_gaps = compared_gaps = 0
        for row in elements.values():
            direct = float(row["alt_log2FC"]) - float(row["ref_log2FC"])
            direct_gaps.append(abs(direct))
            pooled_values = row["alt_log2FC_baseline"], row["ref_log2FC_baseline"]
            if all(map(finite_number, pooled_values)):
                pooled = float(pooled_values[0]) - float(pooled_values[1])
                pooled_gaps.append(abs(pooled))
                discordant += direct * pooled < 0
                compared_gaps += 1
            errors = row["ref_log2FC_SE"], row["alt_log2FC_SE"]
            if all(finite_number(se) and float(se) > 0 for se in errors):
                resolved += abs(direct) > gap_z * sum(map(float, errors))
                checked_gaps += 1

        result[cell] = {
            "median_absolute_direct_gap": median(direct_gaps) if direct_gaps else None,
            "median_absolute_pooled_gap": median(pooled_gaps) if pooled_gaps else None,
            "direct_vs_pooled_sign_disagreements": discordant,
            "elements_with_direct_and_pooled_gap": compared_gaps,
            "direct_parent_gap_interval_excludes_zero": resolved,
            "elements_with_parent_gap_interval": checked_gaps,
            "median_simultaneous_disturbance_half_width": median(widths[cell]) if widths[cell] else None,
        }
    return result


def audit(archive_path: Path, output: Path | None = None) -> dict:
    """Verify the source, reconcile quartets and optionally write a TSV.GZ."""
    with archive_path.open("rb") as stream:
        digest = file_digest(stream, "md5").hexdigest()
        if digest != ARCHIVE_MD5:
            raise ValueError(f"Source MD5 mismatch: {digest}")
        stream.seek(0)
        with ZipFile(stream) as archive:
            dense, reserved = load_designs(archive)
            sequences, conflicts = load_sequences(archive)
            for identifier in conflicts:
                sequences.pop(identifier)
            groups, counts = load_measurements(archive, dense)

    quartets = [
        row for cell in CELLS for element in sorted(dense)
        for row in element_quartets(
            element, cell, groups.get((cell, element), {}), sequences, counts[cell]
        )
    ]
    if output is not None:
        with gzip.open(output, "xt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS, delimiter="\t")
            writer.writeheader()
            writer.writerows(quartets)
    return {
        "source_md5": digest,
        "dense_manifest_elements": len(dense),
        "reserved_manifest_elements": sorted(reserved),
        "conflicting_sequence_ids_in_release": len(conflicts),
        "by_cell_type": counts,
        "precision_diagnostics_log2": precision_summary(quartets),
    }
