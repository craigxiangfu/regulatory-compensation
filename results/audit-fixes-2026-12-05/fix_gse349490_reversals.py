"""Audit evaluation parent-gap reversals and signed vs unsigned utility in GSE349490 (Section 3.3).

Reads historical independent*-pair-decisions.tsv.gz and raw GSE349490 fits without mutating them.
Writes outputs to results/audit-fixes-2026-12-05/.
"""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
INDEP = PROJECT / "results/hepg2-and-independent-rescue-2026-11-29"
sys.path.insert(0, str(INDEP))
from independent import FIELDS, HALVES, agg_ci, inventory, load_fits  # noqa: E402
from support import collapse, paired  # noqa: E402


def read_tsv(path):
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def summarize_with_mode(rr, signed=False):
    """Compute group-weighted always/gate/contrasts using exact independent.py collapse + agg_ci."""
    if not rr:
        return None, []
    adjusted = []
    for r in rr:
        egap = float(r["evaluation_signed_gap"])
        shift = (egap - abs(egap)) if signed else 0.0
        chosen = int(r["chosen"])
        au = float(r["always_utility"]) + shift
        ac = float(r["always_closure"]) + shift
        ad = float(r["always_disturbance"])
        ar = float(r["always_restoration"]) + (shift / float(r["discovery_gap"]))
        adjusted.append(dict(
            locus=r["locus"],
            group=r["group"],
            chosen=chosen,
            always_utility=au,
            always_closure=ac,
            always_disturbance=ad,
            always_restoration=ar,
            gate_utility=au * chosen,
            gate_closure=ac * chosen,
            gate_disturbance=ad * chosen,
            gate_restoration=ar * chosen,
            reversed=int(egap < 0),
        ))
    fields = ("chosen", *["always_" + k for k in FIELDS], *["gate_" + k for k in FIELDS])
    g = collapse(adjusted, fields)
    levels = agg_ci({k: [v[f] for f in fields] for k, v in g.items()})
    # Reversal rates: raw pair-directions, unique pairs, and group-weighted
    rev_raw = sum(x["reversed"] for x in adjusted)
    rev_g = collapse(adjusted, ("reversed",))
    rev_weighted = float(np.mean([v["reversed"] for v in rev_g.values()]))
    # Also reversal rate among chosen directions
    chosen_rows = [x for x in adjusted if x["chosen"]]
    rev_chosen = sum(x["reversed"] for x in chosen_rows)
    return dict(
        groups=len(g),
        pairs=len({x["locus"] for x in adjusted}),
        pair_directions=len(adjusted),
        chosen_directions=len(chosen_rows),
        reversed_directions=rev_raw,
        reversed_rate_raw=rev_raw / len(adjusted),
        reversed_rate_group_weighted=rev_weighted,
        reversed_among_chosen=rev_chosen,
        reversed_rate_among_chosen=(rev_chosen / len(chosen_rows)) if chosen_rows else 0.0,
        levels=levels,
    ), adjusted


def verify_raw_signed_identity():
    """Independently verify on raw GSE349490 fits that signed_closure - abs_closure == egap - |egap|."""
    _, data, _ = inventory()
    fits, _ = load_fits(data, {"K": "qc", "G": "qc"})
    keys = sorted(data["K"].keys() & data["G"].keys())
    iK = np.array([fits["K"][1][k] for k in keys])
    iG = np.array([fits["G"][1][k] for k in keys])
    dis = fits["K"][0]["odd", "0"][iK]
    ev = fits["G"][0]["even", "1"][iG]
    flip = dis[:, 0, 0] < dis[:, 1, 0]
    order = np.where(flip[:, None], [[1, 0, 3, 2]], [[0, 1, 2, 3]])
    y = np.take_along_axis(ev[:, :, 0], order, axis=1)
    fin = np.isfinite(y).all(axis=1)
    y = y[fin]
    h, l, hm, lm = y.T
    egap = h - l
    u_abs = np.abs(egap) - np.abs(lm - h) - np.abs(hm - h)
    u_sgn = egap - np.abs(lm - h) - np.abs(hm - h)
    max_diff = float(np.max(np.abs((u_sgn - u_abs) - (egap - np.abs(egap)))))
    assert max_diff < 1e-12, max_diff
    return dict(checked_pairs=int(fin.sum()), max_identity_err=max_diff)


def main():
    id_check = verify_raw_signed_identity()
    datasets = [
        ("original", "independent-pair-decisions.tsv.gz", "independent-results.json"),
        ("qc", "independent-qc-pair-decisions.tsv.gz", "independent-qc-results.json"),
        ("original_k_to_qc_g", "independent-original-k-to-qc-g-pair-decisions.tsv.gz", "independent-original-k-to-qc-g-results.json"),
    ]
    output = {"raw_signed_identity_check": id_check, "modes": {}}
    tsv_rows = []
    max_arch_err = 0.0

    for mode, tsv_name, json_name in datasets:
        rows = read_tsv(INDEP / tsv_name)
        archived = json.loads((INDEP / json_name).read_text())
        by_key = defaultdict(list)
        for r in rows:
            by_key[r["analysis"], r["barcode"]].append(r)

        mode_out = {}
        for analysis in sorted({r["analysis"] for r in rows}):
            mode_out[analysis] = {}
            for barcode in ("disjoint", "shared"):
                rr = by_key[analysis, barcode]
                res_abs, adj_abs = summarize_with_mode(rr, signed=False)
                res_sgn, adj_sgn = summarize_with_mode(rr, signed=True)

                # Verify exact match to archived independent*-results.json
                arch_lvl = archived["results"][analysis][barcode]["levels"]
                for k in ("coverage", "always_utility", "gate_utility", "gate_minus_always_utility", "gate_minus_matched_random_utility"):
                    err = abs(res_abs["levels"][k]["mean"] - arch_lvl[k]["mean"])
                    max_arch_err = max(max_arch_err, err)

                # Stratified: non-reversed (evaluation_signed_gap >= 0) vs reversed (< 0)
                nonrev = [r for r in rr if float(r["evaluation_signed_gap"]) >= 0]
                rev = [r for r in rr if float(r["evaluation_signed_gap"]) < 0]
                strat_nonrev, _ = summarize_with_mode(nonrev, signed=True)
                strat_rev_abs, _ = summarize_with_mode(rev, signed=False)
                strat_rev_sgn, _ = summarize_with_mode(rev, signed=True)

                mode_out[analysis][barcode] = dict(
                    archived_abs=res_abs,
                    signed=res_sgn,
                    stratified_non_reversed=strat_nonrev,
                    stratified_reversed_abs=strat_rev_abs,
                    stratified_reversed_signed=strat_rev_sgn,
                )

                for regime, blk in (("archived_abs", res_abs), ("signed", res_sgn), ("non_reversed", strat_nonrev)):
                    if blk is None:
                        continue
                    lv = blk["levels"]
                    tsv_rows.append(dict(
                        mode=mode, analysis=analysis, barcode=barcode, regime=regime,
                        groups=blk["groups"], pair_directions=blk["pair_directions"],
                        reversed_directions=blk["reversed_directions"],
                        reversed_rate_raw=f"{blk['reversed_rate_raw']:.4f}",
                        reversed_rate_group_weighted=f"{blk['reversed_rate_group_weighted']:.4f}",
                        always_u=f"{lv['always_utility']['mean']:.4f}",
                        always_u_ci=f"[{lv['always_utility']['lo']:.4f}, {lv['always_utility']['hi']:.4f}]",
                        gate_u=f"{lv['gate_utility']['mean']:.4f}",
                        gate_u_ci=f"[{lv['gate_utility']['lo']:.4f}, {lv['gate_utility']['hi']:.4f}]",
                        gate_minus_always=f"{lv['gate_minus_always_utility']['mean']:.4f}",
                        gate_minus_always_ci=f"[{lv['gate_minus_always_utility']['lo']:.4f}, {lv['gate_minus_always_utility']['hi']:.4f}]",
                        gate_minus_rand=f"{lv['gate_minus_matched_random_utility']['mean']:.4f}",
                        gate_minus_rand_ci=f"[{lv['gate_minus_matched_random_utility']['lo']:.4f}, {lv['gate_minus_matched_random_utility']['hi']:.4f}]",
                    ))
            # Disjoint minus shared under signed H-L
            a_sgn = collapse([x for x in summarize_with_mode(by_key[analysis, "disjoint"], signed=True)[1]], ("gate_utility", "always_utility"))
            b_sgn = collapse([x for x in summarize_with_mode(by_key[analysis, "shared"], signed=True)[1]], ("gate_utility", "always_utility"))
            mode_out[analysis]["disjoint_minus_shared_signed"] = paired(a_sgn, b_sgn, ("gate_utility", "always_utility"))

        output["modes"][mode] = mode_out

    assert max_arch_err < 1e-12, f"Archived GSE349490 mismatch: {max_arch_err}"
    output["archived_verification_max_abs_err"] = max_arch_err
    (HERE / "gse349490-reversal-fixes.json").write_text(json.dumps(output, indent=2) + "\n")
    with (HERE / "gse349490-reversal-fixes.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tsv_rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(tsv_rows)

    print("GSE349490 reversal audit complete. Max archived error:", max_arch_err)
    for mode, ana in (("original", "KtoK"), ("qc", "GtoG"), ("qc", "KtoG"), ("original_k_to_qc_g", "KtoG")):
        d = output["modes"][mode][ana]["disjoint"]
        print(f"  {mode}/{ana} disjoint: rev={d['archived_abs']['reversed_directions']}/{d['archived_abs']['pair_directions']} "
              f"({100*d['archived_abs']['reversed_rate_raw']:.1f}%), "
              f"gate_u abs={d['archived_abs']['levels']['gate_utility']['mean']:.4f} -> "
              f"signed={d['signed']['levels']['gate_utility']['mean']:.4f} "
              f"[{d['signed']['levels']['gate_utility']['lo']:.4f}, {d['signed']['levels']['gate_utility']['hi']:.4f}], "
              f"nonrev={d['stratified_non_reversed']['levels']['gate_utility']['mean']:.4f}")


if __name__ == "__main__":
    main()
