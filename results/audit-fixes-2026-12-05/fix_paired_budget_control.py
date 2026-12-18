"""Audit blind/common plateau tie degeneracy and run non-degenerate scrambled controls across ALL K562 & HepG2 heads (Section 3.4).

Also computes zero-DNA-filtered (dropping d052 on K562) and signed (H - L) estimates for all
paired-background assignment controls and 35/15 asymmetric budget contrasts.
Never modifies historical results/paired-background-budget-2026-11-30/.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PB = PROJECT / "results/paired-background-budget-2026-11-30"
SM = PROJECT / "results/screen-mechanism-2026-11-30"
sys.path.insert(0, str(SM))
sys.path.insert(0, str(PB))
from experiment import HEADS, ORDER, activity_order, checked_fits, components, data_index, dataset, head_scores  # noqa: E402
from io_study import DENSE, read, rows  # noqa: E402
sys.path.insert(0, str(PB))
from summarize import boot_frequency  # noqa: E402


def metrics_abs_signed(y):
    h, l, hm, lm = np.moveaxis(y, -1, 0)
    d = np.abs(hm - h)
    c_abs = np.abs(h - l) - np.abs(lm - h)
    c_sgn = (h - l) - np.abs(lm - h)
    return (c_abs - d, c_abs, d), (c_sgn - d, c_sgn, d)


def tie_degeneracy_summary():
    out = {}
    for cell in ("K562", "HepG2"):
        stem = cell.lower()
        recs = list(rows(PB / f"{stem}-overlap.tsv"))
        by = defaultdict(list)
        for r in recs:
            by[r["region"], r["head"], r["method"]].append(int(r["cutoff_tie"]))
        cell_out = {}
        for (reg, head, meth), vals in sorted(by.items()):
            arr = np.array(vals)
            cell_out[f"{reg}/{head}/{meth}"] = dict(
                cases=len(arr),
                cases_with_cutoff_tie=int((arr > 1).sum()),
                fraction_tied=float((arr > 1).mean()),
                median_tie_size=float(np.median(arr)),
                max_tie_size=int(arr.max()),
            )
        out[cell] = cell_out
    return out


def compute_scrambled_weights(cell, draws_per_batch=256, batches=8):
    """Run exact non-degenerate randomized-assignment (scrambled) control for ALL heads in cell.

    Matches results/paired-background-budget-2026-11-30/scrambled.py identically on K562/activity
    (8 batches x 256 draws = 2,048 draws/menu) and extends to K562/aware, HepG2/hep_activity, HepG2/hep_contrast.
    """
    stem = cell.lower()
    root, names = dataset(cell)
    meta = read(PB / f"{stem}-cases.json")
    grouped = defaultdict(list)
    with np.load(PB / f"{stem}-selection.npz") as f:
        for r in meta:
            menu = f[r["block"] + "_menu"]
            grouped[r["locus"], r["high"], tuple(map(int, menu))].append(r)

    with np.load(DENSE / "dense-predictions.npz") as f:
        preds = {head: f[head].astype(float) for head in HEADS[cell]}

    counts = {head: {} for head in HEADS[cell]}
    with np.load(root / names[3]) as discovery:
        for (locus, high, ids), cases in grouped.items():
            menu = np.array(ids)
            n = len(menu)
            seed = int.from_bytes(hashlib.sha256(menu.astype("<i4").tobytes()).digest()[:8], "little")
            ranks = []
            for r in cases:
                order = discovery[r["case"]]
                order = order[np.isin(order, menu)]
                ranks.append(np.argsort(np.searchsorted(menu, order)))
            for head in HEADS[cell]:
                _, _, scores = head_scores(preds[head][:, menu, :][:, :, ORDER[high]])
                levels = np.stack((scores["full"], scores["reversed"])).round(10)
                keys = np.searchsorted(np.unique(levels), levels)
                for r in cases:
                    counts[head][r["block"]] = np.zeros((batches, 2, n), dtype=np.uint32)
                for b in range(batches):
                    rng = np.random.default_rng([20261130, seed, b])
                    swap = rng.integers(2, size=(draws_per_batch, n))
                    s = keys[swap, np.arange(n)] + rng.random((draws_per_batch, n))
                    ix = np.argpartition(-s, 24, axis=1)[:, :25]
                    direct = ix[
                        np.arange(draws_per_batch)[:, None],
                        np.argpartition(-np.take_along_axis(s, ix, axis=1), 4, axis=1)[:, :5],
                    ]
                    hist = np.bincount(direct.ravel(), minlength=n)
                    for r, rank in zip(cases, ranks):
                        screen = ix[
                            np.arange(draws_per_batch)[:, None],
                            np.argpartition(rank[ix], 4, axis=1)[:, :5],
                        ]
                        counts[head][r["block"]][b, 0] = hist
                        counts[head][r["block"]][b, 1] = np.bincount(screen.ravel(), minlength=n)
    return counts


def summarize_cell(cell, scrambled_counts, draws_per_batch=256, batches=8):
    stem = cell.lower()
    _, ids, index = data_index()
    fits = checked_fits(cell, ids)
    meta = read(PB / f"{stem}-cases.json")

    # Archived estimates for exact verification
    arch_est = {(r["cell"], r["region"], r["head"], r["endpoint"], r["contrast"], r["metric"]): float(r["mean"])
                for r in rows(PB / "estimates.tsv")}
    arch_scram = None
    if cell == "K562":
        arch_scram = {(r["region"], r["endpoint"], r["method"]): float(r["mean"])
                      for r in rows(PB / "scrambled-256-estimates.tsv")}

    # Compute per-case vectors for both abs and signed
    # Store shape (batches,) for every item so MCSE is tracked cleanly alongside bootstrap CIs
    regimes = ("archived_abs", "clean_abs", "clean_signed") if cell == "K562" else ("archived_abs", "clean_signed")
    case_data = {reg: defaultdict(list) for reg in regimes}

    with np.load(PB / f"{stem}-selection.npz") as frozen:
        for r in meta:
            cid = r["case"]
            block = r["block"]
            reg_name = r["region"]
            menu = frozen[block + "_menu"]
            w = frozen[block + "_w"]
            y, _ = activity_order(fits[r["half"], r["bin"]], index, menu, r["high"])
            (u_abs, c_abs, d_abs), (u_sgn, c_sgn, d_sgn) = metrics_abs_signed(y)
            m_abs = np.column_stack((u_abs, c_abs, d_abs))
            m_sgn = np.column_stack((u_sgn, c_sgn, d_sgn))

            # Frozen policies
            vals_abs = dict(zip(r["policies"], w @ m_abs))
            vals_sgn = dict(zip(r["policies"], w @ m_sgn))

            for mode in regimes:
                if cell == "K562" and mode != "archived_abs" and cid == "d052":
                    continue
                vals_map = vals_sgn if mode == "clean_signed" else vals_abs
                u_vec = u_sgn if mode == "clean_signed" else u_abs
                for head in HEADS[cell]:
                    # Scrambled direct & screen utility per batch
                    sc_u = (scrambled_counts[head][block] @ u_vec) / (5 * draws_per_batch)  # (batches, 2)
                    full_d = vals_map[f"{head}/direct/full"][0]
                    full_s = vals_map[f"{head}/screen/full"][0]
                    blind_d = vals_map[f"{head}/direct/blind"][0]
                    blind_s = vals_map[f"{head}/screen/blind"][0]
                    unif_d = vals_map[f"{head}/direct/uniform"][0]
                    unif_s = vals_map[f"{head}/screen/uniform"][0]
                    rev_d = vals_map[f"{head}/direct/reversed"][0]
                    rev_s = vals_map[f"{head}/screen/reversed"][0]

                    items = {
                        ("direct", "full"): np.full(batches, full_d),
                        ("screen", "full"): np.full(batches, full_s),
                        ("direct", "scrambled"): sc_u[:, 0],
                        ("screen", "scrambled"): sc_u[:, 1],
                        ("direct", "blind"): np.full(batches, blind_d),
                        ("screen", "blind"): np.full(batches, blind_s),
                        ("direct", "full minus scrambled"): full_d - sc_u[:, 0],
                        ("screen", "full minus scrambled"): full_s - sc_u[:, 1],
                        ("screen minus direct", "full minus scrambled"): (full_s - sc_u[:, 1]) - (full_d - sc_u[:, 0]),
                        ("direct", "full minus blind"): np.full(batches, full_d - blind_d),
                        ("screen", "full minus blind"): np.full(batches, full_s - blind_s),
                        ("screen minus direct", "full minus blind"): np.full(batches, (full_s - blind_s) - (full_d - blind_d)),
                        ("direct", "full minus uniform"): np.full(batches, full_d - unif_d),
                        ("screen", "full minus uniform"): np.full(batches, full_s - unif_s),
                        ("direct", "full minus reversed"): np.full(batches, full_d - rev_d),
                        ("screen", "full minus reversed"): np.full(batches, full_s - rev_s),
                    }
                    # Budget strategies
                    b25 = vals_map[f"{head}/budget/both25"][0]
                    items[("budget", "both25")] = np.full(batches, b25)
                    for pol in ("closure35", "disturbance35", "closure50", "disturbance50"):
                        pv = vals_map[f"{head}/budget/{pol}"][0]
                        items[("budget", pol)] = np.full(batches, pv)
                        items[("budget", f"{pol} minus both25")] = np.full(batches, pv - b25)

                    for (ep, comp), vec in items.items():
                        case_data[mode][reg_name, head, ep, comp, r["group"], r["locus"]].append(vec)

    out = {}
    tsv_rows = []
    max_arch_err = 0.0
    max_scram_err = 0.0
    for mode in regimes:
        by_group = defaultdict(list)
        for (reg_name, head, ep, comp, g, l), vecs in case_data[mode].items():
            by_group[reg_name, head, ep, comp, g].append(np.mean(vecs, axis=0))
        groups = sorted({g for _, _, _, _, g in by_group})
        n = len(groups)
        bfreq = boot_frequency(n)  # exact same RNG seed & multinomial/frequency matrix as archived summarize.py!
        mode_res = {"groups": n, "estimates": {}}
        keys = sorted({(reg_name, head, ep, comp) for reg_name, head, ep, comp, _ in by_group})
        for reg_name, head, ep, comp in keys:
            mat = np.stack([np.mean(by_group[reg_name, head, ep, comp, g], axis=0) for g in groups])  # (n, batches)
            point = mat.mean(axis=1)
            boots = bfreq @ point
            mean = float(point.mean())
            lo95, hi95 = [float(x) for x in np.quantile(boots, [0.025, 0.975])]
            lo975, hi975 = [float(x) for x in np.quantile(boots, [0.0125, 0.9875])]
            bse = float(boots.std(ddof=1))
            mcse = float(mat.mean(axis=0).std(ddof=1) / np.sqrt(batches))
            entry = dict(
                mean=mean, lo95=lo95, hi95=hi95, lo97_5=lo975, hi97_5=hi975,
                bootstrap_se=bse, mcse=mcse, mc_to_bootstrap=(mcse / bse if bse > 0 else 0.0),
            )
            mode_res["estimates"][f"{reg_name}/{head}/{ep}/{comp}"] = entry
            tsv_rows.append(dict(
                cell=cell, regime=mode, region=reg_name, head=head, endpoint=ep, comparison=comp,
                groups=n, mean=f"{mean:.6f}", lo95=f"{lo95:.4f}", hi95=f"{hi95:.4f}",
                lo97_5=f"{lo975:.4f}", hi97_5=f"{hi975:.4f}", mc_to_boot=f"{entry['mc_to_bootstrap']:.4f}",
            ))

            # Verify exact archived match on archived_abs
            if mode == "archived_abs":
                if (cell, reg_name, head, ep, comp, "utility") in arch_est:
                    max_arch_err = max(max_arch_err, abs(mean - arch_est[cell, reg_name, head, ep, comp, "utility"]))
                if cell == "K562" and head == "activity" and (reg_name, ep, comp) in arch_scram:
                    max_scram_err = max(max_scram_err, abs(mean - arch_scram[reg_name, ep, comp]))
        out[mode] = mode_res

    assert max_arch_err < 1e-12, f"{cell} archived mismatch: {max_arch_err}"
    assert max_scram_err < 1e-12, f"{cell} scrambled mismatch: {max_scram_err}"
    out["archived_verification_max_abs_err"] = max_arch_err
    out["scrambled_verification_max_abs_err"] = max_scram_err
    return out, tsv_rows


def main():
    ties = tie_degeneracy_summary()
    all_out = {"tie_degeneracy": ties, "cells": {}}
    all_rows = []
    for cell in ("K562", "HepG2"):
        sc_counts = compute_scrambled_weights(cell, draws_per_batch=256, batches=8)
        cell_res, cell_rows = summarize_cell(cell, sc_counts, draws_per_batch=256, batches=8)
        all_out["cells"][cell] = cell_res
        all_rows.extend(cell_rows)

    (HERE / "paired-budget-control-fixes.json").write_text(json.dumps(all_out, indent=2) + "\n")
    with (HERE / "paired-budget-control-fixes.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)

    print("Paired-background control & budget audit complete.")
    for cell in ("K562", "HepG2"):
        print(f"  {cell}: max_arch_err={all_out['cells'][cell]['archived_verification_max_abs_err']:.2e}, "
              f"max_scram_err={all_out['cells'][cell]['scrambled_verification_max_abs_err']:.2e}")
        for head in HEADS[cell]:
            for reg in ("all", "distal"):
                for mode in all_out["cells"][cell]:
                    if mode.endswith("_err"):
                        continue
                    e_s = all_out["cells"][cell][mode]["estimates"][f"{reg}/{head}/screen/full minus scrambled"]
                    e_b = all_out["cells"][cell][mode]["estimates"][f"{reg}/{head}/screen/full minus blind"]
                    e_d = all_out["cells"][cell][mode]["estimates"][f"{reg}/{head}/direct/full minus scrambled"]
                    if mode in ("archived_abs", "clean_signed") and head in ("activity", "hep_activity"):
                        print(f"    {cell}/{mode}/{reg}/{head}: screen-scram={e_s['mean']:+.4f} [{e_s['lo95']:+.4f},{e_s['hi95']:+.4f}] "
                              f"(vs blind={e_b['mean']:+.4f}), direct-scram={e_d['mean']:+.4f} [{e_d['lo95']:+.4f},{e_d['hi95']:+.4f}]")


if __name__ == "__main__":
    main()
