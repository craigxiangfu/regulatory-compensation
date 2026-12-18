"""Audit zero-DNA oligos (notably d052) and signed vs unsigned evaluation gaps across K562/HepG2 replays.

Historical bundles under results/*-2026-11-* are read-only and never modified.
Outputs are written to results/audit-fixes-2026-12-05/.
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
CACHE = Path.home() / "Library/Caches/coms-w4762-rescue"
RAW_K562 = CACHE / "replicate-transfer-2026-11-29"
RAW_HEPG2 = CACHE / "hepg2-independent-2026-11-29"

K25 = PROJECT / "results/k562-25-to-five-and-new-loci-2026-11-29"
H25 = PROJECT / "results/hepg2-25-edit-screen-2026-11-29"
REP = PROJECT / "results/k562-replicate-and-transfer-2026-11-29"
PRES = PROJECT / "results/k562-preservation-and-prospective-2026-11-30"
SIZE = PROJECT / "results/k562-screen-size-and-replication-2026-11-30"
MECH = PROJECT / "results/screen-mechanism-2026-11-30"
RESV = PROJECT / "results/k562-reserved-background-screen-2026-11-30"
EXACT5 = PROJECT / "results/exact-five-rescue-2026-11-30"
SEL5 = PROJECT / "results/selective-five-2026-11-30"
TWOSTAGE = PROJECT / "results/two-stage-full-menu-2026-11-30"
REPEAT = PROJECT / "results/repeat-ranking-held-loci-2026-11-30"

sys.path.insert(0, str(K25))
import shared  # noqa: E402,F401
from common import KFILES, ORDER, activity_order, aliases, align_fit, data_index, fit_path  # noqa: E402
from freeze import inclusion_probs  # noqa: E402


def read_tsv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def metrics_abs_and_signed(y):
    """Return (abs_metrics, signed_metrics) each of shape (..., 3): (utility, closure, disturbance)."""
    h, l, hm, lm = np.moveaxis(y, -1, 0)
    dist = np.abs(hm - h)
    clos_abs = np.abs(h - l) - np.abs(lm - h)
    clos_sgn = (h - l) - np.abs(lm - h)
    return (
        np.stack([clos_abs - dist, clos_abs, dist], axis=-1),
        np.stack([clos_sgn - dist, clos_sgn, dist], axis=-1),
    )


def load_dna_counts(ids, res_ids):
    all_ids = {}
    for k in ids:
        all_ids.setdefault(k, len(all_ids))
    for k in res_ids:
        all_ids.setdefault(k, len(all_ids))
    k562_dna, k562_rna = {}, {}
    for b, name in enumerate(("odd", "even")):
        d_odd = np.full(len(all_ids), -1, dtype=np.int64)
        d_even = np.full(len(all_ids), -1, dtype=np.int64)
        r_odd = np.full(len(all_ids), -1, dtype=np.int64)
        r_even = np.full(len(all_ids), -1, dtype=np.int64)
        with open(RAW_K562 / f"counts-barcode_{name}.tsv") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                hits = [all_ids[a] for a in aliases(row["Oligo"]) if a in all_ids]
                if not hits:
                    continue
                p = [int(row[f"plasmid_r{i}"]) for i in range(1, 6)]
                k = [int(row[f"k562_r{i}"]) for i in range(1, 6)]
                for h in hits:
                    d_odd[h] = p[0] + p[2] + p[4]
                    d_even[h] = p[1] + p[3]
                    r_odd[h] = k[0] + k[2] + k[4]
                    r_even[h] = k[1] + k[3]
        k562_dna["odd", b] = d_odd
        k562_dna["even", b] = d_even
        k562_rna["odd", b] = r_odd
        k562_rna["even", b] = r_even
    hep_dna = {}
    for b in (0, 1):
        d_odd = np.full(len(ids), -1, dtype=np.int64)
        d_even = np.full(len(ids), -1, dtype=np.int64)
        with open(RAW_HEPG2 / f"hep-{b}.tsv") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                hits = [ids[a] for a in aliases(row["Oligo"]) if a in ids]
                if not hits:
                    continue
                p = [int(row[f"plasmid_r{i}"]) for i in range(1, 6)]
                for h in hits:
                    d_odd[h] = p[0] + p[2] + p[4]
                    d_even[h] = p[1] + p[3]
        hep_dna["odd", b] = d_odd
        hep_dna["even", b] = d_even
    rev_ids = {v: k for k, v in ids.items()}
    dense_to_all = np.array([all_ids[rev_ids[i]] for i in range(len(ids))])
    rev_res = {v: k for k, v in res_ids.items()}
    res_to_all = np.array([all_ids[rev_res[i]] for i in range(len(res_ids))])
    return k562_dna, k562_rna, hep_dna, dense_to_all, res_to_all


def group_bootstrap(records, policies, contrasts, seed=20261205, draws=20000):
    """Equal locus-within-group, equal group weighting + paired 20,000-draw group bootstrap."""
    by_locus = defaultdict(list)
    for r in records:
        by_locus[r["policy"], r["group"], r["locus"]].append([r["utility"], r["closure"], r["disturbance"]])
    by_group = defaultdict(list)
    for (p, g, _), vals in by_locus.items():
        by_group[p, g].append(np.mean(vals, axis=0))
    groups = sorted({g for _, g in by_group})
    n = len(groups)
    mats = {p: np.array([np.mean(by_group[p, g], axis=0) for g in groups]) for p in policies}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))

    def ci(arr):
        means = arr.mean(axis=0)
        bs = np.concatenate([arr[part].mean(axis=1) for part in np.array_split(idx, 20)])
        lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
        out = {}
        for i, f in enumerate(("utility", "closure", "disturbance")):
            out[f] = dict(mean=float(means[i]), lo=float(lo[i]), hi=float(hi[i]), n=n)
        return out

    levels = {p: ci(mats[p]) for p in policies}
    paired = {f"{a}_minus_{b}": ci(mats[a] - mats[b]) for a, b in contrasts}
    return dict(groups=n, levels=levels, paired=paired)


def load_k562_fits(ids):
    return {(h, b): align_fit(fit_path("K562", h, b), ids, expand=True) for h, b in KFILES}


def load_hepg2_fits(ids):
    return {(h, b): align_fit(fit_path("HepG2", h, b), ids, expand=True) for h, b in KFILES}


def audit_zero_dna_and_reversals(ids, index, k562_fits, hepg2_fits, k562_dna, k562_rna, hep_dna, dense_to_all, res_entries, res_index, res_to_all):
    # 1. Dense K562
    k_cases = read_tsv(K25 / "replay-menus.tsv")
    k_picks = defaultdict(lambda: defaultdict(list))
    for r in read_tsv(K25 / "replay-final-five.tsv.gz"):
        k_picks[r["case"]][r["policy"]].append(int(r["row"]))
    k_zero_parents, k_zero_edits, k_nominated_zero_edits, k_reversals = [], [], [], []
    with np.load(K25 / "replay-menus.npz") as menus:
        for c in k_cases:
            tag = c["case"]
            m = menus[c["menu"]]
            q = dense_to_all[index[m]]
            for role, h, b in (("discovery", c["discovery"], int(c["bin"])), ("evaluation", c["evaluation"], int(c["evaluation_bin"]))):
                ds = k562_dna[h, b][q]
                rs = k562_rna[h, b][q]
                if (ds[0, :2] == 0).any():
                    k_zero_parents.append(dict(
                        case=tag, locus=c["locus"], group=c["group"], role=role, half=h, bin=b,
                        ref_dna=int(ds[0, 0]), alt_dna=int(ds[0, 1]),
                        ref_rna=int(rs[0, 0]), alt_rna=int(rs[0, 1]),
                    ))
                zed_pos = np.flatnonzero((ds[:, 2:] == 0).any(axis=1))
                if len(zed_pos):
                    zed_rows = set(int(m[i]) for i in zed_pos)
                    k_zero_edits.append(dict(case=tag, locus=c["locus"], role=role, half=h, bin=b, count=len(zed_rows), rows=sorted(zed_rows)))
                    for pol, sel in k_picks[tag].items():
                        hit = sorted(zed_rows & set(sel))
                        if hit:
                            k_nominated_zero_edits.append(dict(case=tag, locus=c["locus"], role=role, policy=pol, rows=hit))
            ye, _ = activity_order(k562_fits[c["evaluation"], int(c["evaluation_bin"])], index, m, c["high"])
            egap = float(ye[0, 0] - ye[0, 1])
            if egap < 0:
                k_reversals.append(dict(case=tag, locus=c["locus"], group=c["group"], eval_gap=egap))

    # 2. Dense HepG2
    h_cases = read_tsv(H25 / "eligible-menus.tsv")
    h_zero_parents, h_zero_edits, h_reversals = [], [], []
    with np.load(H25 / "available-candidates.npz") as menus:
        for c in h_cases:
            m = menus[c["menu_id"]]
            q = index[m]
            for role, h, b in (("discovery", c["discovery_half"], int(c["discovery_bin"])), ("evaluation", c["evaluation_half"], int(c["evaluation_bin"]))):
                ds = hep_dna[h, b][q]
                if (ds[0, :2] == 0).any():
                    h_zero_parents.append(dict(case=c["case"], locus=c["locus"], role=role, half=h, bin=b))
                zed_pos = np.flatnonzero((ds[:, 2:] == 0).any(axis=1))
                if len(zed_pos):
                    h_zero_edits.append(dict(case=c["case"], locus=c["locus"], role=role, half=h, bin=b, count=int(len(zed_pos))))
            ye, _ = activity_order(hepg2_fits[c["evaluation_half"], int(c["evaluation_bin"])], index, m, c["high"])
            egap = float(ye[0, 0] - ye[0, 1])
            if egap < 0:
                h_reversals.append(dict(case=c["case"], locus=c["locus"], group=c["group"], eval_gap=egap))

    # 3. Reserved K562
    res_cases = read_tsv(RESV / "directions.tsv")
    res_loci = defaultdict(list)
    for i, r in enumerate(res_entries):
        res_loci[r["locus"]].append(i)
    res_menus = defaultdict(list)
    for r in read_tsv(RESV / "common-candidates.tsv.gz"):
        res_menus[r["locus"]].append(int(r["row"]))
    res_picks = defaultdict(list)
    for r in read_tsv(RESV / "frozen-fives.tsv.gz"):
        res_picks[r["case"], r["arm"], r["policy"]].append(int(r["row"]))
    res_zero_parents, res_zero_edits, res_nom_zero = [], [], []
    for c in res_cases:
        parent = res_loci[c["locus"]][0]
        m = np.array(res_menus[c["locus"]])
        pq = res_to_all[res_index[parent]]
        mq = res_to_all[res_index[m]]
        for role, h, b in (("discovery", c["discovery"], int(c["bin"])), ("evaluation", c["evaluation"], int(c["evaluation_bin"]))):
            pds = k562_dna[h, b][pq]
            if (pds == 0).any():
                res_zero_parents.append(dict(case=c["case"], locus=c["locus"], role=role, half=h, bin=b, dna=pds.tolist()))
            mds = k562_dna[h, b][mq]
            zed_pos = np.flatnonzero((mds == 0).any(axis=1))
            if len(zed_pos):
                zrows = set(int(m[i]) for i in zed_pos)
                res_zero_edits.append(dict(case=c["case"], locus=c["locus"], role=role, half=h, bin=b, rows=sorted(zrows)))
                for (cid, arm, pol), sel in res_picks.items():
                    if cid == c["case"] and (zrows & set(sel)):
                        res_nom_zero.append(dict(case=cid, arm=arm, policy=pol, rows=sorted(zrows & set(sel))))

    return dict(
        k562_dense=dict(
            cases=len(k_cases),
            zero_dna_parents=k_zero_parents,
            zero_dna_edit_case_roles=len(k_zero_edits),
            zero_dna_edits_nominated_by_any_policy=k_nominated_zero_edits,
            eval_gap_reversals=k_reversals,
            eval_gap_reversal_count=len(k_reversals),
            eval_gap_reversal_rate=len(k_reversals) / len(k_cases),
        ),
        hepg2_dense=dict(
            cases=len(h_cases),
            zero_dna_parents=h_zero_parents,
            zero_dna_edit_case_roles=len(h_zero_edits),
            eval_gap_reversals=h_reversals,
            eval_gap_reversal_count=len(h_reversals),
            eval_gap_reversal_rate=len(h_reversals) / len(h_cases),
        ),
        k562_reserved=dict(
            cases=len(res_cases),
            zero_dna_parents=res_zero_parents,
            zero_dna_edits=res_zero_edits,
            zero_dna_edits_nominated=res_nom_zero,
        ),
    )


def fix_k562_25_to_five(ids, index, k562_fits, k562_dna, dense_to_all):
    cases = read_tsv(K25 / "replay-menus.tsv")
    picks = defaultdict(lambda: defaultdict(list))
    for r in read_tsv(K25 / "replay-final-five.tsv.gz"):
        picks[r["case"]][r["policy"]].append(int(r["row"]))
    weights = defaultdict(list)
    for r in read_tsv(K25 / "random-probabilities.tsv.gz"):
        weights[int(r["n"])].append(float(r["weight"]))
    archived = json.loads((K25 / "replay-results.json").read_text())

    regimes = {k: [] for k in ("archived_abs", "drop_d052_abs", "drop_all_zero_dna_abs", "all_signed", "drop_d052_signed", "drop_all_zero_dna_signed")}
    # Precompute clean menus excluding any zero-DNA edit in discovery OR evaluation for strict sensitivity check
    with np.load(K25 / "replay-menus.npz") as menus, np.load(K25 / "replay-discovery-order.npz") as orders:
        for c in cases:
            tag = c["case"]
            m = menus[c["menu"]]
            ye, _ = activity_order(k562_fits[c["evaluation"], int(c["evaluation_bin"])], index, m, c["high"])
            v_abs, v_sgn = metrics_abs_and_signed(ye)
            order = orders[tag]
            ord_ix = np.searchsorted(m, order)
            w_rand = np.array(weights[len(m)])

            # Zero-DNA mask for edits in discovery or evaluation
            q_all = dense_to_all[index[m]]
            d_disc = k562_dna[c["discovery"], int(c["bin"])][q_all]
            d_eval = k562_dna[c["evaluation"], int(c["evaluation_bin"])][q_all]
            parent_ok = bool((d_disc[0, :2] > 0).all() and (d_eval[0, :2] > 0).all())
            edit_ok = (d_disc[:, 2:] > 0).all(axis=1) & (d_eval[:, 2:] > 0).all(axis=1)
            assert parent_ok == (tag != "d052")

            def eval_dict(v, filter_edits=False):
                if not filter_edits or edit_ok.all():
                    vals = {
                        "random_25": w_rand @ v[ord_ix],
                        "uniform5": v.mean(axis=0),
                        "no_edit": np.zeros(3),
                    }
                    for pol, sel in picks[tag].items():
                        pos = np.searchsorted(m, sel)
                        vals[pol] = v[pos].mean(axis=0)
                    return vals
                # Filter out zero-DNA edits cleanly for uniform5 / random_25 and selected panels
                m_ok = m[edit_ok]
                ord_ok = order[np.isin(order, m_ok)]
                ord_ok_ix = np.searchsorted(m, ord_ok)
                w_ok = inclusion_probs(len(m_ok), 25, 5) / 5.0
                vals = {
                    "random_25": w_ok @ v[ord_ok_ix],
                    "uniform5": v[edit_ok].mean(axis=0),
                    "no_edit": np.zeros(3),
                }
                for pol, sel in picks[tag].items():
                    pos = np.searchsorted(m, sel)
                    kept = pos[edit_ok[pos]]
                    vals[pol] = v[kept].mean(axis=0)
                return vals

            for mode_name, v, drop_parent, filter_ed in (
                ("archived_abs", v_abs, False, False),
                ("drop_d052_abs", v_abs, True, False),
                ("drop_all_zero_dna_abs", v_abs, True, True),
                ("all_signed", v_sgn, False, False),
                ("drop_d052_signed", v_sgn, True, False),
                ("drop_all_zero_dna_signed", v_sgn, True, True),
            ):
                if drop_parent and not parent_ok:
                    continue
                for pol, vals in eval_dict(v, filter_edits=filter_ed).items():
                    regimes[mode_name].append(dict(
                        case=tag, locus=c["locus"], group=c["group"], policy=pol,
                        utility=float(vals[0]), closure=float(vals[1]), disturbance=float(vals[2]),
                    ))

    policies = ("aware_25", "activity_25", "random_25", "full_screen", "aware_direct5", "activity_direct5", "uniform5", "no_edit")
    contrasts = [
        ("aware_25", "random_25"), ("activity_25", "random_25"),
        ("aware_25", "no_edit"), ("activity_25", "no_edit"),
        ("aware_25", "activity_25"), ("aware_25", "aware_direct5"), ("activity_25", "activity_direct5"),
        ("full_screen", "random_25"), ("full_screen", "no_edit"),
    ]
    out = {}
    for name, recs in regimes.items():
        out[name] = group_bootstrap(recs, policies, contrasts)

    # Exact verification against archived replay-results.json
    max_err = 0.0
    for pol in policies:
        for f in ("utility", "closure", "disturbance"):
            err = abs(out["archived_abs"]["levels"][pol][f]["mean"] - archived["levels"][pol][f]["mean"])
            max_err = max(max_err, err)
    assert max_err < 1e-12, f"k562-25 replay mismatch: {max_err}"
    out["archived_verification_max_abs_err"] = max_err
    return out


def fix_matched_barcodes(ids, index, k562_fits):
    """Recompute k562-replicate-and-transfer-2026-11-29 matched_barcodes.py under all 4 regimes."""
    # Re-evaluate directly from matched-barcode-per-direction.tsv + raw fits for exact signed gap
    rows_raw = read_tsv(REP / "matched-barcode-per-direction.tsv")
    archived = json.loads((REP / "matched-barcode-results.json").read_text())
    # Map (locus, discovery, barcode_bin) -> eval_gap for both shared and disjoint
    # Use K25 dense-design & replay-menus to get high allele and common menus per locus
    k_cases = read_tsv(K25 / "replay-menus.tsv")
    high_map = {c["locus"]: c["high"] for c in k_cases}
    menu_map = {}
    with np.load(K25 / "replay-menus.npz") as menus:
        for c in k_cases:
            menu_map[c["locus"]] = menus[c["menu"]]

    # Exact signed correction: when eval_gap < 0, |H-L| - (H-L) = -2 * eval_gap = 2 * |eval_gap|
    # Note: for every edit in a given (locus, evaluation_half, evaluation_bin),
    # closure_signed = closure_abs + (eval_gap - |eval_gap|) = closure_abs - 2 * max(0, -eval_gap)!
    # That is an EXACT algebraic identity! Verify it directly on raw fits.
    gap_shift = {}
    d052_eval_loci = set()
    for locus, m in menu_map.items():
        for h, b in KFILES:
            y, _ = activity_order(k562_fits[h, b], index, m, high_map[locus])
            g = float(y[0, 0] - y[0, 1])
            gap_shift[locus, h, b] = (g - abs(g))  # 0 if g>=0, 2*g (<0) if g<0
            if locus == "15:65714008:C:G:wC" and (h, b) == ("even", 0):
                d052_eval_loci.add((locus, h, b))

    # matched-barcode-per-direction.tsv averages across seeds within (policy, locus, discovery, barcode_bin, evaluation)
    # Wait: let's match matched_barcodes.py summarize() exact weighting:
    # Let's aggregate by (policy, evaluation, locus, group, discovery, bin) averaging over seeds first!
    by_dir = defaultdict(list)
    for r in rows_raw:
        if r["evaluation"] not in ("disjoint", "shared"):
            continue
        if r["policy"] not in ("measured", "random", "activity_fixed", "aware_fixed"):
            continue
        key = (r["policy"], r["evaluation"], r["locus"], r["group"], r["discovery"], int(r["barcode_bin"]))
        by_dir[key].append([float(r["utility"]), float(r["closure"]), float(r["disturbance"])])

    regimes = {k: [] for k in ("archived_abs", "drop_d052_abs", "all_signed", "drop_d052_signed")}
    for (pol, ev_mode, locus, group, disc_h, disc_b), vals in by_dir.items():
        mean_v = np.mean(vals, axis=0)
        ev_h = "even" if disc_h == "odd" else "odd"
        ev_b = disc_b if ev_mode == "shared" else (1 - disc_b)
        is_zero_dna_parent = (locus == "15:65714008:C:G:wC") and (ev_h == "even") and (ev_b == 0)
        # Note: in shared mode, odd bin 1 -> eval (even, 1) has DNA=27? Let's check: zero-DNA parent is ONLY (even, 0) AND (odd, 0)!
        # Wait: let's check whether (odd, 0) also had 0 DNA for 15:65714008:C:G:wC!
        # In counts-barcode_odd.tsv (bin=0), ref DNA was 0 across ALL 5 replicates!
        # So ANY evaluation using bin=0 on 15:65714008:C:G:wC has 0 DNA on ref!
        # Wait: for discovery (odd, 1) -> disjoint is (even, 0) [ZERO DNA], shared is (even, 1) [NONZERO DNA]!
        shift = gap_shift[locus, ev_h, ev_b]
        pol_key = f"{pol}/{ev_mode}"
        for mode_name, drop_d052, signed in (
            ("archived_abs", False, False),
            ("drop_d052_abs", True, False),
            ("all_signed", False, True),
            ("drop_d052_signed", True, True),
        ):
            # Drop the d052 direction (15:65714008:C:G:wC, disc=odd, bin=1) from BOTH disjoint and shared so paired comparison stays matched!
            if drop_d052 and locus == "15:65714008:C:G:wC" and disc_h == "odd" and disc_b == 1:
                continue
            u, cl, d = mean_v
            if signed:
                u = u + shift
                cl = cl + shift
            regimes[mode_name].append(dict(policy=pol_key, group=group, locus=locus, utility=u, closure=cl, disturbance=d))

    pols = [f"{p}/{e}" for p in ("measured", "random", "activity_fixed", "aware_fixed") for e in ("disjoint", "shared")]
    contrasts = [(f"{p}/disjoint", f"{p}/shared") for p in ("measured", "random", "activity_fixed", "aware_fixed")]
    out = {}
    for name, recs in regimes.items():
        out[name] = group_bootstrap(recs, pols, contrasts)
    max_err = max(
        abs(out["archived_abs"]["levels"][p][f]["mean"] - archived["policies"][p][f]["mean"])
        for p in pols for f in ("utility", "closure", "disturbance")
    )
    assert max_err < 1e-12, f"matched_barcodes mismatch: {max_err}"
    out["archived_verification_max_abs_err"] = max_err
    return out


def fix_generic_k562_per_direction(name, path, policies, contrasts, archived_means, eval_gap_by_case):
    rows_raw = read_tsv(path)
    regimes = {k: [] for k in ("archived_abs", "drop_d052_abs", "all_signed", "drop_d052_signed")}
    for r in rows_raw:
        pol = r["policy"]
        if pol not in policies:
            continue
        cid = r["case"]
        g = eval_gap_by_case[cid]
        shift = g - abs(g)
        u, cl, d = float(r["utility"]), float(r["closure"]), float(r["disturbance"])
        for mode_name, drop_d052, signed in (
            ("archived_abs", False, False),
            ("drop_d052_abs", True, False),
            ("all_signed", False, True),
            ("drop_d052_signed", True, True),
        ):
            if drop_d052 and cid == "d052":
                continue
            regimes[mode_name].append(dict(
                case=cid, group=r["group"], locus=r["locus"], policy=pol,
                utility=u + (shift if signed else 0.0),
                closure=cl + (shift if signed else 0.0),
                disturbance=d,
            ))
    out = {k: group_bootstrap(recs, policies, contrasts) for k, recs in regimes.items()}
    max_err = max(
        abs(out["archived_abs"]["levels"][p][f]["mean"] - archived_means[p][f])
        for p in policies for f in ("utility", "closure", "disturbance")
        if p in archived_means
    )
    assert max_err < 1e-12, f"{name} mismatch: {max_err}"
    out["archived_verification_max_abs_err"] = max_err
    return out


def fix_five_of_five_and_exact_five(eval_gap_by_case):
    """Audit d052 and signed H-L impact on exact-five-rescue, selective-five, two-stage-full-menu, repeat-ranking-held-loci."""
    out = {}

    # 1. exact-five-rescue-2026-11-30
    e5_cases = read_tsv(EXACT5 / "case-scores.tsv")
    e5_slots = read_tsv(EXACT5 / "heldout-slots.tsv")
    slots_by_cp = defaultdict(list)
    for s in e5_slots:
        slots_by_cp[s["case"], s["policy"]].append(s)
    e5_summary = {}
    for pol in ("assisted_0.20", "sequence_0.20", "full_measured", "original_direct"):
        rows_p = [r for r in e5_cases if r["policy"] == pol]
        d052_row = [r for r in rows_p if r["case"] == "d052"][0]
        rec_abs, rec_nod052_abs, rec_nod052_sgn = [], [], []
        all5_abs = all5_nod052_abs = all5_nod052_sgn = 0
        for r in rows_p:
            cid = r["case"]
            shift = eval_gap_by_case[cid] - abs(eval_gap_by_case[cid])
            sl = slots_by_cp[cid, pol]
            pts_abs = sum(1 for x in sl if float(x["utility"]) > 0 and float(x["disturbance"]) < 0.25)
            pts_sgn = sum(1 for x in sl if (float(x["utility"]) + shift) > 0 and float(x["disturbance"]) < 0.25)
            all5_abs += int(pts_abs == 5)
            if cid != "d052":
                all5_nod052_abs += int(pts_abs == 5)
                all5_nod052_sgn += int(pts_sgn == 5)
            rec_abs.append(dict(policy="p", group=r["group"], locus=r["locus"],
                                utility=float(r["utility"]), closure=float(r["closure"]), disturbance=float(r["disturbance"])))
            if cid != "d052":
                rec_nod052_abs.append(rec_abs[-1])
                rec_nod052_sgn.append(dict(policy="p", group=r["group"], locus=r["locus"],
                                           utility=float(r["utility"]) + shift, closure=float(r["closure"]) + shift, disturbance=float(r["disturbance"])))
        e5_summary[pol] = dict(
            d052_utility=float(d052_row["utility"]),
            d052_edit_points=int(d052_row["edit_points"]),
            cases_all5_archived_abs=all5_abs,
            cases_all5_drop_d052_abs=all5_nod052_abs,
            cases_all5_drop_d052_signed=all5_nod052_sgn,
            archived_abs=group_bootstrap(rec_abs, ("p",), ())["levels"]["p"],
            drop_d052_abs=group_bootstrap(rec_nod052_abs, ("p",), ())["levels"]["p"],
            drop_d052_signed=group_bootstrap(rec_nod052_sgn, ("p",), ())["levels"]["p"],
        )
    out["exact_five_rescue"] = e5_summary

    # 2. selective-five-2026-11-30 (K562)
    s5_panels = [r for r in read_tsv(SEL5 / "panel-outcomes.tsv") if r["cell"] == "K562"]
    s5_edits = defaultdict(list)
    for e in read_tsv(SEL5 / "heldout-edits.tsv"):
        if e["cell"] == "K562":
            s5_edits[e["case"]].append(e)
    case_meta = {c["case"]: c for c in read_tsv(K25 / "replay-menus.tsv")}
    s5_summary = {}
    for meth in ("ranked", "uniform"):
        rows_m = [r for r in s5_panels if r["method"] == meth]
        d052_r = [r for r in rows_m if r["case"] == "d052"][0]
        by_g_abs, by_g_nod052, by_g_sgn = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows_m:
            cid = r["case"]
            g = case_meta[cid]["group"]
            shift = eval_gap_by_case[cid] - abs(eval_gap_by_case[cid])
            by_g_abs[g].append([float(r["five"]), float(r["successful_edits"]), float(r["utility"]), float(r["disturbance"])])
            if cid != "d052":
                by_g_nod052[g].append([float(r["five"]), float(r["successful_edits"]), float(r["utility"]), float(r["disturbance"])])
                eds = sorted(s5_edits[cid], key=lambda x: int(x["rank"]))
                if meth == "ranked":
                    top5 = eds[:5]
                    hits = sum(1 for x in top5 if (float(x["utility"]) + shift) > 0 and float(x["disturbance"]) < 0.25)
                    five_s = float(hits == 5)
                    u_s = float(np.mean([float(x["utility"]) + shift for x in top5]))
                    d_s = float(np.mean([float(x["disturbance"]) for x in top5]))
                else:
                    import math
                    hits_25 = sum(1 for x in eds if (float(x["utility"]) + shift) > 0 and float(x["disturbance"]) < 0.25)
                    five_s = math.comb(hits_25, 5) / math.comb(25, 5) if hits_25 >= 5 else 0.0
                    hits = hits_25 / 5.0
                    u_s = float(np.mean([float(x["utility"]) + shift for x in eds]))
                    d_s = float(np.mean([float(x["disturbance"]) for x in eds]))
                by_g_sgn[g].append([five_s, hits, u_s, d_s])
        def grp_mean(d):
            arr = np.array([np.mean(v, axis=0) for v in d.values()])
            return dict(groups=len(d), five=float(arr[:, 0].mean()), passing_edits=float(arr[:, 1].mean()),
                        utility=float(arr[:, 2].mean()), disturbance=float(arr[:, 3].mean()))
        s5_summary[meth] = dict(
            d052_five=float(d052_r["five"]), d052_utility=float(d052_r["utility"]),
            archived_abs=grp_mean(by_g_abs), drop_d052_abs=grp_mean(by_g_nod052), drop_d052_signed=grp_mean(by_g_sgn),
        )
    out["selective_five_k562"] = s5_summary

    # 3. two-stage-full-menu-2026-11-30 (K562)
    ts_cases = [r for r in read_tsv(TWOSTAGE / "per-case.tsv") if r["cell"] == "K562" and r["scope"] == "all"]
    ts_summary = {}
    for arm in ("one", "two_25", "two_full", "worst_full"):
        rows_a = [r for r in ts_cases if r["arm"] == arm]
        d052_r = [r for r in rows_a if r["case"] == "d052"][0]
        by_g_all, by_g_no = defaultdict(list), defaultdict(list)
        for r in rows_a:
            vec = [float(r["five"]), float(r["passing_edits"]), float(r["utility"]), float(r["disturbance"])]
            by_g_all[r["group"]].append(vec)
            if r["case"] != "d052":
                by_g_no[r["group"]].append(vec)
        def gmean(d):
            arr = np.array([np.mean(v, axis=0) for v in d.values()])
            return dict(groups=len(d), five=float(arr[:, 0].mean()), passing_edits=float(arr[:, 1].mean()),
                        utility=float(arr[:, 2].mean()), disturbance=float(arr[:, 3].mean()))
        ts_summary[arm] = dict(
            d052_five=float(d052_r["five"]), d052_passing_edits=float(d052_r["passing_edits"]), d052_utility=float(d052_r["utility"]),
            archived_abs=gmean(by_g_all), drop_d052_abs=gmean(by_g_no),
        )
    out["two_stage_full_menu_k562"] = ts_summary

    # 4. repeat-ranking-held-loci-2026-11-30 (K562 primary & all)
    rr_panels = [r for r in read_tsv(REPEAT / "case-panels.tsv") if r["cell"] == "K562"]
    rr_edits = defaultdict(list)
    for r in read_tsv(REPEAT / "edit-outcomes.tsv"):
        if r["cell"] == "K562":
            rr_edits[r["case"], r["method"]].append(r)
    rr_summary = {}
    for scope in ("primary", "all"):
        rr_summary[scope] = {}
        for meth in ("learned", "margin", "durable", "uniform"):
            rows_m = [r for r in rr_panels if r["method"] == meth and (scope == "all" or int(r["primary"]))]
            d052_list = [r for r in rows_m if r["case"] == "d052"]
            by_g_all, by_g_no, by_g_sgn = defaultdict(list), defaultdict(list), defaultdict(list)
            for r in rows_m:
                cid = r["case"]
                vec = [float(r["five"]), float(r["passing"]), float(r["utility"]), float(r["disturbance"])]
                by_g_all[r["group"]].append(vec)
                if cid != "d052":
                    by_g_no[r["group"]].append(vec)
                    shift = eval_gap_by_case[cid] - abs(eval_gap_by_case[cid])
                    if meth != "uniform":
                        eds = rr_edits[cid, meth]
                        hits = sum(1 for x in eds if (float(x["utility"]) + shift) > 0 and float(x["disturbance"]) < 0.25)
                        by_g_sgn[r["group"]].append([float(hits == 5), float(hits), float(r["utility"]) + shift, float(r["disturbance"])])
            def gmean(d):
                if not d:
                    return None
                arr = np.array([np.mean(v, axis=0) for v in d.values()])
                return dict(groups=len(d), five=float(arr[:, 0].mean()), passing=float(arr[:, 1].mean()),
                            utility=float(arr[:, 2].mean()), disturbance=float(arr[:, 3].mean()))
            rr_summary[scope][meth] = dict(
                d052_present=len(d052_list),
                d052_five=float(d052_list[0]["five"]) if d052_list else None,
                d052_utility=float(d052_list[0]["utility"]) if d052_list else None,
                archived_abs=gmean(by_g_all),
                drop_d052_abs=gmean(by_g_no),
                drop_d052_signed=gmean(by_g_sgn),
            )
    out["repeat_ranking_k562"] = rr_summary
    return out


def fix_hepg2_and_reserved_signed(ids, index, hepg2_fits):
    """Audit signed H-L vs |H-L| on HepG2 25-edit screen and K562 reserved-background screen."""
    # HepG2
    h_cases = read_tsv(H25 / "eligible-menus.tsv")
    h_gaps = {}
    with np.load(H25 / "available-candidates.npz") as menus:
        for c in h_cases:
            y, _ = activity_order(hepg2_fits[c["evaluation_half"], int(c["evaluation_bin"])], index, menus[c["menu_id"]], c["high"])
            h_gaps[c["case"]] = float(y[0, 0] - y[0, 1])
    h_rows = read_tsv(H25 / "per-direction.tsv.gz")
    h_arch = json.loads((H25 / "results.json").read_text())
    h_pols = ("hep_activity_25", "hep_contrast_25", "random_25", "full_screen", "hep_activity_direct5", "hep_contrast_direct5", "uniform5", "no_edit")
    h_contrasts = [("hep_activity_25", "random_25"), ("hep_contrast_25", "random_25"), ("hep_activity_25", "hep_activity_direct5"), ("hep_contrast_25", "hep_contrast_direct5")]
    h_reg = {"archived_abs": [], "signed": []}
    for r in h_rows:
        if r["policy"] not in h_pols:
            continue
        g = h_gaps[r["case"]]
        shift = g - abs(g)
        u, cl, d = float(r["utility"]), float(r["closure"]), float(r["disturbance"])
        h_reg["archived_abs"].append(dict(group=r["group"], locus=r["locus"], policy=r["policy"], utility=u, closure=cl, disturbance=d))
        h_reg["signed"].append(dict(group=r["group"], locus=r["locus"], policy=r["policy"], utility=u + shift, closure=cl + shift, disturbance=d))
    hep_out = {k: group_bootstrap(v, h_pols, h_contrasts) for k, v in h_reg.items()}
    hep_err = max(abs(hep_out["archived_abs"]["levels"][p][f]["mean"] - h_arch["levels"][p][f]["mean"]) for p in h_pols for f in ("utility", "closure", "disturbance"))
    assert hep_err < 1e-12, f"HepG2 mismatch: {hep_err}"
    hep_out["archived_verification_max_abs_err"] = hep_err

    # K562 reserved-background-screen-2026-11-30
    res_gaps = {(r["case"], r["evaluation_background"]): float(r["gap"]) for r in read_tsv(RESV / "evaluation-gaps.tsv")}
    res_rows = read_tsv(RESV / "per-direction.tsv.gz")
    res_est = {(r["sample"], r["comparison"], r["endpoint"]): float(r["mean"]) for r in read_tsv(RESV / "estimates.tsv") if r["kind"] == "level"}
    res_pols = ("target_aware_screen", "target_activity_screen", "target_random", "target_aware_direct", "target_activity_direct",
                "target_aware_rerank_same25", "target_aware_local25", "source_aware_screen", "source_activity_screen", "target_no_edit")
    res_contrasts = [("target_aware_screen", "target_random"), ("target_aware_screen", "target_no_edit"),
                     ("target_activity_screen", "target_random"), ("target_activity_screen", "target_no_edit"),
                     ("target_aware_screen", "target_aware_direct")]
    res_out = {}
    for sample in ("all_sources", "both_discovery_gaps"):
        rr = res_rows if sample == "all_sources" else [r for r in res_rows if int(r["both"])]
        reg = {"archived_abs": [], "signed": []}
        for r in rr:
            if r["policy"] not in res_pols:
                continue
            where = "target" if r["policy"].startswith("target_") else "source"
            g = res_gaps[r["case"], where]
            shift = g - abs(g)
            u, cl, d = float(r["utility"]), float(r["closure"]), float(r["disturbance"])
            reg["archived_abs"].append(dict(group=r["group"], locus=r["locus"], policy=r["policy"], utility=u, closure=cl, disturbance=d))
            reg["signed"].append(dict(group=r["group"], locus=r["locus"], policy=r["policy"], utility=u + shift, closure=cl + shift, disturbance=d))
        res_out[sample] = {k: group_bootstrap(v, res_pols, res_contrasts) for k, v in reg.items()}
        r_err = max(abs(res_out[sample]["archived_abs"]["levels"][p][f]["mean"] - res_est[sample, p, f])
                    for p in res_pols for f in ("utility", "closure", "disturbance"))
        assert r_err < 1e-12, f"Reserved {sample} mismatch: {r_err}"
        res_out[sample]["archived_verification_max_abs_err"] = r_err

    return dict(hepg2_25_edit_screen=hep_out, k562_reserved_background_screen=res_out)


def main():
    _, ids, index = data_index()
    res_entries = read_tsv(REP / "reserved-constructs.tsv.gz")
    res_ids = {}
    res_index = np.array([[res_ids.setdefault(r[g + "_id"], len(res_ids)) for g in ("RR", "AR", "RA", "AA")] for r in res_entries])
    k562_dna, k562_rna, hep_dna, dense_to_all, res_to_all = load_dna_counts(ids, res_ids)
    k562_fits = load_k562_fits(ids)
    hepg2_fits = load_hepg2_fits(ids)

    zero_audit = audit_zero_dna_and_reversals(ids, index, k562_fits, hepg2_fits, k562_dna, k562_rna, hep_dna, dense_to_all, res_entries, res_index, res_to_all)
    (HERE / "zero-dna-audit.json").write_text(json.dumps(zero_audit, indent=2) + "\n")

    # Map case -> evaluation_gap for all 218 K562 dense cases
    eval_gap_by_case = {}
    for r in read_tsv(K25 / "replay-per-direction.tsv.gz"):
        if r["policy"] == "full_screen":
            eval_gap_by_case[r["case"]] = float(r["evaluation_gap"])
    assert len(eval_gap_by_case) == 218

    results = {}
    results["k562_25_to_five"] = fix_k562_25_to_five(ids, index, k562_fits, k562_dna, dense_to_all)
    results["k562_matched_barcodes"] = fix_matched_barcodes(ids, index, k562_fits)

    # Preservation-first
    pres_arch = json.loads((PRES / "results.json").read_text())["levels"]
    pres_means = {p: {f: pres_arch[p][f]["mean"] for f in ("utility", "closure", "disturbance")} for p in pres_arch}
    results["k562_preservation_first"] = fix_generic_k562_per_direction(
        "preservation", PRES / "per-direction.tsv.gz",
        ("aware", "activity", "random", "aware_previous", "activity_previous", "random_previous", "no_edit"),
        [("aware", "random"), ("activity", "random"), ("aware", "aware_previous"), ("activity", "activity_previous"), ("aware", "no_edit"), ("activity", "no_edit")],
        pres_means, eval_gap_by_case,
    )

    # Screen-size and replication
    sz_est = defaultdict(dict)
    for r in read_tsv(SIZE / "estimates.tsv"):
        sz_est[r["policy"]][r["endpoint"]] = float(r["mean"])
    sz_pols = ("aware_b5", "aware_b10", "aware_b25", "aware_b50", "aware_b100",
               "activity_b5", "activity_b10", "activity_b25", "activity_b50", "activity_b100",
               "random_b5", "random_b25", "random_b100", "full",
               "aware_r1", "aware_r2", "activity_r1", "activity_r2", "random_r1", "random_r2",
               "aware_hindsight25", "activity_hindsight25", "hindsight_full")
    sz_contrasts = [("aware_b100", "aware_b25"), ("aware_r2", "aware_r1"), ("activity_b100", "activity_b25"), ("activity_r2", "activity_r1"),
                    ("aware_b25", "random_b25"), ("activity_b25", "random_b25"), ("aware_b100", "random_b100"), ("activity_b100", "random_b100")]
    results["k562_screen_size_and_replication"] = fix_generic_k562_per_direction(
        "screen_size", SIZE / "per-direction.tsv.gz", sz_pols, sz_contrasts, sz_est, eval_gap_by_case,
    )

    # Screen mechanism (K562)
    mech_est = defaultdict(dict)
    for r in read_tsv(MECH / "screen-estimates.tsv"):
        if r["cell"] != "K562":
            continue
        comp = r["comparison"]
        if r["section"] == "positions" and comp in ("exact", "fixed", "distance"):
            mech_est[f"{r['pool']}/{comp}"][r["metric"]] = float(r["mean"])
        elif r["section"] == "positions" and comp == "uniform":
            mech_est["uniform"][r["metric"]] = float(r["mean"])
        elif r["section"] == "components" and comp in ("PP", "DP", "PD", "DD") and r["pool"] == r["head"]:
            mech_est[f"{r['pool']}/{r['head']}/{comp}"][r["metric"]] = float(r["mean"])
    mech_pols = ("uniform", "activity/exact", "activity/fixed", "activity/distance",
                 "aware/exact", "aware/fixed", "aware/distance",
                 "activity/activity/PP", "activity/activity/DP", "activity/activity/PD", "activity/activity/DD",
                 "aware/aware/PP", "aware/aware/DP", "aware/aware/PD", "aware/aware/DD")
    mech_contrasts = [
        ("activity/exact", "activity/fixed"), ("activity/exact", "activity/distance"), ("activity/fixed", "uniform"),
        ("aware/exact", "aware/fixed"), ("aware/exact", "aware/distance"), ("aware/fixed", "uniform"),
        ("activity/activity/DD", "activity/activity/DP"), ("activity/activity/DD", "activity/activity/PD"), ("activity/activity/DD", "activity/activity/PP"),
        ("aware/aware/DD", "aware/aware/DP"), ("aware/aware/DD", "aware/aware/PD"), ("aware/aware/DD", "aware/aware/PP"),
    ]
    results["k562_screen_mechanism"] = fix_generic_k562_per_direction(
        "screen_mechanism", MECH / "refinement-1024/k562-per-case.tsv", mech_pols, mech_contrasts, mech_est, eval_gap_by_case,
    )

    results["five_of_five_audits"] = fix_five_of_five_and_exact_five(eval_gap_by_case)
    results.update(fix_hepg2_and_reserved_signed(ids, index, hepg2_fits))

    (HERE / "k562-replay-fixes.json").write_text(json.dumps(results, indent=2) + "\n")

    # Compact summary TSV of headline utility numbers across regimes
    summary_rows = []
    for study, pol_list in (
        ("k562_25_to_five", ["aware_25", "activity_25", "random_25", "full_screen", "aware_direct5", "activity_direct5", "uniform5",
                             "aware_25_minus_random_25", "activity_25_minus_random_25", "aware_25_minus_aware_direct5", "activity_25_minus_activity_direct5"]),
        ("k562_matched_barcodes", ["measured/disjoint", "measured/shared", "measured/disjoint_minus_measured/shared",
                                   "random/disjoint", "activity_fixed/disjoint", "aware_fixed/disjoint"]),
        ("k562_preservation_first", ["aware", "activity", "random", "aware_minus_random", "activity_minus_random", "aware_minus_aware_previous"]),
        ("k562_screen_size_and_replication", ["aware_b25", "aware_b100", "activity_b25", "activity_b100", "aware_b100_minus_aware_b25", "aware_r2_minus_aware_r1"]),
        ("k562_screen_mechanism", ["activity/exact", "activity/fixed", "activity/distance", "activity/exact_minus_activity/fixed",
                                   "activity/activity/DD_minus_activity/activity/DP", "activity/activity/DD_minus_activity/activity/PD"]),
    ):
        block = results[study]
        for label in pol_list:
            row = dict(study=study, item=label)
            for reg in ("archived_abs", "drop_d052_abs", "all_signed", "drop_d052_signed"):
                src = block[reg]["paired"] if label in block[reg]["paired"] else block[reg]["levels"]
                u = src[label]["utility"]
                row[f"{reg}_mean"] = f"{u['mean']:.6f}"
                row[f"{reg}_ci95"] = f"[{u['lo']:.4f}, {u['hi']:.4f}]"
            summary_rows.append(row)
    with (HERE / "k562-replay-fixes.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    print("Zero-DNA audit + K562/HepG2 replay fixes complete.")
    print("K562 dense zero-DNA parents:", len(zero_audit["k562_dense"]["zero_dna_parents"]),
          "reversals:", zero_audit["k562_dense"]["eval_gap_reversal_count"], "/", zero_audit["k562_dense"]["cases"])
    print("HepG2 dense zero-DNA parents:", len(zero_audit["hepg2_dense"]["zero_dna_parents"]),
          "reversals:", zero_audit["hepg2_dense"]["eval_gap_reversal_count"], "/", zero_audit["hepg2_dense"]["cases"])
    print("K562 25-to-5 activity_25 utility:",
          {k: round(results["k562_25_to_five"][k]["levels"]["activity_25"]["utility"]["mean"], 4)
           for k in ("archived_abs", "drop_d052_abs", "drop_all_zero_dna_abs", "all_signed", "drop_d052_signed", "drop_all_zero_dna_signed")})
    print("K562 25-to-5 full_screen utility:",
          {k: round(results["k562_25_to_five"][k]["levels"]["full_screen"]["utility"]["mean"], 4)
           for k in ("archived_abs", "drop_d052_abs", "all_signed", "drop_d052_signed")})


if __name__ == "__main__":
    main()
