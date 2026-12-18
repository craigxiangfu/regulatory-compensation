"""Fix additive tie-breaking in mutation-assignment-2026-11-30 and independently audit gap_control + bootstrap CIs (Section 3.5).

Covers:
1. Exact uniform tie-integration for mutation-assignment-2026-11-30 (all 41/50 additive cutoff ties) + signed vs abs gap check.
2. Independent end-to-end verification of mutation-assignment-2026-11-30/gap_control.py from raw predictions & fits.
3. Independent bootstrap CI verification (exact seed reproduction + independent-seed MC check) for:
   - results/two-stage-full-menu-2026-11-30/ ({arm-estimates,paired-contrasts,advancement-ceilings}.tsv)
   - results/repeat-ranking-held-loci-2026-11-30/ ({estimates,contrasts}.tsv)

Never modifies any historical results/*-2026-11-* file.
"""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
MA = PROJECT / "results/mutation-assignment-2026-11-30"
TS = PROJECT / "results/two-stage-full-menu-2026-11-30"
RR = PROJECT / "results/repeat-ranking-held-loci-2026-11-30"

sys.path.insert(0, str(MA))
from assignment_io import METRICS, cross_score  # noqa: E402
import k562 as ma_k562  # noqa: E402


def read_tsv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def uniform_top5_weights(score, menu, atol=0.0):
    """Exact uniform inclusion probabilities (summing to 5.0) over any cutoff tie."""
    order = np.lexsort((menu, -score))
    thresh = score[order[4]]
    if atol > 0.0:
        fixed = score > thresh + atol
        tied = np.abs(score - thresh) <= atol
    else:
        fixed = score > thresh
        tied = score == thresh
    c = int(fixed.sum())
    t = int(tied.sum())
    k = 5 - c
    assert 0 <= c < 5 and t >= k >= 1
    prob = fixed.astype(float) + tied.astype(float) * (k / t)
    assert np.isclose(prob.sum(), 5.0)
    return prob, t, k


def expected_cross_score(h, lows, edited_high, edited_lows, probs, signed=False):
    """Exact expected cross-assignment metrics under independent panel inclusion probabilities (summing to 5)."""
    raw_gap = h - np.asarray(lows)
    gap = raw_gap if signed else np.abs(raw_gap)
    cost = np.abs(edited_high - h)
    closure = gap[:, None] - np.abs(edited_lows - h)
    utility = closure - cost
    w0, w1 = probs[0] / 5.0, probs[1] / 5.0
    own = np.array([w0 @ utility[0], w1 @ utility[1]])
    swap = np.array([w1 @ utility[0], w0 @ utility[1]])
    own_close = float(0.5 * (w0 @ closure[0] + w1 @ closure[1]))
    swapped_close = float(0.5 * (w1 @ closure[0] + w0 @ closure[1]))
    disturbance = float(0.5 * (w0 @ cost + w1 @ cost))
    advantage = float((own - swap).mean())
    assert np.isclose(advantage, own_close - swapped_close)
    assert np.isclose(own.mean(), own_close - disturbance)
    overlap = float((probs[0] @ probs[1]) / 5.0)
    return dict(zip(METRICS, map(float, (advantage, own.mean(), swap.mean(), own_close, disturbance, overlap))))


def summarize_ma(records, contrasts, seed=20261130):
    groups = sorted({r["group"] for r in records})
    methods = sorted({r["method"] for r in records})
    by_window = defaultdict(list)
    for r in records:
        by_window[r["method"], r["group"], r["window"]].append([r[m] for m in METRICS])
    by_group = defaultdict(list)
    for (method, group, window), values in by_window.items():
        by_group[method, group].append(np.mean(values, axis=0))
    matrices = {m: np.array([np.mean(by_group[m, g], axis=0) for g in groups]) for m in methods}
    draws = np.random.default_rng(seed).integers(len(groups), size=(20000, len(groups)))

    def interval(vals):
        avg = float(vals.mean())
        lo, hi = [float(x) for x in np.quantile(vals[draws].mean(axis=1), [0.025, 0.975])]
        loo = ((vals.sum() - vals) / (len(vals) - 1)).tolist() if len(vals) > 1 else []
        return dict(mean=avg, low=lo, high=hi, positive=int((vals > 0).sum()),
                    leave_one_out=[float(min(loo)), float(max(loo))] if loo else [])

    out = {"groups": len(groups), "methods": {}, "paired_advantage": {}}
    for m in methods:
        stats = {metric: interval(matrices[m][:, j]) for j, metric in enumerate(METRICS)}
        stats["benefit_and_preservation"] = stats["intended"]["low"] > 0 and stats["disturbance"]["high"] < 0.25
        out["methods"][m] = stats
    for a, b in contrasts:
        out["paired_advantage"][f"{a} minus {b}"] = interval(matrices[a][:, 0] - matrices[b][:, 0])
    return out


def audit_mutation_assignment_ties_and_gap_control():
    reserved = ma_k562.reserved
    audit, inf, entries, ids, index, loci = reserved.design()
    menus = defaultdict(list)
    for r in read_tsv(ma_k562.ARCH / "common-candidates.tsv.gz"):
        menus[r["locus"]].append(int(r["row"]))
    with np.load(reserved.OLD / "reserved-predictions.npz") as store:
        all_pred = store["predicted_activities"].astype(float)
    models = {arm: all_pred[[j for j, fit in enumerate(inf["fits"]) if fit["arm"] == arm]] for arm in ("aware", "activity")}
    models["additive"] = ma_k562.additive_predictions(entries)
    held = {k: reserved.fit(*k, ids)[index] for k in reserved.KFILES}

    arch_choices = json.loads((MA / "k562-choices.json").read_text())
    arch_summary = json.loads((MA / "k562-summary.json").read_text())
    arch_gap_choices = json.loads((MA / "gap-only-choices.json").read_text())
    arch_gap_summary = json.loads((MA / "gap-only-summary.json").read_text())

    # 1. Recompute k562 deterministic vs exact tie-integrated (and signed vs abs gap)
    det_records, tie_exact_records, tie_tol_records, tie_signed_records = [], [], [], []
    tie_stats = defaultdict(list)
    eval_reversals = 0
    total_lesion_evals = 0

    for r in arch_choices:
        group, half, bin_id, parent = r["group"], r["half"], r["bin"], r["parent"]
        h, a, b = r["h"], r["a"], r["b"]
        method = r["method"]
        menu = np.array(menus[group])
        disc = held[half, bin_id]
        fits = disc[None, :, :, 0] if method == "measured" else models[method]

        high = fits[:, parent, h, None]
        damage = np.abs(fits[:, menu, h] - high)
        det_panels, probs_exact, probs_tol = [], [], []
        for low in (a, b):
            score = (-np.abs(fits[:, menu, low] - high) - damage).mean(axis=0)
            order = np.lexsort((menu, -score))
            det_panels.append(menu[order[:5]].tolist())
            p_ex, t_ex, k_ex = uniform_top5_weights(score, menu, atol=0.0)
            p_tl, t_tl, k_tl = uniform_top5_weights(score, menu, atol=1e-12)
            probs_exact.append(p_ex)
            probs_tol.append(p_tl)
            tie_stats[method].append((t_ex, k_ex, t_tl))
        assert det_panels == r["panels"], f"Determinstic panel mismatch on {group}/{method}"

        v = held[reserved.opposite(half), 1 - bin_id][:, :, 0]
        par = v[parent]
        if method == "aware":
            for low in (a, b):
                total_lesion_evals += 1
                if par[h] - par[low] < 0:
                    eval_reversals += 1
        meta = dict(group=group, window=group, half=half, bin=bin_id, h=h, method=method)
        m_det = cross_score(par[h], par[[a, b]], v[:, h], v[:, [a, b]].T, det_panels)
        m_ex = expected_cross_score(par[h], par[[a, b]], v[menu, h], v[menu][:, [a, b]].T, probs_exact, signed=False)
        m_tl = expected_cross_score(par[h], par[[a, b]], v[menu, h], v[menu][:, [a, b]].T, probs_tol, signed=False)
        m_sg = expected_cross_score(par[h], par[[a, b]], v[menu, h], v[menu][:, [a, b]].T, probs_exact, signed=True)
        det_records.append(dict(**meta, **m_det))
        tie_exact_records.append(dict(**meta, **m_ex))
        tie_tol_records.append(dict(**meta, **m_tl))
        tie_signed_records.append(dict(**meta, **m_sg))

    contrasts = [("aware", "activity"), ("aware", "additive"), ("activity", "additive")]
    sum_det = summarize_ma(det_records, contrasts)
    sum_tie_exact = summarize_ma(tie_exact_records, contrasts)
    sum_tie_tol = summarize_ma(tie_tol_records, contrasts)
    sum_tie_signed = summarize_ma(tie_signed_records, contrasts)

    # Verify exact reproduction of archived k562-summary.json
    max_det_err = 0.0
    for m in ("aware", "activity", "additive", "measured"):
        for k in METRICS:
            for fld in ("mean", "low", "high"):
                max_det_err = max(max_det_err, abs(sum_det["methods"][m][k][fld] - arch_summary["methods"][m][k][fld]))
    assert max_det_err < 1e-12, f"Archived k562-summary mismatch: {max_det_err}"

    # Tie summary table
    tie_report = {}
    for m, lst in tie_stats.items():
        t_ex = np.array([x[0] for x in lst])
        t_tl = np.array([x[2] for x in lst])
        tie_report[m] = dict(
            lesion_panels=len(lst),
            exact_tied_panels=int((t_ex > 1).sum()),
            tol1e12_tied_panels=int((t_tl > 1).sum()),
            median_exact_tie=float(np.median(t_ex)),
            max_exact_tie=int(t_ex.max()),
        )

    # 2. Independent verification of gap_control.py
    rebuilt_gap_choices = []
    gap_records = [r for r in det_records if r["method"] in ("aware", "activity")]
    for r in arch_choices:
        if r["method"] not in ("aware", "activity"):
            continue
        fits = models[r["method"]]
        parent, h, a, b = r["parent"], r["h"], r["a"], r["b"]
        menu = np.asarray(menus[r["group"]])
        hc = fits[:, parent, h, None]
        disturbance = np.abs(fits[:, menu, h] - hc)
        common = 0.5 * ((fits[:, menu, a] - fits[:, parent, a, None]) + (fits[:, menu, b] - fits[:, parent, b, None]))
        panels = []
        for low in (a, b):
            predicted = fits[:, parent, low, None] + common
            errors = (np.abs(predicted - hc) + disturbance).mean(axis=0)
            panels.append(menu[np.lexsort((menu, errors))[:5]].tolist())
        rebuilt_gap_choices.append(dict(r, method=r["method"] + "_gap_only", panels=panels))

        v = held[reserved.opposite(r["half"]), 1 - r["bin"]][:, :, 0]
        par = v[parent]
        sc = cross_score(par[h], par[[a, b]], v[:, h], v[:, [a, b]].T, panels)
        gap_records.append(dict(group=r["group"], window=r["group"], half=r["half"], bin=r["bin"], h=h,
                                method=r["method"] + "_gap_only", **sc))

    assert len(rebuilt_gap_choices) == len(arch_gap_choices)
    for got, exp in zip(rebuilt_gap_choices, arch_gap_choices):
        assert got["panels"] == exp["panels"] and got["method"] == exp["method"] and got["group"] == exp["group"]
    rebuilt_gap_summary = summarize_ma(gap_records, [("aware", "aware_gap_only"), ("activity", "activity_gap_only")])
    max_gap_err = 0.0
    for m in ("aware", "activity", "aware_gap_only", "activity_gap_only"):
        for k in METRICS:
            for fld in ("mean", "low", "high"):
                max_gap_err = max(max_gap_err, abs(rebuilt_gap_summary["methods"][m][k][fld] - arch_gap_summary["methods"][m][k][fld]))
    for pair in ("aware minus aware_gap_only", "activity minus activity_gap_only"):
        for fld in ("mean", "low", "high"):
            max_gap_err = max(max_gap_err, abs(rebuilt_gap_summary["paired_advantage"][pair][fld] - arch_gap_summary["paired_advantage"][pair][fld]))
    assert max_gap_err < 1e-12, f"Archived gap-only-summary mismatch: {max_gap_err}"

    return dict(
        archived_k562_max_abs_err=max_det_err,
        eval_lesion_reversals=eval_reversals,
        eval_lesion_total=total_lesion_evals,
        tie_report=tie_report,
        deterministic_archived=sum_det,
        tie_integrated_exact=sum_tie_exact,
        tie_integrated_tol1e12=sum_tie_tol,
        tie_integrated_signed_gap=sum_tie_signed,
        gap_control_verification=dict(
            verified_choices=len(rebuilt_gap_choices),
            exact_panel_matches=len(rebuilt_gap_choices),
            max_summary_and_ci_abs_err=max_gap_err,
            recomputed_summary=rebuilt_gap_summary,
        ),
    )


def verify_two_stage_bootstrap_cis():
    """Independently recompute all bootstrap 95% and 97.5% CIs for two-stage-full-menu-2026-11-30."""
    assignments = read_tsv(TS / "assignments.tsv")
    with np.load(TS / "heldout-results.npz") as f:
        values = f["values"]
        metrics = list(f["metrics"])
        opportunity = f["opportunities"]
    with np.load(TS / "nominations.npz") as f:
        arms = list(f["arms"])
    cells = ("K562", "HepG2")
    contrasts = [(a, "one") for a in arms[1:]] + [
        ("two_25", "same_bio_25"), ("two_full", "same_bio_full"),
        ("two_full", "two_25"), ("two_100", "two_25"),
        ("worst_25", "two_25"), ("worst_full", "two_full"), ("two_25", "second_only_25"),
    ]
    arch_est = {(r["cell"], r["scope"], r["arm"], r["metric"]): r for r in read_tsv(TS / "arm-estimates.tsv")}
    arch_con = {(r["cell"], r["scope"], r["arm"], r["reference"], r["metric"]): r for r in read_tsv(TS / "paired-contrasts.tsv")}
    arch_cei = {(r["cell"], r["scope"], r["width"], r["metric"]): r for r in read_tsv(TS / "advancement-ceilings.tsv")}

    def run_seed(seed):
        rng = np.random.default_rng(seed)
        max_err = {"estimates": 0.0, "contrasts": 0.0, "ceilings": 0.0}
        checked = {"estimates": 0, "contrasts": 0, "ceilings": 0}
        for cell in cells:
            for scope in ("all", "canonical"):
                cases = defaultdict(list)
                for m in assignments:
                    if m["cell"] == cell and (scope == "all" or int(m["canonical"])):
                        cases[m["case"]].append(int(m["index"]))
                groups = defaultdict(list)
                for indices in cases.values():
                    first = assignments[indices[0]]
                    groups[first["fold"], first["group"]].append(indices)
                group_keys = sorted(groups)
                counts = np.zeros((20000, len(group_keys)), dtype=np.int16)
                for fold in sorted({g[0] for g in group_keys}):
                    pos = [i for i, g in enumerate(group_keys) if g[0] == fold]
                    counts[:, pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=20000)

                def agg(x):
                    means = np.stack([np.mean([x[ids].mean(axis=0) for ids in groups[g]], axis=0) for g in group_keys])
                    mean = means.mean(axis=0)
                    flat = means.reshape(len(group_keys), -1)
                    boot = (counts @ flat / len(group_keys)).reshape((20000,) + mean.shape)
                    return mean, boot

                mean, boot = agg(values)
                omean, oboot = agg(np.concatenate([opportunity >= 5, opportunity], axis=1))
                for a, arm in enumerate(arms):
                    for k, met in enumerate(metrics):
                        q = np.quantile(boot[:, a, k], [0.0125, 0.025, 0.975, 0.9875])
                        r = arch_est[cell, scope, arm, met]
                        errs = [abs(mean[a, k] - float(r["mean"])), abs(q[1] - float(r["low95"])),
                                abs(q[2] - float(r["high95"])), abs(q[0] - float(r["low97_5"])), abs(q[3] - float(r["high97_5"]))]
                        max_err["estimates"] = max(max_err["estimates"], max(errs))
                        checked["estimates"] += 1
                for arm, ref in contrasts:
                    a, b = arms.index(arm), arms.index(ref)
                    for k, met in enumerate(metrics):
                        q = np.quantile(boot[:, a, k] - boot[:, b, k], [0.0125, 0.025, 0.975, 0.9875])
                        r = arch_con[cell, scope, arm, ref, met]
                        errs = [abs((mean[a, k] - mean[b, k]) - float(r["mean"])), abs(q[1] - float(r["low95"])),
                                abs(q[2] - float(r["high95"])), abs(q[0] - float(r["low97_5"])), abs(q[3] - float(r["high97_5"]))]
                        max_err["contrasts"] = max(max_err["contrasts"], max(errs))
                        checked["contrasts"] += 1
                for i, width in enumerate(["25", "100", "full"]):
                    for j, label in [(i, "at_least_five"), (3 + i, "passing_candidates")]:
                        q = np.quantile(oboot[:, j], [0.0125, 0.025, 0.975, 0.9875])
                        r = arch_cei[cell, scope, width, label]
                        errs = [abs(omean[j] - float(r["mean"])), abs(q[1] - float(r["low95"])),
                                abs(q[2] - float(r["high95"])), abs(q[0] - float(r["low97_5"])), abs(q[3] - float(r["high97_5"]))]
                        max_err["ceilings"] = max(max_err["ceilings"], max(errs))
                        checked["ceilings"] += 1
        return checked, max_err

    checked, exact_err = run_seed(47621130)
    _, indep_err = run_seed(20261205)
    assert max(exact_err.values()) < 1e-12, exact_err
    return dict(checked_rows=checked, exact_seed_max_abs_err=exact_err, independent_seed_max_ci_diff=indep_err)


def verify_repeat_ranking_bootstrap_cis():
    """Independently recompute all bootstrap 95% CIs + exact binomial/McNemar p-values for repeat-ranking-held-loci-2026-11-30."""
    metrics = ("five", "passing", "utility", "disturbance", "bounded_five", "corroborated_five", "corroborated_edits", "average_precision")
    methods = ("margin", "pooled", "learned", "durable", "uniform")
    cells = ("K562", "HepG2")
    panels = read_tsv(RR / "case-panels.tsv")
    arch_est = {(r["cell"], r["scope"], r["method"], r["metric"]): r for r in read_tsv(RR / "estimates.tsv")}
    arch_con = {(r["cell"], r["scope"], r["method"], r["reference"], r["metric"]): r for r in read_tsv(RR / "contrasts.tsv")}

    # Reconstruct per-(cell, case) arrays of shape (len(methods), len(metrics))
    by_cc = defaultdict(dict)
    for r in panels:
        by_cc[r["cell"], r["case"]][r["method"]] = r
    all_cases = []
    for (cell, cid), mdict in sorted(by_cc.items()):
        r0 = mdict["margin"]
        arr = np.array([[float(mdict[m][k]) for k in metrics] for m in methods])
        all_cases.append(dict(
            cell=cell, case=cid, group=r0["group"], fold=int(r0["fold"]),
            primary=int(r0["primary"]), canonical=int(r0["canonical"]), values=arr,
        ))

    def run_seed(seed):
        rng = np.random.default_rng(seed)
        max_err = {"estimates": 0.0, "contrasts": 0.0}
        checked = {"estimates": 0, "contrasts": 0}
        for cell in cells:
            for scope in ("primary", "all", "canonical"):
                cases = [c for c in all_cases if c["cell"] == cell and (scope == "all" or c[scope])]
                groups = defaultdict(list)
                for c in cases:
                    groups[c["fold"], c["group"]].append(c)
                keys = sorted(groups)
                weights = np.zeros((20000, len(keys)))
                for fold in sorted({f for f, g in keys}):
                    ix = [i for i, (f, g) in enumerate(keys) if f == fold]
                    weights[:, ix] = rng.multinomial(len(ix), [1 / len(ix)] * len(ix), size=20000)
                weights /= len(keys)
                vals = np.array([np.mean([r["values"] for r in groups[k]], axis=0) for k in keys])
                avg = vals.mean(axis=0)
                boot = (weights @ vals.reshape(len(keys), -1)).reshape((20000, *avg.shape))
                for j, arm in enumerate(methods):
                    for k, met in enumerate(metrics):
                        lo, hi = np.quantile(boot[:, j, k], [0.025, 0.975])
                        r = arch_est[cell, scope, arm, met]
                        errs = [abs(avg[j, k] - float(r["estimate"])), abs(lo - float(r["lo95"])), abs(hi - float(r["hi95"]))]
                        max_err["estimates"] = max(max_err["estimates"], max(errs))
                        checked["estimates"] += 1
                for meth, ref in (("learned", "margin"), ("learned", "uniform"), ("learned", "pooled"), ("durable", "learned")):
                    a, b = methods.index(meth), methods.index(ref)
                    for k, met in enumerate(metrics):
                        lo, hi = np.quantile(boot[:, a, k] - boot[:, b, k], [0.025, 0.975])
                        r = arch_con[cell, scope, meth, ref, met]
                        errs = [abs((avg[a, k] - avg[b, k]) - float(r["difference"])), abs(lo - float(r["lo95"])), abs(hi - float(r["hi95"]))]
                        if scope in ("primary", "canonical") and met == "five" and ref != "uniform":
                            gain = int((vals[:, a, k] > vals[:, b, k]).sum())
                            loss = int((vals[:, a, k] < vals[:, b, k]).sum())
                            pex = binomtest(gain, gain + loss, 0.5).pvalue if (gain + loss) else 1.0
                            assert gain == int(r["paired_gains"]) and loss == int(r["paired_losses"])
                            errs.append(abs(pex - float(r["mcnemar_exact_two_sided"])))
                        max_err["contrasts"] = max(max_err["contrasts"], max(errs))
                        checked["contrasts"] += 1
        return checked, max_err

    checked, exact_err = run_seed(476211)
    _, indep_err = run_seed(20261205)
    assert max(exact_err.values()) < 1e-12, exact_err
    return dict(checked_rows=checked, exact_seed_max_abs_err=exact_err, independent_seed_max_ci_diff=indep_err)


def main():
    ma_res = audit_mutation_assignment_ties_and_gap_control()
    ts_res = verify_two_stage_bootstrap_cis()
    rr_res = verify_repeat_ranking_bootstrap_cis()

    out = dict(
        mutation_assignment=ma_res,
        two_stage_bootstrap_audit=ts_res,
        repeat_ranking_bootstrap_audit=rr_res,
    )
    (HERE / "mutation-assignment-and-ci-audits.json").write_text(json.dumps(out, indent=2) + "\n")

    print("Mutation-assignment ties + gap_control + bootstrap CI audits complete:")
    print("  Additive tie stats:", ma_res["tie_report"]["additive"])
    for label, blk in (
        ("det_archived", ma_res["deterministic_archived"]),
        ("tie_exact", ma_res["tie_integrated_exact"]),
        ("tie_tol1e12", ma_res["tie_integrated_tol1e12"]),
        ("tie_signed", ma_res["tie_integrated_signed_gap"]),
    ):
        add_adv = blk["methods"]["additive"]["advantage"]
        aw_add = blk["paired_advantage"]["aware minus additive"]
        print(f"  {label}: additive_adv={add_adv['mean']:+.4f} [{add_adv['low']:+.4f},{add_adv['high']:+.4f}], "
              f"aware-additive={aw_add['mean']:+.4f} [{aw_add['low']:+.4f},{aw_add['high']:+.4f}]")
    print("  gap_control max err:", ma_res["gap_control_verification"]["max_summary_and_ci_abs_err"])
    print("  two_stage CI exact max err:", ts_res["exact_seed_max_abs_err"], "indep diff:", ts_res["independent_seed_max_ci_diff"])
    print("  repeat_ranking CI exact max err:", rr_res["exact_seed_max_abs_err"], "indep diff:", rr_res["independent_seed_max_ci_diff"])


if __name__ == "__main__":
    main()
