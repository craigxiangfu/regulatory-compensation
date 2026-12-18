"""Zero-leakage selective-editing (abstention) policy study on locked Malinois v2 predictions.

Evaluates whether abstaining (scoring exact 0.0 utility = no edit) when predicted utility
falls below a validation-selected threshold tau* lifts held-out expected rescue utility
strictly above zero (no edit), without retraining any model or tuning on test/reserved loci.

Policies evaluated at fixed gamma = 1.0:
- always_edit: standard top-5 nomination (parity-checked to <1e-6 vs locked v2 archive).
- slot(tau): apply up to top-5 edits with pred_utility >= tau; remaining slots abstain (= 0).
- locus(tau): apply top-5 edits if mean(pred_utility_top5) >= tau; else abstain entire locus (= 0).
- top1(tau): apply single best edit if max(pred_utility) >= tau; else abstain (= 0).
- prox10_slot(tau): restrict candidate pool to proximal edits (|pos - focal| <= 10 bp),
  then apply slot(tau).

Validation selection:
- Nested per-(arm, seed, fold) tau* selected strictly on that fold's saved validation
  predictions before evaluating outer-test loci.
- Global development-locked tau* selected strictly by pooling validation partitions across
  folds/seeds, then applied once without re-tuning to the already-frozen v2 predictions on
  the 10 eligible reserved multi-background loci (post-hoc policy check on frozen predictions).
"""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

import numpy as np

from .mechanistic_v2 import (
    ARMS_V2,
    SEEDS,
    cluster_ci,
    load_dense_data,
    load_dense_v2_predictions,
    load_reserved_data,
    read_json,
    write_json,
)
from .nested_gamma_and_reserved import EQUIVALENCE_MARGIN, paired_cluster_bootstrap

TAU_GRID = (
    -1e9, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.50, 0.60, 0.75, 1.00, 1.25, 1.50,
)


def tau_label(tau):
    return "always" if tau < -1e8 else f"{tau:.2f}"


def pred_utility_vec(p_ph, p_pl, p_ch, p_cl, gamma=1.0):
    return (p_ph - p_pl) - np.abs(p_cl - p_ph) - float(gamma) * np.abs(p_ch - p_ph)


def score_policy_locus(p_util, obs_u, obs_r, obs_c, obs_gc, dist, policy, tau, top_k=5):
    """Score one locus under a selective-editing policy; abstained slots score exact 0.0."""
    n = len(p_util)
    if policy == "prox10_slot":
        pool = np.where(dist <= 10)[0]
    else:
        pool = np.arange(n)

    if len(pool) == 0:
        return {
            "utility": 0.0, "slot_cov": 0.0, "locus_edited": 0.0,
            "n_selected": 0, "cond_u": np.nan, "cond_r": np.nan,
            "cond_c": np.nan, "cond_gc": np.nan, "selected_idx": [],
        }

    p_pool = p_util[pool]
    order_local = np.argsort(-p_pool, kind="stable")
    order = pool[order_local]

    if policy in ("slot", "prox10_slot"):
        cand = order[:top_k]
        keep = cand[p_util[cand] >= tau]
        denom = float(top_k)
    elif policy == "locus":
        cand = order[:top_k]
        keep = cand if float(p_util[cand].mean()) >= tau else np.array([], dtype=np.int64)
        denom = float(top_k)
    elif policy == "top1":
        cand = order[:1]
        keep = cand if float(p_util[cand[0]]) >= tau else np.array([], dtype=np.int64)
        denom = 1.0
    else:
        raise ValueError(f"Unknown policy: {policy}")

    m = len(keep)
    if m == 0:
        return {
            "utility": 0.0, "slot_cov": 0.0, "locus_edited": 0.0,
            "n_selected": 0, "cond_u": np.nan, "cond_r": np.nan,
            "cond_c": np.nan, "cond_gc": np.nan, "selected_idx": [],
        }
    return {
        "utility": float(obs_u[keep].sum() / denom),
        "slot_cov": float(m / denom),
        "locus_edited": 1.0,
        "n_selected": int(m),
        "cond_u": float(obs_u[keep].mean()),
        "cond_r": float(obs_r[keep].mean()),
        "cond_c": float(obs_c[keep].mean()),
        "cond_gc": float(obs_gc[keep].mean()),
        "selected_idx": keep.tolist(),
    }


def load_val_v2_predictions(eval_dir, elements, splits):
    """Load saved validation predictions for every (arm, seed, fold)."""
    val_preds = {}  # (arm, seed, fold, eid) -> (p_ph, p_pl, p_ch, p_cl)
    for arm in ARMS_V2:
        for seed in SEEDS:
            for fold in range(5):
                val_eids = set(splits["folds"][fold]["validation"])
                p = eval_dir / f"seed-{seed}-fold-{fold}/{arm}-utility-val-predictions.tsv.gz"
                lookup = defaultdict(dict)
                with gzip.open(p, "rt") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        lookup[row["element"]][(int(row["position"]), row["to_base"])] = (
                            float(row["pred_high"]), float(row["pred_low"]),
                            float(row["pred_high_edit"]), float(row["pred_low_edit"]),
                        )
                assert set(lookup) == val_eids, f"Val mismatch in {p}"
                for eid in sorted(val_eids):
                    ed = elements[eid]
                    arr = np.array([lookup[eid][k] for k in ed["keys"]], dtype=np.float64)
                    val_preds[(arm, seed, fold, eid)] = (arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3])
    return val_preds


def select_best_tau(grid_means):
    """Maximize validation utility; break ties by higher coverage (smallest tau)."""
    best = max(grid_means.values())
    tied = [t for t, v in grid_means.items() if abs(v - best) <= 1e-12]
    return float(min(tied))


def summarize_matrix(u_mat, cov_mat, ed_mat, cond_u_mat, cond_r_mat, cond_c_mat, eids, groups_map, seeds):
    """Cluster-bootstrap summary across eligible loci and seeds."""
    groups = [groups_map[e] for e in eids]
    u_locus = u_mat.mean(axis=1)
    cov_locus = cov_mat.mean(axis=1)
    ed_locus = ed_mat.mean(axis=1)
    u_ci = cluster_ci(u_locus, groups)
    cov_ci = cluster_ci(cov_locus, groups)
    ed_ci = cluster_ci(ed_locus, groups)
    valid_cond = ~np.isnan(cond_u_mat)
    # Conditional locus-level mean across edited (locus, seed) entries
    cond_u_mean = float(np.nanmean(cond_u_mat)) if valid_cond.any() else None
    cond_r_mean = float(np.nanmean(cond_r_mat)) if valid_cond.any() else None
    cond_c_mean = float(np.nanmean(cond_c_mat)) if valid_cond.any() else None
    per_slot_u = float(u_ci["mean"] / cov_ci["mean"]) if cov_ci["mean"] > 0.0 else None
    n_loci_any_edited = int((~np.isnan(cond_u_mat)).any(axis=1).sum())
    return {
        "utility_mean": u_ci["mean"],
        "utility_ci95": u_ci["ci95"],
        "beats_no_edit_95": bool(u_ci["ci95"][0] > 0.0),
        "slot_coverage": cov_ci["mean"],
        "slot_coverage_ci95": cov_ci["ci95"],
        "locus_edit_rate": ed_ci["mean"],
        "n_loci_any_edited": n_loci_any_edited,
        "per_slot_conditional_utility": per_slot_u,
        "conditional_utility": cond_u_mean,
        "conditional_restoration": cond_r_mean,
        "conditional_disturbance": cond_c_mean,
        "seed_means": {str(s): float(u_mat[:, j].mean()) for j, s in enumerate(seeds)},
    }


def run(project_root: Path, cache_dir: Path, out_dir: Path):
    splits = read_json(project_root / "k562-splits.json")
    groups_map = splits["groups"]
    elements = load_dense_data(cache_dir, project_root / "k562-splits.json")
    eval_dir = cache_dir / "clean-comparison-v2-2026-12-05/evaluated"
    test_preds = load_dense_v2_predictions(eval_dir, elements)
    val_preds = load_val_v2_predictions(eval_dir, elements, splits)

    elig_eids = sorted(e for e, d in elements.items() if d["eligible"])
    assert len(elig_eids) == 63, f"Expected 63 eligible dense K562 loci, got {len(elig_eids)}"
    eid_to_fold = {e: elements[e]["fold"] for e in elig_eids}

    # Exact parity check against sealed nested-gamma-utility-results.json
    sealed_ng = read_json(
        project_root / "results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json"
    )
    always_mats = {}
    for arm in ARMS_V2:
        mat = np.zeros((len(elig_eids), len(SEEDS)), dtype=np.float64)
        for i, eid in enumerate(elig_eids):
            ed = elements[eid]
            for j, seed in enumerate(SEEDS):
                pu = pred_utility_vec(*test_preds[(arm, seed, eid)])
                res = score_policy_locus(pu, ed["obs_u"], ed["obs_r"], ed["obs_c"], ed["obs_gc"], ed["dist"], "slot", -1e9)
                mat[i, j] = res["utility"]
        always_mats[arm] = mat
        ref_u = sealed_ng["fixed_gamma_1"]["utility"]["levels"][arm]["mean"]
        diff = abs(float(mat.mean()) - ref_u)
        assert diff < 1e-6, f"Parity mismatch for {arm}: {mat.mean()} vs {ref_u} (diff={diff})"
    print("PARITY CHECK PASSED (<1e-6) against sealed nested-gamma-utility-results.json")

    policies = ("slot", "locus", "top1", "prox10_slot")
    dense_results = {}
    locked_global_taus = {}

    for policy in policies:
        # 1. Compute validation grid for every (arm, seed, fold)
        val_grid = {}  # (arm, seed, fold) -> {tau: mean_val_u}
        nested_tau_selected = {}  # arm -> {seed: {fold: tau}}
        global_tau_selected = {}  # arm -> tau
        global_val_curve = {}

        for arm in ARMS_V2:
            nested_tau_selected[arm] = {}
            pooled_val = {tau: [] for tau in TAU_GRID}
            for seed in SEEDS:
                nested_tau_selected[arm][str(seed)] = {}
                for fold in range(5):
                    val_elig = [e for e in splits["folds"][fold]["validation"] if elements[e]["eligible"]]
                    gmeans = {}
                    for tau in TAU_GRID:
                        vals = []
                        for eid in val_elig:
                            ed = elements[eid]
                            pu = pred_utility_vec(*val_preds[(arm, seed, fold, eid)])
                            vals.append(score_policy_locus(
                                pu, ed["obs_u"], ed["obs_r"], ed["obs_c"], ed["obs_gc"], ed["dist"], policy, tau
                            )["utility"])
                        mval = float(np.mean(vals))
                        gmeans[tau] = mval
                        pooled_val[tau].extend(vals)
                    val_grid[(arm, seed, fold)] = gmeans
                    nested_tau_selected[arm][str(seed)][str(fold)] = select_best_tau(gmeans)
            pooled_means = {tau: float(np.mean(vs)) for tau, vs in pooled_val.items()}
            global_tau_selected[arm] = select_best_tau(pooled_means)
            global_val_curve[arm] = {tau_label(t): v for t, v in pooled_means.items()}
        locked_global_taus[policy] = global_tau_selected

        # 2. Evaluate full outer-test risk-coverage curve at fixed tau grid
        curve_by_arm = {}
        for arm in ARMS_V2:
            curve = []
            for tau in TAU_GRID:
                u_m = np.zeros((len(elig_eids), len(SEEDS)))
                c_m = np.zeros_like(u_m)
                e_m = np.zeros_like(u_m)
                cu_m = np.full_like(u_m, np.nan)
                cr_m = np.full_like(u_m, np.nan)
                cc_m = np.full_like(u_m, np.nan)
                for i, eid in enumerate(elig_eids):
                    ed = elements[eid]
                    for j, seed in enumerate(SEEDS):
                        pu = pred_utility_vec(*test_preds[(arm, seed, eid)])
                        r = score_policy_locus(
                            pu, ed["obs_u"], ed["obs_r"], ed["obs_c"], ed["obs_gc"], ed["dist"], policy, tau
                        )
                        u_m[i, j] = r["utility"]
                        c_m[i, j] = r["slot_cov"]
                        e_m[i, j] = r["locus_edited"]
                        cu_m[i, j] = r["cond_u"]
                        cr_m[i, j] = r["cond_r"]
                        cc_m[i, j] = r["cond_c"]
                s = summarize_matrix(u_m, c_m, e_m, cu_m, cr_m, cc_m, elig_eids, groups_map, SEEDS)
                diff_always = cluster_ci((u_m - always_mats[arm]).mean(axis=1), [groups_map[e] for e in elig_eids])
                s["tau"] = None if tau < -1e8 else float(tau)
                s["tau_label"] = tau_label(tau)
                s["gain_vs_always_edit"] = diff_always["mean"]
                s["gain_vs_always_edit_ci95"] = diff_always["ci95"]
                curve.append(s)
            curve_by_arm[arm] = curve

        # 3. Evaluate STRICT NESTED validation-selected tau* (per fold/seed) and GLOBAL val-locked tau*
        nested_mats = {}
        nested_summary = {}
        global_mats = {}
        global_summary = {}
        for arm in ARMS_V2:
            for mode, target_mats, target_sum in (
                ("nested", nested_mats, nested_summary),
                ("global", global_mats, global_summary),
            ):
                u_m = np.zeros((len(elig_eids), len(SEEDS)))
                c_m = np.zeros_like(u_m)
                e_m = np.zeros_like(u_m)
                cu_m = np.full_like(u_m, np.nan)
                cr_m = np.full_like(u_m, np.nan)
                cc_m = np.full_like(u_m, np.nan)
                for i, eid in enumerate(elig_eids):
                    ed = elements[eid]
                    fold = eid_to_fold[eid]
                    for j, seed in enumerate(SEEDS):
                        tau = (
                            nested_tau_selected[arm][str(seed)][str(fold)]
                            if mode == "nested"
                            else global_tau_selected[arm]
                        )
                        pu = pred_utility_vec(*test_preds[(arm, seed, eid)])
                        r = score_policy_locus(
                            pu, ed["obs_u"], ed["obs_r"], ed["obs_c"], ed["obs_gc"], ed["dist"], policy, tau
                        )
                        u_m[i, j] = r["utility"]
                        c_m[i, j] = r["slot_cov"]
                        e_m[i, j] = r["locus_edited"]
                        cu_m[i, j] = r["cond_u"]
                        cr_m[i, j] = r["cond_r"]
                        cc_m[i, j] = r["cond_c"]
                target_mats[arm] = u_m
                s = summarize_matrix(u_m, c_m, e_m, cu_m, cr_m, cc_m, elig_eids, groups_map, SEEDS)
                diff_always = cluster_ci((u_m - always_mats[arm]).mean(axis=1), [groups_map[e] for e in elig_eids])
                s["gain_vs_always_edit"] = diff_always["mean"]
                s["gain_vs_always_edit_ci95"] = diff_always["ci95"]
                if mode == "global":
                    s["locked_tau"] = None if global_tau_selected[arm] < -1e8 else float(global_tau_selected[arm])
                target_sum[arm] = s

        _, nested_arm_contrasts = paired_cluster_bootstrap(
            nested_mats, elig_eids, groups_map, SEEDS, margin=EQUIVALENCE_MARGIN
        )
        _, global_arm_contrasts = paired_cluster_bootstrap(
            global_mats, elig_eids, groups_map, SEEDS, margin=EQUIVALENCE_MARGIN
        )

        dense_results[policy] = {
            "nested_tau_selected_per_fold_seed": nested_tau_selected,
            "global_tau_selected_val_locked": {
                a: (None if t < -1e8 else float(t)) for a, t in global_tau_selected.items()
            },
            "global_val_curve": global_val_curve,
            "nested_outer_test": {
                "arms": nested_summary,
                "arm_contrasts": nested_arm_contrasts,
            },
            "global_locked_outer_test": {
                "arms": global_summary,
                "arm_contrasts": global_arm_contrasts,
            },
            "risk_coverage_curve": curve_by_arm,
        }

    # 4. Out-of-sample post-hoc policy check on FROZEN v2 reserved predictions (ZERO tuning on reserved!)
    res_loci, preds_arr, _, arm_fit_idx = load_reserved_data(project_root, cache_dir)
    assert all(len(arm_fit_idx[a]) == 15 for a in ARMS_V2)

    # Parity check on reserved always-edit utility
    sealed_res = read_json(
        project_root / "results/clean-encoder-v2-2026-12-05/reserved-confirmation/reserved-results.json"
    )
    elig_res = sorted(
        l for l, d in res_loci.items() if any(b["eligible"] for b in d["bgs"].values())
    )
    assert len(elig_res) == 10, f"Expected 10 eligible reserved loci, got {len(elig_res)}"

    reserved_always = {}
    for arm in ARMS_V2:
        l_means = []
        for locus in elig_res:
            ld = res_loci[locus]
            row_ix = ld["idx"]
            p_row = ld["parent"]
            dist = ld["dist_focal"]
            bgs = [b for b in ld["bgs"].values() if b["eligible"]]
            bg_vals = []
            for bg in bgs:
                hi_g, lo_g = bg["hi_g"], bg["lo_g"]
                ck_vals = []
                for ci in arm_fit_idx[arm]:
                    p_ph = preds_arr[ci, p_row, hi_g]
                    p_pl = preds_arr[ci, p_row, lo_g]
                    p_ch = preds_arr[ci, row_ix, hi_g]
                    p_cl = preds_arr[ci, row_ix, lo_g]
                    pu = pred_utility_vec(p_ph, p_pl, p_ch, p_cl)
                    r = score_policy_locus(pu, bg["obs_u"], bg["obs_r"], bg["obs_c"], bg["obs_gc"], dist, "slot", -1e9)
                    ck_vals.append(r["utility"])
                bg_vals.append(float(np.mean(ck_vals)))
            l_means.append(float(np.mean(bg_vals)))
        reserved_always[arm] = np.array(l_means, dtype=np.float64)
        ref_u = sealed_res["rules"]["fixed_gamma_1"]["all_eligible"]["levels"][f"{arm}_same"]["utility"]["mean"]
        diff = abs(float(np.mean(l_means)) - ref_u)
        assert diff < 1e-6, f"Reserved parity mismatch for {arm}: {np.mean(l_means)} vs {ref_u}"
    print("RESERVED PARITY CHECK PASSED (<1e-6) against sealed reserved-results.json")

    reserved_policy_check = {}
    for policy in policies:
        res_by_arm = {}
        for arm in ARMS_V2:
            tau = locked_global_taus[policy][arm]
            l_u, l_cov, l_ed = [], [], []
            per_locus = []
            for locus in elig_res:
                ld = res_loci[locus]
                row_ix = ld["idx"]
                p_row = ld["parent"]
                dist = ld["dist_focal"]
                bgs = [b for b in ld["bgs"].values() if b["eligible"]]
                bg_u, bg_cov, bg_ed, bg_cu = [], [], [], []
                for bg in bgs:
                    hi_g, lo_g = bg["hi_g"], bg["lo_g"]
                    ck_u, ck_cov, ck_ed, ck_cu = [], [], [], []
                    for ci in arm_fit_idx[arm]:
                        pu = pred_utility_vec(
                            preds_arr[ci, p_row, hi_g], preds_arr[ci, p_row, lo_g],
                            preds_arr[ci, row_ix, hi_g], preds_arr[ci, row_ix, lo_g],
                        )
                        r = score_policy_locus(
                            pu, bg["obs_u"], bg["obs_r"], bg["obs_c"], bg["obs_gc"], dist, policy, tau
                        )
                        ck_u.append(r["utility"])
                        ck_cov.append(r["slot_cov"])
                        ck_ed.append(r["locus_edited"])
                        if not np.isnan(r["cond_u"]):
                            ck_cu.append(r["cond_u"])
                    bg_u.append(float(np.mean(ck_u)))
                    bg_cov.append(float(np.mean(ck_cov)))
                    bg_ed.append(float(np.mean(ck_ed)))
                    if ck_cu:
                        bg_cu.append(float(np.mean(ck_cu)))
                lu = float(np.mean(bg_u))
                lc = float(np.mean(bg_cov))
                le = float(np.mean(bg_ed))
                l_u.append(lu)
                l_cov.append(lc)
                l_ed.append(le)
                per_locus.append({
                    "locus": locus,
                    "variant_sep": int(ld["variant_sep_bp"]),
                    "always_edit_utility": float(reserved_always[arm][elig_res.index(locus)]),
                    "abstention_utility": lu,
                    "slot_coverage": lc,
                    "locus_edit_rate": le,
                    "conditional_utility": float(np.mean(bg_cu)) if bg_cu else None,
                })
            l_u_arr = np.array(l_u)
            groups = [res_loci[l]["group"] for l in elig_res]
            uci = cluster_ci(l_u_arr, groups)
            dci = cluster_ci(l_u_arr - reserved_always[arm], groups)
            close_u = [r["abstention_utility"] for r in per_locus if r["variant_sep"] <= 13]
            close_cov = [r["slot_coverage"] for r in per_locus if r["variant_sep"] <= 13]
            far_u = [r["abstention_utility"] for r in per_locus if r["variant_sep"] >= 14]
            far_cov = [r["slot_coverage"] for r in per_locus if r["variant_sep"] >= 14]
            res_by_arm[arm] = {
                "locked_dev_tau": None if tau < -1e8 else float(tau),
                "utility_mean": uci["mean"],
                "utility_ci95": uci["ci95"],
                "gain_vs_always_edit": dci["mean"],
                "gain_vs_always_edit_ci95": dci["ci95"],
                "slot_coverage": float(np.mean(l_cov)),
                "per_slot_conditional_utility": float(uci["mean"] / np.mean(l_cov)) if np.mean(l_cov) > 0.0 else None,
                "locus_edit_rate": float(np.mean(l_ed)),
                "sep_le13_mean_utility": float(np.mean(close_u)),
                "sep_le13_slot_coverage": float(np.mean(close_cov)),
                "sep_ge14_mean_utility": float(np.mean(far_u)),
                "sep_ge14_slot_coverage": float(np.mean(far_cov)),
                "per_locus": per_locus,
            }
        reserved_policy_check[policy] = res_by_arm

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Zero-leakage selective-editing (abstention) policy study on locked Malinois v2 "
            "predictions (63 eligible dense K562 loci + development-locked post-hoc check on "
            "frozen v2 predictions for 10 eligible reserved loci)."
        ),
        "tau_grid": [None if t < -1e8 else float(t) for t in TAU_GRID],
        "dense_k562": dense_results,
        "reserved_posthoc_dev_locked_check": reserved_policy_check,
    }
    out_path = out_dir / "abstention-policy-v2.json"
    write_json(out_path, payload)

    print("\n=== SUMMARY: DENSE K562 (63 ELIGIBLE LOCI, NESTED VAL-SELECTED TAU*) ===")
    for policy in policies:
        print(f"\nPolicy: {policy}")
        for arm in ARMS_V2:
            ns = dense_results[policy]["nested_outer_test"]["arms"][arm]
            gs = dense_results[policy]["global_locked_outer_test"]["arms"][arm]
            rs = reserved_policy_check[policy][arm]
            print(
                f"  {arm:16s} | nested U={ns['utility_mean']:+.3f} [{ns['utility_ci95'][0]:+.3f},{ns['utility_ci95'][1]:+.3f}] "
                f"(vs always {ns['gain_vs_always_edit']:+.3f} [{ns['gain_vs_always_edit_ci95'][0]:+.3f},{ns['gain_vs_always_edit_ci95'][1]:+.3f}], "
                f"cov={ns['slot_coverage']*100:4.1f}%, condU={ns['conditional_utility']:+.3f}) | "
                f"global tau={gs['locked_tau']} U={gs['utility_mean']:+.3f} | "
                f"res U={rs['utility_mean']:+.3f} (vs always {rs['gain_vs_always_edit']:+.3f}, cov={rs['slot_coverage']*100:4.1f}%)"
            )


def main():
    root = Path(__file__).resolve().parents[1]
    cache = Path.home() / "Library/Caches/coms-w4762-rescue"
    out_dir = root / "results/abstention-and-hepg2-2026-12-06"
    run(root, cache, out_dir)


if __name__ == "__main__":
    main()
