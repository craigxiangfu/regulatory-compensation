"""Component 1 (Nested nomination-weight selection) and Component 2 (Single frozen 14-reserved confirmation).

Implements the exact advisor-recommended final evaluation protocol:
- Biological equivalence margin: +/- 0.10 log2FC (~16% of median parent gap 0.63),
  assessed via paired locus-level 95% cluster-bootstrap intervals (20,000 draws).
- Component 1 (nested_gamma): Selects nomination weight gamma in {0, 0.125, 0.25, 0.5, 1, 2, 4, 8}
  strictly on each fold's validation predictions (and one global locked gamma across all 5
  validation partitions), locks selections before reading outer test predictions, and evaluates
  against fixed gamma = 1 and across arms with equivalence testing.
- Component 2 (reserved_eval): Evaluates all locked fold/seed checkpoints ONCE on the 14 reserved
  multi-background K562 designs (12 sequence-oriented, 10 eligible loci, 18 eligible backgrounds,
  8 both-eligible transport loci) under both fixed gamma = 1 and development-locked global gamma*,
  testing same-background rescue and cross-background transport against +/- 0.10 equivalence.
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

import numpy as np
import torch

from .audit_results import correlation, diagnostic, quantities, sources
from .malinois import encode_inserts
from .prepare import digest
from .siraj import table as siraj_table
from .transfer_v3 import build_model

GAMMA_GRID = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
EQUIVALENCE_MARGIN = 0.10
GENOS = ("RR", "AR", "RA", "AA")
Z975 = NormalDist().inv_cdf(0.975)


def sha(path):
    return digest(path, "sha256")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj, overwrite=False):
    mode = "w" if overwrite else "x"
    with Path(path).open(mode) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def is_eligible_gap(y, se, min_gap=0.25):
    gap = float(y[0, 0] - y[0, 1])
    return bool(gap >= min_gap and gap > Z975 * float(se[0, :2].sum()))


def rank_and_score_locus(pred, meas, gamma_nom, top_k=5):
    """Rank candidates by pred_closure - gamma_nom * pred_disturbance; evaluate at gamma_eval = 1.0."""
    ph, pl, phm, plm = pred.T
    score = (ph - pl) - np.abs(plm - ph) - float(gamma_nom) * np.abs(phm - ph)
    top = np.argsort(-score, kind="stable")[:top_k]
    gap = float(meas[0, 0] - meas[0, 1])
    closure = gap - np.abs(meas[top, 3] - meas[0, 0])
    disturbance = np.abs(meas[top, 2] - meas[0, 0])
    utility = closure - disturbance
    return {
        "utility": float(utility.mean()),
        "restoration": float(closure.mean() / gap),
        "disturbance": float(disturbance.mean()),
        "gap_closure": float(closure.mean()),
        "high_signed": float((meas[top, 2] - meas[0, 0]).mean()),
        "low_signed": float((meas[top, 3] - meas[0, 1]).mean()),
        "top_indices": top.tolist(),
    }


def select_best_gamma(grid_means):
    """Maximize mean utility; exact tie favors 1.0 first, then smallest gamma (matches E2 protocol)."""
    best_val = max(grid_means.values())
    tied = [g for g, v in grid_means.items() if abs(v - best_val) <= 1e-12]
    if 1.0 in tied:
        return 1.0
    return float(min(tied))


def equivalence_summary(mean, lo95, hi95, margin=EQUIVALENCE_MARGIN):
    return {
        "margin": float(margin),
        "mean": float(mean),
        "ci95": [float(lo95), float(hi95)],
        "equivalent_within_margin": bool(lo95 > -margin and hi95 < margin),
        "excludes_zero": bool(lo95 > 0.0 or hi95 < 0.0),
        "exceeds_positive_margin": bool(lo95 > margin),
        "exceeds_negative_margin": bool(hi95 < -margin),
    }


def paired_cluster_bootstrap(matrices_by_arm, elements, groups_map, seeds, seed_rng=89173, draws=20000, margin=EQUIVALENCE_MARGIN):
    """Exact utility_report-compatible paired locus-cluster & crossed seed/locus bootstrap with equivalence checks."""
    groups = sorted({groups_map[e] for e in elements})
    members = [np.array([i for i, e in enumerate(elements) if groups_map[e] == g]) for g in groups]
    sizes = np.array([len(ix) for ix in members])
    rng = np.random.default_rng(seed_rng)
    g_draws = rng.integers(len(groups), size=(draws, len(groups)))
    s_draws = rng.integers(len(seeds), size=(draws, len(seeds)))
    denom = sizes[g_draws].sum(axis=1)

    out_levels = {}
    sampled_arms = {}
    cluster_sums = {}
    for arm, mat in matrices_by_arm.items():
        # mat shape: (n_elements, n_seeds)
        cs = np.stack([mat[ix].sum(axis=0) for ix in members])  # (n_groups, n_seeds)
        cluster_sums[arm] = cs
        samp = cs[g_draws].mean(axis=2).sum(axis=1) / denom
        sampled_arms[arm] = samp
        lo, hi = np.quantile(samp, [0.025, 0.975])
        out_levels[arm] = {
            "mean": float(mat.mean()),
            "locus_ci95": [float(lo), float(hi)],
            "seed_means": {str(s): float(mat[:, j].mean()) for j, s in enumerate(seeds)},
            "elements": len(elements),
            "groups": len(groups),
        }

    out_contrasts = {}
    arms = list(matrices_by_arm)
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            a, b = arms[i], arms[j]
            diff_mat = matrices_by_arm[b] - matrices_by_arm[a]
            diff_samp = sampled_arms[b] - sampled_arms[a]
            lo, hi = np.quantile(diff_samp, [0.025, 0.975])
            cdiff = cluster_sums[b] - cluster_sums[a]
            tot = cdiff[g_draws].sum(axis=1)
            crossed = tot[np.arange(draws)[:, None], s_draws].mean(axis=1) / denom
            clo, chi = np.quantile(crossed, [0.025, 0.975])
            out_contrasts[f"{b}_minus_{a}"] = {
                **equivalence_summary(float(diff_mat.mean()), float(lo), float(hi), margin=margin),
                "crossed_seed_locus_ci95": [float(clo), float(chi)],
                "crossed_equivalent_within_margin": bool(clo > -margin and chi < margin),
                "seed_paired_differences": {str(s): float(diff_mat[:, k].mean()) for k, s in enumerate(seeds)},
            }
    return out_levels, out_contrasts


def load_predictions_file(path, raw_rows):
    """Read a prediction TSV.GZ and align with raw K562 measurements."""
    by_elem = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            by_elem[r["element"]].append(r)
    aligned = {}
    for elem, rows in by_elem.items():
        keys = [(int(r["position"]), r["from_base"], r["to_base"]) for r in rows]
        assert len(keys) == len(set(keys)) and set(keys) == set(raw_rows[elem])
        meas = np.array([raw_rows[elem][k][0] for k in keys], dtype=np.float64)
        errs = np.array([raw_rows[elem][k][1] for k in keys], dtype=np.float64)
        pred = np.array([[float(r[f"pred_{s}"]) for s in ("high", "low", "high_edit", "low_edit")] for r in rows], dtype=np.float64)
        aligned[elem] = (pred, meas, errs)
    return aligned


def run_nested_gamma(run_root, raw_archive, quartets_path, split_path, output_dir, selection="activity", arms=None, seeds=(4762, 4763, 4764), margin=EQUIVALENCE_MARGIN):
    """Component 1: Select gamma strictly on validation partitions, lock choices, then score outer test."""
    run_root = Path(run_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split = read_json(split_path)
    raw_rows, raw_checks = sources(raw_archive, quartets_path, split)

    if arms is None:
        settings0 = read_json(run_root / f"seed-{seeds[0]}-fold-0/settings.json")
        arms = list(settings0["arms"])

    # Stage 1: Strictly validation-only grid search and lock
    val_hashes = {}
    fold_selected = {arm: {} for arm in arms}
    fold_grid = {arm: {} for arm in arms}
    pooled_val_by_gamma = {arm: {g: defaultdict(list) for g in GAMMA_GRID} for arm in arms}

    for fold in range(5):
        val_elems = split["folds"][fold]["validation"]
        for arm in arms:
            per_gamma_locus = {g: defaultdict(list) for g in GAMMA_GRID}
            for seed in seeds:
                vp = run_root / f"seed-{seed}-fold-{fold}/{arm}-{selection}-val-predictions.tsv.gz"
                val_hashes[str(vp.relative_to(run_root))] = sha(vp)
                aligned = load_predictions_file(vp, raw_rows)
                assert set(aligned) == set(val_elems)
                for e in val_elems:
                    pred, meas, errs = aligned[e]
                    if not is_eligible_gap(meas, errs):
                        continue
                    for g in GAMMA_GRID:
                        u = rank_and_score_locus(pred, meas, g)["utility"]
                        per_gamma_locus[g][e].append(u)
                        pooled_val_by_gamma[arm][g][e].append(u)
            grid_means = {g: float(np.mean([np.mean(vs) for vs in per_gamma_locus[g].values()])) for g in GAMMA_GRID}
            chosen_g = select_best_gamma(grid_means)
            fold_selected[arm][str(fold)] = chosen_g
            fold_grid[arm][str(fold)] = {str(g): v for g, v in grid_means.items()}

    global_selected = {}
    global_grid = {}
    for arm in arms:
        g_means = {g: float(np.mean([np.mean(vs) for vs in pooled_val_by_gamma[arm][g].values()])) for g in GAMMA_GRID}
        global_selected[arm] = select_best_gamma(g_means)
        global_grid[arm] = {str(g): v for g, v in g_means.items()}

    lock_record = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": selection,
        "arms": arms,
        "seeds": list(seeds),
        "gamma_grid": list(GAMMA_GRID),
        "equivalence_margin": margin,
        "fold_selected_gamma": fold_selected,
        "global_locked_gamma_for_reserved": global_selected,
        "fold_validation_grid_utility": fold_grid,
        "global_validation_grid_utility": global_grid,
        "validation_predictions_sha256": val_hashes,
    }
    lock_path = output_dir / f"nested-gamma-{selection}-lock.json"
    write_json(lock_path, lock_record, overwrite=True)

    # Stage 2: Score locked nested gamma vs fixed gamma=1.0 on outer test folds
    test_root = run_root if selection == "utility" else run_root / "activity-selection"
    eligible_elements = []
    all_elements = []
    for fold in range(5):
        for e in split["folds"][fold]["test"]:
            all_elements.append(e)
            keys = sorted(raw_rows[e])
            meas = np.array([raw_rows[e][k][0] for k in keys], dtype=np.float64)
            errs = np.array([raw_rows[e][k][1] for k in keys], dtype=np.float64)
            if is_eligible_gap(meas, errs):
                eligible_elements.append(e)
    eligible_elements = sorted(eligible_elements)
    all_elements = sorted(all_elements)
    elem_to_idx = {e: i for i, e in enumerate(eligible_elements)}
    n_elig = len(eligible_elements)
    n_seeds = len(seeds)

    metrics_list = ("utility", "restoration", "disturbance", "gap_closure")
    fixed_mats = {m: {arm: np.zeros((n_elig, n_seeds)) for arm in arms} for m in metrics_list}
    nested_mats = {m: {arm: np.zeros((n_elig, n_seeds)) for arm in arms} for m in metrics_list}
    global_mats = {m: {arm: np.zeros((n_elig, n_seeds)) for arm in arms} for m in metrics_list}
    diag_acc = {arm: defaultdict(list) for arm in arms}

    for fold in range(5):
        test_elems = split["folds"][fold]["test"]
        for si, seed in enumerate(seeds):
            for arm in arms:
                tp = test_root / f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz"
                aligned = load_predictions_file(tp, raw_rows)
                assert set(aligned) == set(test_elems)
                g_nested = fold_selected[arm][str(fold)]
                g_global = global_selected[arm]
                for e in test_elems:
                    pred, meas, errs = aligned[e]
                    pq, yq = quantities(pred), quantities(meas)
                    for qn in ("activity", "high_effect", "low_effect", "interaction", "utility"):
                        d = diagnostic(yq[qn], pq[qn])
                        for stat in ("mae", "r2", "spearman"):
                            if d[stat] is not None:
                                diag_acc[arm][f"{qn}_{stat}"].append(d[stat])
                    diag_acc[arm]["predicted_gap"].append(float(pred[0, 0] - pred[0, 1]))
                    diag_acc[arm]["measured_gap"].append(float(meas[0, 0] - meas[0, 1]))
                    if e not in elem_to_idx:
                        continue
                    ei = elem_to_idx[e]
                    r_fix = rank_and_score_locus(pred, meas, 1.0)
                    r_nes = rank_and_score_locus(pred, meas, g_nested)
                    r_glb = rank_and_score_locus(pred, meas, g_global)
                    for m in metrics_list:
                        fixed_mats[m][arm][ei, si] = r_fix[m]
                        nested_mats[m][arm][ei, si] = r_nes[m]
                        global_mats[m][arm][ei, si] = r_glb[m]

    # Summarize fixed, nested, global, and nested-minus-fixed per arm
    fixed_out, nested_out, global_out, gain_out = {}, {}, {}, {}
    for m in metrics_list:
        fl, fc = paired_cluster_bootstrap(fixed_mats[m], eligible_elements, split["groups"], seeds, margin=margin)
        nl, nc = paired_cluster_bootstrap(nested_mats[m], eligible_elements, split["groups"], seeds, margin=margin)
        gl, gc = paired_cluster_bootstrap(global_mats[m], eligible_elements, split["groups"], seeds, margin=margin)
        fixed_out[m] = {"levels": fl, "paired_arm_contrasts": fc}
        nested_out[m] = {"levels": nl, "paired_arm_contrasts": nc}
        global_out[m] = {"levels": gl, "paired_arm_contrasts": gc}
        gain_out[m] = {}
        for arm in arms:
            _, diff_c = paired_cluster_bootstrap(
                {"fixed": fixed_mats[m][arm], "nested": nested_mats[m][arm]},
                eligible_elements, split["groups"], seeds, margin=margin,
            )
            gain_out[m][arm] = diff_c["nested_minus_fixed"]

    diagnostics_macro = {
        arm: {k: float(np.mean(vs)) for k, vs in d.items()}
        for arm, d in diag_acc.items()
    }

    report = {
        "scored_utc": datetime.now(timezone.utc).isoformat(),
        "lock_sha256": sha(lock_path),
        "selection_policy": selection,
        "arms": arms,
        "seeds": list(seeds),
        "eligible_elements": n_elig,
        "all_elements": len(all_elements),
        "equivalence_margin": margin,
        "fold_selected_gamma": fold_selected,
        "global_locked_gamma": global_selected,
        "fixed_gamma_1": fixed_out,
        "nested_gamma": nested_out,
        "global_locked_gamma_outer": global_out,
        "nested_minus_fixed_by_arm": gain_out,
        "outer_element_macro_diagnostics": diagnostics_macro,
        "raw_checks": raw_checks,
    }
    out_path = output_dir / f"nested-gamma-{selection}-results.json"
    write_json(out_path, report, overwrite=True)
    return report


@torch.inference_mode()
def run_reserved_evaluation(
    run_root,
    raw_archive,
    reserved_bundle_dir,
    gamma_lock_path,
    output_dir,
    selection="activity",
    zero_shot_ckpt=None,
    device="mps",
    margin=EQUIVALENCE_MARGIN,
):
    """Component 2: Single frozen evaluation on the 14 reserved multi-background elements.

    Strict write-once guard (open('x')) on reserved-results.json so this confirmation set
    cannot be silently re-evaluated or tuned.
    """
    run_root = Path(run_root)
    reserved_bundle_dir = Path(reserved_bundle_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "reserved-results.json"
    if results_path.exists():
        raise FileExistsError(f"Reserved evaluation already sealed at {results_path}; refusing to re-run.")

    gamma_lock = read_json(gamma_lock_path)
    arms = list(gamma_lock["arms"])
    seeds = list(gamma_lock["seeds"])
    global_gamma = {arm: float(gamma_lock["global_locked_gamma_for_reserved"][arm]) for arm in arms}
    settings0 = read_json(run_root / f"seed-{seeds[0]}-fold-0/settings.json")
    dropout_scale = settings0["dropout_scale"]
    orientation_policy = settings0["orientation_policy"]

    # Verify reserved design manifest
    design_lock = read_json(reserved_bundle_dir / "reserved-design-lock.json")
    manifest_path = reserved_bundle_dir / "reserved-constructs.tsv.gz"
    assert sha(manifest_path) == design_lock["manifest_sha256"]
    with gzip.open(manifest_path, "rt") as f:
        rs = list(csv.DictReader(f, delimiter="\t"))

    # Stage 1: Freeze all predictions BEFORE reading raw reserved measurements
    seqs = list(dict.fromkeys(r[g + "_sequence"] for r in rs for g in GENOS))
    seq_lut = {s: i for i, s in enumerate(seqs)}
    seq_idx = np.array([[seq_lut[r[g + "_sequence"]] for g in GENOS] for r in rs], dtype=np.int64)
    codes = encode_inserts(seqs)
    dev = torch.device(device)
    model = build_model(dropout_scale=dropout_scale, orientation_policy=orientation_policy).to(dev).eval()

    fit_records = []
    pred_list = []
    for arm in arms:
        for seed in seeds:
            for fold in range(5):
                ckpt = run_root / f"seed-{seed}-fold-{fold}/{arm}-{selection}.pt"
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
                y = torch.cat([model(batch.to(dev)).cpu() for batch in codes.split(128)]).numpy()
                assert y.shape == (len(seqs),) and np.isfinite(y).all()
                pred_list.append(y[seq_idx])
                fit_records.append({"arm": arm, "seed": seed, "fold": fold, "sha256": sha(ckpt), "path": str(ckpt)})

    zs_pred = None
    if zero_shot_ckpt is not None:
        zs_ckpt = Path(zero_shot_ckpt)
        model.load_state_dict(torch.load(zs_ckpt, map_location="cpu", weights_only=True), strict=True)
        y = torch.cat([model(batch.to(dev)).cpu() for batch in codes.split(128)]).numpy()
        assert y.shape == (len(seqs),) and np.isfinite(y).all()
        zs_pred = y[seq_idx]

    preds_arr = np.stack(pred_list)  # (n_fits, len(rs), 4)
    npz_path = output_dir / "reserved-predictions.npz"
    save_dict = {"predicted_activities": preds_arr}
    if zs_pred is not None:
        save_dict["zero_shot_activities"] = zs_pred
    np.savez_compressed(npz_path, **save_dict)

    inf_lock = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": selection,
        "orientation_policy": orientation_policy,
        "dropout_scale": dropout_scale,
        "gamma_lock_sha256": sha(gamma_lock_path),
        "global_locked_gamma": global_gamma,
        "equivalence_margin": margin,
        "constructs_manifest_sha256": sha(manifest_path),
        "predictions_sha256": sha(npz_path),
        "unique_sequences": len(seqs),
        "rows": len(rs),
        "fits": fit_records,
        "zero_shot_checkpoint": str(zero_shot_ckpt) if zero_shot_ckpt else None,
        "zero_shot_sha256": sha(zero_shot_ckpt) if zero_shot_ckpt else None,
    }
    inf_lock_path = output_dir / "reserved-inference-lock.json"
    write_json(inf_lock_path, inf_lock)

    # Stage 2: Read raw K562 measurements ONCE and score all locked rules
    needed = {r[g + "_id"] for r in rs for g in GENOS}
    raw_meas = {}
    with ZipFile(raw_archive) as src, siraj_table(src, "OL50_K562_20230216.out.gz") as rr:
        for r in rr:
            if r["ID"] in needed:
                v = tuple(float(r[k]) if r[k] != "NA" else np.nan for k in ("log2FoldChange", "lfcSE"))
                assert r["ID"] not in raw_meas or np.allclose(raw_meas[r["ID"]], v, equal_nan=True)
                raw_meas[r["ID"]] = v
    meas_arr = np.array([[raw_meas.get(r[g + "_id"], (np.nan, np.nan)) for g in GENOS] for r in rs], dtype=np.float64)

    by_locus = defaultdict(list)
    for i, r in enumerate(rs):
        by_locus[r["locus"]].append(i)

    # Fit indices per arm (15 fits = 3 seeds x 5 folds)
    arm_fit_idx = {arm: [j for j, f in enumerate(fit_records) if f["arm"] == arm] for arm in arms}
    eval_arms = list(arms) + (["zero_shot"] if zs_pred is not None else [])
    rules = ("fixed_gamma_1", "locked_global_gamma")
    metrics_fields = ("utility", "restoration", "disturbance", "gap_closure", "high_signed", "low_signed")

    # Collect per-(rule, subset, policy, locus) averages (averaging over eligible backgrounds & fits within locus)
    # Matches reserved_score.py exact weighting: equal weight per eligible genomic locus!
    locus_scores = {
        rule: {
            subset: {pol: defaultdict(list) for pol in (
                ["no_edit", "random"]
                + [f"{a}_same" for a in eval_arms]
                + [f"{a}_transport" for a in eval_arms]
            )}
            for subset in ("all_eligible", "both_eligible")
        }
        for rule in rules
    }
    diag_by_arm = {a: defaultdict(list) for a in eval_arms}
    coverage_rows = []

    for locus, inds in sorted(by_locus.items()):
        parent, *candidates = inds
        assert rs[parent]["position"] == "0" and all(int(rs[i]["position"]) > 0 for i in candidates)
        idx = np.array(candidates, dtype=np.int64)
        idx = idx[np.isfinite(meas_arr[idx]).all(axis=(1, 2))]
        assert len(idx) >= 5 and np.isfinite(meas_arr[parent]).all()
        hg = rs[parent]["high"]
        lo = "R" if hg == "A" else "A"
        group = rs[parent]["group"]

        obs = {}
        good = {}
        # Precompute per-background predictions for every fit and zero-shot
        pred_bg = {}
        for b in ("R", "A"):
            h, l = [GENOS.index(a + b) for a in (hg, lo)]
            data = np.concatenate((np.tile(meas_arr[parent, [h, l]][None, :, :], (len(idx), 1, 1)), meas_arr[idx][:, [h, l]]), axis=1)
            y, se = data.transpose(2, 0, 1)  # (len(idx), 4)
            obs[b] = y
            good[b] = is_eligible_gap(y, se)
            coverage_rows.append(dict(
                locus=locus, group=group, background=b, high=hg,
                candidates=int(len(idx)), gap=float(y[0, 0] - y[0, 1]),
                high_se=float(se[0, 0]), low_se=float(se[0, 1]), eligible=int(good[b]),
            ))
            # Build (n_fits, len(idx), 4) predicted quartets for background b
            ph = np.broadcast_to(preds_arr[:, parent, h, None], (len(preds_arr), len(idx)))
            pl = np.broadcast_to(preds_arr[:, parent, l, None], (len(preds_arr), len(idx)))
            p_b = np.stack([ph, pl, preds_arr[:, idx, h], preds_arr[:, idx, l]], axis=-1)
            pred_bg[b] = p_b

            # Diagnostics (activity MAE, high/low effect Spearman, interaction Spearman, parent gap) across all 12 oriented designs
            yq = quantities(y)
            for arm in arms:
                p_mean = p_b[arm_fit_idx[arm]].mean(axis=0)
                pq = quantities(p_mean)
                for qn in ("activity", "high_effect", "low_effect", "interaction"):
                    d = diagnostic(yq[qn], pq[qn])
                    for st in ("mae", "spearman"):
                        if d[st] is not None:
                            diag_by_arm[arm][f"{qn}_{st}"].append(d[st])
                diag_by_arm[arm]["predicted_gap"].append(float(p_mean[0, 0] - p_mean[0, 1]))
                diag_by_arm[arm]["measured_gap"].append(float(y[0, 0] - y[0, 1]))
            if zs_pred is not None:
                zh = np.full(len(idx), zs_pred[parent, h])
                zl = np.full(len(idx), zs_pred[parent, l])
                zp_b = np.stack([zh, zl, zs_pred[idx, h], zs_pred[idx, l]], axis=-1)
                zpq = quantities(zp_b)
                for qn in ("activity", "high_effect", "low_effect", "interaction"):
                    d = diagnostic(yq[qn], zpq[qn])
                    for st in ("mae", "spearman"):
                        if d[st] is not None:
                            diag_by_arm["zero_shot"][f"{qn}_{st}"].append(d[st])
                diag_by_arm["zero_shot"]["predicted_gap"].append(float(zp_b[0, 0] - zp_b[0, 1]))
                diag_by_arm["zero_shot"]["measured_gap"].append(float(y[0, 0] - y[0, 1]))

        both_ok = all(good.values())
        for b in ("R", "A"):
            if not good[b]:
                continue
            y = obs[b]
            gap = float(y[0, 0] - y[0, 1])
            rand_closure = gap - np.abs(y[:, 3] - y[0, 0])
            rand_dist = np.abs(y[:, 2] - y[0, 0])
            rand_vec = np.array([
                float((rand_closure - rand_dist).mean()),
                float((rand_closure / gap).mean()),
                float(rand_dist.mean()),
                float(rand_closure.mean()),
                float((y[:, 2] - y[0, 0]).mean()),
                float((y[:, 3] - y[0, 1]).mean()),
            ])
            zero_vec = np.zeros(len(metrics_fields))
            other = "A" if b == "R" else "R"

            for rule in rules:
                for subset in (("all_eligible", "both_eligible") if both_ok else ("all_eligible",)):
                    locus_scores[rule][subset]["no_edit"][group].append(zero_vec)
                    locus_scores[rule][subset]["random"][group].append(rand_vec)
                for nom_bg, suffix in ([(b, "same"), (other, "transport")] if both_ok else [(b, "same")]):
                    for arm in arms:
                        g_nom = 1.0 if rule == "fixed_gamma_1" else global_gamma[arm]
                        fit_vecs = []
                        for j in arm_fit_idx[arm]:
                            res = rank_and_score_locus(pred_bg[nom_bg][j], y, g_nom)
                            fit_vecs.append([res[m] for m in metrics_fields])
                        arm_vec = np.mean(fit_vecs, axis=0)
                        for subset in (("all_eligible", "both_eligible") if both_ok else ("all_eligible",)):
                            if suffix == "transport" and subset == "all_eligible":
                                continue
                            locus_scores[rule][subset][f"{arm}_{suffix}"][group].append(arm_vec)
                    if zs_pred is not None:
                        h_n, l_n = [GENOS.index(a + nom_bg) for a in (hg, lo)]
                        zh = np.full(len(idx), zs_pred[parent, h_n])
                        zl = np.full(len(idx), zs_pred[parent, l_n])
                        zp_n = np.stack([zh, zl, zs_pred[idx, h_n], zs_pred[idx, l_n]], axis=-1)
                        res = rank_and_score_locus(zp_n, y, 1.0)
                        zvec = np.array([res[m] for m in metrics_fields])
                        for subset in (("all_eligible", "both_eligible") if both_ok else ("all_eligible",)):
                            if suffix == "transport" and subset == "all_eligible":
                                continue
                            locus_scores[rule][subset][f"zero_shot_{suffix}"][group].append(zvec)

    # Paired genomic-group bootstrap (20,000 draws) + equivalence check at +/- 0.10
    def summarize_subset(pol_dict, active_pols, contrast_pairs):
        groups = sorted(pol_dict["random"])
        n = len(groups)
        rng = np.random.default_rng(20261205)
        idx_boot = rng.integers(0, n, size=(20000, n))
        mats = {p: np.array([np.mean(pol_dict[p][g], axis=0) for g in groups]) for p in active_pols}

        def ci_dict(arr, check_equiv=False):
            mean = arr.mean(axis=0)
            bs = np.concatenate([arr[part].mean(axis=1) for part in np.array_split(idx_boot, 20)])
            lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
            res = {}
            for i, m in enumerate(metrics_fields):
                entry = {"n": n, "mean": float(mean[i]), "lo": float(lo[i]), "hi": float(hi[i])}
                if check_equiv and m == "utility":
                    entry["equivalence"] = equivalence_summary(float(mean[i]), float(lo[i]), float(hi[i]), margin=margin)
                res[m] = entry
            return res

        levels = {p: ci_dict(mats[p]) for p in active_pols}
        paired = {f"{b}_minus_{a}": ci_dict(mats[b] - mats[a], check_equiv=True) for a, b in contrast_pairs}
        return {"groups": n, "levels": levels, "paired": paired}

    final_rules = {}
    for rule in rules:
        same_pols = ["no_edit", "random"] + [f"{a}_same" for a in eval_arms]
        same_pairs = [(f"{arms[i]}_same", f"{arms[j]}_same") for i in range(len(arms)) for j in range(i + 1, len(arms))]
        same_pairs += [("random", f"{a}_same") for a in eval_arms]
        if zs_pred is not None:
            same_pairs += [("zero_shot_same", f"{a}_same") for a in arms]

        both_pols = same_pols + [f"{a}_transport" for a in eval_arms]
        both_pairs = [(f"{a}_same", f"{a}_transport") for a in eval_arms]
        both_pairs += [(f"{arms[i]}_transport", f"{arms[j]}_transport") for i in range(len(arms)) for j in range(i + 1, len(arms))]

        final_rules[rule] = {
            "all_eligible": summarize_subset(locus_scores[rule]["all_eligible"], same_pols, same_pairs),
            "both_eligible": summarize_subset(locus_scores[rule]["both_eligible"], both_pols, both_pairs),
        }

    report = {
        "scored_utc": datetime.now(timezone.utc).isoformat(),
        "inference_lock_sha256": sha(inf_lock_path),
        "gamma_lock_sha256": sha(gamma_lock_path),
        "selection_policy": selection,
        "arms": arms,
        "global_locked_gamma": global_gamma,
        "equivalence_margin": margin,
        "designs_total": len(design_lock["designs"]),
        "sequence_oriented_designs": len(by_locus),
        "eligible_backgrounds": sum(r["eligible"] for r in coverage_rows),
        "eligible_loci": final_rules["fixed_gamma_1"]["all_eligible"]["groups"],
        "both_eligible_loci": final_rules["fixed_gamma_1"]["both_eligible"]["groups"],
        "coverage": coverage_rows,
        "element_macro_diagnostics": {a: {k: float(np.mean(vs)) for k, vs in d.items()} for a, d in diag_by_arm.items()},
        "rules": final_rules,
    }
    write_json(results_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("nested-gamma")
    p1.add_argument("--run-root", type=Path, required=True)
    p1.add_argument("--raw-archive", type=Path, required=True)
    p1.add_argument("--quartets", type=Path, required=True)
    p1.add_argument("--split", type=Path, required=True)
    p1.add_argument("--output-dir", type=Path, required=True)
    p1.add_argument("--selection", choices=("activity", "utility"), default="activity")
    p1.add_argument("--margin", type=float, default=EQUIVALENCE_MARGIN)

    p2 = sub.add_parser("reserved-eval")
    p2.add_argument("--run-root", type=Path, required=True)
    p2.add_argument("--raw-archive", type=Path, required=True)
    p2.add_argument("--reserved-bundle", type=Path, required=True)
    p2.add_argument("--gamma-lock", type=Path, required=True)
    p2.add_argument("--output-dir", type=Path, required=True)
    p2.add_argument("--selection", choices=("activity", "utility"), default="activity")
    p2.add_argument("--zero-shot-ckpt", type=Path, default=None)
    p2.add_argument("--device", default="mps")
    p2.add_argument("--margin", type=float, default=EQUIVALENCE_MARGIN)

    args = parser.parse_args()
    if args.cmd == "nested-gamma":
        rep = run_nested_gamma(
            args.run_root, args.raw_archive, args.quartets, args.split, args.output_dir,
            selection=args.selection, margin=args.margin,
        )
        print("NESTED GAMMA COMPLETE:", json.dumps({
            "global_locked_gamma": rep["global_locked_gamma"],
            "fixed_utility": rep["fixed_gamma_1"]["utility"]["levels"],
            "nested_utility": rep["nested_gamma"]["utility"]["levels"],
            "fixed_contrasts": rep["fixed_gamma_1"]["utility"]["paired_arm_contrasts"],
            "nested_contrasts": rep["nested_gamma"]["utility"]["paired_arm_contrasts"],
            "nested_minus_fixed": rep["nested_minus_fixed_by_arm"]["utility"],
        }, indent=2), flush=True)
    else:
        rep = run_reserved_evaluation(
            args.run_root, args.raw_archive, args.reserved_bundle, args.gamma_lock, args.output_dir,
            selection=args.selection, zero_shot_ckpt=args.zero_shot_ckpt,
            device=args.device, margin=args.margin,
        )
        print("RESERVED CONFIRMATION COMPLETE:", json.dumps({
            "eligible_loci": rep["eligible_loci"],
            "both_eligible_loci": rep["both_eligible_loci"],
            "diagnostics": rep["element_macro_diagnostics"],
            "fixed_all": rep["rules"]["fixed_gamma_1"]["all_eligible"]["levels"],
            "fixed_paired": rep["rules"]["fixed_gamma_1"]["all_eligible"]["paired"],
            "locked_gamma_all": rep["rules"]["locked_global_gamma"]["all_eligible"]["levels"],
            "locked_gamma_paired": rep["rules"]["locked_global_gamma"]["all_eligible"]["paired"],
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
