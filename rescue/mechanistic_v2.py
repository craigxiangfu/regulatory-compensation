"""Zero-leakage mechanistic, interpretability, and diagnostic analyses on locked Malinois v2.

Computes and archives four read-only analyses without mutating any historical bundle or
re-opening/tuning on the 14 reserved multi-background elements:
- M1A: Distance-to-focal-variant epistasis decay (dense 101/63 K562 + locked reserved 12/10).
- M1B: Exact analytical uniform-tie zero-interaction (additive-projection) ablation.
- M2:  Held-out base-pair gradient saliency and full ISM profiles on representative loci.
- M3:  Per-locus reserved-loci paradox breakdown versus the 63 eligible dense K562 loci.
"""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from .audit_results import correlation
from .malinois import DOWNSTREAM, UPSTREAM, encode_inserts
from .nested_gamma_and_reserved import GENOS, siraj_table
from .transfer_v3 import build_model

Z975 = NormalDist().inv_cdf(0.975)
BINS = [
    ("1-5 bp", 1, 5),
    ("6-10 bp", 6, 10),
    ("11-20 bp", 11, 20),
    ("21-50 bp", 21, 50),
    (">50 bp", 51, 1000),
]
SPLIT_BINS = [
    ("proximal_le10", 1, 10),
    ("distal_gt10", 11, 1000),
]
ARMS_V2 = ("activity", "aware", "aware_resolved15")
SEEDS = (4762, 4763, 4764)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def cluster_ci(vals, groups, seed=89173, draws=20000):
    grouped = defaultdict(list)
    for v, g in zip(vals, groups):
        grouped[g].append(float(v))
    sums = np.array([sum(v) for v in grouped.values()], dtype=np.float64)
    sizes = np.array([len(v) for v in grouped.values()], dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(sums), size=(draws, len(sums)))
    boot = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean": float(np.mean(vals)),
        "ci95": [float(lo), float(hi)],
        "n_items": len(vals),
        "n_groups": len(grouped),
    }


def uniform_tie_top_k_mean(scores, obs_vals, k=5, tol=1e-9):
    """Exact analytical expectation over uniform random tie-breaking for top-k."""
    scores = np.asarray(scores, dtype=np.float64)
    obs_vals = np.asarray(obs_vals, dtype=np.float64)
    order = np.argsort(-scores)
    s_sorted = scores[order]
    v_sorted = obs_vals[order]
    thresh = s_sorted[k - 1]
    above = s_sorted > thresh + tol
    tied = np.abs(s_sorted - thresh) <= tol
    n_above = int(above.sum())
    n_rem = k - n_above
    return float((v_sorted[above].sum() + n_rem * v_sorted[tied].mean()) / k)


def load_dense_data(cache_dir, splits_path):
    splits = read_json(splits_path)
    directions = splits["directions"]
    groups = splits["groups"]
    fold_of = {}
    for fi, fdict in enumerate(splits["folds"]):
        for e in fdict["test"]:
            fold_of[e] = fi

    by_elem = defaultdict(list)
    with gzip.open(cache_dir / "dense-quartets.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["cell_type"] == "K562" and r["element"] in directions:
                by_elem[r["element"]].append(r)

    elements = {}
    for eid in sorted(by_elem):
        rows = sorted(by_elem[eid], key=lambda r: (int(r["position"]), r["to_base"]))
        ha = directions[eid]["high_allele"]
        hi = "ref" if ha == "R" else "alt"
        lo = "alt" if hi == "ref" else "ref"
        r0 = rows[0]
        ph, pl = float(r0[f"{hi}_log2FC"]), float(r0[f"{lo}_log2FC"])
        seh, sel = float(r0[f"{hi}_log2FC_SE"]), float(r0[f"{lo}_log2FC_SE"])
        gap = ph - pl
        eligible = bool(gap >= 0.25 and gap > Z975 * (seh + sel))
        sH, sL = r0[f"{hi}_sequence"], r0[f"{lo}_sequence"]
        diffs = [k + 1 for k, (a, b) in enumerate(zip(sH, sL)) if a != b]
        assert len(diffs) == 1, f"Expected 1 focal diff in {eid}, got {diffs}"
        focal = diffs[0]  # 1-based (1..200)
        pos_raw = np.array([int(r["position"]) for r in rows], dtype=np.int64)
        pos = pos_raw + 1  # dense-quartets.tsv.gz position is 0-based (0..199) -> standardize to 1-based (1..200)
        high_edit_seqs = [r[f"{hi}_edit_sequence"] for r in rows]
        low_edit_seqs = [r[f"{lo}_edit_sequence"] for r in rows]
        # Verify exact 1-based coordinate alignment against sequences!
        assert sH[pos[0] - 1] == rows[0]["from_base"] and high_edit_seqs[0][pos[0] - 1] == rows[0]["to_base"]
        to_base = [r["to_base"] for r in rows]
        from_base = [r["from_base"] for r in rows]
        ch = np.array([float(r[f"{hi}_edit_log2FC"]) for r in rows], dtype=np.float64)
        cl = np.array([float(r[f"{lo}_edit_log2FC"]) for r in rows], dtype=np.float64)
        ch_se = np.array([float(r[f"{hi}_edit_log2FC_SE"]) for r in rows], dtype=np.float64)
        cl_se = np.array([float(r[f"{lo}_edit_log2FC_SE"]) for r in rows], dtype=np.float64)
        obs_dh = ch - ph
        obs_dl = cl - pl
        obs_I = obs_dl - obs_dh
        obs_c = np.abs(obs_dh)
        obs_gc = gap - np.abs(cl - ph)
        obs_u = obs_gc - obs_c
        obs_r = obs_gc / gap if eligible else np.full_like(obs_u, np.nan)
        elements[eid] = {
            "eid": eid,
            "group": groups[eid],
            "fold": fold_of[eid],
            "high_allele": ha,
            "high_seq": sH,
            "low_seq": sL,
            "high_edit_seqs": high_edit_seqs,
            "low_edit_seqs": low_edit_seqs,
            "focal_pos": focal,
            "pos": pos,
            "dist": np.abs(pos - focal),
            "from_base": from_base,
            "to_base": to_base,
            "keys": [(int(p), b) for p, b in zip(pos_raw, to_base)],
            "ph": ph, "pl": pl, "seh": seh, "sel": sel, "gap": gap, "eligible": eligible,
            "ch": ch, "cl": cl, "ch_se": ch_se, "cl_se": cl_se,
            "obs_dh": obs_dh, "obs_dl": obs_dl, "obs_I": obs_I,
            "obs_c": obs_c, "obs_gc": obs_gc, "obs_u": obs_u, "obs_r": obs_r,
        }
    return elements


def load_dense_v2_predictions(eval_dir, elements):
    preds = {}  # (arm, seed, eid) -> (p_ph, p_pl, p_ch, p_cl)
    for arm in ARMS_V2:
        for seed in SEEDS:
            lookup = defaultdict(dict)
            for fold in range(5):
                p = eval_dir / f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz"
                with gzip.open(p, "rt") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        lookup[row["element"]][(int(row["position"]), row["to_base"])] = (
                            float(row["pred_high"]), float(row["pred_low"]),
                            float(row["pred_high_edit"]), float(row["pred_low_edit"]),
                        )
            for eid, ed in elements.items():
                arr = np.array([lookup[eid][k] for k in ed["keys"]], dtype=np.float64)
                preds[(arm, seed, eid)] = (arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3])
    return preds


def load_dense_v1_predictions(v1_eval_dir, elements):
    preds = {}
    for arm in ("activity", "aware"):
        for seed in SEEDS:
            lookup = defaultdict(dict)
            for fold in range(5):
                p = v1_eval_dir / f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz"
                if not p.exists():
                    continue
                with gzip.open(p, "rt") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        lookup[row["element"]][(int(row["position"]), row["to_base"])] = (
                            float(row["pred_high"]), float(row["pred_low"]),
                            float(row["pred_high_edit"]), float(row["pred_low_edit"]),
                        )
            if len(lookup) == len(elements):
                for eid, ed in elements.items():
                    arr = np.array([lookup[eid][k] for k in ed["keys"]], dtype=np.float64)
                    preds[(f"v1_{arm}", seed, eid)] = (arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3])
    return preds


@torch.inference_mode()
def compute_zero_shot_dense_predictions(ckpt_path, elements, device):
    model = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
    # Deduplicate all sequences
    seqs = []
    for ed in elements.values():
        seqs.append(ed["high_seq"])
        seqs.append(ed["low_seq"])
        seqs.extend(ed["high_edit_seqs"])
        seqs.extend(ed["low_edit_seqs"])
    uniq = list(dict.fromkeys(seqs))
    lut = {s: i for i, s in enumerate(uniq)}
    codes = encode_inserts(uniq)
    out = torch.cat([model(b.to(device)).cpu() for b in codes.split(256)]).numpy().astype(np.float64)
    preds = {}
    for eid, ed in elements.items():
        p_ph = out[lut[ed["high_seq"]]]
        p_pl = out[lut[ed["low_seq"]]]
        ch_idx = [lut[s] for s in ed["high_edit_seqs"]]
        cl_idx = [lut[s] for s in ed["low_edit_seqs"]]
        preds[("zero_shot", 0, eid)] = (p_ph, p_pl, out[ch_idx], out[cl_idx])
    return preds


def load_reserved_data(project_root, cache_dir):
    res_manifest = project_root / "results/k562-replicate-and-transfer-2026-11-29/reserved-constructs.tsv.gz"
    with gzip.open(res_manifest, "rt") as f:
        rs = list(csv.DictReader(f, delimiter="\t"))

    res_v2_dir = cache_dir / "clean-comparison-v2-2026-12-05/evaluated/reserved-confirmation"
    inf_lock = read_json(res_v2_dir / "reserved-inference-lock.json")
    npz = np.load(res_v2_dir / "reserved-predictions.npz")
    preds_arr = npz["predicted_activities"].astype(np.float64)  # (45, 7136, 4)
    zs_pred = npz["zero_shot_activities"].astype(np.float64)    # (7136, 4)

    needed = {r[g + "_id"] for r in rs for g in GENOS}
    raw_meas = {}
    with ZipFile(cache_dir / "data_satmut.zip") as src, siraj_table(src, "OL50_K562_20230216.out.gz") as rr:
        for r in rr:
            if r["ID"] in needed:
                raw_meas[r["ID"]] = tuple(float(r[k]) if r[k] != "NA" else np.nan for k in ("log2FoldChange", "lfcSE"))
    meas_arr = np.array([[raw_meas.get(r[g + "_id"], (np.nan, np.nan)) for g in GENOS] for r in rs], dtype=np.float64)

    by_locus = defaultdict(list)
    for i, r in enumerate(rs):
        by_locus[r["locus"]].append(i)

    fit_records = inf_lock["fits"]
    arm_fit_idx = {a: [j for j, f in enumerate(fit_records) if f["arm"] == a] for a in ARMS_V2}

    # Exact background mapping matching rescue/nested_gamma_and_reserved.py!
    loci = {}
    for locus, inds in sorted(by_locus.items()):
        parent, *cands = inds
        idx = np.array(cands, dtype=np.int64)
        idx = idx[np.isfinite(meas_arr[idx]).all(axis=(1, 2))]
        hg = rs[parent]["high"]
        if hg not in ("R", "A"):
            continue
        lo = "R" if hg == "A" else "A"
        # Check exact positions of the two haplotype variants
        # GENOS = ("RA", "AA", "RR", "AR"): first char = focal variant, second char = background variant
        seq_RA, seq_AA, seq_RR = rs[parent]["RA_sequence"], rs[parent]["AA_sequence"], rs[parent]["RR_sequence"]
        d_focal = [k + 1 for k, (a, b) in enumerate(zip(seq_RA, seq_AA)) if a != b]
        d_bg = [k + 1 for k, (a, b) in enumerate(zip(seq_RA, seq_RR)) if a != b]
        assert len(d_focal) == 1 and len(d_bg) == 1
        focal_pos, bg_pos = d_focal[0], d_bg[0]
        pos = np.array([int(rs[i]["position"]) for i in idx], dtype=np.int64)
        # Verify reserved 1-based coordinate alignment against sequences!
        assert rs[idx[0]]["RA_sequence"][pos[0] - 1] != seq_RA[pos[0] - 1]
        dist_focal = np.abs(pos - focal_pos)

        bgs = {}
        for bg in ("R", "A"):
            hi_g = GENOS.index(hg + bg)
            lo_g = GENOS.index(lo + bg)
            ph, ph_se = meas_arr[parent, hi_g]
            pl, pl_se = meas_arr[parent, lo_g]
            gap = float(ph - pl)
            eligible = bool(gap >= 0.25 and gap > Z975 * (ph_se + pl_se))
            ch = meas_arr[idx, hi_g, 0]
            cl = meas_arr[idx, lo_g, 0]
            obs_dh = ch - ph
            obs_dl = cl - pl
            obs_I = obs_dl - obs_dh
            obs_c = np.abs(obs_dh)
            obs_gc = gap - np.abs(cl - ph)
            obs_u = obs_gc - obs_c
            obs_r = obs_gc / gap if eligible else np.full_like(obs_u, np.nan)
            bgs[bg] = {
                "hi_g": hi_g, "lo_g": lo_g,
                "ph": ph, "pl": pl, "ph_se": ph_se, "pl_se": pl_se,
                "gap": gap, "eligible": eligible,
                "ch": ch, "cl": cl,
                "obs_dh": obs_dh, "obs_dl": obs_dl, "obs_I": obs_I,
                "obs_c": obs_c, "obs_gc": obs_gc, "obs_u": obs_u, "obs_r": obs_r,
            }
        loci[locus] = {
            "locus": locus,
            "group": rs[parent]["group"],
            "parent": parent,
            "idx": idx,
            "pos": pos,
            "focal_pos": focal_pos,
            "bg_pos": bg_pos,
            "variant_sep_bp": abs(focal_pos - bg_pos),
            "dist_focal": dist_focal,
            "bgs": bgs,
        }
    return loci, preds_arr, zs_pred, arm_fit_idx


def eval_pred_tuple(obs_gap, obs_u, obs_r, obs_c, obs_gc, p_ph, p_pl, p_ch, p_cl, gamma=1.0):
    pD = p_ph - p_pl
    p_u = (pD - np.abs(p_cl - p_ph)) - gamma * np.abs(p_ch - p_ph)
    top5 = np.argsort(-p_u, kind="mergesort")[:5]
    # Exact zero-interaction (additive) ablation: dH = dL = 0.5 * (dH + dL)
    p_dh = p_ch - p_ph
    p_dl = p_cl - p_pl
    p_dbar = 0.5 * (p_dh + p_dl)
    p_u_add = (pD - np.abs(p_pl + p_dbar - p_ph)) - gamma * np.abs(p_dbar)
    plat_n = int((np.abs(p_u_add - p_u_add.max()) <= 1e-9).sum())
    return {
        "pD": float(pD),
        "sign_ok": float(pD > 0),
        "top5": top5,
        "u": float(obs_u[top5].mean()),
        "r": float(obs_r[top5].mean()),
        "c": float(obs_c[top5].mean()),
        "gc": float(obs_gc[top5].mean()),
        "zeroI_u": uniform_tie_top_k_mean(p_u_add, obs_u, k=5),
        "zeroI_r": uniform_tie_top_k_mean(p_u_add, obs_r, k=5),
        "zeroI_c": uniform_tie_top_k_mean(p_u_add, obs_c, k=5),
        "zeroI_gc": uniform_tie_top_k_mean(p_u_add, obs_gc, k=5),
        "plateau_size": plat_n,
    }


def run_m1_and_m3(project_root, cache_dir, out_dir, device):
    elements = load_dense_data(cache_dir, project_root / "k562-splits.json")
    eval_v2 = cache_dir / "clean-comparison-v2-2026-12-05/evaluated"
    v2_ckpt = cache_dir / "clean-pretrain-v2-2026-12-05/k562-epoch-26.pt"
    dense_preds = load_dense_v2_predictions(eval_v2, elements)
    zs_dense = compute_zero_shot_dense_predictions(v2_ckpt, elements, device)
    dense_preds.update(zs_dense)

    # Try loading v1 predictions too if cached
    v1_eval = cache_dir / "clean-transfer-2026-11-08/evaluated"
    if not v1_eval.exists():
        v1_eval = project_root / "results/clean-transfer-2026-11-08"
    v1_preds = load_dense_v1_predictions(v1_eval, elements)
    dense_preds.update(v1_preds)

    # Verify exact parity with results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json!
    ref_v2 = read_json(project_root / "results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json")
    elig_ids = [eid for eid, ed in elements.items() if ed["eligible"]]
    assert len(elig_ids) == 63, f"Expected 63 eligible dense loci, got {len(elig_ids)}"
    groups_elig = [elements[eid]["group"] for eid in elig_ids]

    # M1A: Distance-bin epistasis decay on dense 101/63 K562
    dense_arms_present = ["zero_shot", "activity", "aware", "aware_resolved15"]
    for a in ("v1_activity", "v1_aware"):
        if (a, SEEDS[0], elig_ids[0]) in dense_preds:
            dense_arms_present.insert(0, a)

    dense_bins_out = {}
    for bin_set_name, bin_defs in (("fine_bins", BINS), ("prox_vs_dist", SPLIT_BINS)):
        dense_bins_out[bin_set_name] = {}
        for label, lo_bp, hi_bp in bin_defs:
            obs_sd_vals, base_fracs, orc_fracs = [], [], []
            for eid in sorted(elements):
                ed = elements[eid]
                m = (ed["dist"] >= lo_bp) & (ed["dist"] <= hi_bp)
                base_fracs.append(float(m.mean()))
                if m.sum() >= 5:
                    obs_sd_vals.append(float(np.std(ed["obs_I"][m])))
                if ed["eligible"]:
                    orc5 = np.argsort(-ed["obs_u"], kind="mergesort")[:5]
                    orc_fracs.append(float(m[orc5].mean()))
            rec = {
                "range_bp": [lo_bp, hi_bp],
                "candidate_fraction_mean": float(np.mean(base_fracs)),
                "observed_I_sd_mean": float(np.mean(obs_sd_vals)),
                "oracle_top5_fraction": cluster_ci(orc_fracs, groups_elig),
                "arms": {},
            }
            for arm in dense_arms_present:
                seeds_here = (0,) if arm == "zero_shot" else SEEDS
                rho_loci, rho_groups, pred_sd_loci = [], [], []
                top5_frac_loci, restricted_u_loci = [], []
                for eid in sorted(elements):
                    ed = elements[eid]
                    m = (ed["dist"] >= lo_bp) & (ed["dist"] <= hi_bp)
                    if m.sum() >= 5:
                        rs_s, sds_s = [], []
                        for s in seeds_here:
                            p_ph, p_pl, p_ch, p_cl = dense_preds[(arm, s, eid)]
                            p_I = (p_cl - p_pl) - (p_ch - p_ph)
                            r = correlation(p_I[m], ed["obs_I"][m])
                            if r is not None and np.isfinite(r):
                                rs_s.append(r)
                            sds_s.append(float(np.std(p_I[m])))
                        if rs_s:
                            rho_loci.append(float(np.mean(rs_s)))
                            rho_groups.append(ed["group"])
                            pred_sd_loci.append(float(np.mean(sds_s)))
                    if ed["eligible"]:
                        f_s, ru_s = [], []
                        for s in seeds_here:
                            p_ph, p_pl, p_ch, p_cl = dense_preds[(arm, s, eid)]
                            pD = p_ph - p_pl
                            p_u = (pD - np.abs(p_cl - p_ph)) - np.abs(p_ch - p_ph)
                            top5 = np.argsort(-p_u, kind="mergesort")[:5]
                            f_s.append(float(m[top5].mean()))
                            if m.sum() >= 5:
                                sub_idx = np.flatnonzero(m)
                                sub_top = sub_idx[np.argsort(-p_u[sub_idx], kind="mergesort")[:5]]
                                ru_s.append(float(ed["obs_u"][sub_top].mean()))
                        top5_frac_loci.append(float(np.mean(f_s)))
                        if ru_s:
                            restricted_u_loci.append(float(np.mean(ru_s)))
                rec["arms"][arm] = {
                    "interaction_spearman": cluster_ci(rho_loci, rho_groups),
                    "predicted_I_sd_mean": float(np.mean(pred_sd_loci)),
                    "top5_fraction": cluster_ci(top5_frac_loci, groups_elig),
                    "restricted_menu_utility": cluster_ci(restricted_u_loci, groups_elig) if len(restricted_u_loci) == len(elig_ids) else None,
                }
            dense_bins_out[bin_set_name][label] = rec

    # M1B: Exact Zero-Interaction Ablation on Dense 63 Loci
    dense_zeroI_out = {}
    rand_u_dense = [float(elements[eid]["obs_u"].mean()) for eid in elig_ids]
    orc_u_dense, orc_r_dense, orc_c_dense, frac_pos_dense, gap_dense = [], [], [], [], []
    for eid in elig_ids:
        ed = elements[eid]
        orc5 = np.argsort(-ed["obs_u"], kind="mergesort")[:5]
        orc_u_dense.append(float(ed["obs_u"][orc5].mean()))
        orc_r_dense.append(float(ed["obs_r"][orc5].mean()))
        orc_c_dense.append(float(ed["obs_c"][orc5].mean()))
        frac_pos_dense.append(float((ed["obs_u"] > 0).mean()))
        gap_dense.append(float(ed["gap"]))

    dense_zeroI_out["references"] = {
        "random_utility": cluster_ci(rand_u_dense, groups_elig),
        "oracle_top5_utility": cluster_ci(orc_u_dense, groups_elig),
        "oracle_top5_restoration": cluster_ci(orc_r_dense, groups_elig),
        "oracle_top5_disturbance": cluster_ci(orc_c_dense, groups_elig),
        "positive_utility_fraction": cluster_ci(frac_pos_dense, groups_elig),
        "parent_gap_mean": float(np.mean(gap_dense)),
        "parent_gap_median": float(np.median(gap_dense)),
    }
    dense_per_locus = {}
    for arm in dense_arms_present:
        seeds_here = (0,) if arm == "zero_shot" else SEEDS
        fu, fr, fc, fgc, zu, zr, zc, zgc, plat, sign_ok = [], [], [], [], [], [], [], [], [], []
        for eid in elig_ids:
            ed = elements[eid]
            evs = [
                eval_pred_tuple(ed["gap"], ed["obs_u"], ed["obs_r"], ed["obs_c"], ed["obs_gc"], *dense_preds[(arm, s, eid)])
                for s in seeds_here
            ]
            fu.append(np.mean([x["u"] for x in evs]))
            fr.append(np.mean([x["r"] for x in evs]))
            fc.append(np.mean([x["c"] for x in evs]))
            fgc.append(np.mean([x["gc"] for x in evs]))
            zu.append(np.mean([x["zeroI_u"] for x in evs]))
            zr.append(np.mean([x["zeroI_r"] for x in evs]))
            zc.append(np.mean([x["zeroI_c"] for x in evs]))
            zgc.append(np.mean([x["zeroI_gc"] for x in evs]))
            plat.append(np.mean([x["plateau_size"] for x in evs]))
            sign_ok.append(np.mean([x["sign_ok"] for x in evs]))
            if arm == "activity":
                prox = ed["dist"] <= 10
                orc5 = np.argsort(-ed["obs_u"], kind="mergesort")[:5]
                dense_per_locus[eid] = {
                    "fold": ed["fold"],
                    "focal_pos": ed["focal_pos"],
                    "gap": ed["gap"],
                    "pred_gap": float(np.mean([x["pD"] for x in evs])),
                    "sign_ok": float(np.mean([x["sign_ok"] for x in evs])),
                    "act_u": float(fu[-1]),
                    "act_r": float(fr[-1]),
                    "act_c": float(fc[-1]),
                    "act_gc": float(fgc[-1]),
                    "zeroI_u": float(zu[-1]),
                    "oracle_u": float(ed["obs_u"][orc5].mean()),
                    "random_u": float(ed["obs_u"].mean()),
                    "frac_pos_u": float((ed["obs_u"] > 0).mean()),
                    "prox_top5": float(np.mean([prox[x["top5"]].mean() for x in evs])),
                    "prox_oracle5": float(prox[orc5].mean()),
                }
        # Verify exact match with nested-gamma-utility-results.json for v2 arms!
        if arm in ARMS_V2:
            expected_u = ref_v2["fixed_gamma_1"]["utility"]["levels"][arm]["mean"]
            assert abs(np.mean(fu) - expected_u) < 1e-6, f"Parity fail {arm}: {np.mean(fu)} vs {expected_u}"
        ep_diff = np.array(fu) - np.array(zu)
        add_diff = np.array(zu) - np.array(rand_u_dense)
        tot_diff = np.array(fu) - np.array(rand_u_dense)
        dense_zeroI_out[arm] = {
            "full_utility": cluster_ci(fu, groups_elig),
            "full_restoration": cluster_ci(fr, groups_elig),
            "full_disturbance": cluster_ci(fc, groups_elig),
            "full_gap_closure": cluster_ci(fgc, groups_elig),
            "zeroI_utility": cluster_ci(zu, groups_elig),
            "zeroI_restoration": cluster_ci(zr, groups_elig),
            "zeroI_disturbance": cluster_ci(zc, groups_elig),
            "zeroI_gap_closure": cluster_ci(zgc, groups_elig),
            "mean_plateau_size": float(np.mean(plat)),
            "gap_sign_agreement": float(np.mean(sign_ok)),
            "epistasis_gain_full_minus_zeroI": cluster_ci(ep_diff, groups_elig),
            "additive_filter_gain_zeroI_minus_random": cluster_ci(add_diff, groups_elig),
            "total_gain_full_minus_random": cluster_ci(tot_diff, groups_elig),
        }

    # --- RESERVED 12/10 LOCI ---
    res_loci, res_preds, res_zs, res_arm_fit = load_reserved_data(project_root, cache_dir)
    ref_res = read_json(project_root / "results/clean-encoder-v2-2026-12-05/reserved-confirmation/reserved-results.json")
    elig_res_loci = [loc for loc, d in sorted(res_loci.items()) if any(b["eligible"] for b in d["bgs"].values())]
    assert len(elig_res_loci) == 10, f"Expected 10 eligible reserved loci, got {len(elig_res_loci)}"
    res_groups_elig = [res_loci[loc]["group"] for loc in elig_res_loci]

    # Distance decay on reserved (all 12 oriented designs, averaging R/A backgrounds within locus!)
    res_bins_out = {}
    for bin_set_name, bin_defs in (("fine_bins", BINS), ("prox_vs_dist", SPLIT_BINS)):
        res_bins_out[bin_set_name] = {}
        for label, lo_bp, hi_bp in bin_defs:
            obs_sd_vals, base_fracs, orc_fracs = [], [], []
            for loc, ld in sorted(res_loci.items()):
                m = (ld["dist_focal"] >= lo_bp) & (ld["dist_focal"] <= hi_bp)
                base_fracs.append(float(m.mean()))
                if m.sum() >= 5:
                    obs_sd_vals.append(float(np.mean([np.std(ld["bgs"][bg]["obs_I"][m]) for bg in ("R", "A")])))
                ebgs = [ld["bgs"][bg] for bg in ("R", "A") if ld["bgs"][bg]["eligible"]]
                if ebgs:
                    orc_fracs.append(float(np.mean([m[np.argsort(-b["obs_u"], kind="mergesort")[:5]].mean() for b in ebgs])))
            rec = {
                "range_bp": [lo_bp, hi_bp],
                "candidate_fraction_mean": float(np.mean(base_fracs)),
                "observed_I_sd_mean": float(np.mean(obs_sd_vals)),
                "oracle_top5_fraction": cluster_ci(orc_fracs, res_groups_elig),
                "arms": {},
            }
            for arm in ("zero_shot", *ARMS_V2):
                rho_loci, rho_groups, pred_sd_loci, top5_frac_loci = [], [], [], []
                for loc, ld in sorted(res_loci.items()):
                    m = (ld["dist_focal"] >= lo_bp) & (ld["dist_focal"] <= hi_bp)
                    p_ix, idx = ld["parent"], ld["idx"]
                    fit_list = [None] if arm == "zero_shot" else res_arm_fit[arm]
                    if m.sum() >= 5:
                        bg_rhos, bg_sds = [], []
                        for bg in ("R", "A"):
                            b = ld["bgs"][bg]
                            hi_g, lo_g = b["hi_g"], b["lo_g"]
                            f_r, f_sd = [], []
                            for f in fit_list:
                                arr = res_zs if f is None else res_preds[f]
                                p_I = (arr[idx, lo_g] - arr[p_ix, lo_g]) - (arr[idx, hi_g] - arr[p_ix, hi_g])
                                r = correlation(p_I[m], b["obs_I"][m])
                                if r is not None and np.isfinite(r):
                                    f_r.append(r)
                                f_sd.append(float(np.std(p_I[m])))
                            if f_r:
                                bg_rhos.append(float(np.mean(f_r)))
                                bg_sds.append(float(np.mean(f_sd)))
                        if bg_rhos:
                            rho_loci.append(float(np.mean(bg_rhos)))
                            rho_groups.append(ld["group"])
                            pred_sd_loci.append(float(np.mean(bg_sds)))
                    ebgs = [ld["bgs"][bg] for bg in ("R", "A") if ld["bgs"][bg]["eligible"]]
                    if ebgs:
                        bg_fs = []
                        for b in ebgs:
                            hi_g, lo_g = b["hi_g"], b["lo_g"]
                            f_fs = []
                            for f in fit_list:
                                arr = res_zs if f is None else res_preds[f]
                                pD = arr[p_ix, hi_g] - arr[p_ix, lo_g]
                                p_u = (pD - np.abs(arr[idx, lo_g] - arr[p_ix, hi_g])) - np.abs(arr[idx, hi_g] - arr[p_ix, hi_g])
                                top5 = np.argsort(-p_u, kind="mergesort")[:5]
                                f_fs.append(float(m[top5].mean()))
                            bg_fs.append(float(np.mean(f_fs)))
                        top5_frac_loci.append(float(np.mean(bg_fs)))
                rec["arms"][arm] = {
                    "interaction_spearman": cluster_ci(rho_loci, rho_groups),
                    "predicted_I_sd_mean": float(np.mean(pred_sd_loci)),
                    "top5_fraction": cluster_ci(top5_frac_loci, res_groups_elig),
                }
            res_bins_out[bin_set_name][label] = rec

    # M1B & M3 on Reserved 10 Eligible Loci (Exact locus-level parity with reserved-results.json!)
    res_zeroI_out = {}
    res_per_locus = []
    rand_u_res, orc_u_res, orc_r_res, orc_c_res, frac_pos_res, gap_res = [], [], [], [], [], []
    arm_locus_metrics = {a: defaultdict(list) for a in ("zero_shot", *ARMS_V2)}

    for loc in elig_res_loci:
        ld = res_loci[loc]
        p_ix, idx = ld["parent"], ld["idx"]
        prox = ld["dist_focal"] <= 10
        ebgs = [(bg, ld["bgs"][bg]) for bg in ("R", "A") if ld["bgs"][bg]["eligible"]]

        rand_u_res.append(float(np.mean([b["obs_u"].mean() for _, b in ebgs])))
        orc_b = [np.argsort(-b["obs_u"], kind="mergesort")[:5] for _, b in ebgs]
        orc_u_res.append(float(np.mean([b["obs_u"][o].mean() for (_, b), o in zip(ebgs, orc_b)])))
        orc_r_res.append(float(np.mean([b["obs_r"][o].mean() for (_, b), o in zip(ebgs, orc_b)])))
        orc_c_res.append(float(np.mean([b["obs_c"][o].mean() for (_, b), o in zip(ebgs, orc_b)])))
        frac_pos_res.append(float(np.mean([(b["obs_u"] > 0).mean() for _, b in ebgs])))
        gap_res.append(float(np.mean([b["gap"] for _, b in ebgs])))

        loc_rec = {
            "locus": loc,
            "eligible_backgrounds": len(ebgs),
            "focal_pos": ld["focal_pos"],
            "bg_pos": ld["bg_pos"],
            "variant_sep_bp": ld["variant_sep_bp"],
            "gap_mean": gap_res[-1],
            "random_u": rand_u_res[-1],
            "oracle_u": orc_u_res[-1],
            "oracle_r": orc_r_res[-1],
            "oracle_c": orc_c_res[-1],
            "frac_pos_u": frac_pos_res[-1],
            "prox_oracle5": float(np.mean([prox[o].mean() for o in orc_b])),
            "arms": {},
        }
        for arm in ("zero_shot", *ARMS_V2):
            fit_list = [None] if arm == "zero_shot" else res_arm_fit[arm]
            bg_vals = defaultdict(list)
            for _, b in ebgs:
                hi_g, lo_g = b["hi_g"], b["lo_g"]
                evs = []
                for f in fit_list:
                    arr = res_zs if f is None else res_preds[f]
                    evs.append(eval_pred_tuple(
                        b["gap"], b["obs_u"], b["obs_r"], b["obs_c"], b["obs_gc"],
                        arr[p_ix, hi_g], arr[p_ix, lo_g], arr[idx, hi_g], arr[idx, lo_g],
                    ))
                for k in ("pD", "sign_ok", "u", "r", "c", "gc", "zeroI_u", "zeroI_r", "zeroI_c", "zeroI_gc", "plateau_size"):
                    bg_vals[k].append(float(np.mean([x[k] for x in evs])))
                bg_vals["prox_top5"].append(float(np.mean([prox[x["top5"]].mean() for x in evs])))
            arm_summary = {k: float(np.mean(v)) for k, v in bg_vals.items()}
            loc_rec["arms"][arm] = arm_summary
            for k, v in arm_summary.items():
                arm_locus_metrics[arm][k].append(v)
        res_per_locus.append(loc_rec)

    # Verify exact parity with reserved-results.json!
    for arm in ("zero_shot", *ARMS_V2):
        expected_u = ref_res["rules"]["fixed_gamma_1"]["all_eligible"]["levels"][f"{arm}_same"]["utility"]["mean"]
        got_u = float(np.mean(arm_locus_metrics[arm]["u"]))
        assert abs(got_u - expected_u) < 1e-6, f"Reserved parity fail {arm}: {got_u} vs {expected_u}"
        fu = np.array(arm_locus_metrics[arm]["u"])
        zu = np.array(arm_locus_metrics[arm]["zeroI_u"])
        ru = np.array(rand_u_res)
        res_zeroI_out[arm] = {
            "full_utility": cluster_ci(fu, res_groups_elig),
            "full_restoration": cluster_ci(arm_locus_metrics[arm]["r"], res_groups_elig),
            "full_disturbance": cluster_ci(arm_locus_metrics[arm]["c"], res_groups_elig),
            "full_gap_closure": cluster_ci(arm_locus_metrics[arm]["gc"], res_groups_elig),
            "zeroI_utility": cluster_ci(zu, res_groups_elig),
            "zeroI_restoration": cluster_ci(arm_locus_metrics[arm]["zeroI_r"], res_groups_elig),
            "zeroI_disturbance": cluster_ci(arm_locus_metrics[arm]["zeroI_c"], res_groups_elig),
            "mean_plateau_size": float(np.mean(arm_locus_metrics[arm]["plateau_size"])),
            "gap_sign_agreement": float(np.mean(arm_locus_metrics[arm]["sign_ok"])),
            "epistasis_gain_full_minus_zeroI": cluster_ci(fu - zu, res_groups_elig),
            "additive_filter_gain_zeroI_minus_random": cluster_ci(zu - ru, res_groups_elig),
            "total_gain_full_minus_random": cluster_ci(fu - ru, res_groups_elig),
        }

    res_zeroI_out["references"] = {
        "random_utility": cluster_ci(rand_u_res, res_groups_elig),
        "oracle_top5_utility": cluster_ci(orc_u_res, res_groups_elig),
        "oracle_top5_restoration": cluster_ci(orc_r_res, res_groups_elig),
        "oracle_top5_disturbance": cluster_ci(orc_c_res, res_groups_elig),
        "positive_utility_fraction": cluster_ci(frac_pos_res, res_groups_elig),
        "parent_gap_mean": float(np.mean(gap_res)),
        "parent_gap_median": float(np.median(gap_res)),
    }

    now = datetime.now(timezone.utc).isoformat()
    write_json(out_dir / "mechanistic-distance-decay.json", {
        "created_utc": now,
        "parity_verified": True,
        "dense_k562": dense_bins_out,
        "reserved_k562": res_bins_out,
    })
    write_json(out_dir / "zero-interaction-ablation.json", {
        "created_utc": now,
        "parity_verified": True,
        "dense_63_loci": dense_zeroI_out,
        "reserved_10_loci": res_zeroI_out,
    })
    write_json(out_dir / "reserved-paradox.json", {
        "created_utc": now,
        "parity_verified": True,
        "dense_63_summary": {
            "oracle_top5_utility": dense_zeroI_out["references"]["oracle_top5_utility"],
            "random_utility": dense_zeroI_out["references"]["random_utility"],
            "positive_utility_fraction": dense_zeroI_out["references"]["positive_utility_fraction"],
            "parent_gap_mean": dense_zeroI_out["references"]["parent_gap_mean"],
            "parent_gap_median": dense_zeroI_out["references"]["parent_gap_median"],
            "activity_utility": dense_zeroI_out["activity"]["full_utility"],
            "activity_gap_closure": dense_zeroI_out["activity"]["full_gap_closure"],
            "activity_disturbance": dense_zeroI_out["activity"]["full_disturbance"],
            "activity_gap_sign_agreement": dense_zeroI_out["activity"]["gap_sign_agreement"],
        },
        "reserved_10_summary": {
            "oracle_top5_utility": res_zeroI_out["references"]["oracle_top5_utility"],
            "random_utility": res_zeroI_out["references"]["random_utility"],
            "positive_utility_fraction": res_zeroI_out["references"]["positive_utility_fraction"],
            "parent_gap_mean": res_zeroI_out["references"]["parent_gap_mean"],
            "parent_gap_median": res_zeroI_out["references"]["parent_gap_median"],
            "activity_utility": res_zeroI_out["activity"]["full_utility"],
            "activity_gap_closure": res_zeroI_out["activity"]["full_gap_closure"],
            "activity_disturbance": res_zeroI_out["activity"]["full_disturbance"],
            "activity_gap_sign_agreement": res_zeroI_out["activity"]["gap_sign_agreement"],
        },
        "reserved_per_locus": res_per_locus,
        "dense_top5_best": sorted(dense_per_locus.items(), key=lambda kv: -kv[1]["act_u"])[:8],
        "dense_top5_worst": sorted(dense_per_locus.items(), key=lambda kv: kv[1]["act_u"])[:8],
    })
    return elements, dense_preds, dense_per_locus


def input_gradient_rc_mean(model, seq_200, device):
    """Exact input gradient d(y_rc_mean)/d(one_hot_insert) for a 200-bp insert (shape 4 x 200)."""
    model.eval()
    left_codes = encode_inserts([UPSTREAM])[0].long().to(device)
    right_codes = encode_inserts([DOWNSTREAM])[0].long().to(device)
    ins_codes = encode_inserts([seq_200])[0].long().to(device)

    left_oh = F.one_hot(left_codes, num_classes=4).T.float().unsqueeze(0)   # (1, 4, 200)
    right_oh = F.one_hot(right_codes, num_classes=4).T.float().unsqueeze(0)
    ins_oh = F.one_hot(ins_codes, num_classes=4).T.float().unsqueeze(0).detach().requires_grad_(True)

    full_fwd = torch.cat([left_oh, ins_oh, right_oh], dim=2)  # (1, 4, 600)
    # Reverse complement of full 600-bp padded reporter: flip base channel (A<->T, C<->G) and spatial axis
    full_rc = full_fwd.flip(dims=(1, 2))
    both = torch.cat([full_fwd, full_rc], dim=0)  # (2, 4, 600)
    hidden = model.encoder(both)
    for layer in model.activity:
        hidden = layer(hidden)
    pred = hidden.squeeze(1).mean()
    pred.backward()
    grad = ins_oh.grad[0].detach().cpu().numpy().astype(np.float64)  # (4, 200)
    ins_np = ins_oh[0].detach().cpu().numpy().astype(np.float64)
    # Verify exact numerical parity with model(codes)!
    with torch.inference_mode():
        ref_pred = float(model(encode_inserts([seq_200]).to(device)).item())
    assert abs(float(pred.item()) - ref_pred) < 1e-4, f"Grad forward mismatch: {pred.item()} vs {ref_pred}"
    return float(pred.item()), grad, ins_np


def run_m2_saliency(cache_dir, out_dir, elements, dense_preds, device):
    eval_v2 = cache_dir / "clean-comparison-v2-2026-12-05/evaluated"
    case_ids = [
        ("motif_repair_proximal", "7:139875230:C:T:wC"),
        ("saturation_distal", "20:61464184:C:T:wC"),
        ("motif_repair_proximal_2", "14:65796846:G:C:wC"),
        ("failure_sign_flip", "14:78023519:C:G:wC"),
    ]
    cases_out = {}
    model = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()

    for label, eid in case_ids:
        ed = elements[eid]
        fold = ed["fold"]
        gH_list, gL_list = [], []
        pH_list, pL_list = [], []
        for seed in SEEDS:
            ckpt = eval_v2 / f"seed-{seed}-fold-{fold}/activity-utility.pt"
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            pH, gH, ohH = input_gradient_rc_mean(model, ed["high_seq"], device)
            pL, gL, ohL = input_gradient_rc_mean(model, ed["low_seq"], device)
            gH_list.append(gH); gL_list.append(gL)
            pH_list.append(pH); pL_list.append(pL)

        # Mean-centered per position (standard ISM-consistent gradient normalization: g_c - mean_c g)
        gH_mean = np.mean(gH_list, axis=0)  # (4, 200)
        gL_mean = np.mean(gL_list, axis=0)
        gH_c = gH_mean - gH_mean.mean(axis=0, keepdims=True)
        gL_c = gL_mean - gL_mean.mean(axis=0, keepdims=True)
        # Grad x input (contribution of reference base at each position)
        gxi_H = (gH_c * ohH).sum(axis=0)  # (200,)
        gxi_L = (gL_c * ohL).sum(axis=0)  # (200,)
        # Differential gradient (4, 200) -> max positive gradient toward activating L over H
        g_diff = gL_c - gH_c
        g_diff_l2 = np.linalg.norm(g_diff, axis=0)

        # Aggregate locked held-out ISM predictions across the 3 seeds for activity arm
        p_dh_s, p_dl_s, p_I_s, p_u_s = [], [], [], []
        for seed in SEEDS:
            p_ph, p_pl, p_ch, p_cl = dense_preds[("activity", seed, eid)]
            p_dh_s.append(p_ch - p_ph)
            p_dl_s.append(p_cl - p_pl)
            p_I_s.append((p_cl - p_pl) - (p_ch - p_ph))
            pD = p_ph - p_pl
            p_u_s.append((pD - np.abs(p_cl - p_ph)) - np.abs(p_ch - p_ph))
        p_dh = np.mean(p_dh_s, axis=0)
        p_dl = np.mean(p_dl_s, axis=0)
        p_I = np.mean(p_I_s, axis=0)
        p_u = np.mean(p_u_s, axis=0)

        # Per-position best-edit summaries (200 bp)
        pos_obs_max_u = np.full(200, np.nan)
        pos_pred_max_u = np.full(200, np.nan)
        pos_obs_max_I = np.full(200, np.nan)
        pos_pred_max_I = np.full(200, np.nan)
        pos_obs_mean_dh = np.full(200, np.nan)
        pos_obs_mean_dl = np.full(200, np.nan)
        pos_pred_mean_dh = np.full(200, np.nan)
        pos_pred_mean_dl = np.full(200, np.nan)
        for bp in range(1, 201):
            m = ed["pos"] == bp
            if m.any():
                i = bp - 1
                pos_obs_max_u[i] = float(ed["obs_u"][m].max())
                pos_pred_max_u[i] = float(p_u[m].max())
                pos_obs_max_I[i] = float(ed["obs_I"][m].max())
                pos_pred_max_I[i] = float(p_I[m].max())
                pos_obs_mean_dh[i] = float(ed["obs_dh"][m].mean())
                pos_obs_mean_dl[i] = float(ed["obs_dl"][m].mean())
                pos_pred_mean_dh[i] = float(p_dh[m].mean())
                pos_pred_mean_dl[i] = float(p_dl[m].mean())

        top5_pred = np.argsort(-p_u, kind="mergesort")[:5]
        top5_orc = np.argsort(-ed["obs_u"], kind="mergesort")[:5]

        def edit_records(indices):
            out = []
            for ix in indices:
                out.append({
                    "position": int(ed["pos"][ix]),
                    "dist_focal": int(ed["dist"][ix]),
                    "from_base": ed["from_base"][ix],
                    "to_base": ed["to_base"][ix],
                    "obs_dh": float(ed["obs_dh"][ix]),
                    "obs_dl": float(ed["obs_dl"][ix]),
                    "obs_I": float(ed["obs_I"][ix]),
                    "obs_u": float(ed["obs_u"][ix]),
                    "pred_dh": float(p_dh[ix]),
                    "pred_dl": float(p_dl[ix]),
                    "pred_I": float(p_I[ix]),
                    "pred_u": float(p_u[ix]),
                })
            return out

        # Local window +/-25 bp around focal variant (all edits)
        fpos = ed["focal_pos"]
        w_lo, w_hi = max(1, fpos - 25), min(200, fpos + 25)
        cases_out[label] = {
            "element_id": eid,
            "held_out_fold": fold,
            "focal_pos": fpos,
            "high_parent_lfc": ed["ph"],
            "low_parent_lfc": ed["pl"],
            "measured_gap": ed["gap"],
            "pred_high_parent": float(np.mean(pH_list)),
            "pred_low_parent": float(np.mean(pL_list)),
            "pred_gap": float(np.mean(pH_list) - np.mean(pL_list)),
            "high_seq": ed["high_seq"],
            "low_seq": ed["low_seq"],
            "window_bp": [w_lo, w_hi],
            "top5_nominated_mean_u": float(ed["obs_u"][top5_pred].mean()),
            "top5_oracle_mean_u": float(ed["obs_u"][top5_orc].mean()),
            "top5_nominated": edit_records(top5_pred),
            "top5_oracle": edit_records(top5_orc),
            "grad_x_input_high": [float(x) for x in gxi_H],
            "grad_x_input_low": [float(x) for x in gxi_L],
            "grad_diff_l2": [float(x) for x in g_diff_l2],
            "grad_high_4x200_window": gH_c[:, w_lo - 1:w_hi].tolist(),
            "grad_low_4x200_window": gL_c[:, w_lo - 1:w_hi].tolist(),
            "pos_obs_max_u": [None if np.isnan(x) else float(x) for x in pos_obs_max_u],
            "pos_pred_max_u": [None if np.isnan(x) else float(x) for x in pos_pred_max_u],
            "pos_obs_max_I": [None if np.isnan(x) else float(x) for x in pos_obs_max_I],
            "pos_pred_max_I": [None if np.isnan(x) else float(x) for x in pos_pred_max_I],
            "pos_obs_mean_dh": [None if np.isnan(x) else float(x) for x in pos_obs_mean_dh],
            "pos_obs_mean_dl": [None if np.isnan(x) else float(x) for x in pos_obs_mean_dl],
            "pos_pred_mean_dh": [None if np.isnan(x) else float(x) for x in pos_pred_mean_dh],
            "pos_pred_mean_dl": [None if np.isnan(x) else float(x) for x in pos_pred_mean_dl],
        }
        print(
            f"[M2] {label:24s} ({eid}, fold {fold}): yH={ed['ph']:.2f} yL={ed['pl']:.2f} D={ed['gap']:.2f} "
            f"pH={np.mean(pH_list):.2f} pL={np.mean(pL_list):.2f} | "
            f"top5U={ed['obs_u'][top5_pred].mean():+.3f} (orc={ed['obs_u'][top5_orc].mean():+.3f})",
            flush=True,
        )
        for e in cases_out[label]["top5_nominated"]:
            print(
                f"     pos={e['position']:3d} (d={e['dist_focal']:2d}) {e['from_base']}->{e['to_base']} "
                f"obs(dH={e['obs_dh']:+.2f}, dL={e['obs_dl']:+.2f}, I={e['obs_I']:+.2f}, U={e['obs_u']:+.2f}) "
                f"pred(dH={e['pred_dh']:+.2f}, dL={e['pred_dl']:+.2f}, I={e['pred_I']:+.2f}, U={e['pred_u']:+.2f})",
                flush=True,
            )

    write_json(out_dir / "saliency-ism-case-studies.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arm": "activity",
        "seeds": list(SEEDS),
        "orientation_policy": "rc_mean",
        "bases_order": ["A", "C", "G", "T"],
        "cases": cases_out,
    })


def main():
    project_root = Path(".").resolve()
    cache_dir = Path.home() / "Library/Caches/coms-w4762-rescue"
    out_dir = project_root / "results/mechanistic-and-extensions-2026-12-05"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running M1-M3 on device={device} -> {out_dir}", flush=True)

    elements, dense_preds, _ = run_m1_and_m3(project_root, cache_dir, out_dir, device)
    run_m2_saliency(cache_dir, out_dir, elements, dense_preds, device)

    # Print crisp executive summary
    dd = read_json(out_dir / "mechanistic-distance-decay.json")
    zi = read_json(out_dir / "zero-interaction-ablation.json")
    rp = read_json(out_dir / "reserved-paradox.json")

    print("\n=== M1A: DISTANCE-DECAY INTERACTION SPEARMAN RHO (DENSE 101 vs RESERVED 12) ===")
    for b, _, _ in BINS:
        d_act = dd["dense_k562"]["fine_bins"][b]["arms"]["activity"]["interaction_spearman"]
        d_aw = dd["dense_k562"]["fine_bins"][b]["arms"]["aware"]["interaction_spearman"]
        d_r15 = dd["dense_k562"]["fine_bins"][b]["arms"]["aware_resolved15"]["interaction_spearman"]
        r_act = dd["reserved_k562"]["fine_bins"][b]["arms"]["activity"]["interaction_spearman"]
        print(
            f"  {b:8s}: Dense act={d_act['mean']:.3f} [{d_act['ci95'][0]:.3f},{d_act['ci95'][1]:.3f}] "
            f"aw={d_aw['mean']:.3f} r15={d_r15['mean']:.3f} | "
            f"Reserved act={r_act['mean']:.3f} [{r_act['ci95'][0]:.3f},{r_act['ci95'][1]:.3f}]"
        )
    for b, _, _ in SPLIT_BINS:
        d_act = dd["dense_k562"]["prox_vs_dist"][b]["arms"]["activity"]
        r_act = dd["reserved_k562"]["prox_vs_dist"][b]["arms"]["activity"]
        print(
            f"  {b:14s}: Dense act I_rho={d_act['interaction_spearman']['mean']:.3f} "
            f"(top5={100*d_act['top5_fraction']['mean']:.1f}%, orc={100*dd['dense_k562']['prox_vs_dist'][b]['oracle_top5_fraction']['mean']:.1f}%) | "
            f"Reserved act I_rho={r_act['interaction_spearman']['mean']:.3f} "
            f"(top5={100*r_act['top5_fraction']['mean']:.1f}%, orc={100*dd['reserved_k562']['prox_vs_dist'][b]['oracle_top5_fraction']['mean']:.1f}%)"
        )

    print("\n=== M1B: EXACT UNIFORM-TIE ZERO-INTERACTION ABLATION ===")
    for panel_name, key in (("Dense 63 loci", "dense_63_loci"), ("Reserved 10 loci", "reserved_10_loci")):
        blk = zi[key]
        print(f"  {panel_name} (Random={blk['references']['random_utility']['mean']:+.3f}, Oracle={blk['references']['oracle_top5_utility']['mean']:+.3f}):")
        for arm in ("zero_shot", *ARMS_V2):
            a = blk[arm]
            print(
                f"    {arm:18s}: Full={a['full_utility']['mean']:+.3f} (R={100*a['full_restoration']['mean']:5.1f}%, C={a['full_disturbance']['mean']:.3f}) | "
                f"ZeroI={a['zeroI_utility']['mean']:+.3f} (R={100*a['zeroI_restoration']['mean']:5.1f}%, C={a['zeroI_disturbance']['mean']:.3f}, plat={a['mean_plateau_size']:.0f}) | "
                f"EpGain={a['epistasis_gain_full_minus_zeroI']['mean']:+.3f} [{a['epistasis_gain_full_minus_zeroI']['ci95'][0]:+.3f},{a['epistasis_gain_full_minus_zeroI']['ci95'][1]:+.3f}] | "
                f"AddFilt={a['additive_filter_gain_zeroI_minus_random']['mean']:+.3f}"
            )

    print("\n=== M3: RESERVED PARADOX SUMMARY ===")
    ds, rs_s = rp["dense_63_summary"], rp["reserved_10_summary"]
    print(f"  Dense 63   : OracleU={ds['oracle_top5_utility']['mean']:+.3f}, RandU={ds['random_utility']['mean']:+.3f}, PosFrac={100*ds['positive_utility_fraction']['mean']:.1f}%, SignOK={100*ds['activity_gap_sign_agreement']:.1f}%, ActU={ds['activity_utility']['mean']:+.3f} (GC={ds['activity_gap_closure']['mean']:+.3f}, C={ds['activity_disturbance']['mean']:.3f})")
    print(f"  Reserved 10: OracleU={rs_s['oracle_top5_utility']['mean']:+.3f}, RandU={rs_s['random_utility']['mean']:+.3f}, PosFrac={100*rs_s['positive_utility_fraction']['mean']:.1f}%, SignOK={100*rs_s['activity_gap_sign_agreement']:.1f}%, ActU={rs_s['activity_utility']['mean']:+.3f} (GC={rs_s['activity_gap_closure']['mean']:+.3f}, C={rs_s['activity_disturbance']['mean']:.3f})")


if __name__ == "__main__":
    main()
