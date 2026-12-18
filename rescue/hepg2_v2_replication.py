"""Clean 3-cell Malinois v2 cross-cell replication on dense HepG2 saturation mutagenesis.

Extracts branch 1 (HepG2) from the decontaminated 3-cell Malinois v2 encoder
(multitask-epoch-26.pt, chr 7/13 HepG2 R^2 = 0.735, Spearman = 0.800), verifies exact
forward equivalence (<1e-5) against MalinoisMultiTask[:, 1], orients dense HepG2 loci from
original-screen Table S2 using the exact rescue.prepare rule (101 oriented, 65 eligible,
16 opposite-orientation vs K562, identical 5 locus-grouped folds), and runs the matched
5-fold x 3-arm (activity, aware, aware_resolved15) v3 transfer comparison (seed 4762,
2 LRs [3e-5, 1e-4], 1 sweep, cosine schedule, dropout_scale=0.0, rc_mean, frozen BN stats).

Evaluates:
- Zero-shot, activity, aware, aware_resolved15 (utility-selected primary & activity sensitivity).
- Fixed gamma = 1 and nested validation-selected gamma with +/-0.10 log2 equivalence tests.
- Exact uniform-tie zero-interaction ablation (additive filtering vs sequence-learned epistasis).
- Distance-to-focal-variant epistasis decay (1-5, 6-10, 11-20, 21-50, >50 bp).
- Nested validation-selected selective-editing abstention (slot(tau*) and global val-locked tau*).
- Zero evaluation on the 14 reserved K562 elements (write-once confirmation lock preserved).
"""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import NormalDist
import time

import numpy as np
import torch
from torch.nn import functional as F

from .abstention_v2 import TAU_GRID, pred_utility_vec, score_policy_locus, select_best_tau, tau_label
from .audit_results import correlation, quantities
from .malinois import MalinoisK562, encode_inserts
from .mechanistic_v2 import BINS, SPLIT_BINS, cluster_ci, uniform_tie_top_k_mean, write_json
from .nested_gamma_and_reserved import (
    EQUIVALENCE_MARGIN,
    GAMMA_GRID,
    equivalence_summary,
    rank_and_score_locus,
    select_best_gamma,
)
from .objective import reliable_gap, utility
from .objective_v3 import population_metadata_v3, population_objective_v3
from .pilot import Element, GAMMA, MIN_GAP, TOP_K, cycle_batches, predict_batch
from .prepare import SCREEN_MD5, SPLIT_SEED, digest, load_parents, locus_groups, make_splits
from .pretrain_v2 import MalinoisMultiTask
from .siraj import ARCHIVE_MD5, STATES, finite_number
from .transfer import keys, snapshot
from .transfer_v3 import augmented_batch_v3, build_model, cosine_lr

Z975 = NormalDist().inv_cdf(0.975)
ARMS = ("activity", "aware", "aware_resolved15")
SEED = 4762
LRS = (3e-5, 1e-4)
SWEEPS = 1
WEIGHT_DECAY = 0.01
AWARE_WEIGHTS = (0.5, 0.5, 0.25)
TEMPERATURE = 0.5
INVVAR_TAU = 0.05
MULTITASK_EXPECTED_SHA256 = "4f2d29577c0ac3fb882be6c2ab6b8c362a4984a474ef3c7be60a5996304f1353"


def extract_branch_state_dict(multitask_sd: dict[str, torch.Tensor], branch_idx: int) -> dict[str, torch.Tensor]:
    """Extract a single cell-type branch (0=K562, 1=HepG2, 2=SKNSH) into MalinoisK562 keys."""
    dst = MalinoisK562(profile="published").state_dict()
    dst["left"] = multitask_sd["left"].detach().cpu().clone()
    dst["right"] = multitask_sd["right"].detach().cpu().clone()
    for k, v in multitask_sd.items():
        if k.startswith("encoder."):
            dst[k] = v.detach().cpu().clone()
    for sub_src, sub_dst in (("linear1.0", "activity.0"), ("linear1.1", "activity.1")):
        for k, v in multitask_sd.items():
            if k.startswith(sub_src + "."):
                suffix = k[len(sub_src) + 1:]
                dst[f"{sub_dst}.{suffix}"] = v.detach().cpu().clone()
    sl = slice(branch_idx, branch_idx + 1)
    for name, idx in (("branched_1", 4), ("branched_2", 7), ("branched_3", 10), ("output", 11)):
        dst[f"activity.{idx}.weight"] = multitask_sd[f"{name}.weight"][sl].detach().cpu().clone()
        dst[f"activity.{idx}.bias"] = multitask_sd[f"{name}.bias"][sl].detach().cpu().clone()
    return dst


@torch.inference_mode()
def verify_hepg2_extraction(multitask_sd, hepg2_sd, device):
    """Verify exact forward equivalence between MalinoisMultiTask[:, 1] and extracted branch."""
    mt = MalinoisMultiTask(n_outputs=3).to(device).eval()
    mt.load_state_dict(multitask_sd, strict=True)
    sb = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()
    sb.load_state_dict(hepg2_sd, strict=True)
    rng = torch.Generator().manual_seed(20261206)
    probe = torch.randint(0, 4, (64, 200), generator=rng).to(device)
    mt_out = 0.5 * (mt(probe, reverse=False)[:, 1] + mt(probe, reverse=True)[:, 1])
    sb_out = sb(probe)
    max_diff = float((mt_out - sb_out).abs().max().item())
    assert max_diff < 1e-5, f"HepG2 branch extraction mismatch: max_diff={max_diff}"
    return max_diff


def prepare_hepg2_splits(cache_dir: Path, project_root: Path, out_path: Path) -> dict:
    """Build HepG2 grouped folds using the exact rescue.prepare rule."""
    archive = cache_dir / "data_satmut.zip"
    quartets = cache_dir / "dense-quartets.tsv.gz"
    screen = cache_dir / "Table_S2__MPRA_dataset.txt"
    assert digest(archive) == ARCHIVE_MD5
    assert digest(screen) == SCREEN_MD5

    parents, dense, reserved = load_parents(archive)
    groups, links = locus_groups(parents)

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
            value, se = row["HepG2_log2FC"], row["HepG2_lfcSE"]
            if not finite_number(value) or not finite_number(se) or float(se) <= 0:
                continue
            for element in targets.get((variant, allele, row["sequence"]), ()):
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
                "screen_pairs": sorted(pairs, key=lambda r: (r["library"], r["window"])),
            }
        else:
            exclusions[element] = "discordant_screen_signs" if pairs else "no_nonzero_matched_screen_pair"

    folds, reserved_exclusions = make_splits(groups, directions, reserved)
    k562_split = json.loads((project_root / "k562-splits.json").read_text())
    assert folds == k562_split["folds"], "Expected identical 5 locus-grouped folds to K562"
    flipped = sorted(
        e for e in directions if directions[e]["high_allele"] != k562_split["directions"][e]["high_allele"]
    )

    plan = {
        "cell_type": "HEPG2",
        "seed": SPLIT_SEED,
        "archive_md5": ARCHIVE_MD5,
        "quartets_sha256": digest(quartets, "sha256"),
        "screen_md5": SCREEN_MD5,
        "groups": groups,
        "overlap_links": links,
        "directions": directions,
        "direction_exclusions": exclusions,
        "reserved_exclusions": reserved_exclusions,
        "reserved_designs": sorted(reserved),
        "folds": folds,
        "flipped_orientation_vs_k562": flipped,
    }
    write_json(out_path, plan)
    return plan


def load_all_hepg2_data(cache_dir: Path, split: dict) -> tuple[dict[str, Element], dict[str, dict]]:
    """Load all 101 oriented HEPG2 dense elements once into Element tensors + rich metadata."""
    quartets = cache_dir / "dense-quartets.tsv.gz"
    assert digest(quartets, "sha256") == split["quartets_sha256"]
    directions = split["directions"]
    groups = split["groups"]
    fold_of = {e: fi for fi, fdict in enumerate(split["folds"]) for e in fdict["test"]}

    by_elem = defaultdict(list)
    with gzip.open(quartets, "rt", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            el = row["element"]
            if row["cell_type"] == "HEPG2" and el in directions:
                by_elem[el].append(row)

    data = {}
    meta = {}
    for eid in sorted(by_elem):
        records = sorted(by_elem[eid], key=lambda r: (int(r["position"]), r["to_base"]))
        ha = directions[eid]["high_allele"]
        order = STATES if ha == "R" else ("alt", "ref", "alt_edit", "ref_edit")
        hi, lo = order[0], order[1]
        mutant_seqs = (r[f"{key}_sequence"] for r in records for key in order[2:])
        elem = Element(
            parents=encode_inserts(records[0][f"{key}_sequence"] for key in order[:2]),
            mutants=encode_inserts(mutant_seqs).unflatten(0, (-1, 2)),
            measured=torch.tensor([[float(r[f"{key}_log2FC"]) for key in order] for r in records]),
            errors=torch.tensor([[float(r[f"{key}_log2FC_SE"]) for key in order] for r in records]),
            edits=[(int(r["position"]), r["from_base"], r["to_base"]) for r in records],
        )
        data[eid] = elem

        r0 = records[0]
        sH, sL = r0[f"{hi}_sequence"], r0[f"{lo}_sequence"]
        diffs = [k + 1 for k, (a, b) in enumerate(zip(sH, sL)) if a != b]
        assert len(diffs) == 1
        focal = diffs[0]
        pos_raw = np.array([int(r["position"]) for r in records], dtype=np.int64)
        pos = pos_raw + 1
        assert sH[pos[0] - 1] == r0["from_base"] and r0[f"{order[2]}_sequence"][pos[0] - 1] == r0["to_base"]
        meas = elem.measured.numpy().astype(np.float64)
        errs = elem.errors.numpy().astype(np.float64)
        ph, pl = float(meas[0, 0]), float(meas[0, 1])
        seh, sel = float(errs[0, 0]), float(errs[0, 1])
        gap = ph - pl
        eligible = bool(gap >= MIN_GAP and gap > Z975 * (seh + sel))
        ch, cl = meas[:, 2], meas[:, 3]
        obs_dh = ch - ph
        obs_dl = cl - pl
        obs_I = obs_dl - obs_dh
        obs_c = np.abs(obs_dh)
        obs_gc = gap - np.abs(cl - ph)
        obs_u = obs_gc - obs_c
        obs_r = obs_gc / gap if eligible else np.full_like(obs_u, np.nan)
        meta[eid] = {
            "eid": eid,
            "group": groups[eid],
            "fold": fold_of[eid],
            "high_allele": ha,
            "focal_pos": focal,
            "pos": pos,
            "dist": np.abs(pos - focal),
            "ph": ph, "pl": pl, "seh": seh, "sel": sel, "gap": gap, "eligible": eligible,
            "meas": meas,
            "obs_dh": obs_dh, "obs_dl": obs_dl, "obs_I": obs_I,
            "obs_c": obs_c, "obs_gc": obs_gc, "obs_u": obs_u, "obs_r": obs_r,
        }
    return data, meta


@torch.inference_mode()
def predict_elements_batched(model, data, elements, device, batch_size=512) -> dict[str, np.ndarray]:
    """Mathematically identical batched eval-mode prediction across a list of elements."""
    model.eval()
    seqs = []
    slices = {}
    cursor = 0
    for e in elements:
        item = data[e]
        n_mut = len(item.mutants)
        seqs.append(item.parents)
        seqs.append(item.mutants.flatten(0, 1))
        slices[e] = (cursor, cursor + 2, cursor + 2 + 2 * n_mut, n_mut)
        cursor += 2 + 2 * n_mut
    all_codes = torch.cat(seqs, dim=0)
    outs = []
    for chunk in all_codes.split(batch_size):
        outs.append(model(chunk.to(device)).cpu())
    flat = torch.cat(outs, dim=0).numpy().astype(np.float64)
    preds = {}
    for e, (s0, s1, s2, n_mut) in slices.items():
        p_par = flat[s0:s1]
        p_mut = flat[s1:s2].reshape(n_mut, 2)
        arr = np.empty((n_mut, 4), dtype=np.float64)
        arr[:, 0] = p_par[0]
        arr[:, 1] = p_par[1]
        arr[:, 2:] = p_mut
        preds[e] = arr
    return preds


@torch.inference_mode()
def validate_fast(model, data, elements, device):
    """Exact equivalent to transfer_v3.validate using batched GPU inference."""
    pred_map = predict_elements_batched(model, data, elements, device, batch_size=512)
    rows = []
    for e in elements:
        item = data[e]
        pred = torch.from_numpy(pred_map[e].astype(np.float32))
        scores = utility(pred, GAMMA)
        top = torch.argsort(scores, descending=True, stable=True)[:TOP_K]
        target = item.measured
        p, y = quantities(pred.numpy()), quantities(target.numpy())
        row = {
            "element": e,
            "activity_loss": float(F.smooth_l1_loss(
                torch.from_numpy(p["activity"]), torch.from_numpy(y["activity"]), beta=0.5,
            )),
            "activity_mae": float(np.abs(p["activity"] - y["activity"]).mean()),
            "high_effect_spearman": correlation(p["high_effect"], y["high_effect"]),
            "low_effect_spearman": correlation(p["low_effect"], y["low_effect"]),
            "interaction_spearman": correlation(p["interaction"], y["interaction"]),
            "interaction_mae": float(np.abs(p["interaction"] - y["interaction"]).mean()),
            "predicted_gap": float(pred[0, 0] - pred[0, 1]),
            "measured_gap": float(target[0, 0] - target[0, 1]),
        }
        if reliable_gap(target[0], item.errors[0], MIN_GAP):
            chosen = target[top]
            row["top5_utility"] = float(utility(chosen, GAMMA).mean())
            gap = float(target[0, 0] - target[0, 1])
            row["top5_restoration"] = float(1.0 - (chosen[:, 3] - target[0, 0]).abs().mean() / gap)
            row["top5_disturbance"] = float((chosen[:, 2] - target[0, 0]).abs().mean())
        rows.append(row)
    eligible = [r for r in rows if "top5_utility" in r]
    means = {
        key: float(np.mean([r[key] for r in rows if r.get(key) is not None]))
        for key in rows[0]
        if key != "element" and any(r.get(key) is not None for r in rows)
    }
    for key in ("top5_utility", "top5_restoration", "top5_disturbance"):
        means[key] = float(np.mean([r[key] for r in eligible]))
    return {"macro": means, "eligible_loci": len(eligible), "per_element": rows}


def save_predictions_tsv(path: Path, pred_map: dict[str, np.ndarray], data: dict[str, Element]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(("element", "position", "from_base", "to_base", "nominated_rank",
                    "pred_high", "pred_low", "pred_high_edit", "pred_low_edit", "pred_utility"))
        for e in sorted(pred_map):
            arr = pred_map[e]
            scores = pred_utility_vec(arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3], GAMMA)
            top = np.argsort(-scores, kind="stable")[:TOP_K]
            ranks = {int(ix): r + 1 for r, ix in enumerate(top)}
            for i, (edit, vals, sc) in enumerate(zip(data[e].edits, arr.tolist(), scores.tolist())):
                w.writerow((e, *edit, ranks.get(i, ""), *vals, sc))


def fit_fold_arm(data, partition, arm, fold_idx, device, initial_sd, run_dir: Path):
    """Exact transfer_v3 matched training loop on one HepG2 fold & arm."""
    metadata = {
        e: population_metadata_v3(data[e].measured, data[e].errors, tau=INVVAR_TAU)
        for e in partition["train"]
    }
    counts = {e: m["candidate_count"] for e, m in metadata.items()}
    assert len(counts) % 8 == 0 and min(counts.values()) >= 8
    rounds_per_sweep = ceil(max(counts.values()) / 8)
    steps_per_sweep = rounds_per_sweep * (len(counts) // 8)
    total_steps = SWEEPS * steps_per_sweep
    check_every = max(1, ceil(steps_per_sweep / 4))
    check_steps = {50, 150, total_steps} | set(range(check_every, total_steps + 1, check_every))

    chosen = {}
    trials = []
    for lr in LRS:
        torch.manual_seed(SEED)
        model = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device)
        model.load_state_dict(initial_sd, strict=True)
        initial_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
        regression_rng = np.random.default_rng(SEED)
        pair_rng = np.random.default_rng(SEED + 509)
        res_rng = np.random.default_rng(SEED + 1019)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

        baseline = validate_fast(model, data, partition["validation"], device)
        best_keys = keys(baseline)
        best_states = {k: snapshot(model) for k in best_keys}
        best_steps = {k: 0 for k in best_keys}
        best_reports = {k: baseline for k in best_keys}

        visited = {e: set() for e in counts}
        t0 = time.monotonic()
        batches = cycle_batches(counts, regression_rng, rounds_per_sweep * SWEEPS, 8, 8)
        for step, (elements, indices) in enumerate(batches, 1):
            cur_lr = cosine_lr(lr, step, total_steps, min_ratio=0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            model.train().freeze_batchnorm_stats()
            for e, ix in zip(elements, indices):
                visited[e].update(ix)
            codes, y, se, pw, pflags, ry, rflags = augmented_batch_v3(
                data, elements, indices, metadata, pair_rng, res_rng, device, arm=arm,
            )
            p = predict_batch(model, codes, shared_dropout=True)
            pair_p = p[:, 8:12].reshape(len(elements), 2, 2, 4) if arm != "activity" else None
            res_p = p[:, 12:16] if arm == "aware_resolved15" else None
            loss, _ = population_objective_v3(
                p[:, :8], y, se,
                [counts[e] for e in elements],
                [metadata[e]["heuristic_effect_weight_sum"] for e in elements],
                [metadata[e]["heuristic_interaction_weight_sum"] for e in elements],
                pair_p, pw, pflags,
                resolved_predictions=res_p,
                resolved_measured=ry,
                has_resolved=rflags,
                arm=arm,
                weights=AWARE_WEIGHTS,
                temperature=TEMPERATURE,
                tau=INVVAR_TAU,
            )
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss on HepG2 fold={fold_idx} arm={arm} step={step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if step not in check_steps:
                continue
            validation = validate_fast(model, data, partition["validation"], device)
            for policy, key in keys(validation).items():
                if key > best_keys[policy]:
                    best_keys[policy] = key
                    best_states[policy] = snapshot(model)
                    best_steps[policy] = step
                    best_reports[policy] = validation

        assert all(len(visited[e]) == n for e, n in counts.items())
        assert all(torch.equal(initial_buffers[k], v) for k, v in model.named_buffers())
        wall = time.monotonic() - t0
        print(
            f"[HepG2] fold={fold_idx} arm={arm:16s} lr={lr:.1e} wall={wall:5.1f}s "
            f"val_u_best={best_reports['utility']['macro']['top5_utility']:+.3f} (step {best_steps['utility']}) "
            f"val_act_best={best_reports['activity']['macro']['activity_loss']:.4f} (step {best_steps['activity']})",
            flush=True,
        )
        for policy, key in best_keys.items():
            if policy not in chosen or key > chosen[policy]["key"]:
                chosen[policy] = {
                    "key": key,
                    "state": best_states[policy],
                    "learning_rate": lr,
                    "selected_step": best_steps[policy],
                    "selected_validation": best_reports[policy]["macro"],
                }
        trials.append({
            "learning_rate": lr,
            "selected_steps": best_steps,
            "total_steps": total_steps,
            "wall_seconds": wall,
            "frozen_buffers_verified": True,
        })

    # Lock checkpoints + compute validation predictions BEFORE any test scoring
    fold_dir = run_dir / f"fold-{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    locked = {}
    val_preds = {}
    for policy, entry in chosen.items():
        ckpt_path = fold_dir / f"{arm}-{policy}.pt"
        torch.save(entry["state"], ckpt_path)
        m = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()
        m.load_state_dict(entry["state"], strict=True)
        vp = predict_elements_batched(m, data, partition["validation"], device)
        save_predictions_tsv(fold_dir / f"{arm}-{policy}-val-predictions.tsv.gz", vp, data)
        val_preds[policy] = vp
        locked[policy] = {
            "checkpoint": str(ckpt_path),
            "sha256": digest(ckpt_path, "sha256"),
            "learning_rate": entry["learning_rate"],
            "selected_step": entry["selected_step"],
            "selected_validation": entry["selected_validation"],
        }
    return locked, val_preds, trials


def paired_1seed_contrasts(vec_by_arm: dict[str, np.ndarray], groups: list[str], margin=EQUIVALENCE_MARGIN):
    """20,000-draw paired locus-cluster bootstrap contrasts & equivalence checks (single seed)."""
    levels = {a: cluster_ci(v, groups) for a, v in vec_by_arm.items()}
    contrasts = {}
    names = list(vec_by_arm)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ci = cluster_ci(vec_by_arm[b] - vec_by_arm[a], groups)
            contrasts[f"{b}_minus_{a}"] = equivalence_summary(ci["mean"], ci["ci95"][0], ci["ci95"][1], margin=margin)
    return levels, contrasts


def score_arm_predictions(pred_by_eid: dict[str, np.ndarray], meta: dict[str, dict], eids: list[str], gamma_by_eid=None):
    """Compute per-locus utility, restoration, disturbance, gap closure, diagnostics, zero-I, and distance bins."""
    elig_eids = [e for e in eids if meta[e]["eligible"]]
    groups_elig = [meta[e]["group"] for e in elig_eids]
    groups_all = [meta[e]["group"] for e in eids]

    u_vec, r_vec, c_vec, gc_vec, zero_i_u_vec, zero_i_r_vec, prox_frac_vec = [], [], [], [], [], [], []
    for e in elig_eids:
        md = meta[e]
        arr = pred_by_eid[e]
        g = 1.0 if gamma_by_eid is None else gamma_by_eid[e]
        res = rank_and_score_locus(arr, md["meas"], g, top_k=TOP_K)
        u_vec.append(res["utility"])
        r_vec.append(res["restoration"])
        c_vec.append(res["disturbance"])
        gc_vec.append(res["gap_closure"])
        prox_frac_vec.append(float((md["dist"][res["top_indices"]] <= 10).mean()))

        # Exact uniform-tie zero-interaction ablation (additive projection: pred_dl = pred_dh)
        p_ph, p_pl, p_ch, p_cl = arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3]
        p_dh = p_ch - p_ph
        p_dl = p_cl - p_pl
        p_dh_bar = 0.5 * (p_dh + p_dl)
        p_u_zero_i = (p_ph - p_pl) - np.abs((p_pl + p_dh_bar) - p_ph) - np.abs((p_ph + p_dh_bar) - p_ph)
        zero_i_u_vec.append(uniform_tie_top_k_mean(p_u_zero_i, md["obs_u"], k=TOP_K))
        zero_i_r_vec.append(uniform_tie_top_k_mean(p_u_zero_i, md["obs_r"], k=TOP_K))

    u_arr = np.array(u_vec, dtype=np.float64)
    zi_arr = np.array(zero_i_u_vec, dtype=np.float64)
    epistasis_gain = cluster_ci(u_arr - zi_arr, groups_elig)

    # Element-macro correlations across all 101 loci + distance decay
    hi_rhos, lo_rhos, i_rhos, i_maes = [], [], [], []
    bin_rhos = {name: [] for name, _, _ in BINS + SPLIT_BINS}
    bin_groups = {name: [] for name, _, _ in BINS + SPLIT_BINS}
    for e in eids:
        md = meta[e]
        arr = pred_by_eid[e]
        p_dh = arr[:, 2] - arr[0, 0]
        p_dl = arr[:, 3] - arr[0, 1]
        p_I = p_dl - p_dh
        hi_rhos.append(correlation(p_dh, md["obs_dh"]))
        lo_rhos.append(correlation(p_dl, md["obs_dl"]))
        i_rhos.append(correlation(p_I, md["obs_I"]))
        i_maes.append(float(np.abs(p_I - md["obs_I"]).mean()))
        for name, lo_d, hi_d in BINS + SPLIT_BINS:
            mask = (md["dist"] >= lo_d) & (md["dist"] <= hi_d)
            if int(mask.sum()) >= 5:
                rho = correlation(p_I[mask], md["obs_I"][mask])
                if rho is not None and np.isfinite(rho):
                    bin_rhos[name].append(float(rho))
                    bin_groups[name].append(md["group"])

    distance_decay = {
        name: cluster_ci(bin_rhos[name], bin_groups[name])
        for name, _, _ in BINS + SPLIT_BINS
    }

    return {
        "utility_vec": u_arr,
        "zero_i_utility_vec": zi_arr,
        "summary": {
            "utility": cluster_ci(u_arr, groups_elig),
            "restoration": cluster_ci(r_vec, groups_elig),
            "disturbance": cluster_ci(c_vec, groups_elig),
            "gap_closure": cluster_ci(gc_vec, groups_elig),
            "proximal_top5_fraction": cluster_ci(prox_frac_vec, groups_elig),
            "zero_interaction_utility": cluster_ci(zi_arr, groups_elig),
            "zero_interaction_restoration": cluster_ci(zero_i_r_vec, groups_elig),
            "epistasis_gain_over_zero_i": epistasis_gain,
            "high_effect_spearman": cluster_ci([x for x in hi_rhos if x is not None], groups_all),
            "low_effect_spearman": cluster_ci([x for x in lo_rhos if x is not None], groups_all),
            "interaction_spearman": cluster_ci([x for x in i_rhos if x is not None], groups_all),
            "interaction_mae": cluster_ci(i_maes, groups_all),
            "distance_decay_i_rho": distance_decay,
        },
    }


def run(project_root: Path, cache_dir: Path, out_dir: Path):
    t_total = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running HepG2 Clean Malinois v2 replication on device={device}", flush=True)

    run_dir = cache_dir / "hepg2-v2-replication-2026-12-06"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare HepG2 splits & load all 101 oriented dense HepG2 elements
    splits_path = out_dir / "hepg2-splits.json"
    split = prepare_hepg2_splits(cache_dir, project_root, splits_path)
    data, meta = load_all_hepg2_data(cache_dir, split)
    all_eids = sorted(data)
    elig_eids = [e for e in all_eids if meta[e]["eligible"]]
    groups_elig = [meta[e]["group"] for e in elig_eids]
    flipped_set = set(split["flipped_orientation_vs_k562"])
    flipped_elig = [e for e in elig_eids if e in flipped_set]
    same_elig = [e for e in elig_eids if e not in flipped_set]
    print(
        f"HepG2 loaded: {len(all_eids)} oriented loci, {len(elig_eids)} eligible "
        f"({len(flipped_elig)} flipped orientation vs K562, {len(same_elig)} same)",
        flush=True,
    )

    # 2. Extract HepG2 branch (branch 1) from clean 3-cell multitask-epoch-26.pt
    mt_path = cache_dir / "clean-pretrain-v2-2026-12-05/multitask-epoch-26.pt"
    mt_sha = digest(mt_path, "sha256")
    assert mt_sha == MULTITASK_EXPECTED_SHA256, f"Unexpected multitask SHA256: {mt_sha}"
    multitask_sd = torch.load(mt_path, map_location="cpu", weights_only=True)
    hepg2_init_sd = extract_branch_state_dict(multitask_sd, branch_idx=1)
    max_diff = verify_hepg2_extraction(multitask_sd, hepg2_init_sd, device)
    init_path = run_dir / "hepg2-epoch-26.pt"
    torch.save(hepg2_init_sd, init_path)
    init_sha = digest(init_path, "sha256")
    print(f"Extracted HepG2 branch (max_abs_diff={max_diff:.2e}, sha256={init_sha[:12]}...)", flush=True)

    # 3. Exact random & oracle ceilings on the 65 eligible HepG2 loci
    rand_u = np.array([float(meta[e]["obs_u"].mean()) for e in elig_eids])
    rand_r = np.array([float(meta[e]["obs_r"].mean()) for e in elig_eids])
    rand_c = np.array([float(meta[e]["obs_c"].mean()) for e in elig_eids])
    orac_u = np.array([float(np.sort(meta[e]["obs_u"])[-TOP_K:].mean()) for e in elig_eids])
    orac_r = np.array([float(meta[e]["obs_r"][np.argsort(-meta[e]["obs_u"])[:TOP_K]].mean()) for e in elig_eids])
    orac_prox = np.array([float((meta[e]["dist"][np.argsort(-meta[e]["obs_u"])[:TOP_K]] <= 10).mean()) for e in elig_eids])

    # 4. Zero-shot HepG2 evaluation (all 101 loci)
    zs_model = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()
    zs_model.load_state_dict(hepg2_init_sd, strict=True)
    zs_preds = predict_elements_batched(zs_model, data, all_eids, device)
    save_predictions_tsv(run_dir / "zero-shot-predictions.tsv.gz", zs_preds, data)
    zs_scored = score_arm_predictions(zs_preds, meta, all_eids)
    zs_s = zs_scored["summary"]
    print(
        f"[HepG2 zero-shot] U={zs_s['utility']['mean']:+.3f} "
        f"R={100*zs_s['restoration']['mean']:.1f}% C={zs_s['disturbance']['mean']:.3f} "
        f"I_rho={zs_s['interaction_spearman']['mean']:.3f} "
        f"(1-5bp={zs_s['distance_decay_i_rho']['1-5 bp']['mean']:.3f}, "
        f">50bp={zs_s['distance_decay_i_rho']['>50 bp']['mean']:.3f})",
        flush=True,
    )

    # 5. Stage A: Train & lock ALL 5 folds x 3 arms BEFORE any outer-test scoring
    lock_manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "folds": {}}
    val_preds_all = {policy: {arm: {} for arm in ARMS} for policy in ("utility", "activity")}
    training_records = {}

    for fold_idx in range(5):
        partition = split["folds"][fold_idx]
        lock_manifest["folds"][str(fold_idx)] = {}
        training_records[str(fold_idx)] = {}
        for arm in ARMS:
            locked, vp, trials = fit_fold_arm(data, partition, arm, fold_idx, device, hepg2_init_sd, run_dir)
            lock_manifest["folds"][str(fold_idx)][arm] = locked
            training_records[str(fold_idx)][arm] = trials
            for policy in ("utility", "activity"):
                val_preds_all[policy][arm][fold_idx] = vp[policy]

    write_json(run_dir / "pre-evaluation-checkpoints.json", lock_manifest)
    print("ALL 15 HepG2 FOLD x ARM CHECKPOINTS LOCKED BEFORE OUTER-TEST SCORING.", flush=True)

    # 6. Stage B: Score outer test for every locked checkpoint (both utility & activity selection)
    test_preds_all = {policy: {arm: {} for arm in ARMS} for policy in ("utility", "activity")}
    for policy in ("utility", "activity"):
        for arm in ARMS:
            for fold_idx in range(5):
                test_eids = split["folds"][fold_idx]["test"]
                ckpt_path = Path(lock_manifest["folds"][str(fold_idx)][arm][policy]["checkpoint"])
                m = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()
                m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
                tp = predict_elements_batched(m, data, test_eids, device)
                save_predictions_tsv(run_dir / f"fold-{fold_idx}/{arm}-{policy}-test-predictions.tsv.gz", tp, data)
                test_preds_all[policy][arm].update(tp)

    # 7. Evaluate fixed gamma=1, nested validation gamma, and nested validation abstention (slot)
    policy_reports = {}
    for policy in ("utility", "activity"):
        # Fixed gamma = 1
        fixed_scored = {arm: score_arm_predictions(test_preds_all[policy][arm], meta, all_eids) for arm in ARMS}
        fixed_vecs = {arm: fixed_scored[arm]["utility_vec"] for arm in ARMS}
        _, fixed_contrasts = paired_1seed_contrasts(fixed_vecs, groups_elig)

        # Additive filtering gain vs random on HepG2
        additive_filter = {
            arm: cluster_ci(fixed_scored[arm]["zero_i_utility_vec"] - rand_u, groups_elig)
            for arm in ARMS
        }

        # Nested validation gamma selection
        nested_gamma_by_arm = {}
        global_gamma_by_arm = {}
        nested_gamma_vecs = {}
        nested_gamma_summaries = {}
        nested_minus_fixed = {}
        for arm in ARMS:
            fold_gammas = {}
            pooled_g = {g: [] for g in GAMMA_GRID}
            for fold_idx in range(5):
                val_elig = [e for e in split["folds"][fold_idx]["validation"] if meta[e]["eligible"]]
                gmeans = {}
                for g in GAMMA_GRID:
                    vals = [
                        rank_and_score_locus(val_preds_all[policy][arm][fold_idx][e], meta[e]["meas"], g)["utility"]
                        for e in val_elig
                    ]
                    gmeans[g] = float(np.mean(vals))
                    pooled_g[g].extend(vals)
                fold_gammas[str(fold_idx)] = select_best_gamma(gmeans)
            global_gamma_by_arm[arm] = select_best_gamma({g: float(np.mean(vs)) for g, vs in pooled_g.items()})
            nested_gamma_by_arm[arm] = fold_gammas
            g_by_eid = {e: fold_gammas[str(meta[e]["fold"])] for e in all_eids}
            ns = score_arm_predictions(test_preds_all[policy][arm], meta, all_eids, gamma_by_eid=g_by_eid)
            nested_gamma_vecs[arm] = ns["utility_vec"]
            nested_gamma_summaries[arm] = ns["summary"]
            diff_ci = cluster_ci(ns["utility_vec"] - fixed_vecs[arm], groups_elig)
            nested_minus_fixed[arm] = equivalence_summary(diff_ci["mean"], diff_ci["ci95"][0], diff_ci["ci95"][1])
        _, nested_gamma_contrasts = paired_1seed_contrasts(nested_gamma_vecs, groups_elig)

        # Nested validation selective-editing abstention (slot(tau*)) on HepG2!
        abst_nested = {}
        abst_global = {}
        abst_nested_vecs = {}
        abst_global_vecs = {}
        for arm in ARMS:
            fold_taus = {}
            pooled_t = {t: [] for t in TAU_GRID}
            for fold_idx in range(5):
                val_elig = [e for e in split["folds"][fold_idx]["validation"] if meta[e]["eligible"]]
                tmeans = {}
                for tau in TAU_GRID:
                    vals = []
                    for e in val_elig:
                        arr = val_preds_all[policy][arm][fold_idx][e]
                        pu = pred_utility_vec(arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3])
                        md = meta[e]
                        vals.append(score_policy_locus(
                            pu, md["obs_u"], md["obs_r"], md["obs_c"], md["obs_gc"], md["dist"], "slot", tau
                        )["utility"])
                    tmeans[tau] = float(np.mean(vals))
                    pooled_t[tau].extend(vals)
                fold_taus[str(fold_idx)] = select_best_tau(tmeans)
            global_tau = select_best_tau({t: float(np.mean(vs)) for t, vs in pooled_t.items()})

            for mode, out_dict, vec_dict in (
                ("nested", abst_nested, abst_nested_vecs),
                ("global", abst_global, abst_global_vecs),
            ):
                u_l, cov_l, ed_l, cu_l, cr_l = [], [], [], [], []
                for e in elig_eids:
                    tau = fold_taus[str(meta[e]["fold"])] if mode == "nested" else global_tau
                    arr = test_preds_all[policy][arm][e]
                    pu = pred_utility_vec(arr[0, 0], arr[0, 1], arr[:, 2], arr[:, 3])
                    md = meta[e]
                    r = score_policy_locus(
                        pu, md["obs_u"], md["obs_r"], md["obs_c"], md["obs_gc"], md["dist"], "slot", tau
                    )
                    u_l.append(r["utility"])
                    cov_l.append(r["slot_cov"])
                    ed_l.append(r["locus_edited"])
                    if not np.isnan(r["cond_u"]):
                        cu_l.append(r["cond_u"])
                        cr_l.append(r["cond_r"])
                u_arr = np.array(u_l, dtype=np.float64)
                vec_dict[arm] = u_arr
                uci = cluster_ci(u_arr, groups_elig)
                gci = cluster_ci(u_arr - fixed_vecs[arm], groups_elig)
                out_dict[arm] = {
                    "selected_tau": fold_taus if mode == "nested" else (None if global_tau < -1e8 else float(global_tau)),
                    "utility_mean": uci["mean"],
                    "utility_ci95": uci["ci95"],
                    "beats_no_edit_95": bool(uci["ci95"][0] > 0.0),
                    "gain_vs_always_edit": gci["mean"],
                    "gain_vs_always_edit_ci95": gci["ci95"],
                    "slot_coverage": float(np.mean(cov_l)),
                    "per_slot_conditional_utility": float(uci["mean"] / np.mean(cov_l)) if np.mean(cov_l) > 0.0 else None,
                    "locus_edit_rate": float(np.mean(ed_l)),
                    "conditional_utility": float(np.mean(cu_l)) if cu_l else None,
                    "conditional_restoration": float(np.mean(cr_l)) if cr_l else None,
                }
        _, abst_nested_contrasts = paired_1seed_contrasts(abst_nested_vecs, groups_elig)
        _, abst_global_contrasts = paired_1seed_contrasts(abst_global_vecs, groups_elig)

        # Flipped vs same orientation breakdown (16 opposite-sign loci in HepG2 vs K562)
        orientation_split = {}
        for arm in ARMS:
            flip_u = [fixed_vecs[arm][elig_eids.index(e)] for e in flipped_elig]
            same_u = [fixed_vecs[arm][elig_eids.index(e)] for e in same_elig]
            orientation_split[arm] = {
                "flipped_vs_k562": cluster_ci(flip_u, [meta[e]["group"] for e in flipped_elig]),
                "same_as_k562": cluster_ci(same_u, [meta[e]["group"] for e in same_elig]),
            }

        policy_reports[policy] = {
            "fixed_gamma_1": {
                "arms": {a: fixed_scored[a]["summary"] for a in ARMS},
                "arm_contrasts": fixed_contrasts,
                "additive_filtering_gain_over_random": additive_filter,
                "orientation_split": orientation_split,
            },
            "nested_gamma": {
                "fold_selected_gamma": nested_gamma_by_arm,
                "global_locked_gamma": global_gamma_by_arm,
                "arms": nested_gamma_summaries,
                "arm_contrasts": nested_gamma_contrasts,
                "nested_minus_fixed_by_arm": nested_minus_fixed,
            },
            "selective_abstention_slot": {
                "nested_outer_test": {"arms": abst_nested, "arm_contrasts": abst_nested_contrasts},
                "global_locked_outer_test": {"arms": abst_global, "arm_contrasts": abst_global_contrasts},
            },
        }

    # Include zero-shot vs fine-tuned activity contrast
    ft_act_minus_zs = cluster_ci(
        score_arm_predictions(test_preds_all["utility"]["activity"], meta, all_eids)["utility_vec"]
        - zs_scored["utility_vec"],
        groups_elig,
    )

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds_total": time.monotonic() - t_total,
        "protocol": {
            "cell_type": "HEPG2",
            "multitask_checkpoint": str(mt_path),
            "multitask_checkpoint_sha256": mt_sha,
            "extracted_hepg2_checkpoint_sha256": init_sha,
            "extracted_branch_index": 1,
            "extracted_branch_max_abs_diff": max_diff,
            "arms": list(ARMS),
            "seed": SEED,
            "folds": 5,
            "lrs": list(LRS),
            "sweeps": SWEEPS,
            "weight_decay": WEIGHT_DECAY,
            "dropout_scale": 0.0,
            "orientation_policy": "rc_mean",
            "aware_weights": list(AWARE_WEIGHTS),
            "temperature": TEMPERATURE,
            "equivalence_margin": EQUIVALENCE_MARGIN,
            "oriented_elements": len(all_eids),
            "eligible_loci": len(elig_eids),
            "flipped_orientation_total": len(flipped_set),
            "flipped_orientation_eligible": len(flipped_elig),
        },
        "references": {
            "random": {
                "utility": cluster_ci(rand_u, groups_elig),
                "restoration": cluster_ci(rand_r, groups_elig),
                "disturbance": cluster_ci(rand_c, groups_elig),
            },
            "oracle": {
                "utility": cluster_ci(orac_u, groups_elig),
                "restoration": cluster_ci(orac_r, groups_elig),
                "proximal_top5_fraction": cluster_ci(orac_prox, groups_elig),
            },
        },
        "zero_shot": zs_scored["summary"],
        "finetuned_activity_minus_zero_shot": ft_act_minus_zs,
        "selection_policies": policy_reports,
        "training_summary": training_records,
    }
    write_json(out_dir / "hepg2-v2-replication.json", payload)

    print("\n=== HEPG2 CLEAN MALINOIS V2 REPLICATION SUMMARY (65 ELIGIBLE LOCI, UTILITY-SELECTED) ===")
    fg = policy_reports["utility"]["fixed_gamma_1"]
    print(f"  Random={rand_u.mean():+.3f}  Oracle={orac_u.mean():+.3f}  Zero-shot={zs_s['utility']['mean']:+.3f}")
    for a in ARMS:
        s = fg["arms"][a]
        ab = policy_reports["utility"]["selective_abstention_slot"]["global_locked_outer_test"]["arms"][a]
        abn = policy_reports["utility"]["selective_abstention_slot"]["nested_outer_test"]["arms"][a]
        print(
            f"  {a:16s} | U={s['utility']['mean']:+.3f} [{s['utility']['ci95'][0]:+.3f},{s['utility']['ci95'][1]:+.3f}] "
            f"R={100*s['restoration']['mean']:4.1f}% C={s['disturbance']['mean']:.3f} "
            f"I_rho={s['interaction_spearman']['mean']:.3f} (1-5bp={s['distance_decay_i_rho']['1-5 bp']['mean']:.3f}, >50bp={s['distance_decay_i_rho']['>50 bp']['mean']:.3f}) | "
            f"Zero-I={s['zero_interaction_utility']['mean']:+.3f} (+epist={s['epistasis_gain_over_zero_i']['mean']:+.3f}) | "
            f"Abst(nested)={abn['utility_mean']:+.3f} (cov={100*abn['slot_coverage']:.1f}%) "
            f"Abst(global tau={ab['selected_tau']})={ab['utility_mean']:+.3f} [{ab['utility_ci95'][0]:+.3f},{ab['utility_ci95'][1]:+.3f}]"
        )
    print("  Equivalence contrasts (fixed gamma=1):")
    for k, c in fg["arm_contrasts"].items():
        print(f"    {k}: {c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] equiv={c['equivalent_within_margin']}")
    print(f"Total wall time: {time.monotonic() - t_total:.1f}s")


def main():
    root = Path(__file__).resolve().parents[1]
    cache = Path.home() / "Library/Caches/coms-w4762-rescue"
    out_dir = root / "results/abstention-and-hepg2-2026-12-06"
    run(root, cache, out_dir)


if __name__ == "__main__":
    main()
