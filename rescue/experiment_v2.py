"""End-to-end orchestrator for Clean Malinois v2 advisor-aligned final study.

Stages:
1. ``audit-encoder``: Compare clean 3-cell Malinois v2 vs old epoch-08.pt on parameter norms,
   train()/eval() Jensen shift, upstream chr 7/13 R^2, and zero-shot K562 101-locus diagnostics.
2. ``dev-loss-study``: Strictly development-only (folds 0 & 1 train/val; ZERO outer-test or
   reserved evaluation) 4-arm comparison of ``activity``, ``aware``, ``aware_invvar`` (true
   inverse-variance weighting), and ``aware_resolved15`` (interaction & preference supervised
   only on the ~15.3% statistically resolved quartets), plus learning-rate calibration, to select
   which signal-filtered arm is promoted into the full 5-fold 3-arm comparison.
3. ``run``: Full locked 5-fold x 3-seed 3-arm comparison (``activity``, ``aware``, promoted arm):
   - Trains all 15 blocks with ``--train-only``, saving locked checkpoints + validation predictions.
   - Seals ``pre-evaluation-checkpoints.json`` before ANY outer-test inference.
   - Scores outer test, runs ``rescue.audit_results`` / ``utility_report`` / ``policy_audit``
     (on activity vs aware), runs Component 1 (nested validation gamma selection + +/-0.10 log2FC
     equivalence tests across all 3 arms), and runs Component 2 (single locked evaluation on the
     14 reserved multi-background elements, same-background + transport, +/-0.10 equivalence).
   - Archives the compact verifiable bundle into ``results/clean-encoder-v2-2026-12-05/``.
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import NormalDist
import subprocess
import sys
import time

import numpy as np
import torch

from .aggregate import aggregate_seeds
from .audit_results import audit as independent_audit
from .audit_results import diagnostic, quantities
from .nested_gamma_and_reserved import (
    EQUIVALENCE_MARGIN,
    run_nested_gamma,
    run_reserved_evaluation,
)
from .objective_v3 import VALID_ARMS
from .pilot import load_fold, nominate_element
from .policy_audit import run as run_policy_audit
from .prepare import digest
from .siraj import ARCHIVE_MD5
from .transfer_v3 import build_model, evaluate_run
from .utility_report import report as run_utility_report

SEEDS = (4762, 4763, 4764)
BLOCKS = tuple((seed, fold) for seed in SEEDS for fold in range(5))


def sha(path):
    return digest(path, "sha256")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj, overwrite=False):
    mode = "w" if overwrite else "x"
    with Path(path).open(mode) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


@torch.inference_mode()
def k562_jensen_and_norms(model, probe_codes, device, draws=16):
    x = probe_codes.to(device)
    x_mut = x.clone()
    x_mut[:, 100] = (x_mut[:, 100] + 1) % 4
    model = model.to(device)
    model.eval()
    e_base = model(x, reverse=False)
    e_mut = model(x_mut, reverse=False)
    e_delta = e_mut - e_base

    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    paired = torch.stack((x, x_mut), dim=1)
    torch.manual_seed(20261205)
    tb, td = [], []
    for _ in range(draws):
        out = model(paired)
        tb.append(out[:, 0])
        td.append(out[:, 1] - out[:, 0])
    t_base_mean = torch.stack(tb).mean(dim=0)
    t_delta_mean = torch.stack(td).mean(dim=0)
    eval_rms = float(e_delta.square().mean().sqrt())
    train_rms = float(t_delta_mean.square().mean().sqrt())
    sd = model.state_dict()
    norms = {
        "encoder4_weight_norm": float(sd["encoder.4.weight"].float().norm()),
        "lin1_weight_norm": float(sd["activity.0.weight"].float().norm()),
        "lin1_bn_running_var_mean": float(sd["activity.1.running_var"].float().mean()),
        "branch1_weight_norm": float(sd["activity.4.weight"].float().norm()),
        "branch2_weight_norm": float(sd["activity.7.weight"].float().norm()),
        "output_weight_norm": float(sd["activity.11.weight"].float().norm()),
    }
    jensen = {
        "eval_mean": float(e_base.mean()),
        "train_dropout_mean": float(t_base_mean.mean()),
        "mean_jensen_shift": float((t_base_mean - e_base).mean()),
        "rms_jensen_shift": float((t_base_mean - e_base).square().mean().sqrt()),
        "eval_1bp_delta_rms": eval_rms,
        "train_expected_1bp_delta_rms": train_rms,
        "expected_contrast_rms_ratio": train_rms / max(eval_rms, 1e-8),
    }
    return norms, jensen


@torch.inference_mode()
def evaluate_zero_shot_all_folds(checkpoint_path, quartets_path, split_path, device, orientation_policy="rc_mean"):
    split = read_json(split_path)
    data, _ = load_fold(quartets_path, split, 0)
    model = build_model(dropout_scale=0.0, orientation_policy=orientation_policy).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()

    elements = sorted(data)
    per_elem = {}
    all_u, all_r, all_d, all_gc, all_groups = [], [], [], [], []
    for e in elements:
        item = data[e]
        pred, _, top = nominate_element(model, item.parents, item.mutants, device)
        p_np = pred.numpy()
        y_np = item.measured.numpy()
        se_np = item.errors.numpy()
        pq, yq = quantities(p_np), quantities(y_np)
        rec = {name: diagnostic(yq[name], pq[name]) for name in yq}
        gap = float(y_np[0, 0] - y_np[0, 1])
        pgap = float(p_np[0, 0] - p_np[0, 1])
        eligible = bool(gap >= 0.25 and gap > NormalDist().inv_cdf(0.975) * float(se_np[0, :2].sum()))
        rec["parent_gap"] = {
            "predicted": pgap,
            "measured": gap,
            "mae": abs(pgap - gap),
            "sign_agreement": float(pgap * gap > 0),
        }
        rec["eligible"] = eligible
        if eligible:
            top_ix = top.numpy()
            closure = gap - np.abs(y_np[top_ix, 3] - y_np[0, 0])
            disturbance = np.abs(y_np[top_ix, 2] - y_np[0, 0])
            u = float((closure - disturbance).mean())
            r = float(closure.mean() / gap)
            d = float(disturbance.mean())
            gc = float(closure.mean())
            rec["top5"] = {"utility": u, "restoration": r, "disturbance": d, "gap_closure": gc}
            all_u.append(u)
            all_r.append(r)
            all_d.append(d)
            all_gc.append(gc)
            all_groups.append(split["groups"][e])
        per_elem[e] = rec

    def cluster_ci(vals, groups):
        grouped = defaultdict(list)
        for v, g in zip(vals, groups):
            grouped[g].append(v)
        sums = np.array([sum(v) for v in grouped.values()])
        sizes = np.array([len(v) for v in grouped.values()])
        idx = np.random.default_rng(89173).integers(len(sums), size=(20000, len(sums)))
        boot = sums[idx].sum(1) / sizes[idx].sum(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return {"mean": float(np.mean(vals)), "locus_ci95": [float(lo), float(hi)], "elements": len(vals), "groups": len(grouped)}

    macro = {}
    for qname in ("activity", "high_effect", "low_effect", "interaction", "utility"):
        macro[qname] = {}
        for stat in ("mae", "r2", "spearman", "predicted_sd", "measured_sd"):
            vals = [per_elem[e][qname][stat] for e in elements if per_elem[e][qname][stat] is not None]
            macro[qname][stat] = float(np.mean(vals)) if vals else None
    macro["parent_gap"] = {
        "mean_predicted": float(np.mean([per_elem[e]["parent_gap"]["predicted"] for e in elements])),
        "mean_measured": float(np.mean([per_elem[e]["parent_gap"]["measured"] for e in elements])),
        "mae": float(np.mean([per_elem[e]["parent_gap"]["mae"] for e in elements])),
        "sign_agreement": float(np.mean([per_elem[e]["parent_gap"]["sign_agreement"] for e in elements])),
        "compression_ratio": float(
            np.mean([per_elem[e]["parent_gap"]["measured"] for e in elements])
            / max(abs(np.mean([per_elem[e]["parent_gap"]["predicted"] for e in elements])), 1e-8)
        ),
    }
    macro["top5_eligible"] = {
        "utility": cluster_ci(all_u, all_groups),
        "restoration": cluster_ci(all_r, all_groups),
        "disturbance": cluster_ci(all_d, all_groups),
        "gap_closure": cluster_ci(all_gc, all_groups),
    }
    return {"checkpoint": str(checkpoint_path), "checkpoint_sha256": sha(checkpoint_path),
            "orientation_policy": orientation_policy, "macro": macro, "per_element": per_elem}


def cmd_audit_encoder(args):
    device = torch.device(args.device)
    pre = read_json(args.pretraining / "results.json")
    v2_ckpt = args.pretraining / pre["selected_checkpoint"]
    v1_ckpt = args.old_pretraining / "epoch-08.pt"

    with np.load(args.upstream_dataset) as d:
        va = d["partition"] == 1
        probe = torch.from_numpy(d["codes"][va][:128])

    comparison = {"created_utc": datetime.now(timezone.utc).isoformat(), "v2_pretraining_validation": pre["selected_validation"]}
    checkpoints = [("clean_v2", v2_ckpt, "rc_mean"), ("old_v1_epoch08", v1_ckpt, "forward"), ("old_v1_epoch08_rc", v1_ckpt, "rc_mean")]

    from .malinois import MalinoisK562
    for label, ckpt, orient in checkpoints:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = MalinoisK562(profile="published")
        model.load_state_dict(state)
        norms, jensen = k562_jensen_and_norms(model, probe, device, draws=16)
        zs = evaluate_zero_shot_all_folds(ckpt, args.quartets, args.split, device, orientation_policy=orient)
        comparison[label] = {
            "checkpoint": str(ckpt),
            "parameter_norms": norms,
            "jensen_diagnostic": jensen,
            "zero_shot_k562_101_loci": zs["macro"],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, comparison, overwrite=True)
    for k in ("clean_v2", "old_v1_epoch08", "old_v1_epoch08_rc"):
        blk = comparison[k]
        zs = blk["zero_shot_k562_101_loci"]
        print(
            f"{k:18s}: lin1_norm={blk['parameter_norms']['lin1_weight_norm']:6.2f} "
            f"jensen={blk['jensen_diagnostic']['mean_jensen_shift']:+.4f} "
            f"act_mae={zs['activity']['mae']:.4f} "
            f"hi_rho={zs['high_effect']['spearman']:.4f} "
            f"lo_rho={zs['low_effect']['spearman']:.4f} "
            f"i_rho={zs['interaction']['spearman']:.4f} "
            f"gap={zs['parent_gap']['mean_predicted']:.3f}/{zs['parent_gap']['mean_measured']:.3f} "
            f"top5_u={zs['top5_eligible']['utility']['mean']:+.4f}",
            flush=True,
        )


def cmd_dev_loss_study(args):
    """Run strictly development-only (folds 0 & 1 train/val; ZERO outer-test scoring) 4-arm loss comparison."""
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    quartets = args.cache.resolve() / "dense-quartets.tsv.gz"
    split_path = args.split.resolve()
    pretraining = args.pretraining.resolve()
    arms = list(VALID_ARMS)

    summary_rows = []
    per_arm_val = {arm: defaultdict(list) for arm in arms}
    for fold in args.folds:
        folder = work / f"dev-seed-{args.seed}-fold-{fold}"
        if not (folder / "training.json").exists():
            if folder.exists():
                shutil.rmtree(folder)
            t0 = time.monotonic()
            log_path = work / f"dev-fold-{fold}.log"
            cmd = [
                sys.executable, "-B", "-m", "rescue.transfer_v3",
                str(quartets), str(split_path), str(pretraining), str(folder),
                "--fold", str(fold), "--seed", str(args.seed),
                "--arms", *arms,
                "--sweeps", str(args.sweeps),
                "--lrs", *[str(x) for x in args.lrs],
                "--dropout-scale", str(args.dropout_scale),
                "--orientation-policy", str(args.orientation_policy),
                "--device", str(args.device),
                "--train-only",
            ]
            print(f"[DEV-LOSS] fold={fold} arms={arms} lrs={args.lrs}...", flush=True)
            with log_path.open("w") as lf:
                subprocess.run(cmd, cwd=str(args.project), stdout=lf, stderr=subprocess.STDOUT, check=True)
            print(f"[DEV-LOSS] fold={fold} done in {time.monotonic() - t0:.1f}s", flush=True)
        tr = read_json(folder / "training.json")
        for arm in arms:
            for sel in ("activity", "utility"):
                s = tr[arm]["selection"][sel]
                m = s["selected_validation"]["macro"]
                summary_rows.append({
                    "fold": fold,
                    "arm": arm,
                    "selection": sel,
                    "lr": s["learning_rate"],
                    "step": s["selected_step"],
                    "activity_loss": m["activity_loss"],
                    "activity_mae": m["activity_mae"],
                    "high_effect_spearman": m["high_effect_spearman"],
                    "low_effect_spearman": m["low_effect_spearman"],
                    "interaction_spearman": m["interaction_spearman"],
                    "top5_utility": m["top5_utility"],
                    "top5_restoration": m["top5_restoration"],
                    "top5_disturbance": m["top5_disturbance"],
                })
                if sel == "activity":
                    for k in ("activity_loss", "interaction_spearman", "top5_utility", "top5_restoration", "top5_disturbance"):
                        per_arm_val[arm][k].append(m[k])

    macro_by_arm = {
        arm: {k: float(np.mean(vs)) for k, vs in d.items()}
        for arm, d in per_arm_val.items()
    }
    # Promote whichever of (aware_invvar, aware_resolved15) has higher mean validation top5_utility
    # (tie-broken by higher interaction_spearman) under activity-selected checkpoints!
    candidates = ("aware_invvar", "aware_resolved15")
    promoted = max(
        candidates,
        key=lambda a: (macro_by_arm[a]["top5_utility"], macro_by_arm[a]["interaction_spearman"]),
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "folds": list(args.folds),
        "seed": args.seed,
        "sweeps": args.sweeps,
        "lrs": list(args.lrs),
        "outer_test_evaluated": False,
        "reserved_evaluated": False,
        "per_fold_selection": summary_rows,
        "macro_activity_selected_validation": macro_by_arm,
        "promoted_signal_filtered_arm": promoted,
    }
    write_json(work / "dev-loss-study.json", report, overwrite=True)
    print("=== DEV LOSS STUDY (validation only, activity-selected) ===")
    for arm in arms:
        m = macro_by_arm[arm]
        print(
            f"  {arm:18s}: act_loss={m['activity_loss']:.4f} i_rho={m['interaction_spearman']:.4f} "
            f"top5_u={m['top5_utility']:+.4f} rest={m['top5_restoration']:+.4f} dist={m['top5_disturbance']:.4f}",
            flush=True,
        )
    print(f"PROMOTED 3rd ARM: {promoted}", flush=True)


def cmd_run(args):
    """Run full locked 5-fold x 3-seed comparison + Component 1 (nested gamma) + Component 2 (14 reserved once)."""
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cache = args.cache.resolve()
    quartets = cache / "dense-quartets.tsv.gz"
    raw_archive = cache / "data_satmut.zip"
    split_path = args.split.resolve()
    split = read_json(split_path)
    pretraining = args.pretraining.resolve()
    upstream = read_json(pretraining / "results.json")
    if not upstream["competence_gate_pass"]:
        raise ValueError("Pretraining v2 competence gate failed")
    initializer = pretraining / upstream["selected_checkpoint"]
    assert sha(initializer) == upstream["checkpoint_sha256"]
    assert sha(quartets) == split["quartets_sha256"]
    assert digest(raw_archive) == ARCHIVE_MD5

    arms = list(args.arms)
    ckpts = tuple(f"{arm}-{sel}.pt" for arm in arms for sel in ("activity", "utility"))
    val_preds = tuple(f"{arm}-{sel}-val-predictions.tsv.gz" for arm in arms for sel in ("activity", "utility"))
    lock_files = ("settings.json", "training.json", "training.log", *ckpts, *val_preds)

    protocol_path = work / "protocol.json"
    if not protocol_path.exists():
        protocol = {
            "comparison": "K562 Clean Malinois v2 (3-cell multi-task) 3-arm comparison + nested gamma + 14 reserved",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "cache": str(cache),
            "raw_archive_md5": ARCHIVE_MD5,
            "split_sha256": sha(split_path),
            "quartets_sha256": split["quartets_sha256"],
            "pretraining_directory": str(pretraining),
            "initializer_checkpoint": str(initializer),
            "initializer_sha256": upstream["checkpoint_sha256"],
            "upstream_dataset_sha256": upstream["protocol"]["dataset_sha256"],
            "arms": arms,
            "folds": list(range(5)),
            "seeds": list(SEEDS),
            "sweeps": args.sweeps,
            "lrs": list(args.lrs),
            "weight_decay": args.weight_decay,
            "dropout_scale": args.dropout_scale,
            "orientation_policy": args.orientation_policy,
            "aware_weights": list(args.aware_weights),
            "temperature": args.temperature,
            "invvar_tau": args.tau,
            "equivalence_margin": EQUIVALENCE_MARGIN,
            "primary_selection": "utility",
            "sensitivity_selection": "activity",
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": str(torch.__version__),
                "device": args.device,
            },
        }
        write_json(protocol_path, protocol)
    protocol = read_json(protocol_path)
    arms = list(protocol["arms"])

    # Stage 1: Train all 15 blocks with --train-only & lock all checkpoints + validation predictions
    fit_root = work / "fits"
    fit_root.mkdir(exist_ok=True)
    locked = {}
    for seed, fold in BLOCKS:
        bname = f"seed-{seed}-fold-{fold}"
        folder = fit_root / bname
        lock_file = folder / "fit-lock.json"
        if not lock_file.exists():
            if folder.exists():
                shutil.rmtree(folder)
            t0 = time.monotonic()
            log_path = work / f"train-{bname}.log"
            cmd = [
                sys.executable, "-B", "-m", "rescue.transfer_v3",
                str(quartets), str(split_path), str(pretraining), str(folder),
                "--fold", str(fold), "--seed", str(seed),
                "--arms", *arms,
                "--sweeps", str(protocol["sweeps"]),
                "--lrs", *[str(x) for x in protocol["lrs"]],
                "--weight-decay", str(protocol["weight_decay"]),
                "--dropout-scale", str(protocol["dropout_scale"]),
                "--orientation-policy", str(protocol["orientation_policy"]),
                "--aware-weights", *[str(x) for x in protocol["aware_weights"]],
                "--temperature", str(protocol["temperature"]),
                "--tau", str(protocol["invvar_tau"]),
                "--device", str(args.device),
                "--train-only",
            ]
            print(f"[TRAIN] starting {bname} arms={arms}...", flush=True)
            with log_path.open("w") as lf:
                subprocess.run(cmd, cwd=str(args.project), stdout=lf, stderr=subprocess.STDOUT, check=True)
            shutil.copy2(log_path, folder / "training.log")
            files_sha = {n: sha(folder / n) for n in lock_files}
            write_json(lock_file, {"utc": datetime.now(timezone.utc).isoformat(), "files": files_sha})
            print(f"[TRAIN] finished {bname} in {time.monotonic() - t0:.1f}s", flush=True)
        fl = read_json(lock_file)
        for n, h in fl["files"].items():
            assert sha(folder / n) == h, (bname, n)
        locked[bname] = fl["files"]

    pre_eval_path = work / "pre-evaluation-checkpoints.json"
    if not pre_eval_path.exists():
        write_json(pre_eval_path, {
            "locked_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": sha(protocol_path),
            "blocks": len(locked),
            "arms": arms,
            "checkpoints": len(locked) * len(arms) * 2,
            "files": locked,
        })
        print(f"[LOCKED] All {len(locked)} blocks ({len(locked) * len(arms) * 2} checkpoints) locked before outer scoring.", flush=True)

    # Stage 2: Outer-test evaluation (utility-selected primary at root; activity-selected sensitivity in activity-selection/)
    scored = work / "evaluated"
    scored.mkdir(exist_ok=True)
    act_sel = scored / "activity-selection"
    act_sel.mkdir(exist_ok=True)
    for name in ("protocol.json", "pre-evaluation-checkpoints.json"):
        if not (scored / name).exists():
            shutil.copy2(work / name, scored / name)

    device = torch.device(args.device)
    data, _ = load_fold(quartets, split, 0)
    for seed, fold in BLOCKS:
        bname = f"seed-{seed}-fold-{fold}"
        dst = scored / bname
        if not (dst / "results.json").exists():
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir()
            for n in (*lock_files, "fit-lock.json"):
                os.link(fit_root / bname / n, dst / n)
            evaluate_run(dst, data, split["folds"][fold], split, device)
        link = act_sel / bname
        if not link.exists() and not link.is_symlink():
            link.symlink_to(Path("..") / bname / "activity-selection", target_is_directory=True)

    # Stage 3: Independent raw-archive audits (activity vs aware) + Component 1 (nested gamma across ALL arms)
    block_dirs = [f"seed-{s}-fold-{f}" for s, f in BLOCKS]
    for label, root, sel in (("utility_selection", scored, "utility"), ("activity_selection", act_sel, "activity")):
        if not (root / "results.json").exists():
            write_json(root / "results.json", aggregate_seeds(split_path, [root / b for b in block_dirs], list(SEEDS)))
        if not (root / "independent-audit.json").exists():
            ind = independent_audit(raw_archive, quartets, split_path, root)
            assert ind["checks"]["prediction_rows_checked"] == 361602
            assert ind["checks"]["maximum_saved_metric_discrepancy"] < 5e-6
            write_json(root / "independent-audit.json", ind)
        if not (root / "utility-report.json").exists():
            write_json(root / "utility-report.json", run_utility_report(root, split_path))
        if not (root / "policy-audit.json").exists():
            write_json(root / "policy-audit.json", run_policy_audit(raw_archive, quartets, split_path, root))

    # Component 1: Nested validation gamma selection + +/-0.10 equivalence tests across ALL 3 arms!
    comp1_dir = scored / "nested-gamma"
    comp1_util = run_nested_gamma(scored, raw_archive, quartets, split_path, comp1_dir, selection="utility", arms=arms)
    comp1_act = run_nested_gamma(scored, raw_archive, quartets, split_path, comp1_dir, selection="activity", arms=arms)

    # Zero-shot outer audit
    if not (scored / "zero-shot-outer-audit.json").exists():
        write_json(scored / "zero-shot-outer-audit.json", evaluate_zero_shot_all_folds(
            initializer, quartets, split_path, device, orientation_policy=protocol["orientation_policy"],
        ))

    # Stage 4: Component 2 — Single locked evaluation on the 14 reserved multi-background elements!
    reserved_out = scored / "reserved-confirmation"
    if not (reserved_out / "reserved-results.json").exists():
        res_bundle = args.project.resolve() / "results/k562-replicate-and-transfer-2026-11-29"
        run_reserved_evaluation(
            scored,
            raw_archive,
            res_bundle,
            comp1_dir / "nested-gamma-utility-lock.json",
            reserved_out,
            selection="utility",
            zero_shot_ckpt=initializer,
            device=args.device,
            margin=EQUIVALENCE_MARGIN,
        )

    # Archive compact verifiable bundle into results/clean-encoder-v2-2026-12-05/
    if args.archive_dest:
        dest = args.archive_dest.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("protocol.json", "pre-evaluation-checkpoints.json", "results.json",
                     "independent-audit.json", "utility-report.json", "policy-audit.json",
                     "zero-shot-outer-audit.json"):
            shutil.copy2(scored / name, dest / name)
        for subname in ("activity-selection", "nested-gamma", "reserved-confirmation"):
            sd = dest / subname
            sd.mkdir(exist_ok=True)
            for p in (scored / subname).glob("*.json"):
                shutil.copy2(p, sd / p.name)
        pre_dest = dest / "pretraining"
        pre_dest.mkdir(exist_ok=True)
        for name in ("results.json", "history.jsonl"):
            if (pretraining / name).exists():
                shutil.copy2(pretraining / name, pre_dest / name)
        # Copy per-block predictions & locks (keeping heavy .pt checkpoints in cache)
        for bname in block_dirs:
            bdest = dest / bname
            bdest.mkdir(exist_ok=True)
            for fn in ("settings.json", "fit-lock.json", "results.json", *[f"{a}-predictions.tsv.gz" for a in arms]):
                shutil.copy2(scored / bname / fn, bdest / fn)
        print(f"[ARCHIVED] Compact verified bundle written to {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit-encoder")
    p_aud.add_argument("--pretraining", type=Path, required=True)
    p_aud.add_argument("--old-pretraining", type=Path, required=True)
    p_aud.add_argument("--upstream-dataset", type=Path, required=True)
    p_aud.add_argument("--quartets", type=Path, required=True)
    p_aud.add_argument("--split", type=Path, required=True)
    p_aud.add_argument("--output", type=Path, required=True)
    p_aud.add_argument("--device", default="mps")

    p_dev = sub.add_parser("dev-loss-study")
    p_dev.add_argument("--cache", type=Path, required=True)
    p_dev.add_argument("--split", type=Path, required=True)
    p_dev.add_argument("--pretraining", type=Path, required=True)
    p_dev.add_argument("--work", type=Path, required=True)
    p_dev.add_argument("--project", type=Path, required=True)
    p_dev.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    p_dev.add_argument("--seed", type=int, default=4762)
    p_dev.add_argument("--sweeps", type=int, default=2)
    p_dev.add_argument("--lrs", type=float, nargs="+", default=[3e-5, 1e-4])
    p_dev.add_argument("--dropout-scale", type=float, default=0.0)
    p_dev.add_argument("--orientation-policy", default="rc_mean")
    p_dev.add_argument("--device", default="mps")

    p_run = sub.add_parser("run")
    p_run.add_argument("--cache", type=Path, required=True)
    p_run.add_argument("--split", type=Path, required=True)
    p_run.add_argument("--pretraining", type=Path, required=True)
    p_run.add_argument("--work", type=Path, required=True)
    p_run.add_argument("--project", type=Path, required=True)
    p_run.add_argument("--archive-dest", type=Path, default=None)
    p_run.add_argument("--arms", nargs="+", choices=VALID_ARMS, required=True)
    p_run.add_argument("--sweeps", type=int, default=2)
    p_run.add_argument("--lrs", type=float, nargs="+", default=[3e-5, 1e-4])
    p_run.add_argument("--weight-decay", type=float, default=0.01)
    p_run.add_argument("--dropout-scale", type=float, default=0.0)
    p_run.add_argument("--orientation-policy", default="rc_mean")
    p_run.add_argument("--aware-weights", type=float, nargs=3, default=[0.5, 0.5, 0.25])
    p_run.add_argument("--temperature", type=float, default=0.5)
    p_run.add_argument("--tau", type=float, default=0.05)
    p_run.add_argument("--device", default="mps")

    args = parser.parse_args()
    if args.cmd == "audit-encoder":
        cmd_audit_encoder(args)
    elif args.cmd == "dev-loss-study":
        cmd_dev_loss_study(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
