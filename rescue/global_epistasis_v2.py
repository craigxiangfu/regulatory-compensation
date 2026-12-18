"""T2: Upstream-data-matched global-epistasis and frozen-feature linear-probe baselines.

Evaluates two strictly out-of-sample (5-fold locus-grouped CV on dense K562) baselines
sharing the exact same 608,234-sequence decontaminated Malinois v2 encoder (k562-epoch-26.pt):
1. ``v2_global_epistasis_iso`` and ``v2_global_epistasis_sig``:
   Applies a strictly monotone global-epistasis nonlinearity g(phi) fitted ONLY on each fold's
   training loci to clean v2's strictly additive (background-averaged) latent edit effects
   phi_add(x_Hm) = phi_H + dbar, phi_add(x_Lm) = phi_L + dbar. This captures nonspecific
   saturation/threshold epistasis while strictly forbidding specific local motif epistasis.
2. ``v2_frozen_ridge_probe``:
   Fits an L2-regularized linear readout on frozen clean v2 penultimate 140-D embeddings
   (averaged over forward + reverse-complement orientations, alpha chosen on validation),
   measuring how much end-to-end fine-tuning adds beyond frozen representation transfer.

Never touches the 14 reserved elements.
"""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from .audit_results import correlation
from .malinois import encode_inserts
from .mechanistic_v2 import (
    cluster_ci,
    load_dense_data,
    load_dense_v2_predictions,
    read_json,
    uniform_tie_top_k_mean,
    write_json,
)
from .transfer_v3 import build_model


def fit_pava_isotonic(x, y):
    """Exact Pool Adjacent Violators Algorithm (non-decreasing isotonic regression) in pure NumPy."""
    order = np.argsort(x, kind="mergesort")
    xs = np.asarray(x, dtype=np.float64)[order]
    ys = np.asarray(y, dtype=np.float64)[order]
    # Merge identical x values first
    uniq_x, inv, counts = np.unique(xs, return_inverse=True, return_counts=True)
    sum_y = np.bincount(inv, weights=ys)
    # Stack of blocks: [sum_y, count, min_x, max_x]
    blocks = []
    for ux, sy, c in zip(uniq_x, sum_y, counts):
        blocks.append([float(sy), float(c), float(ux), float(ux)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    # Build piecewise-linear knot interpolation through block centers (monotone, smooth ties)
    knots_x = np.array([0.5 * (b[2] + b[3]) for b in blocks], dtype=np.float64)
    knots_y = np.array([b[0] / b[1] for b in blocks], dtype=np.float64)
    return knots_x, knots_y


def eval_pava_isotonic(knots_x, knots_y, x):
    return np.interp(x, knots_x, knots_y)


def fit_smooth_monotone_global_epistasis(x_train, y_train, x_val, y_val, device):
    """Fit Otwinowski-style smooth monotone global epistasis g(phi) = a + b*phi + sum_k w_k * tanh(s_k*(phi - c_k))
    with positive weights (b >= 0, w_k >= 0, s_k > 0) so g'(phi) > 0 strictly everywhere."""
    xt = torch.tensor(x_train, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.float32, device=device)
    xv = torch.tensor(x_val, dtype=torch.float32, device=device)
    yv = torch.tensor(y_val, dtype=torch.float32, device=device)

    K = 8
    qs = np.quantile(x_train, np.linspace(0.05, 0.95, K)).astype(np.float32)

    best_loss = float("inf")
    best_params = None
    for l2 in (1e-4, 1e-3, 1e-2):
        torch.manual_seed(4762)
        a = torch.nn.Parameter(torch.zeros(1, device=device))
        log_b = torch.nn.Parameter(torch.zeros(1, device=device))
        log_w = torch.nn.Parameter(torch.full((K,), -2.0, device=device))
        log_s = torch.nn.Parameter(torch.zeros(K, device=device))
        c = torch.nn.Parameter(torch.tensor(qs, device=device))
        opt = torch.optim.Adam([a, log_b, log_w, log_s, c], lr=0.05)

        def forward_g(z):
            b = torch.nn.functional.softplus(log_b)
            w = torch.nn.functional.softplus(log_w)
            s = torch.nn.functional.softplus(log_s) + 0.1
            return a + b * z + (w[None, :] * torch.tanh(s[None, :] * (z[:, None] - c[None, :]))).sum(dim=1)

        for _ in range(400):
            pred = forward_g(xt)
            loss = torch.nn.functional.smooth_l1_loss(pred, yt, beta=0.5) + l2 * (log_w.exp().square().sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.inference_mode():
            vloss = float(torch.nn.functional.smooth_l1_loss(forward_g(xv), yv, beta=0.5).item())
        if vloss < best_loss:
            best_loss = vloss
            best_params = (
                float(a.detach().cpu()),
                float(torch.nn.functional.softplus(log_b).detach().cpu()),
                torch.nn.functional.softplus(log_w).detach().cpu().numpy().astype(np.float64),
                (torch.nn.functional.softplus(log_s) + 0.1).detach().cpu().numpy().astype(np.float64),
                c.detach().cpu().numpy().astype(np.float64),
            )
    return best_params


def eval_smooth_global_epistasis(params, x):
    a, b, w, s, c = params
    x = np.asarray(x, dtype=np.float64)
    return a + b * x + (w[None, :] * np.tanh(s[None, :] * (x[:, None] - c[None, :]))).sum(axis=1)


@torch.inference_mode()
def extract_v2_embeddings_and_preds(ckpt_path, elements, device):
    """Extract frozen clean v2 RC-mean scalar predictions AND 140-D penultimate embeddings."""
    model = build_model(dropout_scale=0.0, orientation_policy="rc_mean").to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)

    seqs = []
    for ed in elements.values():
        seqs.append(ed["high_seq"])
        seqs.append(ed["low_seq"])
        seqs.extend(ed["high_edit_seqs"])
        seqs.extend(ed["low_edit_seqs"])
    uniq = list(dict.fromkeys(seqs))
    lut = {s: i for i, s in enumerate(uniq)}
    codes = encode_inserts(uniq)

    # Extract true nonlinear shared 1000-D post-ReLU trunk representation (activity[:3])
    # rather than activity[10], which precedes linear activity[11] without nonlinearity and is ~rank-1.
    feats_list, preds_list = [], []
    for batch in codes.split(256):
        b = batch.to(device)
        n = b.shape[0]
        padded_fwd = torch.cat((model.left.expand(n, -1), b.long(), model.right.expand(n, -1)), dim=1)
        padded_rc = 3 - padded_fwd.flip(-1)
        both = torch.cat((padded_fwd, padded_rc), dim=0)
        oh = torch.nn.functional.one_hot(both, num_classes=4).transpose(1, 2).float()
        h = model.encoder(oh)
        for idx_l, layer in enumerate(model.activity):
            h = layer(h)
            if idx_l == 2:
                trunk_h = h  # (2n, 1000) post-ReLU shared representation
        out = h.squeeze(1)
        h_mean = 0.5 * (trunk_h[:n] + trunk_h[n:])
        out_mean = 0.5 * (out[:n] + out[n:])
        feats_list.append(h_mean.cpu().numpy().astype(np.float32))
        preds_list.append(out_mean.cpu().numpy().astype(np.float64))

    feats = np.concatenate(feats_list, axis=0)
    preds = np.concatenate(preds_list, axis=0)
    # Parity check on first 16 sequences
    ref = model(codes[:16].to(device)).cpu().numpy()
    assert np.allclose(preds[:16], ref, atol=1e-4), f"Embedding forward mismatch: {np.max(np.abs(preds[:16] - ref))}"
    return lut, feats, preds


def score_model_predictions(elements, pred_dict, splits):
    elig_ids = [eid for eid, ed in sorted(elements.items()) if ed["eligible"]]
    groups_elig = [elements[eid]["group"] for eid in elig_ids]
    groups_all = [elements[eid]["group"] for eid in sorted(elements)]

    u_loci, r_loci, c_loci, gc_loci = [], [], [], []
    i_rho_all, i_rho_prox, i_rho_dist, i_pred_sd = [], [], [], []
    dh_rho_all, dl_rho_all = [], []
    groups_prox, groups_dist = [], []

    for eid in sorted(elements):
        ed = elements[eid]
        p_ph, p_pl, p_ch, p_cl = pred_dict[eid]
        p_dh = p_ch - p_ph
        p_dl = p_cl - p_pl
        p_I = p_dl - p_dh
        dh_rho_all.append(correlation(p_dh, ed["obs_dh"]))
        dl_rho_all.append(correlation(p_dl, ed["obs_dl"]))
        i_rho_all.append(correlation(p_I, ed["obs_I"]))
        i_pred_sd.append(float(np.std(p_I)))

        prox = ed["dist"] <= 10
        if prox.sum() >= 5:
            r = correlation(p_I[prox], ed["obs_I"][prox])
            if r is not None and np.isfinite(r):
                i_rho_prox.append(r)
                groups_prox.append(ed["group"])
        if (~prox).sum() >= 5:
            r = correlation(p_I[~prox], ed["obs_I"][~prox])
            if r is not None and np.isfinite(r):
                i_rho_dist.append(r)
                groups_dist.append(ed["group"])

        if ed["eligible"]:
            pD = p_ph - p_pl
            p_u = (pD - np.abs(p_cl - p_ph)) - np.abs(p_ch - p_ph)
            u_loci.append(uniform_tie_top_k_mean(p_u, ed["obs_u"], k=5))
            r_loci.append(uniform_tie_top_k_mean(p_u, ed["obs_r"], k=5))
            c_loci.append(uniform_tie_top_k_mean(p_u, ed["obs_c"], k=5))
            gc_loci.append(uniform_tie_top_k_mean(p_u, ed["obs_gc"], k=5))

    return {
        "utility": cluster_ci(u_loci, groups_elig),
        "restoration": cluster_ci(r_loci, groups_elig),
        "disturbance": cluster_ci(c_loci, groups_elig),
        "gap_closure": cluster_ci(gc_loci, groups_elig),
        "high_effect_spearman": cluster_ci(dh_rho_all, groups_all),
        "low_effect_spearman": cluster_ci(dl_rho_all, groups_all),
        "interaction_spearman_all": cluster_ci(i_rho_all, groups_all),
        "interaction_spearman_prox_le10": cluster_ci(i_rho_prox, groups_prox),
        "interaction_spearman_dist_gt10": cluster_ci(i_rho_dist, groups_dist),
        "predicted_I_sd_mean": float(np.mean(i_pred_sd)),
        "per_locus_utility": {eid: float(v) for eid, v in zip(elig_ids, u_loci)},
    }


def main():
    project_root = Path(".").resolve()
    cache_dir = Path.home() / "Library/Caches/coms-w4762-rescue"
    out_dir = project_root / "results/mechanistic-and-extensions-2026-12-05"
    v2_ckpt = cache_dir / "clean-pretrain-v2-2026-12-05/k562-epoch-26.pt"
    splits = read_json(project_root / "k562-splits.json")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"[T2] Extracting frozen clean v2 embeddings on {device}...", flush=True)
    elements = load_dense_data(cache_dir, project_root / "k562-splits.json")
    lut, feats, zs_preds = extract_v2_embeddings_and_preds(v2_ckpt, elements, device)

    # Helper to gather (X, y, phi) across a list of elements with equal locus weight
    def gather_xy(elem_ids):
        X_list, y_list, phi_list, w_list = [], [], [], []
        for eid in elem_ids:
            ed = elements[eid]
            idx_list = [lut[ed["high_seq"]], lut[ed["low_seq"]]] + [lut[s] for s in ed["high_edit_seqs"]] + [lut[s] for s in ed["low_edit_seqs"]]
            y_vec = np.concatenate([[ed["ph"], ed["pl"]], ed["ch"], ed["cl"]])
            w_vec = np.full(len(y_vec), 1.0 / len(y_vec), dtype=np.float64)
            X_list.append(feats[idx_list])
            y_list.append(y_vec)
            phi_list.append(zs_preds[idx_list])
            w_list.append(w_vec)
        return (
            np.concatenate(X_list, axis=0).astype(np.float64),
            np.concatenate(y_list, axis=0).astype(np.float64),
            np.concatenate(phi_list, axis=0).astype(np.float64),
            np.concatenate(w_list, axis=0).astype(np.float64),
        )

    pred_ge_iso = {}
    pred_ge_sig = {}
    pred_ridge_probe = {}
    selected_alphas = []

    for fi, fdict in enumerate(splits["folds"]):
        tr_ids, va_ids, te_ids = fdict["train"], fdict["validation"], fdict["test"]
        X_tr, y_tr, phi_tr, w_tr = gather_xy(tr_ids)
        X_va, y_va, phi_va, w_va = gather_xy(va_ids)

        # 1a. Global epistasis (monotone PAVA isotonic on strictly additive v2 latent phenotype)
        kx, ky = fit_pava_isotonic(phi_tr, y_tr)
        # 1b. Global epistasis (smooth strictly-increasing tanh sum on strictly additive v2 latent phenotype)
        sig_params = fit_smooth_monotone_global_epistasis(phi_tr, y_tr, phi_va, y_va, device)

        # 2. Frozen-v2 140-D penultimate linear probe (weighted ridge regression, alpha chosen on val!)
        sw = np.sqrt(w_tr)[:, None]
        X_tr_b = np.hstack([X_tr, np.ones((len(X_tr), 1))])
        X_va_b = np.hstack([X_va, np.ones((len(X_va), 1))])
        Xw = X_tr_b * sw
        yw = y_tr * sw[:, 0]
        XtX = Xw.T @ Xw
        Xty = Xw.T @ yw
        reg_eye = np.eye(XtX.shape[0])
        reg_eye[-1, -1] = 0.0  # do not penalize intercept

        best_val_mse = float("inf")
        best_beta = None
        best_alpha = None
        for alpha in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
            beta = np.linalg.solve(XtX + alpha * reg_eye, Xty)
            pred_va = X_va_b @ beta
            vmse = float(np.sum(w_va * (pred_va - y_va) ** 2) / np.sum(w_va))
            if vmse < best_val_mse:
                best_val_mse = vmse
                best_beta = beta
                best_alpha = alpha
        selected_alphas.append(best_alpha)

        for eid in te_ids:
            ed = elements[eid]
            pH = zs_preds[lut[ed["high_seq"]]]
            pL = zs_preds[lut[ed["low_seq"]]]
            p_ch = zs_preds[[lut[s] for s in ed["high_edit_seqs"]]]
            p_cl = zs_preds[[lut[s] for s in ed["low_edit_seqs"]]]
            # Strictly additive latent edit effects (background-averaged): zero specific epistasis!
            dbar = 0.5 * ((p_ch - pH) + (p_cl - pL))
            phi_H_add = pH + dbar
            phi_L_add = pL + dbar

            pred_ge_iso[eid] = (
                float(eval_pava_isotonic(kx, ky, pH)),
                float(eval_pava_isotonic(kx, ky, pL)),
                eval_pava_isotonic(kx, ky, phi_H_add),
                eval_pava_isotonic(kx, ky, phi_L_add),
            )
            pred_ge_sig[eid] = (
                float(eval_smooth_global_epistasis(sig_params, np.array([pH]))[0]),
                float(eval_smooth_global_epistasis(sig_params, np.array([pL]))[0]),
                eval_smooth_global_epistasis(sig_params, phi_H_add),
                eval_smooth_global_epistasis(sig_params, phi_L_add),
            )

            # Frozen penultimate ridge probe
            h_H = feats[lut[ed["high_seq"]]]
            h_L = feats[lut[ed["low_seq"]]]
            h_ch = feats[[lut[s] for s in ed["high_edit_seqs"]]]
            h_cl = feats[[lut[s] for s in ed["low_edit_seqs"]]]
            pred_ridge_probe[eid] = (
                float(h_H @ best_beta[:-1] + best_beta[-1]),
                float(h_L @ best_beta[:-1] + best_beta[-1]),
                (h_ch @ best_beta[:-1] + best_beta[-1]).astype(np.float64),
                (h_cl @ best_beta[:-1] + best_beta[-1]).astype(np.float64),
            )
        print(f"  [T2] Fold {fi} done (ridge alpha={best_alpha})", flush=True)

    res_iso = score_model_predictions(elements, pred_ge_iso, splits)
    res_sig = score_model_predictions(elements, pred_ge_sig, splits)
    res_probe = score_model_predictions(elements, pred_ridge_probe, splits)

    # Compute exact paired contrasts: full v2 activity minus global-epistasis & minus frozen probe
    elig_ids = [eid for eid, ed in sorted(elements.items()) if ed["eligible"]]
    groups_elig = [elements[eid]["group"] for eid in elig_ids]
    dense_v2_preds = load_dense_v2_predictions(cache_dir / "clean-comparison-v2-2026-12-05/evaluated", elements)
    act_u_list = []
    for eid in elig_ids:
        ed = elements[eid]
        s_u = []
        for seed in (4762, 4763, 4764):
            p_ph, p_pl, p_ch, p_cl = dense_v2_preds[("activity", seed, eid)]
            pD = p_ph - p_pl
            p_u = (pD - np.abs(p_cl - p_ph)) - np.abs(p_ch - p_ph)
            top5 = np.argsort(-p_u, kind="mergesort")[:5]
            s_u.append(float(ed["obs_u"][top5].mean()))
        act_u_list.append(float(np.mean(s_u)))
    act_u_vec = np.array(act_u_list, dtype=np.float64)

    contrasts = {}
    for name, res in (("global_epistasis_smooth", res_sig), ("global_epistasis_isotonic", res_iso), ("frozen_v2_ridge_probe", res_probe)):
        b_vec = np.array([res["per_locus_utility"][eid] for eid in elig_ids])
        contrasts[f"v2_activity_minus_{name}"] = cluster_ci(act_u_vec - b_vec, groups_elig)

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reserved_evaluated": False,
        "selected_ridge_alphas": selected_alphas,
        "models": {
            "v2_global_epistasis_smooth": {k: v for k, v in res_sig.items() if k != "per_locus_utility"},
            "v2_global_epistasis_isotonic": {k: v for k, v in res_iso.items() if k != "per_locus_utility"},
            "v2_frozen_ridge_probe": {k: v for k, v in res_probe.items() if k != "per_locus_utility"},
        },
        "paired_contrasts_63_loci": contrasts,
    }
    write_json(out_dir / "upstream-matched-baselines.json", out)

    print("\n=== T2: UPSTREAM-MATCHED BASELINES (63 ELIGIBLE DENSE K562 LOCI) ===")
    for name, blk in out["models"].items():
        print(
            f"  {name:28s}: U={blk['utility']['mean']:+.3f} [{blk['utility']['ci95'][0]:+.3f},{blk['utility']['ci95'][1]:+.3f}] "
            f"R={100*blk['restoration']['mean']:5.1f}% C={blk['disturbance']['mean']:.3f} | "
            f"I_rho(all)={blk['interaction_spearman_all']['mean']:.3f} "
            f"(prox={blk['interaction_spearman_prox_le10']['mean']:.3f}, dist={blk['interaction_spearman_dist_gt10']['mean']:.3f})"
        )
    print("  Paired contrasts (v2 activity-only minus baseline):")
    for k, c in contrasts.items():
        print(f"    {k:44s}: {c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
