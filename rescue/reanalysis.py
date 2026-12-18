"""Corrected descriptive re-analysis of saved K562 predictions (November 14).

Post-hoc correction, not a newly preregistered test. Read the protocol alongside
the output. Historical outputs and the original script snapshot are retained.
No model is retrained or reloaded. Absolute interaction uncertainty includes all
four states; within-locus Pearson attenuation excludes shared parent offsets.
Gaussian neutral-utility references are sensitivity estimates, not biological
noise corrections. No Spearman ceiling or causal capacity diagnosis is made.
"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from math import erf, pi, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .audit_results import correlation, sources
from .prepare import digest

GAMMA_GRID = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
GAMMA_EVAL = 1.0
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261113
MC_DRAWS = 20000
STATES = ("high", "low", "high_edit", "low_edit")
ROOT_2_OVER_PI = sqrt(2.0 / pi)


# ---------------------------------------------------------------- measured scoring

def score(y, ix, gamma_eval=GAMMA_EVAL):
    """Element-macro per-slot endpoint for nominations `ix`, five slots always."""
    gap = y[0, 0] - y[0, 1]
    if not len(ix):
        return {"restoration": 0.0, "disturbance": 0.0, "utility": 0.0, "coverage": 0.0}
    closure = gap - np.abs(y[ix, 3] - y[0, 0])
    disturbance = np.abs(y[ix, 2] - y[0, 0])
    return {"restoration": float(closure.sum() / gap / 5),
            "disturbance": float(disturbance.sum() / 5),
            "utility": float((closure - gamma_eval * disturbance).sum() / 5),
            "coverage": len(ix) / 5}


def eligible(y, se):
    gap = y[0, 0] - y[0, 1]
    return gap >= 0.25 and gap > NormalDist().inv_cdf(0.975) * (se[0, 0] + se[0, 1])


# ------------------------------------------------------- latent-neutral noise floor

def folded_normal_mean(mu, sigma):
    """E|Y| for Y ~ N(mu, sigma^2), elementwise."""
    sigma = np.maximum(sigma, 1e-12)
    phi = np.exp(-0.5 * (mu / sigma) ** 2) * ROOT_2_OVER_PI * sigma
    cdf = 0.5 * (1.0 + np.vectorize(erf)(mu / (sigma * sqrt(2.0))))
    return phi + mu * (2.0 * cdf - 1.0)


def neutral_utility_closed_form(y, se, parent_errors=True):
    """E[U] for a neutral edit under a plug-in independent Gaussian error model.

    Observed parents set the latent means; eligibility is held fixed. Redrawing
    all four states gives E[D_obs] = D and variances se_Lm^2 + se_H^2 and
    se_Hm^2 + se_H^2 for the two absolute differences. Low-parent error has zero
    mean and enters only D_obs. No E[R] is returned: it is a ratio with a noisy
    denominator. parent_errors=False retains the older conditional reference.
    """
    gap = y[0, 0] - y[0, 1]
    parent_se = se[:, 0] if parent_errors else np.zeros(len(se))
    disturbance = folded_normal_mean(np.zeros(len(se)), np.hypot(se[:, 2], parent_se))
    closure = gap - folded_normal_mean(np.full(len(se), -gap), np.hypot(se[:, 3], parent_se))
    return {"gap_closure": float(closure.mean()),
            "disturbance": float(disturbance.mean()),
            "utility": float((closure - GAMMA_EVAL * disturbance).mean())}


def neutral_utility_monte_carlo(y, se, rng, parent_errors=True, draws=MC_DRAWS):
    """Redraw four states jointly; the same high-parent draw enters both penalties."""
    pick = rng.integers(len(se), size=draws)
    errors = rng.standard_normal((draws, 4)) * se[pick]
    if not parent_errors:
        errors[:, :2] = 0
    high = y[0, 0] + errors[:, 0]
    low = y[0, 1] + errors[:, 1]
    high_edit = y[0, 0] + errors[:, 2]
    low_edit = y[0, 1] + errors[:, 3]
    closure = high - low - np.abs(low_edit - high)
    disturbance = np.abs(high_edit - high)
    return {"gap_closure": float(closure.mean()),
            "disturbance": float(disturbance.mean()),
            "utility": float((closure - GAMMA_EVAL * disturbance).mean())}


def interaction_noise_diagnostic(y, se):
    """Approximate within-locus Pearson attenuation, never a Spearman bound.

    Parent measurements are shared constants within the locus. Their errors
    contribute to absolute interaction uncertainty, but cancel on centering.
    With independent heteroskedastic edited-state errors, sample variance
    (ddof=1) has noise contribution mean(se_Hm^2 + se_Lm^2).
    """
    if len(y) < 2:
        raise ValueError("At least two candidates are needed")
    if not np.all(y[:, :2] == y[0, :2]) or not np.all(se[:, :2] == se[0, :2]):
        raise ValueError("Within-locus diagnostics require shared parents")
    observed = (y[:, 3] - y[:, 1]) - (y[:, 2] - y[:, 0])
    variance = float(observed.var(ddof=1))
    noise_variance = float(np.square(se[:, 2:]).sum(1).mean())
    reliability = 1 - noise_variance / variance if variance > 0 else None
    return {"observed_sd": float(observed.std()),
            "sample_variance": variance,
            "within_locus_noise_variance": noise_variance,
            "mean_absolute_interaction_se": float(np.sqrt(np.square(se).sum(1)).mean()),
            "pearson_reliability_unclipped": reliability,
            "pearson_attenuation_ceiling": sqrt(max(0, reliability)) if reliability is not None else None,
            "zero_predictor_mae": float(np.abs(observed).mean()),
            "candidates": len(observed)}


def random_edit_expectation(y):
    """Exact expectation of the five-slot endpoint under uniform random nomination."""
    gap = y[0, 0] - y[0, 1]
    closure = gap - np.abs(y[:, 3] - y[0, 0])
    disturbance = np.abs(y[:, 2] - y[0, 0])
    return {"restoration": float(closure.mean() / gap),
            "disturbance": float(disturbance.mean()),
            "utility": float((closure - GAMMA_EVAL * disturbance).mean()),
            "coverage": 1.0}


# ------------------------------------------------------------------- aggregation

def macro(per_locus):
    """Average seeds within a locus, then weight eligible loci equally."""
    names = list(next(iter(per_locus.values()))[0])
    locus = {e: {k: float(np.mean([r[k] for r in rows])) for k in names}
             for e, rows in per_locus.items()}
    return {k: float(np.mean([v[k] for v in locus.values()])) for k in names}, locus


def bootstrap(locus_values, groups, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Percentile 95% interval resampling whole locus groups, loci weighted equally."""
    grouped = defaultdict(list)
    for element, value in locus_values.items():
        grouped[groups[element]].append(value)
    sums = np.array([float(sum(v)) for v in grouped.values()])
    sizes = np.array([len(v) for v in grouped.values()])
    if not len(sums):
        return [None, None]
    ix = np.random.default_rng(seed).integers(len(sums), size=(draws, len(sums)))
    dist = sums[ix].sum(1) / sizes[ix].sum(1)
    return np.quantile(dist, [0.025, 0.975]).tolist()


def interval_block(locus_rows, groups, keys=("restoration", "disturbance", "utility")):
    out = {}
    for key in keys:
        values = {e: row[key] for e, row in locus_rows.items()}
        out[key] = {"mean": float(np.mean(list(values.values()))),
                    "locus_ci95": bootstrap(values, groups)}
    return out


def paired_block(left_rows, right_rows, groups, keys=("restoration", "disturbance", "utility")):
    out = {}
    for key in keys:
        diff = {e: left_rows[e][key] - right_rows[e][key] for e in left_rows}
        out[key] = {"mean_difference": float(np.mean(list(diff.values()))),
                    "paired_locus_ci95": bootstrap(diff, groups)}
    return out


# ------------------------------------------------------------------------- driver

def load_predictions(path):
    by_element = defaultdict(list)
    rows = 0
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            by_element[row["element"]].append(row)
            rows += 1
    return by_element, rows


def run(archive, quartets, split_path, root, output):
    split = json.loads(split_path.read_text())
    saved = json.loads((root / "results.json").read_text())
    raw, checks = sources(archive, quartets, split)
    groups = split["groups"]
    seeds = saved["seeds"]

    arms = ("activity", "aware")
    comparators = {a: defaultdict(lambda: defaultdict(list)) for a in arms}
    shared = defaultdict(lambda: defaultdict(list))      # policies with no arm
    gamma_rows = {a: {g: defaultdict(list) for g in GAMMA_GRID} for a in arms}
    interaction = {a: defaultdict(list) for a in arms}
    noise_diagnostics = {}
    neutral_references = {"conditional_on_parents": {}, "independent_four_state": {}}
    prediction_rows = 0
    file_hashes = {}
    mc_rng = np.random.default_rng(BOOTSTRAP_SEED)
    floor_agreement = []

    for seed in seeds:
        for fold in range(5):
            for arm in arms:
                path = root / f"seed-{seed}-fold-{fold}" / f"{arm}-predictions.tsv.gz"
                file_hashes[f"seed-{seed}-fold-{fold}/{arm}-predictions.tsv.gz"] = digest(path, "sha256")
                by_element, n = load_predictions(path)
                prediction_rows += n
                assert set(by_element) == set(split["folds"][fold]["test"]), (seed, fold, arm)
                for element, candidates in by_element.items():
                    keys = [(int(r["position"]), r["from_base"], r["to_base"]) for r in candidates]
                    assert set(keys) == set(raw[element]), element
                    y = np.array([raw[element][k][0] for k in keys])
                    se = np.array([raw[element][k][1] for k in keys])
                    p = np.array([[float(r[f"pred_{s}"]) for s in STATES] for r in candidates])
                    recorded = np.array([float(r["pred_utility"]) for r in candidates])

                    # ---- B: interaction, every oriented locus (not only eligible ones)
                    i_obs = (y[:, 3] - y[:, 1]) - (y[:, 2] - y[:, 0])
                    i_pred = (p[:, 3] - p[:, 1]) - (p[:, 2] - p[:, 0])
                    interaction[arm][element].append({
                        "spearman": correlation(i_obs, i_pred),
                        "pearson": float(np.corrcoef(i_obs, i_pred)[0, 1])
                                   if i_obs.std() > 0 and i_pred.std() > 0 else None,
                        "mae": float(np.abs(i_obs - i_pred).mean()),
                        "predicted_sd": float(i_pred.std())})
                    if arm == arms[0] and seed == seeds[0]:
                        noise_diagnostics[element] = interaction_noise_diagnostic(y, se)

                    if not eligible(y, se):
                        continue

                    # ---- A: comparators
                    comparators[arm]["model_utility_rank_gamma_1"][element].append(
                        score(y, np.argsort(-recorded, kind="stable")[:5]))
                    comparators[arm]["generic_increase_low_activity"][element].append(
                        score(y, np.argsort(-p[:, 3], kind="stable")[:5]))
                    if arm == arms[0]:
                        gap = y[0, 0] - y[0, 1]
                        measured_u = (gap - np.abs(y[:, 3] - y[0, 0])
                                      - GAMMA_EVAL * np.abs(y[:, 2] - y[0, 0]))
                        shared["measured_oracle"][element].append(
                            score(y, np.argsort(-measured_u, kind="stable")[:5]))
                        shared["random_edit"][element].append(random_edit_expectation(y))
                        shared["no_edit"][element].append(
                            {"restoration": 0.0, "disturbance": 0.0, "utility": 0.0, "coverage": 0.0})
                        if seed == seeds[0]:
                            for name, parent_errors in (("conditional_on_parents", False),
                                                        ("independent_four_state", True)):
                                closed = neutral_utility_closed_form(y, se, parent_errors)
                                neutral_references[name][element] = closed
                                mc = neutral_utility_monte_carlo(y, se, mc_rng, parent_errors)
                                floor_agreement.append(abs(closed["utility"] - mc["utility"]))

                    # ---- C: gamma sweep on the fixed predictor
                    pred_gap = p[0, 0] - p[0, 1]
                    pred_closure = pred_gap - np.abs(p[:, 3] - p[0, 0])
                    pred_disturbance = np.abs(p[:, 2] - p[0, 0])
                    for gamma in GAMMA_GRID:
                        s = pred_closure - gamma * pred_disturbance
                        gamma_rows[arm][gamma][element].append(
                            score(y, np.argsort(-s, kind="stable")[:5]))

    # ------------------------------------------------------------------- assemble
    protocol_path = output.parent / "protocol.json"
    report = {"schema_version": 2, "protocol": str(protocol_path),
              "protocol_sha256": digest(protocol_path, "sha256"),
              "analysis_source_sha256": digest(Path(__file__), "sha256"),
              "quartets_sha256": digest(quartets, "sha256"),
              "split_sha256": digest(split_path, "sha256"),
              "source_checks": checks,
              "prediction_rows_read": prediction_rows,
              "prediction_file_sha256": file_hashes,
              "seeds": seeds,
              "gamma_eval": GAMMA_EVAL}

    # A
    analysis_a, locus_cache = {}, {}
    for name, per_locus in shared.items():
        _, locus_rows = macro(per_locus)
        locus_cache[("shared", name)] = locus_rows
        analysis_a[name] = {"arm": None, "loci": len(locus_rows),
                            **interval_block(locus_rows, groups)}
    for arm in arms:
        for name, per_locus in comparators[arm].items():
            _, locus_rows = macro(per_locus)
            locus_cache[(arm, name)] = locus_rows
            analysis_a[f"{arm}:{name}"] = {"arm": arm, "loci": len(locus_rows),
                                           **interval_block(locus_rows, groups)}
    analysis_a_paired = {}
    for name in comparators[arms[0]]:
        analysis_a_paired[f"aware_minus_activity:{name}"] = paired_block(
            locus_cache[("aware", name)], locus_cache[("activity", name)], groups)
    for arm in arms:
        analysis_a_paired[f"{arm}:utility_rank_minus_random_edit"] = paired_block(
            locus_cache[(arm, "model_utility_rank_gamma_1")],
            locus_cache[("shared", "random_edit")], groups)

    # B
    analysis_b = {"per_arm": {}, "pearson_attenuation": {}}
    for arm in arms:
        rows = {e: {k: float(np.mean([r[k] for r in items if r[k] is not None]))
                    for k in ("spearman", "pearson", "mae", "predicted_sd")}
                for e, items in interaction[arm].items()}
        analysis_b["per_arm"][arm] = {
            "element_macro_spearman": float(np.mean([r["spearman"] for r in rows.values()])),
            "element_macro_pearson": float(np.mean([r["pearson"] for r in rows.values()])),
            "element_macro_mae": float(np.mean([r["mae"] for r in rows.values()])),
            "element_macro_predicted_sd": float(np.mean([r["predicted_sd"] for r in rows.values()])),
            "spearman_locus_ci95": bootstrap({e: r["spearman"] for e, r in rows.items()}, groups),
            "pearson_locus_ci95": bootstrap({e: r["pearson"] for e, r in rows.items()}, groups),
            "loci": len(rows)}
    valid = [v for v in noise_diagnostics.values() if v["pearson_reliability_unclipped"] is not None]
    analysis_b["pearson_attenuation"] = {
        "loci": len(valid),
        "element_macro_reliability_unclipped": float(np.mean([v["pearson_reliability_unclipped"] for v in valid])),
        "element_macro_pearson_attenuation_ceiling": float(np.mean([v["pearson_attenuation_ceiling"] for v in valid])),
        "pearson_ceiling_locus_ci95": bootstrap(
            {e: v["pearson_attenuation_ceiling"] for e, v in noise_diagnostics.items()
             if v["pearson_reliability_unclipped"] is not None}, groups),
        "negative_reliability_loci": sum(v["pearson_reliability_unclipped"] < 0 for v in valid),
        "element_macro_zero_predictor_mae": float(np.mean([v["zero_predictor_mae"] for v in valid])),
        "element_macro_observed_sd": float(np.mean([v["observed_sd"] for v in valid])),
        "assumption": "Independent edited-construct errors; shared parent offsets cancel within locus. "
                      "Subtract mean edited-state error variance from sample variance (ddof=1), "
                      "clip negative reliability to zero only for the square root. This plug-in "
                      "Pearson sensitivity diagnostic is not a validated Spearman ceiling, a "
                      "learnability guarantee, or a causal explanation of model performance. "
                      "Locus intervals do not propagate uncertainty in the error model.",
        "per_locus": noise_diagnostics}

    # C
    analysis_c = {"gamma_grid": list(GAMMA_GRID), "arms": {}}
    gamma_cache = {}
    for arm in arms:
        curve = {}
        for gamma in GAMMA_GRID:
            _, locus_rows = macro(gamma_rows[arm][gamma])
            gamma_cache[(arm, gamma)] = locus_rows
            curve[str(gamma)] = {"loci": len(locus_rows), **interval_block(locus_rows, groups)}
        analysis_c["arms"][arm] = curve
    analysis_c["paired_aware_minus_activity"] = {
        str(g): paired_block(gamma_cache[("aware", g)], gamma_cache[("activity", g)], groups)
        for g in GAMMA_GRID}
    analysis_c["within_arm_versus_gamma_1"] = {
        arm: {str(g): paired_block(gamma_cache[(arm, g)], gamma_cache[(arm, 1.0)], groups)
              for g in GAMMA_GRID} for arm in arms}

    report["analysis_A_comparators_and_noise_references"] = {
        "policies": analysis_a, "paired": analysis_a_paired,
        "neutral_references": {name: {"loci": len(rows),
            **interval_block(rows, groups, keys=("gap_closure", "disturbance", "utility")),
            "per_locus": rows} for name, rows in neutral_references.items()},
        "neutral_max_abs_closed_form_minus_monte_carlo": max(floor_agreement),
        "note": "Neutral references use observed parents as plug-in latent means and independent "
                "Gaussian errors, with fixed eligibility and uniform candidate averaging. They "
                "are model sensitivities, not measured floors, biological corrections, or "
                "nomination-specific noise estimates. The measured oracle selects and scores on "
                "the same noisy measurements: an optimistic observed-data upper bound."}
    report["analysis_B_interaction_noise"] = analysis_b
    report["analysis_C_gamma_sweep"] = analysis_c
    report["standing"] = ("Exploratory re-analysis of already-inspected held-out loci. No model was "
                          "retrained and no arm was added. The gamma sweep is a sensitivity curve for "
                          "an untuned hyperparameter, not a tuned method; no gamma is selected. "
                          "Intervals across the grid are pointwise and not adjusted for selection.")
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "quartets", "split", "run_root", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.archive, args.quartets, args.split, args.run_root, args.output)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("source_checks", "prediction_file_sha256",
                                   "analysis_B_interaction_noise")}, indent=2)[:4000])
