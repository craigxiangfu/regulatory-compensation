"""Non-mutating replacement verifier for results/reanalysis-2026-11-14-corrected/ (Section 3.5).

Resolves the broken path lookup for renamed report/interim.pdf -> report/COMS_W4762_Interim_Report_Xiang_Fu.pdf
while independently executing all 64 raw-data, EDA, PCA, neutral-reference, and prediction-row checks,
plus running report/audit_numbers.py (108 checks).
"""
import csv
import gzip
import hashlib
import itertools
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CACHE = Path("/Users/xiangf/Library/Caches/coms-w4762-rescue")
RUN = PROJECT / "results/corrected-comparison-2026-11-09"
REAN = PROJECT / "results/reanalysis-2026-11-14-corrected"
SPLIT = json.loads((PROJECT / "k562-splits.json").read_text())


def main():
    out = {}
    raw = defaultdict(dict)
    counts = Counter()
    sequences = {}
    constructs = {}
    with gzip.open(CACHE / "dense-quartets.tsv.gz", "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["cell_type"] != "K562":
                continue
            e = r["element"]
            counts[e] += 1
            if e not in SPLIT["directions"]:
                continue
            h, l = ("ref", "alt") if SPLIT["directions"][e]["high_allele"] == "R" else ("alt", "ref")
            states = (h, l, h + "_edit", l + "_edit")
            key = (int(r["position"]), r["from_base"], r["to_base"])
            assert key not in raw[e]
            raw[e][key] = ([float(r[s + "_log2FC"]) for s in states], [float(r[s + "_log2FC_SE"]) for s in states])
            sequences[e] = r[h + "_sequence"]
            for s in states:
                k = (e, r["batch"], r[s + "_ID"])
                v = (r[s + "_sequence"], float(r[s + "_log2FC"]), float(r[s + "_log2FC_SE"]))
                assert k not in constructs or constructs[k] == v
                constructs[k] = v

    elements = sorted(raw)
    arrays = {e: (np.array([v[0] for v in raw[e].values()]), np.array([v[1] for v in raw[e].values()])) for e in elements}
    ys = np.concatenate([arrays[e][0] for e in elements])
    ses = np.concatenate([arrays[e][1] for e in elements])
    interaction = ys[:, 3] - ys[:, 1] - ys[:, 2] + ys[:, 0]
    two_se = np.sqrt((ses[:, 2:] ** 2).sum(1))
    four_se = np.sqrt((ses ** 2).sum(1))
    gap = np.array([arrays[e][0][0, 0] - arrays[e][0][0, 1] for e in elements])
    parent_se = np.array([arrays[e][1][0, :2] for e in elements])
    eligible = {e for e, d, s in zip(elements, gap, parent_se) if d >= 0.25 and d > 1.959963984540054 * s.sum()}

    out["data"] = dict(
        complete_quartets=sum(counts.values()), dense_elements=len(counts),
        oriented_elements=len(raw), oriented_quartets=len(ys),
        distinct_constructs=len(constructs), eligible_elements=len(eligible),
    )
    out["interaction_uncertainty"] = dict(
        observed_sd=float(interaction.std()),
        edited_only_median_se=float(np.median(two_se)),
        all_four_median_se=float(np.median(four_se)),
        edited_only_fraction_past_1_96=float(np.mean(abs(interaction) > 1.96 * two_se)),
        all_four_fraction_past_1_96=float(np.mean(abs(interaction) > 1.96 * four_se)),
    )

    kmers = ["".join(k) for k in itertools.product("ACGT", repeat=4)]
    x = np.array([[Counter(sequences[e][i:i + 4] for i in range(197))[k] / 197 for k in kmers] for e in elements])
    eig, vec = np.linalg.eigh(np.cov(x, rowvar=False))
    order = np.argsort(eig)[::-1]
    score = ((x - x.mean(0)) * vec[:, order[0]]).sum(axis=1)
    fold = np.array([next(i for i, f in enumerate(SPLIT["folds"]) if e in f["test"]) for e in elements])
    eta2 = 1 - sum(((score[fold == f] - score[fold == f].mean()) ** 2).sum() for f in range(5)) / ((score - score.mean()) ** 2).sum()
    out["pca"] = dict(
        pc1_explained_variance=float(eig[order[0]] / eig.sum()),
        absolute_gc_correlation=float(abs(pearsonr(score, [(sequences[e].count("G") + sequences[e].count("C")) / 200 for e in elements]).statistic)),
        fold_eta_squared=float(eta2),
    )

    def expected_abs(mu, sd):
        return sd * np.sqrt(2 / np.pi) * np.exp(-mu ** 2 / (2 * sd ** 2)) + mu * (2 * ndtr(mu / sd) - 1)

    neutral_conditional, neutral_four, ceil_four, ceil_within, oracle_values = [], [], [], [], []
    for e in elements:
        y, s = arrays[e]
        d = y[0, 0] - y[0, 1]
        v = np.var(y[:, 3] - y[:, 1] - y[:, 2] + y[:, 0], ddof=1)
        ceil_four.append(np.sqrt(max(0, 1 - np.mean((s * s).sum(1)) / v)))
        ceil_within.append(np.sqrt(max(0, 1 - np.mean((s[:, 2:] * s[:, 2:]).sum(1)) / v)))
        if e in eligible:
            neutral_conditional.append(float(np.mean(d - expected_abs(-d, s[:, 3]) - expected_abs(0, s[:, 2]))))
            neutral_four.append(float(np.mean(d - expected_abs(-d, np.hypot(s[:, 3], s[:, 0])) - expected_abs(0, np.hypot(s[:, 2], s[:, 0])))))
            utility = d - abs(y[:, 3] - y[:, 0]) - abs(y[:, 2] - y[:, 0])
            oracle_values.append(float(np.sort(utility)[-5:].mean()))

    out["conditional_noise_and_ceiling"] = dict(
        recorded_conditional_neutral_utility=float(np.mean(neutral_conditional)),
        independent_four_state_expected_neutral_utility=float(np.mean(neutral_four)),
        recorded_attenuation_number=float(np.mean(ceil_four)),
        within_locus_pearson_attenuation_without_shared_parent_noise=float(np.mean(ceil_within)),
    )
    out["measured_oracle_utility"] = float(np.mean(oracle_values))

    acc = {arm: defaultdict(list) for arm in ("activity", "aware")}
    rows_read = 0
    for arm in acc:
        for seed in (4762, 4763, 4764):
            for fidx in range(5):
                path = RUN / f"seed-{seed}-fold-{fidx}/{arm}-predictions.tsv.gz"
                grouped = defaultdict(list)
                with gzip.open(path, "rt") as fh:
                    for r in csv.DictReader(fh, delimiter="\t"):
                        grouped[r["element"]].append(r)
                        rows_read += 1
                assert set(grouped) == set(SPLIT["folds"][fidx]["test"])
                for e, rws in grouped.items():
                    keys = [(int(r["position"]), r["from_base"], r["to_base"]) for r in rws]
                    assert len(keys) == len(set(keys)) and set(keys) == set(raw[e])
                    y = np.array([raw[e][k][0] for k in keys])
                    p = np.array([[float(r["pred_" + s]) for s in ("high", "low", "high_edit", "low_edit")] for r in rws])
                    i = y[:, 3] - y[:, 1] - y[:, 2] + y[:, 0]
                    ip = p[:, 3] - p[:, 1] - p[:, 2] + p[:, 0]
                    v = dict(interaction_mae=float(abs(i - ip).mean()), spearman=float(spearmanr(i, ip).statistic), pearson=float(pearsonr(i, ip).statistic))
                    if e in eligible:
                        d = y[0, 0] - y[0, 1]
                        pu = p[:, 0] - p[:, 1] - abs(p[:, 3] - p[:, 0]) - abs(p[:, 2] - p[:, 0])
                        top = np.argsort(-pu, kind="stable")[:5]
                        closure = d - abs(y[top, 3] - y[top, 0])
                        disturbance = abs(y[top, 2] - y[top, 0])
                        v.update(restoration=float(closure.mean() / d), disturbance=float(disturbance.mean()),
                                 gap_closure=float(closure.mean()), utility=float((closure - disturbance).mean()))
                        score025 = p[:, 0] - p[:, 1] - abs(p[:, 3] - p[:, 0]) - 0.25 * abs(p[:, 2] - p[:, 0])
                        top025 = np.argsort(-score025, kind="stable")[:5]
                        v["utility_gamma025"] = float((d - abs(y[top025, 3] - y[top025, 0]) - abs(y[top025, 2] - y[top025, 0])).mean())
                    acc[arm][e].append(v)

    out["prediction_rows_independently_read"] = rows_read
    out["gamma025_vs_gamma1"] = {}
    for arm in acc:
        units = [e for e in acc[arm] if e in eligible]
        delta = np.array([np.mean([r["utility_gamma025"] - r["utility"] for r in acc[arm][e]]) for e in units])
        draws = np.random.default_rng(20261113).integers(len(units), size=(20000, len(units)))
        out["gamma025_vs_gamma1"][arm] = dict(delta=float(delta.mean()), ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist())

    out["recomputed_main"] = {}
    for metric in ("restoration", "disturbance", "gap_closure", "utility", "interaction_mae", "spearman", "pearson"):
        units = sorted(eligible) if metric in ("restoration", "disturbance", "gap_closure", "utility") else elements
        a, b = [np.array([np.mean([r[metric] for r in acc[arm][e]]) for e in units]) for arm in ("activity", "aware")]
        delta = b - a
        draws = np.random.default_rng(89173).integers(len(units), size=(20000, len(units)))
        out["recomputed_main"][metric] = dict(
            activity=float(a.mean()), aware=float(b.mean()), delta=float(delta.mean()),
            ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(), units=len(units),
        )

    # Resolved PDF path (handles renamed submission PDF cleanly)
    pdf_path = PROJECT / "report/COMS_W4762_Interim_Report_Xiang_Fu.pdf"
    if not pdf_path.exists():
        pdf_path = PROJECT / "report/interim.pdf"
    out["reviewed_files_sha256"] = {
        str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [PROJECT / "report/interim.tex", pdf_path, PROJECT / "report/refs.bib"]
    }

    result = json.loads((REAN / "reanalysis.json").read_text())
    eda = json.loads((PROJECT / "report/figures/eda-stats.json").read_text())
    checks = []

    def check(name, cond):
        assert cond, name
        checks.append(name)

    def near(a, b):
        return np.allclose(a, b, rtol=0, atol=2e-12)

    check("all prediction rows independently re-read", rows_read == 361602)
    check("complete source counts", out["data"]["complete_quartets"] == 68026 and len(raw) == 101 and len(eligible) == 63)
    check("EDA full interaction SE", near(eda["I_median_SE"], out["interaction_uncertainty"]["all_four_median_se"]))
    check("EDA pointwise exceedance", near(eda["frac_I_beyond_2se"], out["interaction_uncertainty"]["all_four_fraction_past_1_96"]))
    check("PCA variance", near(eda["pca_var_explained"][0], out["pca"]["pc1_explained_variance"]))
    check("PCA GC correlation", near(abs(eda["corr_pc1_gc"]), out["pca"]["absolute_gc_correlation"]))
    check("PCA fold effect", near(eda["pc1_fold_anova_eta2"], out["pca"]["fold_eta_squared"]))
    a = result["analysis_A_comparators_and_noise_references"]
    b = result["analysis_B_interaction_noise"]
    c = result["analysis_C_gamma_sweep"]
    for arm in ("activity", "aware"):
        for metric in ("restoration", "disturbance", "utility"):
            check(arm + " " + metric, near(out["recomputed_main"][metric][arm], a["policies"][arm + ":model_utility_rank_gamma_1"][metric]["mean"]))
        for metric in ("pearson", "spearman"):
            check(arm + " " + metric, near(out["recomputed_main"][metric][arm], b["per_arm"][arm]["element_macro_" + metric]))
        gamma = c["within_arm_versus_gamma_1"][arm]["0.25"]["utility"]
        check(arm + " gamma mean", near(out["gamma025_vs_gamma1"][arm]["delta"], gamma["mean_difference"]))
        check(arm + " gamma interval", near(out["gamma025_vs_gamma1"][arm]["ci95"], gamma["paired_locus_ci95"]))
    check("all-four-state neutral utility", near(out["conditional_noise_and_ceiling"]["independent_four_state_expected_neutral_utility"], a["neutral_references"]["independent_four_state"]["utility"]["mean"]))
    check("conditional neutral utility", near(out["conditional_noise_and_ceiling"]["recorded_conditional_neutral_utility"], a["neutral_references"]["conditional_on_parents"]["utility"]["mean"]))
    check("Pearson attenuation with sample variance", near(out["conditional_noise_and_ceiling"]["within_locus_pearson_attenuation_without_shared_parent_noise"], b["pearson_attenuation"]["element_macro_pearson_attenuation_ceiling"]))
    check("measured oracle utility", near(out["measured_oracle_utility"], a["policies"]["measured_oracle"]["utility"]["mean"]))
    check("neutral Monte Carlo agrees", a["neutral_max_abs_closed_form_minus_monte_carlo"] < 0.02)
    check("no Spearman ceiling field", "attainable_spearman" not in json.dumps(result))
    old = json.loads((PROJECT / "results/reanalysis-2026-11-13/reanalysis.json").read_text())
    check("gamma sweep unchanged", c == old["analysis_C_gamma_sweep"])
    check("observed policies unchanged", all(v == old["analysis_A_noise_matched_comparators"]["policies"][k] for k, v in a["policies"].items()))
    util = json.loads((RUN / "utility-report.json").read_text())["results"]
    for metric in ("restoration", "disturbance", "utility"):
        r = out["recomputed_main"][metric]
        t = util[metric]
        check("Table 1 " + metric, np.allclose(
            [r["activity"], r["aware"], r["delta"], *r["ci95"]],
            [t["activity"]["mean"], t["aware"]["mean"], t["paired_difference"], *t["paired_locus_ci95"]],
            rtol=0, atol=3e-8,
        ))
    for name, digest in result["prediction_file_sha256"].items():
        check("prediction hash " + name, hashlib.sha256((RUN / name).read_bytes()).hexdigest() == digest)
    check("analysis code hash", hashlib.sha256((PROJECT / "rescue/reanalysis.py").read_bytes()).hexdigest() == result["analysis_source_sha256"])
    check("protocol hash", hashlib.sha256((REAN / "protocol.json").read_bytes()).hexdigest() == result["protocol_sha256"])

    # Also run report/audit_numbers.py
    audit_run = subprocess.run(
        [sys.executable, str(PROJECT / "report/audit_numbers.py")],
        cwd=str(PROJECT), capture_output=True, text=True, check=True,
    )
    out["report_audit_numbers_stdout"] = audit_run.stdout.strip()
    out["checks"] = {"passed": len(checks), "failures": 0, "names": checks}
    (HERE / "reanalysis-2026-11-14-verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Reanalysis 2026-11-14 replacement verifier passed {len(checks)}/64 checks; report/audit_numbers.py OK.")


if __name__ == "__main__":
    main()
