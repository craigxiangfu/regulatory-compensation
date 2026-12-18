#!/usr/bin/env python3
"""Automated numerical transcription, style, and format audit for report/final.tex."""
from __future__ import annotations

import json
import re
import sys
import zlib
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
TEX = (PROJ / "report/final.tex").read_text()

checks: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    checks.append((name, bool(cond), detail))


def load_json(rel: str) -> dict:
    return json.loads((PROJ / rel).read_text())


def check_num(label: str, val: float, expected_str: str, tol: float = 0.0015) -> None:
    parsed = float(expected_str.replace("$", "").replace("\\%", "").replace("%", "").replace("+", "").replace("{,}", ""))
    in_tex = expected_str in TEX
    close = abs(val - parsed) <= tol
    check(label, in_tex and close, f"source={val:.6f}, tex_str={expected_str!r}, in_tex={in_tex}, diff={abs(val - parsed):.6f}")


# 1. Load every verified JSON source
eda = load_json("report/figures/eda-stats.json")
v1_pre = load_json("results/clean-transfer-2026-11-08/pretraining/results.json")
v1_ep8 = [h for h in v1_pre["history"] if h["epoch"] == 8][0]["validation"]
v1_u = load_json("results/corrected-comparison-2026-11-09/utility-report.json")["results"]
v1_pol = load_json("results/corrected-comparison-2026-11-09/policy-audit.json")
v1_res = load_json("results/k562-replicate-and-transfer-2026-11-29/reserved-results.json")
ra = load_json("results/reanalysis-2026-11-14-corrected/reanalysis.json")

enc = load_json("results/clean-encoder-v2-2026-12-05/encoder-audit.json")
dev = load_json("results/clean-encoder-v2-2026-12-05/dev-loss-study.json")
ng_u = load_json("results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json")
ng_a = load_json("results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-activity-results.json")
v2_pol = load_json("results/clean-encoder-v2-2026-12-05/policy-audit.json")
v2_ind = load_json("results/clean-encoder-v2-2026-12-05/independent-audit.json")
v2_res = load_json("results/clean-encoder-v2-2026-12-05/reserved-confirmation/reserved-results.json")

mech_dd = load_json("results/mechanistic-and-extensions-2026-12-05/mechanistic-distance-decay.json")
mech_zi = load_json("results/mechanistic-and-extensions-2026-12-05/zero-interaction-ablation.json")
mech_sal = load_json("results/mechanistic-and-extensions-2026-12-05/saliency-ism-case-studies.json")
mech_rp = load_json("results/mechanistic-and-extensions-2026-12-05/reserved-paradox.json")
mech_t2 = load_json("results/mechanistic-and-extensions-2026-12-05/upstream-matched-baselines.json")
mech_t1 = load_json("results/mechanistic-and-extensions-2026-12-05/proximal-and-weight-dev-study.json")
abst_v2 = load_json("results/abstention-and-hepg2-2026-12-06/abstention-policy-v2.json")
hepg2_v2 = load_json("results/abstention-and-hepg2-2026-12-06/hepg2-v2-replication.json")

# --- Section 2: EDA & Dataset ---
check("EDA: 68,026 quartets", "68{,}026" in TEX and v2_ind["checks"]["complete_k562_quartets"] == 68026)
check("EDA: 60,267 candidates", "60{,}267" in TEX and eda["candidates_total"] == 60267)
check("EDA: 101 oriented, 63 eligible", "101" in TEX and "63" in TEX and eda["eligible_elements"] == 63)
check_num("EDA: median gap 0.635", eda["D_median"], "0.635")
check_num("EDA: Pearson dH/dL 0.657", eda["corr_dH_dL"], "0.657")
check_num("EDA: median interaction SE 0.223", eda["I_median_SE"], "0.223")
check_num("EDA: 15.3% > 1.96 SE", 100.0 * eda["frac_I_beyond_2se"], "15.3", tol=0.1)
check("Upstream counts 608,234 / 61,316", "608{,}234" in TEX and "61{,}316" in TEX)
check("Methods: exact minibatch size 8 loci x 8 edits", "eight loci with eight uniform candidate edits" in TEX)

# --- Encoder v1 vs v2 ---
check_num("v1 chr7/13 R2", v1_ep8["r2"], "0.463")
check_num("v1 chr7/13 MAE", v1_ep8["mae"], "0.577")
check_num("v1 chr7/13 Spearman", v1_ep8["spearman"], "0.641")
check_num("v2 chr7/13 K562 R2", enc["v2_pretraining_validation"]["K562"]["r2"], "0.734")
check_num("v2 chr7/13 K562 Pearson", enc["v2_pretraining_validation"]["K562"]["pearson"], "0.860")
check_num("v2 chr7/13 K562 Spearman", enc["v2_pretraining_validation"]["K562"]["spearman"], "0.780")
check_num("v2 chr7/13 HepG2 R2", enc["v2_pretraining_validation"]["HepG2"]["r2"], "0.735")
check_num("v2 chr7/13 SKNSH R2", enc["v2_pretraining_validation"]["SKNSH"]["r2"], "0.733")
check_num("v1 lin1 norm", enc["old_v1_epoch08"]["parameter_norms"]["lin1_weight_norm"], "204", tol=0.5)
check_num("v2 lin1 norm", enc["clean_v2"]["parameter_norms"]["lin1_weight_norm"], "1.61", tol=0.01)
check_num("v1 Jensen shift", enc["old_v1_epoch08"]["jensen_diagnostic"]["mean_jensen_shift"], "-0.144")
check_num("v2 Jensen shift", enc["clean_v2"]["jensen_diagnostic"]["mean_jensen_shift"], "-0.001")
check_num("v2 zero-shot act Spearman", enc["clean_v2"]["zero_shot_k562_101_loci"]["activity"]["spearman"], "0.609")
check_num("v2 zero-shot dH Spearman", enc["clean_v2"]["zero_shot_k562_101_loci"]["high_effect"]["spearman"], "0.510")
check_num("v2 zero-shot dL Spearman", enc["clean_v2"]["zero_shot_k562_101_loci"]["low_effect"]["spearman"], "0.466")
check_num("v2 zero-shot I Spearman", enc["clean_v2"]["zero_shot_k562_101_loci"]["interaction"]["spearman"], "0.153")
check_num("v2 zero-shot utility", enc["clean_v2"]["zero_shot_k562_101_loci"]["top5_eligible"]["utility"]["mean"], "-0.022")
check_num("v2 zero-shot restoration %", 100 * enc["clean_v2"]["zero_shot_k562_101_loci"]["top5_eligible"]["restoration"]["mean"], "22.5", tol=0.1)
check_num("v1 zero-shot utility", enc["old_v1_epoch08"]["zero_shot_k562_101_loci"]["top5_eligible"]["utility"]["mean"], "-0.385")

# --- Random & v1 baselines on 63 loci ---
rand63 = ra["analysis_A_comparators_and_noise_references"]["policies"]["random_edit"]
check_num("Random 63-locus utility", rand63["utility"]["mean"], "-0.454")
check_num("Random 63-locus restoration %", 100 * rand63["restoration"]["mean"], "-9.19", tol=0.02)
check_num("Random 63-locus disturbance", rand63["disturbance"]["mean"], "0.381")
check_num("v1 activity utility", v1_u["utility"]["activity"]["mean"], "-0.421")
check_num("v1 aware utility", v1_u["utility"]["aware"]["mean"], "-0.412")
check_num("v1 aware-activity utility", v1_u["utility"]["paired_difference"], "+0.009")

# --- Clean v2 5-fold x 3-seed K562 (fixed & nested) ---
f1 = ng_u["fixed_gamma_1"]
ng = ng_u["nested_gamma"]
nmf = ng_u["nested_minus_fixed_by_arm"]["utility"]
diag = ng_u["outer_element_macro_diagnostics"]

check_num("v2 fixed activity utility", f1["utility"]["levels"]["activity"]["mean"], "+0.018")
check_num("v2 fixed aware utility", f1["utility"]["levels"]["aware"]["mean"], "+0.028")
check_num("v2 fixed res15 utility", f1["utility"]["levels"]["aware_resolved15"]["mean"], "+0.027")
check_num("v2 fixed activity restoration %", 100 * f1["restoration"]["levels"]["activity"]["mean"], "25.0", tol=0.1)
check_num("v2 fixed aware restoration %", 100 * f1["restoration"]["levels"]["aware"]["mean"], "25.7", tol=0.1)
check_num("v2 fixed res15 restoration %", 100 * f1["restoration"]["levels"]["aware_resolved15"]["mean"], "25.2", tol=0.1)
check_num("v2 fixed activity disturbance", f1["disturbance"]["levels"]["activity"]["mean"], "0.415")
check_num("v2 fixed aware disturbance", f1["disturbance"]["levels"]["aware"]["mean"], "0.411")
check_num("v2 fixed res15 disturbance", f1["disturbance"]["levels"]["aware_resolved15"]["mean"], "0.398")
check_num("v2 fixed aware-activity", f1["utility"]["paired_arm_contrasts"]["aware_minus_activity"]["mean"], "+0.010")
check_num("v2 fixed res15-activity", f1["utility"]["paired_arm_contrasts"]["aware_resolved15_minus_activity"]["mean"], "+0.009")
check_num("v2 fixed res15-aware", f1["utility"]["paired_arm_contrasts"]["aware_resolved15_minus_aware"]["mean"], "-0.001")
check("All 6 v2 fixed+nested arm contrasts equivalent within +-0.10", all(
    c["equivalent_within_margin"] and c["crossed_equivalent_within_margin"]
    for grp in (f1["utility"]["paired_arm_contrasts"], ng["utility"]["paired_arm_contrasts"])
    for c in grp.values()
))

check_num("v2 nested activity utility", ng["utility"]["levels"]["activity"]["mean"], "+0.016")
check_num("v2 nested aware utility", ng["utility"]["levels"]["aware"]["mean"], "+0.037")
check_num("v2 nested res15 utility", ng["utility"]["levels"]["aware_resolved15"]["mean"], "+0.035")
check_num("v2 nested-fixed activity", nmf["activity"]["mean"], "-0.002")
check_num("v2 nested-fixed aware", nmf["aware"]["mean"], "+0.009")
check_num("v2 nested-fixed res15", nmf["aware_resolved15"]["mean"], "+0.008")
check_num("v2 interaction Spearman activity", diag["activity"]["interaction_spearman"], "0.149")
check_num("v2 interaction Spearman aware", diag["aware"]["interaction_spearman"], "0.146")
check_num("v2 interaction Spearman res15", diag["aware_resolved15"]["interaction_spearman"], "0.151")

# Reversal accuracy & generic activation
check_num("v1 reversal accuracy activity %", 100 * v1_pol["reliable_reversal_subset"]["element_macro_seed_averaged"]["activity"]["both_effect_signs_correct"], "26.4", tol=0.1)
check_num("v1 reversal accuracy aware %", 100 * v1_pol["reliable_reversal_subset"]["element_macro_seed_averaged"]["aware"]["both_effect_signs_correct"], "24.2", tol=0.1)
check_num("v2 reversal accuracy activity %", 100 * v2_pol["reliable_reversal_subset"]["element_macro_seed_averaged"]["activity"]["both_effect_signs_correct"], "49.7", tol=0.1)
check_num("v2 reversal accuracy aware %", 100 * v2_pol["reliable_reversal_subset"]["element_macro_seed_averaged"]["aware"]["both_effect_signs_correct"], "48.6", tol=0.1)
check_num("v2 generic activation utility", v2_pol["policies"]["activity"]["generic_increase_low_activity"]["utility_per_five_slots"], "-0.260")
check_num("v2 abstain<=0.50 utility activity", v2_pol["policies"]["activity"]["abstain_predicted_disturbance_le_0.5"]["utility_per_five_slots"], "+0.039")

# --- NEW M1-M3 Mechanistic & T2 Upstream-Matched Baselines ---
zi_d = mech_zi["dense_63_loci"]["activity"]
zi_r = mech_zi["reserved_10_loci"]["activity"]
check_num("M1B: Dense Zero-I utility", zi_d["zeroI_utility"]["mean"], "-0.192")
check_num("M1B: Dense additive filter gain", zi_d["additive_filter_gain_zeroI_minus_random"]["mean"], "+0.262")
check_num("M1B: Dense epistasis gain", zi_d["epistasis_gain_full_minus_zeroI"]["mean"], "+0.210")
check_num("M1B: Reserved Zero-I utility", zi_r["zeroI_utility"]["mean"], "-0.248")
check_num("M1B: Reserved additive filter gain", zi_r["additive_filter_gain_zeroI_minus_random"]["mean"], "+0.266")
check_num("M1B: Reserved epistasis gain (activity)", zi_r["epistasis_gain_full_minus_zeroI"]["mean"], "-0.033")
check_num("M1B: Reserved epistasis gain (aware)", mech_zi["reserved_10_loci"]["aware"]["epistasis_gain_full_minus_zeroI"]["mean"], "-0.082")
check_num("M1B: Reserved epistasis gain (res15)", mech_zi["reserved_10_loci"]["aware_resolved15"]["epistasis_gain_full_minus_zeroI"]["mean"], "-0.101")

check_num("T2: Global epistasis smooth U", mech_t2["models"]["v2_global_epistasis_smooth"]["utility"]["mean"], "-0.155")
check_num("T2: Global epistasis isotonic U", mech_t2["models"]["v2_global_epistasis_isotonic"]["utility"]["mean"], "-0.134")
check_num("T2: Frozen 1000-D ridge probe U", mech_t2["models"]["v2_frozen_ridge_probe"]["utility"]["mean"], "-0.014")
check_num("T2: v2 activity - global smooth", mech_t2["paired_contrasts_63_loci"]["v2_activity_minus_global_epistasis_smooth"]["mean"], "+0.173")
check_num("T2: v2 activity - global isotonic", mech_t2["paired_contrasts_63_loci"]["v2_activity_minus_global_epistasis_isotonic"]["mean"], "+0.151")
check_num("T2: v2 activity - frozen probe", mech_t2["paired_contrasts_63_loci"]["v2_activity_minus_frozen_v2_ridge_probe"]["mean"], "+0.032")

dd_d = mech_dd["dense_k562"]
dd_r = mech_dd["reserved_k562"]
check_num("M1A: Dense 1-5bp I_rho", dd_d["fine_bins"]["1-5 bp"]["arms"]["activity"]["interaction_spearman"]["mean"], "0.467")
check_num("M1A: Reserved 1-5bp I_rho", dd_r["fine_bins"]["1-5 bp"]["arms"]["activity"]["interaction_spearman"]["mean"], "0.571")
check_num("M1A: Dense >50bp I_rho", dd_d["fine_bins"][">50 bp"]["arms"]["activity"]["interaction_spearman"]["mean"], "0.064")
check_num("M1A: Reserved >50bp I_rho", dd_r["fine_bins"][">50 bp"]["arms"]["activity"]["interaction_spearman"]["mean"], "0.049")
check_num("M1A: Dense prox<=10bp I_rho", dd_d["prox_vs_dist"]["proximal_le10"]["arms"]["activity"]["interaction_spearman"]["mean"], "0.418")
check_num("M1A: Reserved prox<=10bp I_rho", dd_r["prox_vs_dist"]["proximal_le10"]["arms"]["activity"]["interaction_spearman"]["mean"], "0.476")
check_num("M1A: Dense prox top5 %", 100 * dd_d["prox_vs_dist"]["proximal_le10"]["arms"]["activity"]["top5_fraction"]["mean"], "45.4", tol=0.1)

c1 = mech_sal["cases"]["motif_repair_proximal"]
c2 = mech_sal["cases"]["saturation_distal"]
check_num("M2: chr7:139.88M top5 utility", c1["top5_nominated_mean_u"], "+2.15", tol=0.01)
check_num("M2: chr7:139.88M oracle utility", c1["top5_oracle_mean_u"], "+2.50", tol=0.01)
check_num("M2: chr20:61.46M top5 utility", c2["top5_nominated_mean_u"], "+1.88", tol=0.01)
check_num("M2: chr20:61.46M oracle utility", c2["top5_oracle_mean_u"], "+2.47", tol=0.01)

check_num("M3: Dense oracle ceiling", mech_rp["dense_63_summary"]["oracle_top5_utility"]["mean"], "+0.749")
check_num("M3: Reserved oracle ceiling", mech_rp["reserved_10_summary"]["oracle_top5_utility"]["mean"], "+0.585")

# --- T1 Development Extensions ---
t1a = mech_t1["extension_activity_selected"]
t1u = mech_t1["extension_utility_selected"]
check_num("T1: aware_prox10 act-sel U", t1a["aware_prox10"]["top5_utility"], "-0.044")
check_num("T1: aware_strong2 act-sel U", t1a["aware_strong2"]["top5_utility"], "-0.096")
check_num("T1: aware_strong5 act-sel U", t1a["aware_strong5"]["top5_utility"], "-0.029")
check_num("T1: aware_prox10_strong2 act-sel U", t1a["aware_prox10_strong2"]["top5_utility"], "-0.056")
check_num("T1: aware_resolved15_strong2 act-sel U", t1a["aware_resolved15_strong2"]["top5_utility"], "-0.061")
check_num("T1: ref activity util-sel U", mech_t1["reference_locked_dev_utility_selected"]["activity"]["top5_utility"], "+0.149")
check_num("T1: aware_prox10 util-sel U", t1u["aware_prox10"]["top5_utility"], "+0.042")
check_num("T1: aware_strong2 util-sel U", t1u["aware_strong2"]["top5_utility"], "+0.091")

# --- Component 2: 14 Reserved Elements ---
r_f1 = v2_res["rules"]["fixed_gamma_1"]["all_eligible"]
r_lg = v2_res["rules"]["locked_global_gamma"]["all_eligible"]
r_tr = v2_res["rules"]["fixed_gamma_1"]["both_eligible"]["paired"]
r_diag = v2_res["element_macro_diagnostics"]

check_num("Reserved random utility", r_f1["levels"]["random"]["utility"]["mean"], "-0.515")
check_num("Reserved v1 activity utility", v1_res["all_eligible"]["activity_fixed"]["utility"]["mean"], "-0.495")
check_num("Reserved v1 aware utility", v1_res["all_eligible"]["aware_fixed"]["utility"]["mean"], "-0.445")
check_num("Reserved v2 zero-shot utility", r_f1["levels"]["zero_shot_same"]["utility"]["mean"], "-0.376")
check_num("Reserved v2 activity utility", r_f1["levels"]["activity_same"]["utility"]["mean"], "-0.282")
check_num("Reserved v2 aware utility", r_f1["levels"]["aware_same"]["utility"]["mean"], "-0.329")
check_num("Reserved v2 res15 utility", r_f1["levels"]["aware_resolved15_same"]["utility"]["mean"], "-0.351")
check_num("Reserved v2 activity - random", r_f1["paired"]["activity_same_minus_random"]["utility"]["mean"], "+0.233")
check_num("Reserved v2 aware - random", r_f1["paired"]["aware_same_minus_random"]["utility"]["mean"], "+0.185")
check_num("Reserved v2 res15 - random", r_f1["paired"]["aware_resolved15_same_minus_random"]["utility"]["mean"], "+0.163")
check_num("Reserved v2 aware - activity", r_f1["paired"]["aware_same_minus_activity_same"]["utility"]["mean"], "-0.048")
check_num("Reserved v2 res15 - activity", r_f1["paired"]["aware_resolved15_same_minus_activity_same"]["utility"]["mean"], "-0.070")
check_num("Reserved v2 activity global gamma*=0.5", r_lg["levels"]["activity_same"]["utility"]["mean"], "-0.377")
check_num("Reserved v2 res15 global gamma*=0.5", r_lg["levels"]["aware_resolved15_same"]["utility"]["mean"], "-0.415")
check_num("Reserved transport activity", r_tr["activity_transport_minus_activity_same"]["utility"]["mean"], "-0.050")
check_num("Reserved transport aware", r_tr["aware_transport_minus_aware_same"]["utility"]["mean"], "-0.052")
check_num("Reserved transport res15", r_tr["aware_resolved15_transport_minus_aware_resolved15_same"]["utility"]["mean"], "-0.048")
check_num("Reserved transport zero-shot", r_tr["zero_shot_transport_minus_zero_shot_same"]["utility"]["mean"], "-0.012")
check_num("Reserved int Spearman activity", r_diag["activity"]["interaction_spearman"], "0.193")
check_num("Reserved int Spearman aware", r_diag["aware"]["interaction_spearman"], "0.202")
check_num("Reserved int Spearman res15", r_diag["aware_resolved15"]["interaction_spearman"], "0.210")

# --- Appendix C & D ---
dm = dev["macro_activity_selected_validation"]
check_num("Dev study activity int_rho", dm["activity"]["interaction_spearman"], "0.161")
check_num("Dev study aware int_rho", dm["aware"]["interaction_spearman"], "0.166")
check_num("Dev study invvar int_rho", dm["aware_invvar"]["interaction_spearman"], "0.151")
check_num("Dev study res15 int_rho", dm["aware_resolved15"]["interaction_spearman"], "0.169")
check_num("Dev study res15 utility", dm["aware_resolved15"]["top5_utility"], "-0.005")
check_num("Act-sel nested activity", ng_a["nested_gamma"]["utility"]["levels"]["activity"]["mean"], "+0.042")
check_num("Act-sel nested aware", ng_a["nested_gamma"]["utility"]["levels"]["aware"]["mean"], "+0.024")
check_num("Act-sel nested res15", ng_a["nested_gamma"]["utility"]["levels"]["aware_resolved15"]["mean"], "+0.037")

# --- Option 1: Selective-Editing Confidence Abstention (v2) ---
ab_s = abst_v2["dense_k562"]["slot"]
ab_g = ab_s["global_locked_outer_test"]["arms"]
ab_n = ab_s["nested_outer_test"]["arms"]
ab_r = abst_v2["reserved_posthoc_dev_locked_check"]["slot"]
check_num("Abst K562 global activity U", ab_g["activity"]["utility_mean"], "+0.128")
check_num("Abst K562 global activity gain", ab_g["activity"]["gain_vs_always_edit"], "+0.110")
check_num("Abst K562 global activity cov%", 100 * ab_g["activity"]["slot_coverage"], "49.9", tol=0.1)
check_num("Abst K562 global activity slotU", ab_g["activity"]["per_slot_conditional_utility"], "+0.256")
check_num("Abst K562 global activity condR%", 100 * ab_g["activity"]["conditional_restoration"], "37.3", tol=0.1)
check_num("Abst K562 global aware U", ab_g["aware"]["utility_mean"], "+0.136")
check_num("Abst K562 global aware cov%", 100 * ab_g["aware"]["slot_coverage"], "53.2", tol=0.1)
check_num("Abst K562 global res15 U", ab_g["aware_resolved15"]["utility_mean"], "+0.141")
check_num("Abst K562 global res15 cov%", 100 * ab_g["aware_resolved15"]["slot_coverage"], "54.3", tol=0.1)
check_num("Abst K562 nested activity U", ab_n["activity"]["utility_mean"], "+0.117")
check_num("Abst K562 nested aware U", ab_n["aware"]["utility_mean"], "+0.120")
check_num("Abst K562 nested res15 U", ab_n["aware_resolved15"]["utility_mean"], "+0.136")
ab_c75 = [r for r in ab_s["risk_coverage_curve"]["activity"] if r["tau_label"] == "0.75"][0]
ab_c50 = [r for r in ab_s["risk_coverage_curve"]["activity"] if r["tau_label"] == "0.50"][0]
check_num("Abst K562 tau=0.50 slotU", ab_c50["per_slot_conditional_utility"], "+1.014")
check_num("Abst K562 tau=0.75 slotU", ab_c75["per_slot_conditional_utility"], "+1.387")
check_num("Abst K562 tau=0.75 cov%", 100 * ab_c75["slot_coverage"], "6.3", tol=0.1)
check_num("Abst Reserved dev-locked activity U", ab_r["activity"]["utility_mean"], "-0.095")
check_num("Abst Reserved dev-locked activity slotU", ab_r["activity"]["per_slot_conditional_utility"], "-0.333")
check_num("Abst Reserved dev-locked activity gain", ab_r["activity"]["gain_vs_always_edit"], "+0.187")
check_num("Abst Reserved dev-locked activity cov%", 100 * ab_r["activity"]["slot_coverage"], "28.5", tol=0.1)
check_num("Abst Reserved dev-locked aware U", ab_r["aware"]["utility_mean"], "-0.106")
check_num("Abst Reserved dev-locked aware gain", ab_r["aware"]["gain_vs_always_edit"], "+0.223")
check_num("Abst Reserved dev-locked res15 U", ab_r["aware_resolved15"]["utility_mean"], "-0.144")
check_num("Abst Reserved dev-locked sep>=14 U", ab_r["activity"]["sep_ge14_mean_utility"], "-0.006")
check_num("Abst Reserved dev-locked sep<=13 U", ab_r["activity"]["sep_le13_mean_utility"], "-0.228")

# --- Option 2: Cross-Cell Clean Malinois v2 HepG2 Replication (65 Eligible Loci) ---
hf = hepg2_v2["selection_policies"]["utility"]["fixed_gamma_1"]
hng = hepg2_v2["selection_policies"]["utility"]["nested_gamma"]
hab = hepg2_v2["selection_policies"]["utility"]["selective_abstention_slot"]
check_num("HepG2 random utility", hepg2_v2["references"]["random"]["utility"]["mean"], "-0.378")
check_num("HepG2 oracle utility", hepg2_v2["references"]["oracle"]["utility"]["mean"], "+0.714")
check_num("HepG2 zero-shot utility", hepg2_v2["zero_shot"]["utility"]["mean"], "-0.145")
check_num("HepG2 zero-shot 1-5bp I_rho", hepg2_v2["zero_shot"]["distance_decay_i_rho"]["1-5 bp"]["mean"], "0.483")
check_num("HepG2 v2 activity U", hf["arms"]["activity"]["utility"]["mean"], "-0.148")
check_num("HepG2 v2 aware U", hf["arms"]["aware"]["utility"]["mean"], "-0.130")
check_num("HepG2 v2 res15 U", hf["arms"]["aware_resolved15"]["utility"]["mean"], "-0.160")
check_num("HepG2 v2 aware - activity", hf["arm_contrasts"]["aware_minus_activity"]["mean"], "+0.018")
check_num("HepG2 v2 res15 - activity", hf["arm_contrasts"]["aware_resolved15_minus_activity"]["mean"], "-0.012")
check_num("HepG2 v2 activity 1-5bp I_rho", hf["arms"]["activity"]["distance_decay_i_rho"]["1-5 bp"]["mean"], "0.475")
check_num("HepG2 v2 activity >50bp I_rho", hf["arms"]["activity"]["distance_decay_i_rho"][">50 bp"]["mean"], "0.047")
check_num("HepG2 v2 activity prox<=10bp I_rho", hf["arms"]["activity"]["distance_decay_i_rho"]["proximal_le10"]["mean"], "0.440")
check_num("HepG2 v2 flipped-orient U", hf["orientation_split"]["activity"]["flipped_vs_k562"]["mean"], "-0.527")
check_num("HepG2 v2 same-orient U", hf["orientation_split"]["activity"]["same_as_k562"]["mean"], "-0.095")
check_num("HepG2 v2 nested_gamma activity U", hng["arms"]["activity"]["utility"]["mean"], "-0.040")
check_num("HepG2 v2 nested_gamma activity delta", hng["nested_minus_fixed_by_arm"]["activity"]["mean"], "+0.108")
check_num("HepG2 v2 abst nested activity U", hab["nested_outer_test"]["arms"]["activity"]["utility_mean"], "-0.002")
check_num("HepG2 v2 abst nested aware U", hab["nested_outer_test"]["arms"]["aware"]["utility_mean"], "+0.000")
check_num("HepG2 v2 abst nested res15 U", hab["nested_outer_test"]["arms"]["aware_resolved15"]["utility_mean"], "-0.011")
check_num("HepG2 v2 abst global activity U", hab["global_locked_outer_test"]["arms"]["activity"]["utility_mean"], "+0.012")
check_num("HepG2 v2 abst global activity slotU", hab["global_locked_outer_test"]["arms"]["activity"]["per_slot_conditional_utility"], "+0.044")
check_num("HepG2 v2 abst global res15 U", hab["global_locked_outer_test"]["arms"]["aware_resolved15"]["utility_mean"], "+0.007")
check_num("HepG2 v2 abst global res15 slotU", hab["global_locked_outer_test"]["arms"]["aware_resolved15"]["per_slot_conditional_utility"], "+0.032")

# --- Format, Course Guideline & Style Guards ---
body = TEX.split("\\begin{document}")[1]
main_body = body.split("\\clearpage")[0]
check("Format: 11pt font", "\\documentclass[11pt,letterpaper]{article}" in TEX)
check("Format: 5 vector figures included", all(
    f"final_figures/{name}.pdf" in main_body
    for name in (
        "fig1_workflow",
        "fig2_data_and_encoder",
        "fig3_equivalence_and_nested_gamma",
        "fig4_mechanistic_saliency",
        "fig5_reserved_confirmation",
    )
))
check("Guidelines: zero tables cluttering main body", "\\begin{table}" not in main_body)
check("Guidelines: GitHub and Hugging Face links included", "\\CodeRepoURL" in main_body and "\\DataHubURL" in main_body)
check("Style: zero semicolons in document body", ";" not in body)
banned = ["load bearing", "load-bearing", "auditable", "leverage", "utilize", "delve",
          "paradigm", "holistic", "synergy", "actionable", "unpack"]
found_banned = [w for w in banned if w in body.lower()]
check("Style: zero banned AI/business buzzwords", len(found_banned) == 0, f"found={found_banned}")
check("Style: logical not chronological (no diary dates in main body)",
      "november" not in main_body.lower() and "december" not in main_body.lower())
check("Advisor: explicit negative-utility sentence present",
      "Picking edits unconditionally from noisy sequence predictions still does worse than doing nothing." in main_body)
check("Transparency: frozen reserved scoring disclosed",
      "once per frozen encoder under a write-once lock" in main_body)
check("Preservation: interim report untouched",
      (PROJ / "report/interim.tex").exists() and (PROJ / "report/COMS_W4762_Interim_Report_Xiang_Fu.pdf").exists())

# Verify PDF page count (exact 8 pages = 5 main body + 3 Refs/Appendices)
pdf_bytes = (PROJ / "report/COMS_W4762_Final_Report_Xiang_Fu.pdf").read_bytes()
counts = [int(m) for m in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", pdf_bytes)]
if not counts:
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.S):
        try:
            dec = zlib.decompress(m.group(1))
        except Exception:
            continue
        counts.extend(int(c) for c in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", dec))
page_count = max(counts) if counts else 0
check("Format: compiled PDF exists and is 8 pages (5 main + 3 refs/appendix)", page_count == 8, f"pages={page_count}")

passed = sum(1 for _, ok, _ in checks if ok)
failed = [(n, d) for n, ok, d in checks if not ok]
print(f"FINAL REPORT AUDIT: {passed}/{len(checks)} checks passed.")
if failed:
    for n, d in failed:
        print(f"  FAIL: {n} ({d})")
    sys.exit(1)
