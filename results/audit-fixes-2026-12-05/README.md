# Audit Fixes Bundle (2026-12-05)

This bundle resolves every newly discovered analytical, statistical, and verification defect (§3.2–§3.5) from the December 2026 forensic audit without mutating any historical `results/*-2026-11-*` archive or breaking any historical `SHA256SUMS`. (The clean multi-task encoder retraining and matched 5-fold × 3-seed downstream comparison for §3.1 are archived separately in `results/clean-encoder-v2-2026-12-05/`.)

## Scripts & Generated Outputs

1. `fix_d052_k562_replays.py` → `zero-dna-audit.json`, `k562-replay-fixes.json`, `k562-replay-fixes.tsv`
   - Audits plasmid DNA counts (`plasmid_sum == 0`) across all K562 dense (218 cases), HepG2 dense (178 cases), and K562 reserved (56 cases) splits, and quantifies signed (`H - L`) vs unsigned (`|H - L|`) evaluation parent gaps across every replay bundle.
   - Verifies `< 1e-12` reproduction of every archived mean before reporting zero-DNA-filtered and signed-gap estimates with 20,000-draw paired genomic-group bootstrap 95% CIs.
2. `fix_gse349490_reversals.py` → `gse349490-reversal-fixes.json`, `gse349490-reversal-fixes.tsv`
   - Quantifies raw and group-weighted parent-gap reversal rates in GSE349490 (`31.5%–40.0%`) and recomputes `always`, `gate`, `gate − always`, and `gate − matched random` under signed `H - L` and stratified non-reversed (`eval_gap >= 0`) vs reversed subsets (`archived max_abs_err = 0.0`).
3. `fix_paired_budget_control.py` → `paired-budget-control-fixes.json`, `paired-budget-control-fixes.tsv`
   - Quantifies `blind`/`common` zero-plateau tie degeneracy across all K562 and HepG2 heads (`64.6%–94.4%` tied cases) and runs high-precision non-degenerate randomized-assignment (`scrambled`, 8 × 256 = 2,048 draws/menu, `MCSE / bootstrap SE <= 0.031`) across **all 4 heads** (`K562 activity/aware`, `HepG2 hep_activity/hep_contrast`) for both `all` and `distal` menus, under archived, zero-DNA-filtered, and signed `H - L` regimes (`archived max_abs_err <= 2.8e-17`).
4. `fix_mutation_assignment_ties_and_audits.py` → `mutation-assignment-and-ci-audits.json`
   - Replaces deterministic row-index tie-breaking on the 41/50 tied `additive` panels in `mutation-assignment-2026-11-30` with exact uniform integration over the tied cutoff set.
   - Independently verifies `mutation-assignment-2026-11-30/gap_control.py` (`max_abs_err = 0.0`) and independently verifies all 95%/97.5% bootstrap CIs and exact tests in `two-stage-full-menu-2026-11-30` and `repeat-ranking-held-loci-2026-11-30` (`exact seed max_abs_err = 0.0`).
5. `verify_reanalysis_2026_11_14.py` → `reanalysis-2026-11-14-verification.json`
   - Clean non-mutating replacement verifier for `results/reanalysis-2026-11-14-corrected/` against renamed `report/COMS_W4762_Interim_Report_Xiang_Fu.pdf` (`64/64` independent checks + `108/108` `report/audit_numbers.py` checks).
6. `ERRATA.md` — Comprehensive errata ledger for all historical `2026-11` archives.
7. `verify_all.py` — Master verification script checking all 16 historical `SHA256SUMS` plus this bundle's `SHA256SUMS` and outputs.

## Key Corrected Numbers Summary

| Audit Item | Archived Value | Corrected Clean Value (95% CI) | Takeaway |
|---|---|---|---|
| K562 `activity_25` utility | `+0.0163 [-0.100, +0.151]` | **`−0.0274 [−0.129, +0.078]`** (`drop d052, signed`) | Flips negative; `d052` zero-DNA parent drove the positive point estimate |
| K562 `aware_25` utility | `−0.0217 [-0.119, +0.096]` | **`−0.0651 [−0.146, +0.015]`** | Drops `−0.043`; upper bound tightens sharply |
| K562 `full_screen` utility | `+0.1128 [-0.075, +0.306]` | **`+0.1027 [−0.092, +0.298]`** | Robust once corrupted `d052` is dropped (`−0.0166` only if `d052` kept under signed `H−L`) |
| K562 `activity_25 − random_25` | `+0.1279 [+0.066, +0.197]` | **`+0.1228 [+0.061, +0.193]`** | Within-locus paired contrast is stable |
| K562 `measured` disjoint − shared | `−0.2099 [−0.352, −0.086]` | **`−0.2398 [−0.385, −0.123]`** | Barcode-artifact penalty is actually *larger* without `d052` |
| K562 `exact-five` `assisted_0.20` | `−0.0620 [−0.157, +0.040]` | **`−0.0974 [−0.181, −0.018]`** | 95% CI becomes strictly negative |
| GSE349490 `KtoK` disjoint `gate_u` | `−0.0523` (34.5% reversed) | **`−0.0855 [−0.102, −0.070]`** (signed) | Reversals masked 39% of the true loss |
| GSE349490 `GtoG` QC disjoint `gate_u` | `−0.0806` (31.5% reversed) | **`−0.1498 [−0.201, −0.105]`** (signed) | Nearly 2× worse under signed orientation |
| GSE349490 `KtoG` orig→QC disjoint | `−0.0564` (40.0% reversed) | **`−0.1082 [−0.129, −0.089]`** (signed) | Nearly 2× worse under signed orientation |
| Paired-budget K562 `activity` screen vs control | `+0.1119` (vs `blind`) | **`+0.0403 [+0.005, +0.080]`** (vs `scrambled`, clean signed) | `blind` inflated gain 2.6×; distal is `+0.0149 [−0.014, +0.044]` |
| Paired-budget K562 `aware` screen vs control | `+0.079` (vs `blind`) | **`+0.0355 [−0.003, +0.076]`** (vs `scrambled`, clean signed) | Crosses zero; distal is `+0.0071 [−0.026, +0.037]` |
| Paired-budget HepG2 `hep_activity` screen | `+0.0539` (vs `blind`) | **`+0.0274 [+0.0002, +0.056]`** (vs `scrambled`) | Cut in half; distal is `+0.0042 [−0.037, +0.041]` |
| Mutation-assignment `additive` advantage | `−0.0031 [−0.033, +0.036]` | **`+0.0212 [+0.0007, +0.055]`** (uniform tie integration) | Row-index tie-breaking biased `additive` downward (`aware − additive`: `+0.1260 → +0.1017`) |
