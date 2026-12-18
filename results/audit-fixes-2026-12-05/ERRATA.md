# Historical Bundle Errata (2026-11 Archives)

All historical directories under `results/*-2026-11-*` are preserved **strictly immutable** so their internal `SHA256SUMS` and lock files remain intact. This errata ledger records all verified defects, rounding discrepancies, stale verifier paths, and methodological caveats discovered in the December 2026 forensic audit, and points to their verified replacements in `results/audit-fixes-2026-12-05/` and `results/clean-encoder-v2-2026-12-05/`.

---

## 1. Substantive Methodological Corrections

### E1. Undertrained Clean Encoder `epoch-08.pt` & `train()`/`eval()` Jensen Shift
- **Affected bundles:** `results/clean-transfer-2026-11-08/`, `results/corrected-comparison-2026-11-09/`, and every downstream replay/panel built on `selected-models.tar.gz` (`k562-replicate-and-transfer-2026-11-29`, `k562-25-to-five-and-new-loci-2026-11-29`, `hepg2-and-independent-rescue-2026-11-29`, `k562-preservation-and-prospective-2026-11-30`, `k562-screen-size-and-replication-2026-11-30`, `screen-mechanism-2026-11-30`, `paired-background-budget-2026-11-30`, `k562-reserved-background-screen-2026-11-30`, `mutation-assignment-2026-11-30`, `exact-five-rescue-2026-11-30`).
- **Root cause:** `rescue/pretrain.py` pretrained on K562-only `smooth_l1(beta=0.5)` with decoupled `AdamW(lr=1e-3, weight_decay=0.01)` at `batch_size=128` (50,520 steps, tiny `1e-5` per-step decay). Scale-invariant pre-BN/pre-ReLU weights random-walked to 3×–37× published Malinois norms (`activity.0.weight` Frobenius norm `203.74` vs published `5.48`; `encoder.4.weight` `121.59` vs `13.61`), yielding held-out chr 7/13 `R² = 0.459` (vs published `0.756`), a 6.2× parent-gap compression (`0.27` vs `1.68` log₂FC), and a `+0.336` log₂FC `train()`-vs-`eval()` Jensen shift through `Dropout(0.5757)` pre-ReLU. Downstream `transfer_v2.py` also applied `ReduceLROnPlateau` on activity loss only for both arms and selected checkpoints on a 9-locus validation `top5_utility` metric that often peaked at step 0–50.
- **Fix:** Multi-task 3-cell (`K562, HepG2, SKNSH`) decontaminated pretraining with BODA2's exact coupled L2 `Adam` and `L1KLmixed(alpha=1, beta=5)` (`rescue/upstream_data_v2.py`, `rescue/pretrain_v2.py`) plus deterministic RC-mean fine-tuning (`rescue/transfer_v3.py`), archived in `results/clean-encoder-v2-2026-12-05/`.

### E2. Zero-DNA Parent Outlier (`d052`) & Unsigned `|H - L|` Gap Formula Across K562 Replays
- **Affected bundles:** `k562-25-to-five-and-new-loci-2026-11-29`, `k562-replicate-and-transfer-2026-11-29`, `k562-preservation-and-prospective-2026-11-30`, `k562-screen-size-and-replication-2026-11-30`, `screen-mechanism-2026-11-30`, `paired-background-budget-2026-11-30`, `exact-five-rescue-2026-11-30`, `selective-five-2026-11-30`, `two-stage-full-menu-2026-11-30`, `repeat-ranking-held-loci-2026-11-30`.
- **Root cause:** In `counts-barcode_odd.tsv` (bin 0), the ref parent of `15:65714008:C:G:wC` had `plasmid_r1..r5 = 0` DNA reads vs `24` even-replicate RNA reads, producing a DESeq2 outlier `L = +9.102 ± 1.739` vs `H = +5.023 ± 0.442` (`eval_gap = -4.080`). Because `d052` is the sole eligible direction for its genomic group, it received full `1/65` weight; and because `vector()`/`components()` used unsigned `|H - L|` instead of signed `H - L`, `d052` added `+8.16` log₂FC phantom closure to every policy (`uniform5 U = +2.34`, `activity_25 U = +2.57`).
- **Impact (see `k562-replay-fixes.tsv` & `zero-dna-audit.json`):**
  - Filtering `d052` and using signed `H - L` lowers all absolute K562 utility means by `~0.04` log₂FC: `activity_25` flips from `+0.0163 [-0.100, +0.151]` to `−0.0274 [−0.129, +0.078]`, `aware_25` moves from `−0.0217` to `−0.0651 [−0.146, +0.015]`, `aware_b100`/`activity_b100` flip from `+0.021` to `−0.008`, and `exact-five-rescue` `assisted_0.20` moves from `−0.0620 [−0.157, +0.040]` to `−0.0974 [−0.181, −0.018]` (CI strictly negative).
  - Within-locus paired contrasts are stable (`activity_25 − random_25`: `+0.1279 → +0.1228`; `aware_25 − random_25`: `+0.0899 → +0.0851`; `measured/disjoint − shared`: `−0.2099 → −0.2398`, stronger).
  - HepG2 dense (178 cases) and K562 reserved (56 cases) have **0** zero-DNA parents and **0** evaluation gap reversals (`|H - L|` and `H - L` are identical).

### E3. High Parent-Gap Reversal Rates in Independent GSE349490 Evaluation
- **Affected bundle:** `results/hepg2-and-independent-rescue-2026-11-29/independent.py:125-138`.
- **Root cause:** Without an external parent screen, orienting alleles on the discovery split and scoring with unsigned `|H - L|` masks evaluation parent-gap reversals (`evaluation_signed_gap < 0`), which occur in **34.5%** (`628/1,822` `KtoK`), **31.5%** (`106/336` `GtoG` QC), **37.5%** (`357/952` `KtoG` QC), and **40.0%** (`725/1,814` original-K-to-QC-G) of disjoint pair-directions.
- **Impact (see `gse349490-reversal-fixes.tsv`):** Under signed `H - L`, disjoint `gate_utility` worsens sharply: `KtoK` `−0.0523 → −0.0855 [−0.1024, −0.0701]`, `GtoG (QC)` `−0.0806 → −0.1498 [−0.2010, −0.1048]`, `KtoG (QC)` `−0.0357 → −0.0558 [−0.0702, −0.0423]`, `original-K-to-QC-G` `−0.0564 → −0.1082 [−0.1294, −0.0886]`.

### E4. Degenerate Zero-Plateau Tie Control (`blind` / `common`) in Paired-Background Budget Study
- **Affected bundle:** `results/paired-background-budget-2026-11-30/experiment.py:73-77` and `README.md`.
- **Root cause:** `blind = (full + reversed_score) / 2 <= 0` achieves a flat zero plateau for every edit with `ΔL, ΔH ∈ [0, g]`, causing massive cutoff ties (`177/218 = 81.2%` K562 `activity` cases, median `155` tied candidates; `127/178 = 71.3%` HepG2 `hep_activity`, median `73`). Historical `scrambled.py` only ran K562 `activity` as a late sensitivity note.
- **Impact (see `paired-budget-control-fixes.tsv`):** Under the non-degenerate randomized-assignment (`scrambled`, 2,048 draws/menu) control across all 4 heads (`clean_signed`), `full − scrambled` is cut more than in half vs `full − blind`:
  - K562 `activity` (`all`): `+0.0403 [+0.0047, +0.0803]` (vs `blind +0.1034`); `distal`: `+0.0149 [−0.0136, +0.0442]`; `direct`: `−0.0569 [−0.1172, +0.0001]`.
  - K562 `aware` (`all`): `+0.0355 [−0.0029, +0.0755]` (vs `blind +0.0720`, crosses 0); `distal`: `+0.0071 [−0.0258, +0.0374]`.
  - HepG2 `hep_activity` (`all`): `+0.0274 [+0.0002, +0.0556]` (vs `blind +0.0539`); `distal`: `+0.0042 [−0.0371, +0.0411]`.
  - HepG2 `hep_contrast` (`all`): `+0.0089 [−0.0186, +0.0378]`; `distal`: `+0.0082 [−0.0360, +0.0552]`.

### E5. Deterministic Row-Index Tie-Breaking on `additive` Baseline in Mutation-Assignment Study
- **Affected bundle:** `results/mutation-assignment-2026-11-30/k562.py:64`.
- **Root cause:** `additive` predictions tied at the top-5 cutoff in **41/50** lesion panels (median tie size `9`, max `426`), and `np.lexsort((menu, -score))` broke ties by smallest candidate row index (low sequence coordinate) rather than averaging uniformly over the tied set.
- **Impact (see `mutation-assignment-and-ci-audits.json`):** Exact uniform integration over tied cutoffs flips `additive` assignment advantage from `−0.0031 [−0.0334, +0.0361]` to **`+0.0212 [+0.0007, +0.0545]`** and narrows `aware − additive` from `+0.1260 [−0.0243, +0.3252]` to **`+0.1017 [−0.0528, +0.3055]`**.

---

## 2. Historical Verifier Gaps & Text/Rounding Errata

| Bundle & Location | Recorded in Historical Archive | Verified Ground Truth | Status / Fix |
|---|---|---|---|
| `results/reanalysis-2026-11-14-corrected/verify.py:162` | Reads `report/interim.pdf` (fails `FileNotFoundError`) | File was renamed to `report/COMS_W4762_Interim_Report_Xiang_Fu.pdf` | Replaced cleanly by `verify_reanalysis_2026_11_14.py` (`64/64` + `108/108` pass) |
| `results/reanalysis-2026-11-14-corrected/README.md:60` | States `102/102` checks in `report/audit_numbers.py` | `report/audit_numbers.py` actually runs `108/108` checks | Documented here; verified `108/108` |
| `results/mutation-assignment-2026-11-30/verify.py` | Does not verify `gap_control.py` outputs | Independently recomputed `gap-only-{choices,case-scores,summary}` from raw predictions & fits | Verified in `fix_mutation_assignment_ties_and_audits.py` (`max_abs_err = 0.0`) |
| `results/two-stage-full-menu-2026-11-30/verify_run.py` | Does not verify bootstrap 95% / 97.5% CIs | Independently recomputed all `estimates`, `contrasts`, `ceilings` CIs | Verified in `fix_mutation_assignment_ties_and_audits.py` (`exact max_abs_err = 0.0`) |
| `results/repeat-ranking-held-loci-2026-11-30/verify.py` | Does not verify bootstrap 95% CIs | Independently recomputed all `estimates`, `contrasts` CIs & exact McNemar p-values | Verified in `fix_mutation_assignment_ties_and_audits.py` (`exact max_abs_err = 0.0`) |
| `results/two-stage-full-menu-2026-11-30/README.md:55` | States *"two archived folds"* (`two_full` / `worst_full`) | Actually spans **all 5 folds** (5-fold stratified groups) | Typo documented here |
| `results/paired-background-budget-2026-11-30/README.md:36` | States `−0.085` for `disturbance35 − both25` (K562 `activity` distal) | Exact archived value in `estimates.tsv` is `-0.083224` (`−0.083`) | Rounding typo documented here |
| `results/k562-replicate-and-transfer-2026-11-29/README.md:37` | States `−0.5353` | Exact archived value is `-0.535249` (`−0.5352`) | Rounding typo documented here |
