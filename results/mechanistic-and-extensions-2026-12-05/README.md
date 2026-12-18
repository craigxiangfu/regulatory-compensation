# Mechanistic Interpretability, Upstream-Matched Baselines, and Dev Extensions (2026-12-05)

Read-only mechanistic analyses on locked clean Malinois v2 checkpoints/predictions plus dense-only extensions.
Preserves all historical archives, `results/audit-fixes-2026-12-05/`, `results/clean-encoder-v2-2026-12-05/`, and the write-once lock on the 14 reserved multi-background elements (zero newly trained models evaluated on reserved elements).

## Contents

1. **`mechanistic-distance-decay.json`** (`rescue/mechanistic_v2.py`) — Interaction Spearman $\rho$ (with 95% locus bootstrap CIs) stratified by distance from the focal variant (`1-5`, `6-10`, `11-20`, `21-50`, `>50` bp and `<=10` vs `>10` bp) across all 101 dense K562 loci and all 12 oriented reserved designs.
   - `1-5 bp`: Dense `0.467 [0.396, 0.536]` (`activity`), `0.472` (`aware`), `0.470` (`aware_resolved15`); Reserved `0.571 [0.441, 0.700]`.
   - `>50 bp`: Dense `0.064 [0.040, 0.088]` (`activity`), `0.066` (`aware`), `0.071` (`aware_resolved15`); Reserved `0.049 [0.022, 0.073]`.
   - Proximal (`<=10 bp`, 10.1% of menu): Dense `0.418` (`45.4%` of v2 top-5 vs `29.2%` oracle); Reserved `0.476` (`40.6%` vs `25.0%` oracle).
2. **`zero-interaction-ablation.json`** (`rescue/mechanistic_v2.py`) — Exact analytical uniform-tie zero-interaction ablation ($\hat{\Delta}_H = \hat{\Delta}_L = \frac{1}{2}(\hat{\Delta}_H + \hat{\Delta}_L)$) on locked dense 63-locus and reserved 10-locus predictions.
   - Dense 63 loci: Additive filtering (`Zero-I − Random`) = `+0.262`; Epistasis gain (`Full − Zero-I`) = `+0.210 [+0.083, +0.351]` (`activity`), `+0.218` (`aware`), `+0.216` (`aware_resolved15`).
   - Reserved 10 loci: Additive filtering = `+0.266` (identical transfer); Epistasis gain = `-0.033 [-0.150, +0.076]` (`activity`), `-0.082` (`aware`), `-0.101` (`aware_resolved15`).
3. **`saliency-ism-case-studies.json`** (`rescue/mechanistic_v2.py`) — Reverse-complement-averaged input-gradient saliency ($\nabla_x \hat{y} \cdot x$) and full 200-bp ISM profiles on unseen outer-fold loci (`7:139875230:C:T:wC`, `20:61464184:C:T:wC`, `14:65796846:G:C:wC`, `14:78023519:C:G:wC`).
   - On `7:139875230:C:T:wC` (fold 1, $D = 3.00$), `100 T->C` creates a *de novo* repressor motif (`AATTA -> AATCA`, negative saliency `-0.80` to `-1.04` at positions 97–100); clean v2 places all 5 picks at positions 98–99 (`U = +2.15` vs `+2.50` oracle).
4. **`reserved-paradox.json`** (`rescue/mechanistic_v2.py`) — Per-locus breakdown of all 10 eligible reserved loci versus the 63 eligible dense K562 loci.
   - Oracle ceiling: `+0.585` reserved vs `+0.749` dense.
   - Post-hoc haplotype variant-separation split: `6/6` positive epistasis gain when `sep >= 14 bp` (mean `+0.096`, utility `-0.086`) vs `4/4` negative when `sep <= 13 bp` (mean `-0.228`, utility `-0.575`), Fisher exact $p = 0.0048$.
5. **`upstream-matched-baselines.json`** (`rescue/global_epistasis_v2.py`) — 5-fold CV out-of-sample baselines sharing the exact frozen 608k Malinois v2 encoder (`k562-epoch-26.pt`):
   - Smooth monotone global epistasis: `U = -0.155 [-0.252, -0.052]`, `R = 14.1%` (`v2 activity` beats by `+0.173 [+0.050, +0.306]`).
   - Isotonic monotone global epistasis: `U = -0.134 [-0.229, -0.037]`, `R = 12.7%` (`v2 activity` beats by `+0.151 [+0.038, +0.270]`).
   - Frozen 1000-D shared trunk ridge probe: `U = -0.014 [-0.161, +0.148]`, `R = 23.2%` (`v2 activity` adds `+0.032 [-0.042, +0.106]`).
6. **`proximal-and-weight-dev-study.json`** (`rescue/proximal_dev_extension.py`) — Strictly development-only (folds 0 & 1 validation partitions, seed 4762, zero outer-test or reserved access) sweep of proximal-only (`<=10 bp`) and 2x–10x stronger interaction/preference weights (`aware_prox10`, `aware_strong2`, `aware_strong5`, `aware_prox10_strong2`, `aware_resolved15_strong2`). None beat `activity-only` (`-0.027` activity-selected / `+0.149` utility-selected) or `aware_resolved15` (`-0.005` activity-selected).
