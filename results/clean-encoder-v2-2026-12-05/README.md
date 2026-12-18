# Clean 3-Cell Malinois v2 & Advisor-Aligned Confirmation Bundle (2026-12-05)

This bundle records the complete clean multi-task encoder retraining (§3.1 remediation), the development-only evaluation of advisor-recommended signal-filtered objectives (`aware_invvar`, `aware_resolved15`), the locked 5-fold × 3-seed × 3-arm K562 comparison, **Component 1** (nested validation selection of nomination weight $\gamma$ with `±0.10` $\log_2$-unit biological equivalence testing), and **Component 2** (single write-once evaluation of the 14 reserved multi-background elements).

No historical `results/*-2026-11-*` archive was modified, and public Malinois weights were never used to initialize any model.

---

## 1. Clean 3-Cell Multi-Task Pretraining (`pretraining/`, `encoder-audit.json`)

The November 8 single-cell encoder (`epoch-08.pt`) was trained for 12 epochs on K562 alone with smooth L1 loss and AdamW (`lr = 1e-3`, `weight_decay = 0.01`, `batch_size = 128`), leaving chr 7/13 validation $R^2 = 0.463$ (`MAE = 0.577`, `predicted_sd = 0.536` vs `1.142`), extreme weight norm (`lin1_weight_norm = 203.75`), a `−0.144` $\log_2$ `train()`/`eval()` Jensen shift, and ~6× parent-gap compression.

`rescue/upstream_data_v2.py` rebuilt the decontaminated upstream dataset (`608,234` training and `61,316` chr 7/13 validation sequences, `dataset_sha256: 6f848283c0613e53526ad9cde7882dea26ac42affb6faf08a403665b2830e5cf`) with all three cell types (`K562, HepG2, SKNSH`), verifying exact sequence/partition match and `max_k562_label_diff = 0.0` against the audited single-cell dataset while keeping all 114 dense and 14 reserved task loci (plus 100 kb neighborhoods and $\ge 95\%$ sequence matches in both orientations) excluded.

`rescue/pretrain_v2.py` trained a randomly initialized 3-branch Malinois model for 28 epochs (`batch_size = 1024`, coupled L2 Adam with Gosai et al. hyperparameters, masked `L1KLmixed(alpha=1.0, beta=5.0)`, cosine schedule, `wall_seconds = 8,994.8`). **Epoch 26 (`k562-epoch-26.pt`, `sha256: c6294d7f...6d92`, extracted branch `max_abs_diff = 0.0`)** passed 4/4 competence gates:

| Metric | Old v1 (`epoch-08.pt`) | Clean 3-Cell v2 (`k562-epoch-26.pt`) |
| --- | ---: | ---: |
| Upstream chr 7/13 K562 $R^2$ / Pearson $r$ / Spearman $\rho$ | `0.463` / — / `0.641` | **`0.7339` / `0.8603` / `0.7800`** |
| Upstream chr 7/13 HepG2 $R^2$ / SKNSH $R^2$ | N/A | **`0.7348` / `0.7326`** |
| `lin1_weight_norm` / Jensen mean shift ($\log_2$) | `203.75` / `−0.144` | **`1.61` / `−0.0010`** (`−0.0022` on val) |
| Expected 1-bp contrast RMS ratio (`train/eval`) | `1.336` | **`0.975`** (`1.007` on val) |
| Zero-shot K562 101-locus activity / $\Delta_H$ / $\Delta_L$ Spearman $\rho$ | `0.440` / `0.340` / `0.302` | **`0.609` / `0.510` / `0.466`** |
| Zero-shot K562 101-locus interaction $I$ Spearman $\rho$ (pred SD) | `0.065` (`0.065`) | **`0.153` (`0.121` vs `0.366` obs)** |
| Zero-shot predicted / measured parent gap ($\log_2$, sign agreement) | `0.154 / 0.916` (`78.2%`) | **`0.453 / 0.916` (`80.2%`)** |
| Zero-shot 63-locus top-5 restoration / disturbance | `+0.9%` / `0.433` | **`+22.5% [+14.5%, +30.4%]` / `0.421`** |
| Zero-shot 63-locus top-5 net utility ($\log_2$, no edit = `0`) | `−0.385 [−0.495, −0.282]` | **`−0.022 [−0.180, +0.146]`** |

---

## 2. Development-Only Signal-Filtered Loss Study (`dev-loss-study.json`)

Following advisor feedback that most measured interactions resemble noise (`15.3%` resolved at $|I| > 1.96\,\mathrm{SE}_I$), `rescue/objective_v3.py` implemented two exact-gradient extensions:
- `aware_invvar`: weights interaction and preference terms by inverse measurement variance $(\mathrm{SE}^2 + \tau^2)^{-1}$ ($\tau = 0.05$).
- `aware_resolved15`: restricts interaction supervision to resolved quartets ($|I| \ge 1.96\,\mathrm{SE}_I$, ~15.3% of quartets) with variance-weighted preference pairs.

Evaluated strictly on fold 0 and fold 1 development partitions (`seed = 4762`, `outer_test_evaluated = false`, `reserved_evaluated = false`), `aware_resolved15` outperformed `aware_invvar` and beat both baselines on activity-selected validation utility and interaction Spearman (`i_rho = 0.1691`, `U = −0.0055`, `D = 0.507` vs `aware` `0.1662 / −0.0209`, `activity` `0.1606 / −0.0275`, `aware_invvar` `0.1513 / −0.1022`) and was promoted as the 3rd arm in the full 5-fold comparison.

---

## 3. Full Locked 5-Fold × 3-Seed × 3-Arm K562 Comparison & Component 1 (Nested $\gamma$)

All 15 `(seed, fold)` blocks (`seeds = [4762, 4763, 4764]`, `folds = 0..4`, `arms = [activity, aware, aware_resolved15]`, `lrs = [3e-5, 1e-4]`, `sweeps = 1`, `dropout_scale = 0.0`, `orientation_policy = rc_mean`, 90 checkpoints) were locked in `pre-evaluation-checkpoints.json` before outer-test or reserved inference. Independent raw-archive auditing (`independent-audit.json` and `activity-selection/independent-audit.json`) checked all `136,280` raw construct IDs (`max_abs_diff = 9.0e-18`) and `361,602` primary + `361,602` sensitivity prediction rows (`max_discrepancy <= 1.05e-6`).

### Primary Utility-Selected Checkpoints (63 eligible loci; 101 loci for diagnostics)

| Arm | Fixed $\gamma=1$ Utility ($\log_2$) | Fixed $\gamma=1$ Restoration | Fixed $\gamma=1$ Disturbance | Nested $\gamma$ Utility ($\log_2$) | Nested $\gamma$ Restoration | Nested $\gamma$ Disturbance | Interaction $\rho$ (101 loci) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `activity` | `+0.0177 [−0.130, +0.179]` | `25.0%` | `0.415` | `+0.0161 [−0.129, +0.176]` | `26.4%` | `0.440` | `0.149` |
| `aware` | `+0.0276 [−0.122, +0.191]` | `25.7%` | `0.411` | `+0.0369 [−0.107, +0.197]` | `28.2%` | `0.431` | `0.146` |
| `aware_resolved15` | `+0.0268 [−0.118, +0.185]` | `25.2%` | `0.398` | `+0.0346 [−0.108, +0.192]` | `26.6%` | `0.413` | `0.151` |

*Reference baselines on the same 63 loci:* `no_edit = 0.000`, `random = −0.454 [−0.517, −0.393]` (`R = −9.2%`, `D = 0.381`), `generic_increase_low_activity` (`activity` / `aware`) = `−0.260 / −0.247` (`D = 0.846 / 0.840`). On the 19 reliable sign-reversal edits across 12 loci (`policy-audit.json`), both effect signs are predicted correctly in `49.7%` (`activity`) and `48.6%` (`aware`) of locus-macro cases (up from `26.4% / 24.2%` in v1).

### Paired Arm Contrasts vs `±0.10` $\log_2$ Biological Equivalence Margin (`nested-gamma/nested-gamma-utility-results.json`)

| Contrast | Fixed $\gamma=1$ Paired $\Delta U$ [95% Locus CI] | Crossed Seed/Locus CI | Nested $\gamma$ Paired $\Delta U$ [95% Locus CI] | Crossed Seed/Locus CI | Equivalent within `±0.10`? |
| --- | ---: | ---: | ---: | ---: | :---: |
| `aware − activity` | `+0.0099 [−0.0346, +0.0542]` | `[−0.0440, +0.0622]` | `+0.0207 [−0.0221, +0.0642]` | `[−0.0349, +0.0807]` | **YES** (all 4 CIs) |
| `aware_resolved15 − activity` | `+0.0091 [−0.0272, +0.0445]` | `[−0.0492, +0.0626]` | `+0.0185 [−0.0174, +0.0550]` | `[−0.0369, +0.0728]` | **YES** (all 4 CIs) |
| `aware_resolved15 − aware` | `−0.0008 [−0.0407, +0.0389]` | `[−0.0602, +0.0630]` | `−0.0023 [−0.0360, +0.0332]` | `[−0.0749, +0.0677]` | **YES** (all 4 CIs) |

- **Nested $\gamma$ vs Fixed $\gamma = 1$:** Validation selected `{fold 0..4: 1.0, 1.0, 1.0, 0.25, 1.0}` for every arm. Paired utility changes (`nested − fixed`) were negligible and equivalent within `±0.10`: `activity −0.0016 [−0.0186, +0.0170]`, `aware +0.0092 [−0.0103, +0.0349]`, `aware_resolved15 +0.0078 [−0.0047, +0.0221]`.
- **Activity-selection sensitivity (`nested-gamma/nested-gamma-activity-results.json`):** Fixed $\gamma = 1$ utilities were `+0.0093 / −0.0279 / −0.0085`; nested $\gamma$ lifted all three arms to `+0.0420 / +0.0238 / +0.0370`, with all three nested pairwise locus CIs strictly inside `±0.10`.

---

## 4. Component 2 — Single Locked Evaluation on the 14 Reserved Multi-Background Elements (`reserved-confirmation/reserved-results.json`)

The 14 multi-background designs (`12` sequence-oriented, `10` eligible loci, `18` eligible backgrounds, `8` both-eligible transport loci) were never used in training or validation tuning. They were previously scored once under frozen v1 checkpoints on November 29 (`results/k562-replicate-and-transfer-2026-11-29/reserved-results.json`) and evaluated strictly once under frozen v2 checkpoints (`inference_lock_sha256: 8254fe0c...150a`, write-once guard).

- **Diagnostics (12 designs / 24 locus-backgrounds):** `hi_rho = 0.612–0.614`, `lo_rho = 0.547–0.548`, `i_rho = 0.193` (`activity`), `0.202` (`aware`), **`0.210` (`aware_resolved15`)**, `0.199` (`zero_shot`).
- **Fixed $\gamma = 1$ same-background rescue (`n = 10` eligible loci):**
  - `no_edit = 0.000`, `random = −0.515 [−0.618, −0.431]` (`R = −11.5%`, `D = 0.416`).
  - `activity_same`: **`U = −0.282 [−0.478, −0.105]`** (`R = 17.6%`, `D = 0.463`), beating `random` by **`+0.233 [+0.109, +0.350]`** (strictly above `+0.10`) and improving `+0.214` over v1 `activity` (`−0.495`).
  - `aware_same`: `U = −0.329 [−0.582, −0.122]` (`R = 16.9%`, `D = 0.499`), beating `random` by `+0.185 [+0.017, +0.334]`.
  - `aware_resolved15_same`: `U = −0.351 [−0.627, −0.122]` (`R = 15.0%`, `D = 0.496`), beating `random` by `+0.163 [−0.030, +0.334]`.
  - `zero_shot_same`: `U = −0.376 [−0.666, −0.133]` (`R = 7.2%`, `D = 0.450`).
  - **Paired contrasts ($\gamma = 1$):** `aware − activity = −0.0478 [−0.114, +0.0004]`, `aware_resolved15 − activity = −0.0697 [−0.157, −0.0038]`, `aware_resolved15 − aware = −0.0219 [−0.057, +0.015]` (equivalent).
- **Locked global $\gamma^*$ (`activity: 0.5, aware: 1.0, aware_resolved15: 0.5`):** Lowering $\gamma$ to `0.5` raised restoration (`27.3% / 24.4%`) but sharply increased disturbance (`0.647 / 0.656`), worsening utility to `−0.377` (`activity`) and `−0.415` (`aware_resolved15`).
- **Cross-background transport (`n = 8` both-eligible loci, $\gamma = 1$):** Transferring nominations to the alternate background lowered utility by `−0.050 [−0.117, +0.004]` (`activity`), `−0.052 [−0.114, −0.0001]` (`aware`), `−0.048 [−0.105, −0.001]` (`aware_resolved15`), and `−0.012 [−0.075, +0.047]` (`zero_shot`).

---

## 5. Contents & Integrity

- `protocol.json`, `pretraining/{history.jsonl, results.json}`, `encoder-audit.json`, `dev-loss-study.json`
- `pre-evaluation-checkpoints.json`, `results.json`, `independent-audit.json`, `utility-report.json`, `policy-audit.json`, `zero-shot-outer-audit.json`
- `seed-{4762,4763,4764}-fold-{0..4}/` (per-block predictions, metrics, histories, settings; heavy `.pt` checkpoints retained in `~/Library/Caches/coms-w4762-rescue/clean-comparison-v2-2026-12-05/` with SHA256 hashes recorded in `pre-evaluation-checkpoints.json`)
- `activity-selection/` (sensitivity selection rule results and independent audit)
- `nested-gamma/` (Component 1 validation locks and outer evaluations for both primary and activity selection)
- `reserved-confirmation/` (Component 2 inference lock and single locked evaluation)
- `SHA256SUMS` (verify with `(cd results/clean-encoder-v2-2026-12-05 && shasum -a 256 -c SHA256SUMS)`).
