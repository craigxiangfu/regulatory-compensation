# Corrected descriptive re-analysis — November 14, 2026

This corrects the error propagation and interpretation in the November 13 re-analysis. It uses the same
frozen predictions, locus splits, candidates, and measured endpoints. No model was retrained or reloaded.
The [protocol](protocol.json) records these corrections before recalculation, but the analysis remains
post hoc: the earlier results and test loci had already been inspected.

The current deliverable is the author's [three-page interim report](../../report/interim.pdf), with a
[self-contained Overleaf ZIP](../../report/interim-overleaf.zip). The [calculation output](reanalysis.json),
[independent verification](verification.json), and [diagnostic figure](reanalysis.pdf) are retained here.
The original [November 13 outputs](../reanalysis-2026-11-13/) remain unchanged as historical evidence.

## Corrected quantities

| Quantity | Corrected result and scope |
| --- | --- |
| Absolute interaction uncertainty | Median SE 0.222594; 15.291951% beyond 1.96 SE, assuming independent marginal errors in all four states. No multiple-testing correction. |
| Within-locus interaction attenuation | Approximate Pearson benchmark 0.754610, locus-bootstrap interval [0.719580, 0.787794]. Shared parent offsets cancel within a locus; only edited-construct variance is subtracted from sample variance. |
| Observed interaction correlations | Pearson 0.142352/0.146991 and Spearman 0.054048/0.056960, activity-only/aware. The attenuation calculation is not a Spearman ceiling. |
| Neutral Gaussian utility | −0.109216 with four-state errors; −0.080285 conditional on fixed parents. Both use observed parents as plug-in latent means and keep eligibility fixed. |
| Nomination γ = 0.25 versus 1 | At evaluation γ = 1: activity-only +0.124046 [0.033602, 0.231176]; aware +0.070742 [−0.016894, 0.172598]. Intervals are pointwise and not adjusted for choosing among the grid values. |
| Measured oracle utility | +0.749038, unchanged. An optimistic observed-data upper bound: nominations and scores reuse the same noisy outcomes. |

For interaction I = (y_Lm − y_L) − (y_Hm − y_H), absolute variance is the sum of all four marginal
variances under independence. This is the error model in Figure 1(c). By contrast, within-locus sample
variance removes the shared parent offset. The attenuation diagnostic subtracts mean(se_Lm² + se_Hm²)
from sample variance (ddof = 1), divides by the observed variance, and takes the square root after clipping
negative reliability estimates to zero. It is averaged equally across 101 loci. This plug-in calculation
does not validate the error model, guarantee learnability, or establish the cause of the model's weakness.
The bootstrap interval reflects variation across loci, not uncertainty in every measurement-model
assumption. Marginal covariance is unavailable.

For a latent-neutral edit, the closed-form expected utility is

    D − E|N(−D, se_Lm² + se_H²)| − E|N(0, se_Hm² + se_H²)|.

The low-parent error contributes to the measured gap with mean zero. A single shared high-parent draw
enters both absolute penalties in the Monte Carlo verification. Holding parents fixed instead removes
their variance from the formula and reproduces the older conditional estimate. The reference averages
uniformly over candidates and eligible loci; it is not specific to the model's selected nominations, is
not a measured noise floor, and cannot be subtracted to establish latent biological utility. Expected
fractional restoration is not reported because its denominator would itself be noisy.

The measured policies, full gamma sweep, and Table 1 endpoints reproduce the previous output. The
correction changes the uncertainty calculations and their interpretation. In the separate 24-cell
anchoring study, all eight primary aware-anchoring/aware-minus-activity restoration and utility intervals
at λ = 0.01 include zero. At λ = 0.1, fold-0 aware-minus-activity utility is +0.107968
[0.011298, 0.218961] and restoration is +0.087443 [0.005701, 0.223856]. The utility benefit does not recur
on fold 1. Thus “all intervals include zero” must be scoped to the specified primary comparisons.

A roughly 0.05 utility interval half-width does not establish equivalence. A future equivalence test
needs a scientifically justified margin. Reusing inspected test folds under a fresh protocol remains
exploratory; independent confirmation needs untouched outcomes.

## Verification and reproduction

The independent [verifier](verify.py) passes 64/64 checks, rereads 361,602 primary prediction rows,
recomputes Table 1 and selected gamma intervals, and checks source hashes. It uses separate raw-data
scoring, SciPy's Gaussian CDF, and covariance eigendecomposition for PCA. The
[report audit](../../report/audit_numbers.py) passes 102/102 transcription and methodological checks.
Four [regression tests](../../tests/test_reanalysis.py) cover shared-parent cancellation, rejection of
inconsistent parent measurements, Gaussian integration against simulation, and zero-error behavior.

From the project root, with Python 3.11+, NumPy, SciPy, and Matplotlib:

```sh
python -B report/audit_numbers.py
python -B -m unittest discover -s tests -p 'test_reanalysis.py' -v
python -B results/reanalysis-2026-11-14-corrected/verify.py /path/to/new-verification.json
```

The verifier refuses to overwrite its destination. To rerun the main calculation, copy `protocol.json`
to a new output directory and run `python -B -m rescue.reanalysis` with these five positional paths:
the pinned `data_satmut.zip`, `dense-quartets.tsv.gz`, `k562-splits.json`,
`results/corrected-comparison-2026-11-09`, and the new directory's `reanalysis.json`.
Both pinned data files are in `~/Library/Caches/coms-w4762-rescue`. The script also refuses to replace
an existing output. Figure regeneration commands are in [the report build notes](../../report/README.md).

Source and output hashes are in `manifest.json`. The unmodified November 13 analysis-source snapshot is
[`report/revisions/2026-11-14-corrections/before/rescue/reanalysis.py`](../../report/revisions/2026-11-14-corrections/before/rescue/reanalysis.py);
its hash matches the old result manifest. The independent verification JSON also records the files seen
during review, before the final PDF and ZIP were replaced. Final deliverable hashes are recorded separately
in the [build verification](../../report/revisions/2026-11-14-corrections/build-verification.json).
