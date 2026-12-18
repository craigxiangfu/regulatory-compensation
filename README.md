# Evaluating Interaction- and Decision-Aware Convolutional Neural Networks for Background-Specific Regulatory Compensation

**Xiang Fu** · Department of Computer Science, Columbia University · `xiang.fu@columbia.edu`  
COMS W4762: Machine Learning for Functional Genomics

- **Final Report (8-page PDF):** [`report/COMS_W4762_Final_Report_Xiang_Fu.pdf`](report/COMS_W4762_Final_Report_Xiang_Fu.pdf) ([LaTeX source](report/final.tex))
- **Processed Datasets, Splits & Malinois v2 Checkpoints:** [huggingface.co/datasets/craigxiangfu/regulatory-compensation](https://huggingface.co/datasets/craigxiangfu/regulatory-compensation)
- **Upstream Saturation-Mutagenesis MPRA Archive (Siraj et al., 2026):** [doi.org/10.5281/zenodo.15297965](https://doi.org/10.5281/zenodo.15297965)

---

## Summary of Findings

Most complex-trait variants lie in noncoding enhancers and act heterozygously, weakening one allele while leaving the intact copy functional. We evaluate whether interaction-aware, preference-ranking, and signal-filtered contrast losses outperform standard activity regression inside a decontaminated Malinois CNN across paired-background MPRA maps in K562 (`63` eligible loci across `101` oriented enhancers), HepG2 (`65` eligible loci), and `14` locked multi-background reserved elements (`10` eligible loci).

1. **Three-cell multi-task pretraining drives nearly all usable gains:** Decontaminated three-cell pretraining (`v2`: K562, HepG2, SKNSH; chr 7/13 validation $R^2 = 0.734 / 0.735 / 0.733$) lifts K562 restoration sixfold over single-cell pretraining (`v1`) to `25.0%–25.7%` (`+0.44` $\log_2$ net utility) and outperforms matched additive (`Zero-I`) and monotone global-epistasis baselines.
2. **Supervision losses are equivalent within $\pm 0.10$ $\log_2$ units across both cell types:** Activity-only, interaction-aware (`Aware`), and resolved-15% contrast (`Res15`) arms all fall strictly inside the $\pm 0.10$ equivalence margin under locus and crossed bootstraps in both K562 and HepG2.
3. **Confidence-gated abstention surpasses doing nothing:** Validation-locked slot abstention ($\hat{U} \ge 0.15$) keeps roughly half of K562 edit slots and lifts every `v2` arm strictly above zero (`+0.128` to `+0.141`, all 95% CIs $> 0$, reaching `+1.387` per edited slot at $\tau = 0.75$), while nested abstention returns all HepG2 arms to breakeven.
4. **Local motif epistasis explains both gains and multi-variant breakdowns:** `v2` captures strong epistasis inside `1–10 bp` ($\rho = 0.467$ K562, `0.475` HepG2, `0.571` reserved at `1–5 bp`), disrupting a de novo `GFI1/GFI1B` repressor motif (`AATCACAG`, pos 97–104) while sparing an upstream `ETS` activator (`CTTCCT`, pos 89–94) on `chr7:139.88M`. Past `10 bp` (`90%` of candidates), interactions collapse into assay noise, and on the `10` eligible reserved loci epistasis gain splits `10/10` at `13 bp` focal-to-background spacing (Fisher $p = 0.0048$, treated as an exploratory hypothesis).

---

## Repository Structure

```text
.
├── rescue/                               # Core ML training, evaluation, mechanistic, abstention & audit modules
├── tests/                                # 59 automated unit tests across 17 modules
├── k562-splits.json                      # Frozen 5-fold locus-grouped K562 split manifest
├── results/
│   ├── clean-encoder-v2-2026-12-05/      # Primary v2 5-fold x 3-seed x 3-arm results, nested-gamma & reserved lock + SHA256SUMS
│   ├── mechanistic-and-extensions-2026-12-05/ # Distance decay, Zero-I, global epistasis, saliency & dev sweeps + SHA256SUMS
│   ├── abstention-and-hepg2-2026-12-06/  # Selective abstention & HepG2 cross-cell v2 replication + SHA256SUMS
│   ├── audit-fixes-2026-12-05/           # Historical archive forensic audit & errata + SHA256SUMS
│   └── ...                               # Compact baseline JSONs required for exact report & figure reproduction
└── report/
    ├── COMS_W4762_Final_Report_Xiang_Fu.pdf # Compiled 8-page final report (5 main + 3 refs/appendices)
    ├── final.tex                         # LaTeX source
    ├── refs.bib                          # Bibliography
    ├── audit_final_numbers.py            # 184-check automated numerical transcription & format verifier
    └── final_figures/                    # Print-legible 1:1 vector figures + make_final_figures.py
```

*(Note: The Python package retains its original directory name `rescue/` for import stability across all scripts and unit tests.)*

---

## Quick Reproduction

### 1. Install Dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify All 184 Report Numbers & Archive Checksums
```bash
python report/audit_final_numbers.py
for d in clean-encoder-v2-2026-12-05 mechanistic-and-extensions-2026-12-05 abstention-and-hepg2-2026-12-06 audit-fixes-2026-12-05; do
  (cd "results/$d" && shasum -a 256 -c SHA256SUMS)
done
```

### 3. Run All 59 Automated Unit Tests (17 Modules)
```bash
python -m unittest discover -s tests
```

### 4. Download Processed Datasets & Pretrained Malinois v2 Checkpoints from Hugging Face
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('craigxiangfu/regulatory-compensation', repo_type='dataset', local_dir='./hf_data')"
(cd hf_data && shasum -a 256 -c SHA256SUMS)
```

To regenerate all five publication figures (`report/final_figures/fig1_workflow.pdf` through `fig5_reserved_confirmation.pdf`), copy `hf_data/data/dense-quartets.tsv.gz` into `~/Library/Caches/coms-w4762-rescue/dense-quartets.tsv.gz` and run:
```bash
python report/final_figures/make_final_figures.py
```

---

## License

MIT License. See [`LICENSE`](LICENSE).
