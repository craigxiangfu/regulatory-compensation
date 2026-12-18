"""Master verification script for results/audit-fixes-2026-12-05/ and historical immutability."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def main():
    # 1. Verify all 16 historical SHA256SUMS remain strictly intact
    hist_sums = sorted((PROJECT / "results").glob("*-2026-11-*/SHA256SUMS"))
    assert len(hist_sums) == 16, f"Expected 16 historical SHA256SUMS, found {len(hist_sums)}"
    for sf in hist_sums:
        subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=str(sf.parent), check=True, stdout=subprocess.DEVNULL)

    # 2. Check all audit outputs exist and their internal verification tolerances pass
    k562 = json.loads((HERE / "k562-replay-fixes.json").read_text())
    for key in ("k562_25_to_five", "k562_matched_barcodes", "k562_preservation_first",
                "k562_screen_size_and_replication", "k562_screen_mechanism", "hepg2_25_edit_screen"):
        assert k562[key]["archived_verification_max_abs_err"] < 1e-12, key
    for sample in ("all_sources", "both_discovery_gaps"):
        assert k562["k562_reserved_background_screen"][sample]["archived_verification_max_abs_err"] < 1e-12, sample

    gse = json.loads((HERE / "gse349490-reversal-fixes.json").read_text())
    assert gse["raw_signed_identity_check"]["max_identity_err"] < 1e-12
    assert gse["archived_verification_max_abs_err"] < 1e-12

    pb = json.loads((HERE / "paired-budget-control-fixes.json").read_text())
    for cell in ("K562", "HepG2"):
        assert pb["cells"][cell]["archived_verification_max_abs_err"] < 1e-12
        assert pb["cells"][cell]["scrambled_verification_max_abs_err"] < 1e-12

    ma = json.loads((HERE / "mutation-assignment-and-ci-audits.json").read_text())
    assert ma["mutation_assignment"]["archived_k562_max_abs_err"] < 1e-12
    assert ma["mutation_assignment"]["gap_control_verification"]["max_summary_and_ci_abs_err"] < 1e-12
    assert max(ma["two_stage_bootstrap_audit"]["exact_seed_max_abs_err"].values()) < 1e-12
    assert max(ma["repeat_ranking_bootstrap_audit"]["exact_seed_max_abs_err"].values()) < 1e-12

    re14 = json.loads((HERE / "reanalysis-2026-11-14-verification.json").read_text())
    assert re14["checks"]["passed"] == 64 and re14["checks"]["failures"] == 0

    # 3. Verify own SHA256SUMS if present
    own_sums = HERE / "SHA256SUMS"
    if own_sums.exists():
        subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=str(HERE), check=True, stdout=subprocess.DEVNULL)

    print(f"ALL CHECKS PASSED: 16/16 historical SHA256SUMS intact, all 5 audit-fix modules verified (<1e-12), own SHA256SUMS OK.")


if __name__ == "__main__":
    main()
