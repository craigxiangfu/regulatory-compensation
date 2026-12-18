"""Finish descriptive audits and archive a completed clean-transfer-v1 run."""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .package_run import package
from .prepare import digest


def complete(root):
    lines = (root / "events.jsonl").read_text().splitlines(keepends=True)
    return any(json.loads(line)["stage"] == "completed" for line in lines if line.endswith("\n"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "split", "run", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    deadline = time.monotonic() + 7200
    while not complete(args.run):
        if not args.wait:
            raise ValueError("Training, outer evaluation and both independent scorers must finish first")
        if time.monotonic() > deadline:
            raise TimeoutError("Recorded experiment has not completed within the wait limit")
        time.sleep(5)
    started = time.monotonic()
    jobs = []
    for root in (args.run, args.run / "activity-selection"):
        jobs.extend([
            ("rescue.utility_report", [root, args.split, root / "utility-report.json"], root / "utility-report.log"),
            ("rescue.tie_audit", [args.cache, args.split, root, root / "tie-sensitivity.json"], root / "tie-sensitivity.log"),
            ("rescue.parent_sensitivity", [args.cache / "dense-quartets.tsv.gz", args.split, root, root / "parent-sensitivity.json"], root / "parent-sensitivity.log"),
            ("rescue.policy_audit", [args.cache / "data_satmut.zip", args.cache / "dense-quartets.tsv.gz", args.split, root, root / "policy-audit.json"], root / "policy-audit.log"),
        ])
    jobs.append(("rescue.audit_checkpoints", [args.run, args.cache / "dense-quartets.tsv.gz", args.split,
                                             args.run / "checkpoint-audit.json"], args.run / "checkpoint-audit.log"))

    def execute(job):
        module, arguments, log = job
        with log.open("x") as stream:
            subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        print("VERIFIED", module, str(arguments[-1]), flush=True)
        return {"module": module, "arguments": list(map(str, arguments)), "log": str(log)}

    with ThreadPoolExecutor(max_workers=3) as executor:
        completed = list(executor.map(execute, jobs))
    report = {"all_postprocessing_passed": True, "commands": completed,
              "wall_seconds": time.monotonic() - started,
              "source_sha256": digest(Path(__file__), "sha256"),
              "interpretation": "No fitted model, threshold or recorded nomination is changed by these descriptive audits."}
    with (args.run / "postprocessing.json").open("x") as f:
        json.dump(report, f, indent=2)
    package(args.run, args.destination)
    print("FINALIZATION COMPLETE", str(args.destination), flush=True)


if __name__ == "__main__":
    main()
