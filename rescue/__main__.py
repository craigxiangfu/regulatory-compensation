"""Run the synthetic demo or audit the pinned Siraj archive."""

import argparse
import json
from pathlib import Path

from . import demo, siraj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="exercise the scoring policy on synthetic landscapes")
    audit = commands.add_parser("audit", help="validate and inventory Siraj dense quartets")
    audit.add_argument("archive", type=Path)
    audit.add_argument("--quartets", type=Path, help="write a new compressed TSV")
    args = parser.parse_args()
    result = demo.run() if args.command == "demo" else siraj.audit(args.archive, args.quartets)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
