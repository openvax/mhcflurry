"""Display a live or synchronized release status file."""

import argparse
import json

from ..training_status import format_training_status, training_status


def make_parser(prog="mhcflurry training-status"):
    """Build a lightweight parser for help and shell completion."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Local or synchronized release directory.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable status.")
    return parser


def run(argv, prog="mhcflurry training-status"):
    """Read the most recent structured training report."""
    parser = make_parser(prog)
    args = parser.parse_args(argv)
    try:
        report = training_status(args.run_dir)
        print(json.dumps(report, allow_nan=False) if args.json else format_training_status(report))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read training status from {args.run_dir}: {exc}")
    return 0
