"""Command line: ``facsverse check --config <yaml>`` (also ``python -m facsverse check ...``)."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="facsverse", description="facsverse command line tools")
    sub = ap.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="check a config and its workspace before running the notebooks")
    chk.add_argument("--config", "-c", required=True, help="YAML config file")
    args = ap.parse_args(argv)

    if args.command == "check":
        from .check import check_config
        from .config import load_config

        try:
            cfg = load_config(args.config)
        except (OSError, ValueError, TypeError) as exc:
            print(f"  PROBLEM  config {args.config}: {exc}")
            return 1
        print(f"facsverse check: {cfg.source}")
        report = check_config(cfg)
        print(report)
        return 0 if report.ok else 1
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
