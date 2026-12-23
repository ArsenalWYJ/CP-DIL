#!/usr/bin/env python3
"""Evaluate all CP-DVCD stages and assemble the paper continual metrics."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence


DOMAINS = ("land", "space", "air")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-order", nargs=3, choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment-name", default="cp-dvcd")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--fwt-baseline-json", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--suffix", default=".png")
    parser.add_argument("--best-fa-budget", type=float, default=5e-5)
    parser.add_argument("--roc-thresholds", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.domain_order)) != 3:
        parser.error("--domain-order must contain land, space, and air exactly once")
    if args.run_dir is None:
        args.run_dir = args.output_dir / args.experiment_name
    return args


def build_evaluation_command(args: argparse.Namespace, stage: int) -> List[str]:
    package_root = Path(__file__).resolve().parents[1]
    eval_count = min(stage + 1, len(args.domain_order))
    eval_domains = args.domain_order[:eval_count]
    command = [
        args.python,
        str(package_root / "test_cp_dvcd.py"),
        "--domain-order",
        *args.domain_order,
        "--stage",
        str(stage),
        "--seed",
        str(args.seed),
        "--data-root",
        str(args.data_root),
        "--run-dir",
        str(args.run_dir),
        "--eval-domains",
        *eval_domains,
        "--batch-size",
        str(args.batch_size),
        "--workers",
        str(args.workers),
        "--image-size",
        str(args.image_size),
        "--suffix",
        args.suffix,
        "--best-fa-budget",
        str(args.best_fa_budget),
        "--roc-thresholds",
        str(args.roc_thresholds),
        "--device",
        args.device,
    ]
    if stage == len(args.domain_order) and args.fwt_baseline_json is not None:
        command.extend(["--fwt-baseline-json", str(args.fwt_baseline_json)])
    return command


def display(command: Sequence[str]) -> str:
    return shlex.join(str(part) for part in command)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    for stage in (1, 2, 3):
        command = build_evaluation_command(args, stage)
        print(f"[evaluation stage {stage}/3] {display(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
