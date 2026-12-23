#!/usr/bin/env python3
"""Run the three CP-DVCD stages sequentially with the public example settings."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence


DOMAINS = ("land", "space", "air")
LAYERS = ("pool1", "pool2", "pool3", "pool4")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-order", nargs=3, choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment-name", default="cp-dvcd")
    parser.add_argument("--python", default=sys.executable, help="Python executable to use.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--suffix", default=".png")
    parser.add_argument("--memory-size", type=int, default=500)
    parser.add_argument("--optimizer", choices=("Adagrad", "Adam"), default="Adagrad")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--kd-weight", type=float, default=0.1)
    parser.add_argument("--tdvcd-weight", type=float, default=1.0)
    parser.add_argument("--tdvcd-layers", nargs="+", choices=LAYERS, default=list(LAYERS))
    parser.add_argument("--tdvcd-layer-weights", nargs="+", type=float, default=None)
    parser.add_argument("--tdvcd-selection", choices=("kmeans", "topq"), default="kmeans")
    parser.add_argument("--tdvcd-clusters", type=int, default=3)
    parser.add_argument("--tdvcd-topq", type=float, default=0.5)
    parser.add_argument("--tdvcd-eps", type=float, default=1e-5)
    parser.add_argument(
        "--domain-quota-strategy", choices=("difficulty", "equal"), default="difficulty"
    )
    parser.add_argument("--min-domain-per-level", type=int, default=1)
    parser.add_argument("--hard-ratio", type=float, default=0.0)
    parser.add_argument("--best-fa-budget", type=float, default=5e-5)
    strs = parser.add_mutually_exclusive_group()
    strs.add_argument("--enable-strs", dest="enable_strs", action="store_true")
    strs.add_argument("--disable-strs", dest="enable_strs", action="store_false")
    parser.set_defaults(enable_strs=True)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    args = parser.parse_args(argv)
    if len(set(args.domain_order)) != 3:
        parser.error("--domain-order must contain land, space, and air exactly once")
    if args.tdvcd_layer_weights is not None and (
        len(args.tdvcd_layer_weights) != len(args.tdvcd_layers)
    ):
        parser.error("--tdvcd-layer-weights must match --tdvcd-layers")
    return args


def build_stage_command(args: argparse.Namespace, stage: int) -> List[str]:
    package_root = Path(__file__).resolve().parents[1]
    layer_weights = args.tdvcd_layer_weights
    if layer_weights is None:
        layer_weights = [1.0 / len(args.tdvcd_layers)] * len(args.tdvcd_layers)
    command = [
        args.python,
        str(package_root / "train_cp_dvcd.py"),
        "--domain-order",
        *args.domain_order,
        "--stage",
        str(stage),
        "--seed",
        str(args.seed),
        "--data-root",
        str(args.data_root),
        "--output-dir",
        str(args.output_dir),
        "--experiment-name",
        args.experiment_name,
        "--epochs",
        str(args.epochs),
        "--train-batch-size",
        str(args.train_batch_size),
        "--replay-batch-size",
        str(args.replay_batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--workers",
        str(args.workers),
        "--image-size",
        str(args.image_size),
        "--suffix",
        args.suffix,
        "--memory-size",
        str(args.memory_size),
        "--optimizer",
        args.optimizer,
        "--lr",
        str(args.lr),
        "--min-lr",
        str(args.min_lr),
        "--kd-weight",
        str(args.kd_weight),
        "--tdvcd-weight",
        str(args.tdvcd_weight),
        "--tdvcd-layers",
        *args.tdvcd_layers,
        "--tdvcd-layer-weights",
        *(str(weight) for weight in layer_weights),
        "--tdvcd-selection",
        args.tdvcd_selection,
        "--tdvcd-clusters",
        str(args.tdvcd_clusters),
        "--tdvcd-topq",
        str(args.tdvcd_topq),
        "--tdvcd-eps",
        str(args.tdvcd_eps),
        "--domain-quota-strategy",
        args.domain_quota_strategy,
        "--min-domain-per-level",
        str(args.min_domain_per_level),
        "--hard-ratio",
        str(args.hard_ratio),
        "--best-fa-budget",
        str(args.best_fa_budget),
        "--rebuild-buffer-at-best",
        "--enable-strs" if args.enable_strs else "--disable-strs",
    ]
    return command


def display(command: Sequence[str]) -> str:
    return shlex.join(str(part) for part in command)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    for stage in (1, 2, 3):
        command = build_stage_command(args, stage)
        print(f"[stage {stage}/3] {display(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
