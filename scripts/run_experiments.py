#!/usr/bin/env python3
"""Generate the CP-DVCD experiment grids; print commands unless --execute is set."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


DOMAINS = ("land", "space", "air")
SUITES = ("all", "domain-orders", "weights", "modules", "layers")


@dataclass(frozen=True)
class SequenceExperiment:
    name: str
    domain_order: Tuple[str, str, str]
    extra_args: Tuple[str, ...] = ()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="all")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the generated commands. Without this flag, the script is a safe dry run.",
    )
    return parser.parse_args(argv)


def domain_order_experiments() -> Iterable[SequenceExperiment]:
    orders = (
        ("land", "space", "air"),
        ("space", "air", "land"),
        ("air", "land", "space"),
    )
    for order in orders:
        yield SequenceExperiment("order-" + "-".join(order), order)


def weight_experiments() -> Iterable[SequenceExperiment]:
    for kd_weight in (0.01, 0.1, 1.0):
        for tdvcd_weight in (0.1, 1.0, 10.0):
            name = f"weights-kd{kd_weight:g}-tdvcd{tdvcd_weight:g}"
            yield SequenceExperiment(
                name,
                DOMAINS,
                ("--kd-weight", str(kd_weight), "--tdvcd-weight", str(tdvcd_weight)),
            )


def module_experiments() -> Iterable[SequenceExperiment]:
    settings = (
        ("module-kd-only", ("--kd-weight", "0.1", "--tdvcd-weight", "0", "--disable-strs")),
        ("module-tdvcd-only", ("--kd-weight", "0", "--tdvcd-weight", "1", "--disable-strs")),
        ("module-tdvcd-strs", ("--kd-weight", "0", "--tdvcd-weight", "1", "--enable-strs")),
        ("module-kd-tdvcd", ("--kd-weight", "0.1", "--tdvcd-weight", "1", "--disable-strs")),
        ("module-full", ("--kd-weight", "0.1", "--tdvcd-weight", "1", "--enable-strs")),
    )
    for name, extra_args in settings:
        yield SequenceExperiment(name, DOMAINS, extra_args)


def layer_experiments() -> Iterable[SequenceExperiment]:
    for layer in ("pool1", "pool2", "pool3", "pool4"):
        yield SequenceExperiment(
            f"layer-{layer}", DOMAINS, ("--tdvcd-layers", layer)
        )
    yield SequenceExperiment(
        "layer-all",
        DOMAINS,
        ("--tdvcd-layers", "pool1", "pool2", "pool3", "pool4"),
    )


def selected_sequence_experiments(suite: str) -> Iterable[SequenceExperiment]:
    builders = {
        "domain-orders": domain_order_experiments,
        "weights": weight_experiments,
        "modules": module_experiments,
        "layers": layer_experiments,
    }
    if suite == "all":
        for name in ("domain-orders", "weights", "modules", "layers"):
            yield from builders[name]()
    elif suite in builders:
        yield from builders[suite]()


def sequence_command(
    args: argparse.Namespace, experiment: SequenceExperiment
) -> List[str]:
    package_root = Path(__file__).resolve().parents[1]
    return [
        args.python,
        str(package_root / "scripts" / "run_sequence.py"),
        "--python",
        args.python,
        "--domain-order",
        *experiment.domain_order,
        "--seed",
        str(args.seed),
        "--data-root",
        str(args.data_root),
        "--output-dir",
        str(args.output_dir),
        "--experiment-name",
        experiment.name,
        *experiment.extra_args,
    ]


def print_or_run(command: Sequence[str], execute: bool) -> None:
    print(shlex.join(str(part) for part in command), flush=True)
    if execute:
        subprocess.run(command, check=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    command_count = 0
    for experiment in selected_sequence_experiments(args.suite):
        print_or_run(sequence_command(args, experiment), args.execute)
        command_count += 1
    mode = "executed" if args.execute else "generated (dry run)"
    print(f"{command_count} commands {mode}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
