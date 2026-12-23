"""Command-line interface for CP-DVCD evaluation."""

import argparse
import os
from pathlib import Path

from model.parse_args_cp_dvcd import DOMAINS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a CP-DVCD checkpoint.")
    parser.add_argument("--domain-order", nargs=3, choices=DOMAINS,
                        default=list(DOMAINS), metavar=("D0", "D1", "D2"))
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--eval-domains", nargs="+", choices=DOMAINS, default=None,
                        help=("Domains to evaluate; defaults to all domains seen by --stage. "
                              "Explicitly include the next domain to fill an FWT pre-training cell."))
    parser.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment-name", default="cp-dvcd")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Run directory containing checkpoints/ and eval_logs/.")
    parser.add_argument(
        "--fwt-baseline-json",
        type=Path,
        default=None,
        help="Seed-matched random-initialization b_d JSON produced by the FWT utility.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--split-name", default="splits")
    parser.add_argument("--suffix", default=".png")
    parser.add_argument("--best-fa-budget", type=float, default=5e-5)
    parser.add_argument("--roc-thresholds", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    if len(set(args.domain_order)) != 3:
        raise ValueError("--domain-order must contain land, space, and air exactly once")
    if args.checkpoint is None and args.run_dir is None:
        raise ValueError("provide --checkpoint or --run-dir")

    if args.run_dir is None:
        run_dir = args.output_dir / args.experiment_name
    else:
        run_dir = args.run_dir
        args.output_dir = run_dir.parent
        args.experiment_name = run_dir.name
    checkpoint = args.checkpoint
    if checkpoint is None:
        domain_id = args.stage - 1
        domain = args.domain_order[domain_id]
        checkpoint = run_dir / "checkpoints" / f"DNANet_{domain}_domain{domain_id}_best.pth"

    eval_names = args.eval_domains or args.domain_order[:args.stage]

    args.domain_datasets = list(args.domain_order)
    args.domain_id = args.stage - 1
    args.eval_domains = [str(args.domain_order.index(name)) for name in eval_names]
    args.root = str(args.data_root)
    args.exp_name = args.experiment_name
    args.model_dir = str(checkpoint)
    args.st_model = checkpoint.stem
    args.test_batch_size = args.batch_size
    args.base_size = args.image_size
    args.crop_size = args.image_size
    args.split_method = args.split_name
    args.ROC_thr = args.roc_thresholds
    args.model = "DNANet"
    args.backbone = "resnet_18"
    args.channel_size = "three"
    args.in_channels = 3
    args.deep_supervision = "True"
    args.epochs = 200
    args.gpus = "0"
    os.environ["CP_DVCD_OUTPUT_DIR"] = str(args.output_dir)
    return args
