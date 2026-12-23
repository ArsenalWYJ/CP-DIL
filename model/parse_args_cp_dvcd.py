"""Command-line interface for staged CP-DVCD training."""

import argparse
import os
from pathlib import Path


DOMAINS = ("land", "space", "air")
FEATURE_LAYERS = ("pool1", "pool2", "pool3", "pool4")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CP-DVCD for one domain-incremental stage.")
    parser.add_argument("--domain-order", nargs=3, choices=DOMAINS,
                        default=list(DOMAINS), metavar=("D0", "D1", "D2"))
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=1,
                        help="One-based incremental stage to train.")
    parser.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment-name", default="cp-dvcd",
                        help="Run-directory name shared by all three stages.")

    parser.add_argument("--model", default="DNANet", choices=("DNANet",))
    parser.add_argument("--backbone", default="resnet_18",
                        choices=("resnet_10", "resnet_18", "resnet_34", "vgg_10"))
    parser.add_argument("--channel-size", default="three",
                        choices=("one", "two", "three", "four"))
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--suffix", default=".png")
    parser.add_argument("--split-name", default="splits",
                        help="Split subdirectory below each domain directory.")
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--train-batch-size", "--batch-size", dest="train_batch_size",
                        type=int, default=16)
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=50)
    parser.add_argument("--optimizer", choices=("Adagrad", "Adam"), default="Adagrad")
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=0.05)
    parser.add_argument("--min-lr", "--min-learning-rate", dest="min_lr",
                        type=float, default=1e-5)

    parser.add_argument("--memory-size", type=int, default=500,
                        help="Maximum number of CDAR replay samples.")
    parser.add_argument("--kd-weight", type=float, default=0.1)
    parser.add_argument("--tdvcd-weight", type=float, default=1.0)
    parser.add_argument("--tdvcd-layers", nargs="+", choices=FEATURE_LAYERS,
                        default=list(FEATURE_LAYERS))
    parser.add_argument("--tdvcd-layer-weights", nargs="+", type=float, default=None)
    parser.add_argument("--tdvcd-selection", choices=("kmeans", "topq"), default="kmeans")
    parser.add_argument("--tdvcd-clusters", type=int, default=3)
    parser.add_argument("--tdvcd-topq", type=float, default=0.5)
    parser.add_argument("--tdvcd-eps", type=float, default=1e-5)
    strs = parser.add_mutually_exclusive_group()
    strs.add_argument("--enable-strs", dest="enable_strs", action="store_true",
                      help="Enable the STRS target-preservation weighting (default).")
    strs.add_argument("--disable-strs", dest="enable_strs", action="store_false",
                      help="Ablate STRS while retaining the high-variation off-diagonal mask.")
    parser.set_defaults(enable_strs=True)

    parser.add_argument("--domain-quota-strategy", choices=("difficulty", "equal"),
                        default="difficulty")
    parser.add_argument("--min-domain-per-level", type=int, default=1)
    parser.add_argument("--hard-ratio", type=float, default=0.0)
    parser.add_argument("--best-fa-budget", type=float, default=5e-5)
    parser.add_argument("--roc-thresholds", type=int, default=10)
    parser.add_argument("--rebuild-buffer-at-best", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    if len(set(args.domain_order)) != 3:
        raise ValueError("--domain-order must contain land, space, and air exactly once")
    if args.tdvcd_layer_weights is not None:
        if len(args.tdvcd_layer_weights) != len(args.tdvcd_layers):
            raise ValueError("--tdvcd-layer-weights must match --tdvcd-layers")
        if sum(args.tdvcd_layer_weights) <= 0:
            raise ValueError("--tdvcd-layer-weights must have a positive sum")
    if args.memory_size < 0:
        raise ValueError("--memory-size must be non-negative")

    # Internal names retain the original training implementation's data/model API.
    args.domain_datasets = list(args.domain_order)
    args.domain_id = args.stage - 1
    args.dataset = args.domain_order[args.domain_id]
    args.root = str(args.data_root)
    args.save_dir = args.experiment_name
    args.exp_name = args.experiment_name
    args.buffer_size = args.memory_size
    args.replay_distill_weight = args.kd_weight
    args.test_batch_size = args.eval_batch_size
    args.base_size = args.image_size
    args.crop_size = args.image_size
    args.split_method = args.split_name
    args.ROC_thr = args.roc_thresholds
    args.deep_supervision = "True"
    args.mode = "TXT"
    args.scheduler = "CosineAnnealingLR"
    args.contrast_method = "CP-DVCD"
    args.gpus = "0"
    os.environ["CP_DVCD_OUTPUT_DIR"] = str(args.output_dir)
    return args
