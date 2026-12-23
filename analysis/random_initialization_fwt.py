# 

import argparse
import json
import os
import random
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PACKAGE_ROOT))

if __name__ == "__main__" and any(x in os.sys.argv[1:] for x in ("-h", "--help")):
    _help = argparse.ArgumentParser(
        description="Compute random-initialization DNA-Net baselines for FWT."
    )
    _help.add_argument("--data-root", default="dataset")
    _help.add_argument("--domain-order", nargs="+", default=["land", "space", "air"])
    _help.add_argument("--eval-domains", nargs="+", type=int, default=[1, 2])
    _help.add_argument("--split-method", default="splits")
    _help.add_argument("--model", default="DNANet")
    _help.add_argument("--backbone", default="resnet_18")
    _help.add_argument("--channel-size", default="three")
    _help.add_argument("--in-channels", type=int, default=3)
    _help.add_argument("--deep-supervision", nargs="?", const=True, default=True)
    _help.add_argument("--base-size", type=int, default=256)
    _help.add_argument("--crop-size", type=int, default=256)
    _help.add_argument("--suffix", default=".png")
    _help.add_argument("--workers", type=int, default=4)
    _help.add_argument("--test-batch-size", type=int, default=1)
    _help.add_argument("--roc-thresholds", type=int, default=10)
    _help.add_argument("--fa-budget", type=float, default=5e-5)
    _help.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    _help.add_argument("--seeds", nargs="+", type=int, default=None)
    _help.add_argument("--output-dir", default="outputs/random_initialization_fwt")
    _help.parse_args(["--help"])

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm
from torchvision import transforms

from model.load_param_data import load_dataset, load_param
from model.loss import SoftIoULoss
from model.metric import PD_FA, ROCMetric, mIoU
from model.model_DNANet import DNANet, Res_CBAM_block
from model.utils import (
    AverageMeter,
    TestSetLoader,
    compute_pd_at_fa,
    compute_pixel_f1_curve,
    crop_eval_batch_outputs,
    make_eval_dataloader,
    unpack_eval_batch,
    weights_init_xavier,
)


FIXED_PROB_THRESH = 0.5


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("true", "1", "yes", "y", "t"):
        return True
    if value in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute random-init DNANet b_j baselines for standard FWT."
    )
    parser.add_argument("--data-root", dest="root", type=str, default="dataset")
    parser.add_argument(
        "--domain-order",
        dest="domain_datasets",
        nargs="+",
        type=str,
        default=["land", "space", "air"],
        help="Domain names in continual-learning order.",
    )
    parser.add_argument(
        "--eval-domains",
        dest="eval_domains",
        nargs="+",
        type=int,
        default=[1, 2],
        help="Future domain ids whose b_j should be measured.",
    )
    parser.add_argument("--split-method", dest="split_method", type=str, default="splits")
    parser.add_argument("--model", type=str, default="DNANet")
    parser.add_argument("--backbone", type=str, default="resnet_18")
    parser.add_argument("--channel-size", dest="channel_size", type=str, default="three")
    parser.add_argument("--in-channels", dest="in_channels", type=int, default=3)
    parser.add_argument(
        "--deep-supervision",
        dest="deep_supervision",
        nargs="?",
        const=True,
        default=True,
        type=str2bool,
        help="Use DNANet deep supervision. Accepts True/False.",
    )
    parser.add_argument("--base-size", dest="base_size", type=int, default=256)
    parser.add_argument("--crop-size", dest="crop_size", type=int, default=256)
    parser.add_argument("--suffix", type=str, default=".png")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--test-batch-size", dest="test_batch_size", type=int, default=1)
    parser.add_argument("--roc-thresholds", dest="ROC_thr", type=int, default=10)
    parser.add_argument("--fa-budget", dest="best_fa_budget", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=2027,
                        help="Run seed (default: 2027 for the public example).")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional multi-seed list. Overrides --seed when provided.",
    )
    parser.add_argument(
        "--output-dir",
        dest="save_dir",
        type=str,
        default="outputs/random_initialization_fwt",
    )
    args = parser.parse_args()

    if args.model != "DNANet":
        raise ValueError(f"Unsupported model: {args.model}")
    if args.ROC_thr <= 0:
        raise ValueError("--ROC_thr must be positive.")
    if not args.eval_domains:
        raise ValueError("--eval_domains must contain at least one domain id.")
    max_domain_id = max(args.eval_domains)
    if len(args.domain_datasets) <= max_domain_id:
        raise ValueError(
            f"--domain_datasets has {len(args.domain_datasets)} domains, "
            f"but --eval_domains includes id {max_domain_id}."
        )
    return args


def set_random_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def prob_thresh_to_idx(prob_thresh, roc_thr):
    idx = int(round(float(prob_thresh) * int(roc_thr)))
    idx = max(0, min(idx, int(roc_thr)))
    actual_prob_thresh = idx / float(roc_thr)
    return idx, actual_prob_thresh


def build_random_init_model(args, device):
    nb_filter, num_blocks = load_param(args.channel_size, args.backbone)
    model = DNANet(
        num_classes=1,
        input_channels=args.in_channels,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision=args.deep_supervision,
    )
    model.apply(weights_init_xavier)
    model = model.to(device)
    model.eval()
    return model


def build_test_loader(args, domain_id):
    domain_name = args.domain_datasets[int(domain_id)]
    dataset_dir = os.path.join(args.root, domain_name)
    _, _, test_img_ids, _, test_txt = load_dataset(
        args.root, domain_name, args.split_method
    )

    input_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    testset = TestSetLoader(
        dataset_dir=dataset_dir,
        img_id=test_img_ids,
        base_size=args.base_size,
        crop_size=args.crop_size,
        transform=input_transform,
        suffix=args.suffix,
    )
    loader = make_eval_dataloader(
        testset,
        args,
        shuffle=False,
        num_workers=args.workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.workers > 0),
    )
    return domain_name, test_txt, loader


def safe_float(value):
    value = float(value)
    if np.isfinite(value):
        return value
    return None


def value_at(curve, idx):
    curve = np.asarray(curve, dtype=np.float32)
    if curve.size == 0:
        return 0.0
    return float(curve[int(idx)])


def evaluate_domain(args, model, device, domain_id, domain_name, loader):
    roc_metric = ROCMetric(1, args.ROC_thr)
    pd_fa_metric = PD_FA(1, args.ROC_thr)
    miou_metric = mIoU(1)
    losses = AverageMeter()

    tbar = tqdm(loader, desc=f"Random-init eval {domain_name}")
    with torch.no_grad():
        for batch in tbar:
            data, labels, original_sizes, _ = unpack_eval_batch(batch)
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if original_sizes is not None:
                original_sizes = original_sizes.to(device, non_blocking=True)

            if args.deep_supervision:
                preds = model(data)
                preds, labels = crop_eval_batch_outputs(preds, labels, original_sizes)
                loss = 0.0
                for pred_i in preds:
                    loss += SoftIoULoss(pred_i, labels)
                loss /= len(preds)
                pred = preds[-1]
            else:
                pred = model(data)
                pred, labels = crop_eval_batch_outputs(pred, labels, original_sizes)
                loss = SoftIoULoss(pred, labels)

            losses.update(loss.item(), pred.size(0))
            miou_metric.update(pred, labels)
            pd_fa_metric.update(pred, labels)
            roc_metric.update(pred, labels)
            tbar.set_description(f"[{domain_name}] Loss: {losses.avg:.4f}")

    _, _, recall_curve, precision_curve = roc_metric.get()
    _, mean_iou = miou_metric.get()
    fa_curve, pd_curve = pd_fa_metric.get(len(loader.dataset))
    recall_obj_curve, precision_obj_curve, f1_obj_curve = (
        pd_fa_metric.get_object_metrics()
    )

    recall_curve = np.asarray(recall_curve, dtype=np.float32)
    precision_curve = np.asarray(precision_curve, dtype=np.float32)
    f1_pixel_curve = compute_pixel_f1_curve(recall_curve, precision_curve)
    recall_obj_curve = np.asarray(recall_obj_curve, dtype=np.float32)
    precision_obj_curve = np.asarray(precision_obj_curve, dtype=np.float32)
    f1_obj_curve = np.asarray(f1_obj_curve, dtype=np.float32)
    fa_curve = np.asarray(fa_curve, dtype=np.float32)
    pd_curve = np.asarray(pd_curve, dtype=np.float32)

    fixed_idx, actual_prob_thresh = prob_thresh_to_idx(
        FIXED_PROB_THRESH, args.ROC_thr
    )
    pd_at_fa, pd_at_fa_idx, pd_at_fa_valid, selected_fa = compute_pd_at_fa(
        fa_curve, pd_curve, fa_budget=args.best_fa_budget
    )

    result = {
        "domain_id": int(domain_id),
        "domain_name": str(domain_name),
        "fixed_PD": value_at(pd_curve, fixed_idx),
        "fixed_FA": value_at(fa_curve, fixed_idx),
        "fixed_F1_obj": value_at(f1_obj_curve, fixed_idx),
        "fixed_precision_obj": value_at(precision_obj_curve, fixed_idx),
        "fixed_recall_obj": value_at(recall_obj_curve, fixed_idx),
        "fixed_F1_pixel": value_at(f1_pixel_curve, fixed_idx),
        "fixed_precision_pixel": value_at(precision_curve, fixed_idx),
        "fixed_recall_pixel": value_at(recall_curve, fixed_idx),
        "IoU_aux": float(mean_iou),
        "loss": float(losses.avg),
        "fixed_prob_thresh": float(actual_prob_thresh),
        "fixed_idx": int(fixed_idx),
        "pd_at_fa": float(pd_at_fa),
        "pd_at_fa_idx": int(pd_at_fa_idx),
        "pd_at_fa_valid": bool(pd_at_fa_valid),
        "pd_at_fa_selected_fa": safe_float(selected_fa),
        "fa_budget": float(args.best_fa_budget),
    }
    return result


def save_seed_summary(args, seed, results):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"random_init_bj_seed{seed}_summary.json"
    payload = {
        "seed": int(seed),
        "domain_datasets": list(args.domain_datasets),
        "eval_domains": [int(x) for x in args.eval_domains],
        "model": args.model,
        "backbone": args.backbone,
        "channel_size": args.channel_size,
        "deep_supervision": bool(args.deep_supervision),
        "root": args.root,
        "split_method": args.split_method,
        "fixed_prob_thresh_requested": float(FIXED_PROB_THRESH),
        "results": results,
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return path


def run_one_seed(args, seed, device):
    print(f"\n=== Random-init b_j baseline | seed={seed} ===")
    set_random_seed(seed)
    model = build_random_init_model(args, device)

    results = []
    for domain_id in args.eval_domains:
        domain_name, test_txt, loader = build_test_loader(args, domain_id)
        print(
            f"\nEvaluating domain_id={domain_id} | {domain_name} | "
            f"test_split={test_txt}"
        )
        result = evaluate_domain(args, model, device, domain_id, domain_name, loader)
        result["seed"] = int(seed)
        results.append(result)

        print(
            f"b[domain_id={domain_id}] | {domain_name}: "
            f"F1_obj@0.5={result['fixed_F1_obj']:.6f}, "
            f"PD@0.5={result['fixed_PD']:.6f}, "
            f"FA@0.5={result['fixed_FA']:.8f}"
        )

    save_path = save_seed_summary(args, seed, results)
    print(f"Saved seed summary: {save_path}")
    return results


def summarize_multi_seed(args, all_results):
    if not all_results:
        return None

    metrics = [
        "fixed_PD",
        "fixed_FA",
        "fixed_F1_obj",
        "fixed_precision_obj",
        "fixed_recall_obj",
        "fixed_F1_pixel",
        "fixed_precision_pixel",
        "fixed_recall_pixel",
        "IoU_aux",
        "loss",
    ]
    summary = []
    for domain_id in args.eval_domains:
        items = [r for r in all_results if int(r["domain_id"]) == int(domain_id)]
        if not items:
            continue
        domain_summary = {
            "domain_id": int(domain_id),
            "domain_name": items[0]["domain_name"],
            "num_seeds": len(items),
        }
        for metric in metrics:
            values = np.asarray([float(item[metric]) for item in items], dtype=np.float64)
            domain_summary[f"{metric}_mean"] = float(values.mean())
            domain_summary[f"{metric}_std"] = float(values.std(ddof=0))
        summary.append(domain_summary)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / "random_init_bj_multi_seed_summary.json"
    payload = {
        "seeds": [int(x) for x in (args.seeds if args.seeds else [args.seed])],
        "domain_datasets": list(args.domain_datasets),
        "eval_domains": [int(x) for x in args.eval_domains],
        "fixed_prob_thresh_requested": float(FIXED_PROB_THRESH),
        "results": all_results,
        "summary_by_domain": summary,
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    print("\nMulti-seed mean/std:")
    for item in summary:
        print(
            f"domain_id={item['domain_id']} | {item['domain_name']}: "
            f"F1_obj@0.5={item['fixed_F1_obj_mean']:.6f}"
            f"+/-{item['fixed_F1_obj_std']:.6f}, "
            f"PD@0.5={item['fixed_PD_mean']:.6f}"
            f"+/-{item['fixed_PD_std']:.6f}, "
            f"FA@0.5={item['fixed_FA_mean']:.8f}"
            f"+/-{item['fixed_FA_std']:.8f}"
        )
    print(f"Saved multi-seed summary: {path}")
    return path


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = args.seeds if args.seeds is not None else [args.seed]

    print(f"Device: {device}")
    print("Random-init baseline for FWT:")

    all_results = []
    for seed in seeds:
        all_results.extend(run_one_seed(args, int(seed), device))

    if len(seeds) > 1:
        summarize_multi_seed(args, all_results)

    print("\nRandom-init baseline for FWT:")
    for result in all_results:
        print(
            f"b[domain_id={result['domain_id']}] | {result['domain_name']}: "
            f"F1_obj@0.5={result['fixed_F1_obj']:.6f}, "
            f"PD@0.5={result['fixed_PD']:.6f}, "
            f"FA@0.5={result['fixed_FA']:.8f}"
        )


if __name__ == "__main__":
    main()
