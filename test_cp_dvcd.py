"""Evaluate a CP-DVCD checkpoint on one or more IRSTD-CP domains."""
import sys

if __name__ == "__main__" and any(x in sys.argv[1:] for x in ("-h", "--help")):
    from model.parse_args_eval import build_parser as _build_help_parser
    _build_help_parser().parse_args(["--help"])

from tqdm import tqdm
from model.parse_args_eval import parse_args
from model.continual_metrics import (
    compute_continual_metrics,
    load_random_init_baselines,
)
from model.reproducibility import seed_everything
import scipy.io as scio
import os
import numpy as np
import torch

from torchvision import transforms
from torch.utils.data import DataLoader

from model.utils import *
from model.metric import *
from model.loss import *
from model.load_param_data import load_dataset, load_param

from model.model_DNANet import Res_CBAM_block
from model.model_DNANet import DNANet


class Trainer(object):
    def __init__(self, args):
        self.args = args
        seed_everything(args.seed)
        self.fwt_random_baselines = {}
        if args.fwt_baseline_json is not None:
            self.fwt_random_baselines = load_random_init_baselines(
                args.fwt_baseline_json, seed=args.seed
            )
            print(
                "Loaded random-initialization F1 baselines for FWT: "
                f"{self.fwt_random_baselines}"
            )

        # ==========================================================
        # Paper-consistent evaluation constraints
        # ----------------------------------------------------------
        # 1) paper uses 256x256 inputs
        # 2) PD_FA now supports dynamic H/W and batch size > 1
        # ==========================================================


        # ===== 基本配置 =====
        nb_filter, num_blocks = load_param(args.channel_size, args.backbone)

        # The experiment name identifies the output directory created at training time.
        if not hasattr(args, "exp_name") or str(args.exp_name).strip() == "":
            raise ValueError(
                "--experiment-name must match the training run directory."
            )
        self.exp_name = str(args.exp_name).strip()
        self.cl_paths = get_cl_paths(self.exp_name, root_dir=args.output_dir)

        # ===== 构建模型 =====
        if args.model == 'DNANet':
            model = DNANet(
                num_classes=1,
                input_channels=args.in_channels,
                block=Res_CBAM_block,
                num_blocks=num_blocks,
                nb_filter=nb_filter,
                deep_supervision=args.deep_supervision
            )
        else:
            raise ValueError(f"Unsupported model: {args.model}")

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        use_cuda = torch.cuda.is_available() and args.device != "cpu"
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.model = model.to(self.device)

        # ===== 加载 checkpoint =====
        checkpoint_path = resolve_checkpoint_path(
            args.model_dir, exp_name=self.exp_name, root_dir=args.output_dir)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if not hasattr(args, 'st_model') or str(args.st_model).strip() == '':
            args.st_model = os.path.splitext(os.path.basename(checkpoint_path))[0]

        self.model.load_state_dict(checkpoint['state_dict'], strict=True)
        self.model.eval()

        print(f"✔ Loaded model from: {checkpoint_path}")
        print(f"✔ exp_name = {self.exp_name}")
        print(f"✔ st_model = {args.st_model}")
        print("✔ Evaluation protocol: paper-consistent IoU + PD/FA + fixed single-point logging (prob_thresh=0.5)")
        # ===== 当前评估阶段 =====
        if hasattr(args, 'eval_domains') and args.eval_domains:
            self.eval_domain_ids = sorted([int(x) for x in args.eval_domains])
        else:
            raise ValueError("Please specify --eval-domains (for example, 0 1 2).")

        self.domain_datasets = args.domain_datasets
        self.current_domain_id = args.domain_id

        assert len(self.domain_datasets) > self.current_domain_id, \
            f"domain_datasets only has {len(self.domain_datasets)} domains, but eval_domains include {self.current_domain_id}"

        # ===== DataLoader =====
        self.test_loaders = {}
        self.domain_metrics = {}

        input_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])
        ])

        for did in self.eval_domain_ids:
            domain_name = self.domain_datasets[did]
            dataset_dir = os.path.join(args.root, domain_name)

            train_img_ids, valid_img_ids, test_img_ids, valid_txt, test_txt  = load_dataset(args.root, domain_name, args.split_method)
            
            testset = TestSetLoader(
                dataset_dir=dataset_dir,
                img_id=test_img_ids,
                base_size=args.base_size,
                crop_size=args.crop_size,
                transform=input_transform,
                suffix=args.suffix
            )

            self.test_loaders[domain_name] = make_eval_dataloader(
                testset,
                args,
                shuffle=False,
                num_workers=args.workers,
                drop_last=False,
                pin_memory=True,
                persistent_workers=(args.workers > 0),
            )

        # # ===== 逐域测试 =====
        # for did in self.eval_domain_ids:
        #     domain_name = self.domain_datasets[did]
        #     print(f"\n✔ Testing on domain-{did}: {domain_name}")
        #     results = self.test_on_domain(domain_name, did)
        #     self.domain_metrics[domain_name] = results

        # # ===== 更新多域评估矩阵（只保留 IoU 标量）=====
        # self.metric_matrix_state = self.update_metric_matrix()

        # # ===== 汇总结果 & forgetting =====
        # self.summarize_metrics()

        for did in self.eval_domain_ids:
            domain_name = self.domain_datasets[did]
            print(f"\nTesting domain {did}: {domain_name}")
            self.domain_metrics[domain_name] = self.test_on_domain(domain_name, did)

        self.metric_matrix_state = self.update_metric_matrix()
        self.summarize_metrics()

        # Joint evaluation complements the per-domain metrics above.
        self.joint_metrics = self.test_joint_domains()


    def _prob_thresh_to_idx(self, prob_thresh):
        prob_thresh = float(prob_thresh)
        idx = int(round(prob_thresh * self.args.ROC_thr))
        idx = max(0, min(idx, int(self.args.ROC_thr)))
        actual_prob_thresh = idx / float(self.args.ROC_thr)
        return idx, actual_prob_thresh
    # ==========================================================
    # 单域测试
    # ==========================================================
    def test_on_domain(self, domain, domain_id):
        loader = self.test_loaders[domain]
        tbar = tqdm(loader, desc=f"Domain Dataset {domain}")

        ROC_metric = ROCMetric(1, self.args.ROC_thr)
        Pd_Fa_metric = PD_FA(1, self.args.ROC_thr)
        mIoU_metric = mIoU(1)
        losses = AverageMeter()

        with torch.no_grad():
            for batch in tbar:
                data, labels, original_sizes, _ = unpack_eval_batch(batch)
                data = data.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                if original_sizes is not None:
                    original_sizes = original_sizes.to(data.device, non_blocking=True)

                if str(self.args.deep_supervision) == 'True':
                    preds = self.model(data)
                    preds, labels = crop_eval_batch_outputs(preds, labels, original_sizes)
                    loss = 0.0
                    for pred_i in preds:
                        loss += SoftIoULoss(pred_i, labels)
                    loss /= len(preds)
                    pred = preds[-1]
                else:
                    pred = self.model(data)
                    pred, labels = crop_eval_batch_outputs(pred, labels, original_sizes)
                    loss = SoftIoULoss(pred, labels)

                losses.update(loss.item(), pred.size(0))
                mIoU_metric.update(pred, labels)
                Pd_Fa_metric.update(pred, labels)
                ROC_metric.update(pred, labels)
                tbar.set_description(f"[{domain}] Loss: {losses.avg:.4f}")

        true_positive_rate, false_positive_rate, recall_curve, precision_curve = ROC_metric.get()
        _, mean_IOU = mIoU_metric.get()
        FA_curve, PD_curve = Pd_Fa_metric.get(len(loader.dataset))
        recall_obj_curve, precision_obj_curve, f1_obj_curve = Pd_Fa_metric.get_object_metrics()

        recall_curve = np.asarray(recall_curve, dtype=np.float32)
        precision_curve = np.asarray(precision_curve, dtype=np.float32)
        f1_curve = compute_pixel_f1_curve(recall_curve, precision_curve)
        recall_obj_curve = np.asarray(recall_obj_curve, dtype=np.float32)
        precision_obj_curve = np.asarray(precision_obj_curve, dtype=np.float32)
        f1_obj_curve = np.asarray(f1_obj_curve, dtype=np.float32)
        FA_curve = np.asarray(FA_curve, dtype=np.float32)
        PD_curve = np.asarray(PD_curve, dtype=np.float32)
        true_positive_rate = np.asarray(true_positive_rate, dtype=np.float32)
        false_positive_rate = np.asarray(false_positive_rate, dtype=np.float32)

        fixed_prob_thresh = 0.5
        fixed_idx, actual_prob_thresh = self._prob_thresh_to_idx(fixed_prob_thresh)
        fixed_PD = float(PD_curve[fixed_idx]) if PD_curve.size > 0 else 0.0
        fixed_FA = float(FA_curve[fixed_idx]) if FA_curve.size > 0 else 0.0
        fixed_recall = float(recall_curve[fixed_idx]) if recall_curve.size > 0 else 0.0
        fixed_precision = float(precision_curve[fixed_idx]) if precision_curve.size > 0 else 0.0
        fixed_f1 = float(f1_curve[fixed_idx]) if f1_curve.size > 0 else 0.0
        fixed_recall_obj = float(recall_obj_curve[fixed_idx]) if recall_obj_curve.size > 0 else 0.0
        fixed_precision_obj = float(precision_obj_curve[fixed_idx]) if precision_obj_curve.size > 0 else 0.0
        fixed_f1_obj = float(f1_obj_curve[fixed_idx]) if f1_obj_curve.size > 0 else 0.0

        pd_at_fa, pd_at_fa_idx, pd_at_fa_valid, selected_fa = compute_pd_at_fa(
            FA_curve, PD_curve, fa_budget=self.args.best_fa_budget)

        print(
            f"IoU_aux = {float(mean_IOU):.4f} | "
            f"prob_thresh=0.5 actual={actual_prob_thresh:.2f} | "
            f"PD@0.5 = {fixed_PD:.4f} | "
            f"FA@0.5 = {fixed_FA:.8f} | "
            f"Recall_pixel@0.5 = {fixed_recall:.6f} | "
            f"Precision_pixel@0.5 = {fixed_precision:.6f} | "
            f"F1_pixel@0.5 = {fixed_f1:.6f} | "
            f"Recall_obj@0.5 = {fixed_recall_obj:.6f} | "
            f"Precision_obj@0.5 = {fixed_precision_obj:.6f} | "
            f"F1_obj@0.5 = {fixed_f1_obj:.6f} | "
            f"PD@FA<={self.args.best_fa_budget:g} = {pd_at_fa:.4f} | "
            f"selected_FA = {selected_fa:.8f} | "
            f"selected_idx = {pd_at_fa_idx} | "
            f"valid_flag = {int(pd_at_fa_valid)}"
        )

        domain_save_dir = os.path.join(self.cl_paths["eval"], f"stage_{self.current_domain_id}", domain)
        value_result_dir = os.path.join(domain_save_dir, 'value_result')
        os.makedirs(value_result_dir, exist_ok=True)

        threshold_grid = np.arange(self.args.ROC_thr + 1, dtype=np.float32) / float(self.args.ROC_thr)
        if int(os.environ.get('RANK', '0')) == 0:
            mat_path, _, _ = save_pd_fa_curve(
                value_result_dir,
                self.args.st_model,
                domain_id,
                FA_curve,
                PD_curve,
                threshold_grid=threshold_grid,
                fa_budget=self.args.best_fa_budget,
                pd_at_fa=pd_at_fa,
                selected_idx=pd_at_fa_idx,
                selected_fa=selected_fa,
                valid_flag=pd_at_fa_valid,
                roc_thr=self.args.ROC_thr,
            )
            scio.savemat(
                mat_path,
                {
                    'threshold_grid': threshold_grid,
                    'FA_curve': FA_curve,
                    'PD_curve': PD_curve,
                    'Recall_curve': recall_curve,
                    'Precision_curve': precision_curve,
                    'F1_curve': f1_curve,
                    'Recall_obj_curve': recall_obj_curve,
                    'Precision_obj_curve': precision_obj_curve,
                    'F1_obj_curve': f1_obj_curve,
                    'TPR': true_positive_rate,
                    'FPR': false_positive_rate,
                    'mean_IoU': np.array([float(mean_IOU)], dtype=np.float32),
                    'loss': np.array([float(losses.avg)], dtype=np.float32),
                    'fixed_prob_thresh': np.array([float(actual_prob_thresh)], dtype=np.float32),
                    'fixed_idx': np.array([int(fixed_idx)], dtype=np.int32),
                    'fixed_PD': np.array([float(fixed_PD)], dtype=np.float32),
                    'fixed_FA': np.array([float(fixed_FA)], dtype=np.float32),
                    'fixed_recall': np.array([float(fixed_recall)], dtype=np.float32),
                    'fixed_precision': np.array([float(fixed_precision)], dtype=np.float32),
                    'fixed_f1': np.array([float(fixed_f1)], dtype=np.float32),
                    'fixed_recall_obj': np.array([float(fixed_recall_obj)], dtype=np.float32),
                    'fixed_precision_obj': np.array([float(fixed_precision_obj)], dtype=np.float32),
                    'fixed_f1_obj': np.array([float(fixed_f1_obj)], dtype=np.float32),
                    'fa_budget': np.array([float(self.args.best_fa_budget)], dtype=np.float32),
                    'pd_at_fa': np.array([float(pd_at_fa)], dtype=np.float32),
                    'pd_at_fa_idx': np.array([int(pd_at_fa_idx)], dtype=np.int32),
                    'pd_at_fa_selected_fa': np.array([float(selected_fa)], dtype=np.float32),
                    'pd_at_fa_valid': np.array([int(pd_at_fa_valid)], dtype=np.int32),
                }
            )
            save_result_for_test(
                os.path.join(self.args.root, self.domain_datasets[domain_id]),
                self.args.st_model,
                self.args.epochs,
                mean_IOU,
                recall_curve=recall_curve,
                precision_curve=precision_curve,
                fa_curve=FA_curve,
                pd_curve=PD_curve,
                save_dir=value_result_dir,
                iou_aux=float(mean_IOU),
                loss=float(losses.avg),
                fixed_prob_thresh=float(actual_prob_thresh),
                fixed_idx=int(fixed_idx),
                fixed_PD=float(fixed_PD),
                fixed_FA=float(fixed_FA),
                fixed_recall=float(fixed_recall),
                fixed_precision=float(fixed_precision),
                fixed_f1=float(fixed_f1),
                f1_curve=f1_curve,
                fixed_recall_obj=float(fixed_recall_obj),
                fixed_precision_obj=float(fixed_precision_obj),
                fixed_f1_obj=float(fixed_f1_obj),
                recall_obj_curve=recall_obj_curve,
                precision_obj_curve=precision_obj_curve,
                f1_obj_curve=f1_obj_curve,
                pd_at_fa=float(pd_at_fa),
                pd_at_fa_idx=int(pd_at_fa_idx),
                pd_at_fa_selected_fa=float(selected_fa),
                pd_at_fa_valid=bool(pd_at_fa_valid),
                fa_budget=float(self.args.best_fa_budget),
            )

        return {
            'loss': float(losses.avg),
            'IoU': float(mean_IOU),
            'fixed_prob_thresh': float(actual_prob_thresh),
            'fixed_idx': int(fixed_idx),
            'fixed_PD': float(fixed_PD),
            'fixed_FA': float(fixed_FA),
            'fixed_recall': float(fixed_recall),
            'fixed_precision': float(fixed_precision),
            'fixed_f1': float(fixed_f1),
            'fixed_recall_obj': float(fixed_recall_obj),
            'fixed_precision_obj': float(fixed_precision_obj),
            'fixed_f1_obj': float(fixed_f1_obj),
            'pd_at_fa': float(pd_at_fa),
            'pd_at_fa_idx': int(pd_at_fa_idx),
            'pd_at_fa_selected_fa': float(selected_fa),
            'pd_at_fa_valid': bool(pd_at_fa_valid),
            'FA_curve': FA_curve,
            'PD_curve': PD_curve,
            'Recall_curve': recall_curve,
            'Precision_curve': precision_curve,
            'F1_curve': f1_curve,
            'Recall_obj_curve': recall_obj_curve,
            'Precision_obj_curve': precision_obj_curve,
            'F1_obj_curve': f1_obj_curve,
            'TPR': true_positive_rate,
            'FPR': false_positive_rate,
        }

    # ==========================================================
    # Joint 测试：所有 eval_domains 共享同一套 metric 累加器
    # ==========================================================
    def test_joint_domains(self):
        domain_names = [self.domain_datasets[did] for did in self.eval_domain_ids]
        domain_id_tag = "_".join(str(did) for did in self.eval_domain_ids)
        joint_name = f"joint_domains_{domain_id_tag}"

        print(f"\n✔ Joint testing on domains: {', '.join(domain_names)}")

        ROC_metric = ROCMetric(1, self.args.ROC_thr)
        Pd_Fa_metric = PD_FA(1, self.args.ROC_thr)
        mIoU_metric = mIoU(1)
        losses = AverageMeter()
        total_images = 0

        with torch.no_grad():
            for domain in domain_names:
                loader = self.test_loaders[domain]
                total_images += len(loader.dataset)
                tbar = tqdm(loader, desc=f"Joint Dataset {domain}")

                for batch in tbar:
                    data, labels, original_sizes, _ = unpack_eval_batch(batch)
                    data = data.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                    if original_sizes is not None:
                        original_sizes = original_sizes.to(data.device, non_blocking=True)

                    if str(self.args.deep_supervision) == 'True':
                        preds = self.model(data)
                        preds, labels = crop_eval_batch_outputs(preds, labels, original_sizes)
                        loss = 0.0
                        for pred_i in preds:
                            loss += SoftIoULoss(pred_i, labels)
                        loss /= len(preds)
                        pred = preds[-1]
                    else:
                        pred = self.model(data)
                        pred, labels = crop_eval_batch_outputs(pred, labels, original_sizes)
                        loss = SoftIoULoss(pred, labels)

                    losses.update(loss.item(), pred.size(0))
                    mIoU_metric.update(pred, labels)
                    Pd_Fa_metric.update(pred, labels)
                    ROC_metric.update(pred, labels)
                    tbar.set_description(f"[Joint:{domain}] Loss: {losses.avg:.4f}")

        true_positive_rate, false_positive_rate, recall_curve, precision_curve = ROC_metric.get()
        _, mean_IOU = mIoU_metric.get()
        FA_curve, PD_curve = Pd_Fa_metric.get(total_images)
        recall_obj_curve, precision_obj_curve, f1_obj_curve = Pd_Fa_metric.get_object_metrics()

        recall_curve = np.asarray(recall_curve, dtype=np.float32)
        precision_curve = np.asarray(precision_curve, dtype=np.float32)
        f1_curve = compute_pixel_f1_curve(recall_curve, precision_curve)
        recall_obj_curve = np.asarray(recall_obj_curve, dtype=np.float32)
        precision_obj_curve = np.asarray(precision_obj_curve, dtype=np.float32)
        f1_obj_curve = np.asarray(f1_obj_curve, dtype=np.float32)
        FA_curve = np.asarray(FA_curve, dtype=np.float32)
        PD_curve = np.asarray(PD_curve, dtype=np.float32)
        true_positive_rate = np.asarray(true_positive_rate, dtype=np.float32)
        false_positive_rate = np.asarray(false_positive_rate, dtype=np.float32)

        fixed_prob_thresh = 0.5
        fixed_idx, actual_prob_thresh = self._prob_thresh_to_idx(fixed_prob_thresh)
        fixed_PD = float(PD_curve[fixed_idx]) if PD_curve.size > 0 else 0.0
        fixed_FA = float(FA_curve[fixed_idx]) if FA_curve.size > 0 else 0.0
        fixed_recall = float(recall_curve[fixed_idx]) if recall_curve.size > 0 else 0.0
        fixed_precision = float(precision_curve[fixed_idx]) if precision_curve.size > 0 else 0.0
        fixed_f1 = float(f1_curve[fixed_idx]) if f1_curve.size > 0 else 0.0
        fixed_recall_obj = float(recall_obj_curve[fixed_idx]) if recall_obj_curve.size > 0 else 0.0
        fixed_precision_obj = float(precision_obj_curve[fixed_idx]) if precision_obj_curve.size > 0 else 0.0
        fixed_f1_obj = float(f1_obj_curve[fixed_idx]) if f1_obj_curve.size > 0 else 0.0

        pd_at_fa, pd_at_fa_idx, pd_at_fa_valid, selected_fa = compute_pd_at_fa(
            FA_curve, PD_curve, fa_budget=self.args.best_fa_budget)

        print(
            f"Joint IoU_aux = {float(mean_IOU):.4f} | "
            f"domains = {','.join(domain_names)} | "
            f"num_images = {total_images} | "
            f"prob_thresh=0.5 actual={actual_prob_thresh:.2f} | "
            f"PD@0.5 = {fixed_PD:.4f} | "
            f"FA@0.5 = {fixed_FA:.8f} | "
            f"Recall_pixel@0.5 = {fixed_recall:.6f} | "
            f"Precision_pixel@0.5 = {fixed_precision:.6f} | "
            f"F1_pixel@0.5 = {fixed_f1:.6f} | "
            f"Recall_obj@0.5 = {fixed_recall_obj:.6f} | "
            f"Precision_obj@0.5 = {fixed_precision_obj:.6f} | "
            f"F1_obj@0.5 = {fixed_f1_obj:.6f} | "
            f"PD@FA<={self.args.best_fa_budget:g} = {pd_at_fa:.4f} | "
            f"selected_FA = {selected_fa:.8f} | "
            f"selected_idx = {pd_at_fa_idx} | "
            f"valid_flag = {int(pd_at_fa_valid)}"
        )

        joint_save_dir = os.path.join(self.cl_paths["eval"], f"stage_{self.current_domain_id}", joint_name)
        value_result_dir = os.path.join(joint_save_dir, 'value_result')
        os.makedirs(value_result_dir, exist_ok=True)

        threshold_grid = np.arange(self.args.ROC_thr + 1, dtype=np.float32) / float(self.args.ROC_thr)
        if int(os.environ.get('RANK', '0')) == 0:
            mat_path, _, _ = save_pd_fa_curve(
                value_result_dir,
                self.args.st_model,
                joint_name,
                FA_curve,
                PD_curve,
                threshold_grid=threshold_grid,
                fa_budget=self.args.best_fa_budget,
                pd_at_fa=pd_at_fa,
                selected_idx=pd_at_fa_idx,
                selected_fa=selected_fa,
                valid_flag=pd_at_fa_valid,
                roc_thr=self.args.ROC_thr,
            )
            scio.savemat(
                mat_path,
                {
                    'threshold_grid': threshold_grid,
                    'FA_curve': FA_curve,
                    'PD_curve': PD_curve,
                    'Recall_curve': recall_curve,
                    'Precision_curve': precision_curve,
                    'F1_curve': f1_curve,
                    'Recall_obj_curve': recall_obj_curve,
                    'Precision_obj_curve': precision_obj_curve,
                    'F1_obj_curve': f1_obj_curve,
                    'TPR': true_positive_rate,
                    'FPR': false_positive_rate,
                    'mean_IoU': np.array([float(mean_IOU)], dtype=np.float32),
                    'loss': np.array([float(losses.avg)], dtype=np.float32),
                    'fixed_prob_thresh': np.array([float(actual_prob_thresh)], dtype=np.float32),
                    'fixed_idx': np.array([int(fixed_idx)], dtype=np.int32),
                    'fixed_PD': np.array([float(fixed_PD)], dtype=np.float32),
                    'fixed_FA': np.array([float(fixed_FA)], dtype=np.float32),
                    'fixed_recall': np.array([float(fixed_recall)], dtype=np.float32),
                    'fixed_precision': np.array([float(fixed_precision)], dtype=np.float32),
                    'fixed_f1': np.array([float(fixed_f1)], dtype=np.float32),
                    'fixed_recall_obj': np.array([float(fixed_recall_obj)], dtype=np.float32),
                    'fixed_precision_obj': np.array([float(fixed_precision_obj)], dtype=np.float32),
                    'fixed_f1_obj': np.array([float(fixed_f1_obj)], dtype=np.float32),
                    'fa_budget': np.array([float(self.args.best_fa_budget)], dtype=np.float32),
                    'pd_at_fa': np.array([float(pd_at_fa)], dtype=np.float32),
                    'pd_at_fa_idx': np.array([int(pd_at_fa_idx)], dtype=np.int32),
                    'pd_at_fa_selected_fa': np.array([float(selected_fa)], dtype=np.float32),
                    'pd_at_fa_valid': np.array([int(pd_at_fa_valid)], dtype=np.int32),
                    'joint_domain_ids': np.asarray(self.eval_domain_ids, dtype=np.int32),
                    'joint_domain_names': np.asarray(domain_names, dtype=object),
                    'joint_num_images': np.array([int(total_images)], dtype=np.int32),
                }
            )
            save_result_for_test(
                self.args.root,
                self.args.st_model,
                self.args.epochs,
                mean_IOU,
                recall_curve=recall_curve,
                precision_curve=precision_curve,
                fa_curve=FA_curve,
                pd_curve=PD_curve,
                save_dir=value_result_dir,
                iou_aux=float(mean_IOU),
                loss=float(losses.avg),
                fixed_prob_thresh=float(actual_prob_thresh),
                fixed_idx=int(fixed_idx),
                fixed_PD=float(fixed_PD),
                fixed_FA=float(fixed_FA),
                fixed_recall=float(fixed_recall),
                fixed_precision=float(fixed_precision),
                fixed_f1=float(fixed_f1),
                f1_curve=f1_curve,
                fixed_recall_obj=float(fixed_recall_obj),
                fixed_precision_obj=float(fixed_precision_obj),
                fixed_f1_obj=float(fixed_f1_obj),
                recall_obj_curve=recall_obj_curve,
                precision_obj_curve=precision_obj_curve,
                f1_obj_curve=f1_obj_curve,
                pd_at_fa=float(pd_at_fa),
                pd_at_fa_idx=int(pd_at_fa_idx),
                pd_at_fa_selected_fa=float(selected_fa),
                pd_at_fa_valid=bool(pd_at_fa_valid),
                fa_budget=float(self.args.best_fa_budget),
            )

        return {
            'domain_ids': list(self.eval_domain_ids),
            'domain_names': list(domain_names),
            'num_images': int(total_images),
            'loss': float(losses.avg),
            'IoU': float(mean_IOU),
            'fixed_prob_thresh': float(actual_prob_thresh),
            'fixed_idx': int(fixed_idx),
            'fixed_PD': float(fixed_PD),
            'fixed_FA': float(fixed_FA),
            'fixed_recall': float(fixed_recall),
            'fixed_precision': float(fixed_precision),
            'fixed_f1': float(fixed_f1),
            'fixed_recall_obj': float(fixed_recall_obj),
            'fixed_precision_obj': float(fixed_precision_obj),
            'fixed_f1_obj': float(fixed_f1_obj),
            'pd_at_fa': float(pd_at_fa),
            'pd_at_fa_idx': int(pd_at_fa_idx),
            'pd_at_fa_selected_fa': float(selected_fa),
            'pd_at_fa_valid': bool(pd_at_fa_valid),
            'FA_curve': FA_curve,
            'PD_curve': PD_curve,
            'Recall_curve': recall_curve,
            'Precision_curve': precision_curve,
            'F1_curve': f1_curve,
            'Recall_obj_curve': recall_obj_curve,
            'Precision_obj_curve': precision_obj_curve,
            'F1_obj_curve': f1_obj_curve,
            'TPR': true_positive_rate,
            'FPR': false_positive_rate,
        }

    def _load_or_init_metric_matrix(self):
        num_domains = len(self.domain_datasets)
        save_dir = self.cl_paths["eval"]
        os.makedirs(save_dir, exist_ok=True)
        matrix_path = os.path.join(save_dir, 'metric_matrix.pth')

        def _new_float_matrix():
            return np.full((num_domains, num_domains), np.nan, dtype=np.float32)

        def _new_int_matrix():
            return np.full((num_domains, num_domains), -1, dtype=np.int32)

        def _resize_float_matrix(old_m):
            new_m = _new_float_matrix()
            old_m = np.asarray(old_m)
            h = min(old_m.shape[0], num_domains)
            w = min(old_m.shape[1], num_domains)
            new_m[:h, :w] = old_m[:h, :w]
            return new_m

        def _resize_int_matrix(old_m):
            new_m = _new_int_matrix()
            old_m = np.asarray(old_m)
            h = min(old_m.shape[0], num_domains)
            w = min(old_m.shape[1], num_domains)
            new_m[:h, :w] = old_m[:h, :w]
            return new_m

        if os.path.exists(matrix_path):
            state = torch.load(matrix_path, map_location='cpu')
            def _state_get(new_key, old_key, default):
                return state.get(new_key, state.get(old_key, default))
            iou_matrix = _resize_float_matrix(state.get('iou_matrix', _new_float_matrix()))
            fixed_pd_matrix = _resize_float_matrix(state.get('fixed_pd_matrix', _new_float_matrix()))
            fixed_fa_matrix = _resize_float_matrix(state.get('fixed_fa_matrix', _new_float_matrix()))
            fixed_recall_matrix = _resize_float_matrix(state.get('fixed_recall_matrix', _new_float_matrix()))
            fixed_precision_matrix = _resize_float_matrix(state.get('fixed_precision_matrix', _new_float_matrix()))
            fixed_f1_matrix = _resize_float_matrix(state.get('fixed_f1_matrix', _new_float_matrix()))
            fixed_recall_obj_matrix = _resize_float_matrix(state.get('fixed_recall_obj_matrix', _new_float_matrix()))
            fixed_precision_obj_matrix = _resize_float_matrix(state.get('fixed_precision_obj_matrix', _new_float_matrix()))
            fixed_f1_obj_matrix = _resize_float_matrix(state.get('fixed_f1_obj_matrix', _new_float_matrix()))
            fixed_idx_matrix = _resize_int_matrix(state.get('fixed_idx_matrix', _new_int_matrix()))
            pd_at_fa_matrix = _resize_float_matrix(_state_get('pd_at_fa_matrix', 'pd_at_fa_1e4_matrix', _new_float_matrix()))
            pd_at_fa_idx_matrix = _resize_int_matrix(_state_get('pd_at_fa_idx_matrix', 'pd_at_fa_1e4_idx_matrix', _new_int_matrix()))
            pd_at_fa_selected_fa_matrix = _resize_float_matrix(_state_get('pd_at_fa_selected_fa_matrix', 'pd_at_fa_1e4_selected_fa_matrix', _new_float_matrix()))
            pd_at_fa_valid_matrix = _resize_int_matrix(_state_get('pd_at_fa_valid_matrix', 'pd_at_fa_1e4_valid_matrix', _new_int_matrix()))
        else:
            iou_matrix = _new_float_matrix()
            fixed_pd_matrix = _new_float_matrix()
            fixed_fa_matrix = _new_float_matrix()
            fixed_recall_matrix = _new_float_matrix()
            fixed_precision_matrix = _new_float_matrix()
            fixed_f1_matrix = _new_float_matrix()
            fixed_recall_obj_matrix = _new_float_matrix()
            fixed_precision_obj_matrix = _new_float_matrix()
            fixed_f1_obj_matrix = _new_float_matrix()
            fixed_idx_matrix = _new_int_matrix()
            pd_at_fa_matrix = _new_float_matrix()
            pd_at_fa_idx_matrix = _new_int_matrix()
            pd_at_fa_selected_fa_matrix = _new_float_matrix()
            pd_at_fa_valid_matrix = _new_int_matrix()

        return {
            'exp_name': self.exp_name,
            'domain_names': self.domain_datasets,
            'iou_matrix': iou_matrix,
            'fixed_pd_matrix': fixed_pd_matrix,
            'fixed_fa_matrix': fixed_fa_matrix,
            'fixed_recall_matrix': fixed_recall_matrix,
            'fixed_precision_matrix': fixed_precision_matrix,
            'fixed_f1_matrix': fixed_f1_matrix,
            'fixed_recall_obj_matrix': fixed_recall_obj_matrix,
            'fixed_precision_obj_matrix': fixed_precision_obj_matrix,
            'fixed_f1_obj_matrix': fixed_f1_obj_matrix,
            'fixed_idx_matrix': fixed_idx_matrix,
            'pd_at_fa_matrix': pd_at_fa_matrix,
            'pd_at_fa_idx_matrix': pd_at_fa_idx_matrix,
            'pd_at_fa_selected_fa_matrix': pd_at_fa_selected_fa_matrix,
            'pd_at_fa_valid_matrix': pd_at_fa_valid_matrix,
            'matrix_path': matrix_path,
        }

    def update_metric_matrix(self):
        state = self._load_or_init_metric_matrix()
        t = self.current_domain_id
        for did in self.eval_domain_ids:
            domain_name = self.domain_datasets[did]
            metrics = self.domain_metrics[domain_name]
            state['iou_matrix'][t, did] = metrics['IoU']
            state['fixed_pd_matrix'][t, did] = metrics['fixed_PD']
            state['fixed_fa_matrix'][t, did] = metrics['fixed_FA']
            state['fixed_recall_matrix'][t, did] = metrics['fixed_recall']
            state['fixed_precision_matrix'][t, did] = metrics['fixed_precision']
            state['fixed_f1_matrix'][t, did] = metrics['fixed_f1']
            state['fixed_recall_obj_matrix'][t, did] = metrics['fixed_recall_obj']
            state['fixed_precision_obj_matrix'][t, did] = metrics['fixed_precision_obj']
            state['fixed_f1_obj_matrix'][t, did] = metrics['fixed_f1_obj']
            state['fixed_idx_matrix'][t, did] = metrics['fixed_idx']
            state['pd_at_fa_matrix'][t, did] = metrics['pd_at_fa']
            state['pd_at_fa_idx_matrix'][t, did] = metrics['pd_at_fa_idx']
            state['pd_at_fa_selected_fa_matrix'][t, did] = metrics['pd_at_fa_selected_fa']
            state['pd_at_fa_valid_matrix'][t, did] = int(metrics['pd_at_fa_valid'])

        state['last_stage'] = t
        torch.save(state, state['matrix_path'])
        print(f"\nMetric matrix updated: {state['matrix_path']}")
        return state

    def summarize_metrics(self):
        state = self.metric_matrix_state
        R = state['pd_at_fa_matrix']
        iou_matrix = state['iou_matrix']
        fixed_pd_matrix = state['fixed_pd_matrix']
        fixed_fa_matrix = state['fixed_fa_matrix']
        fixed_recall_matrix = state['fixed_recall_matrix']
        fixed_precision_matrix = state['fixed_precision_matrix']
        fixed_f1_matrix = state['fixed_f1_matrix']
        fixed_recall_obj_matrix = state['fixed_recall_obj_matrix']
        fixed_precision_obj_matrix = state['fixed_precision_obj_matrix']
        fixed_f1_obj_matrix = state['fixed_f1_obj_matrix']
        fixed_idx_matrix = state['fixed_idx_matrix']
        pd_idx_matrix = state['pd_at_fa_idx_matrix']
        pd_selected_fa_matrix = state['pd_at_fa_selected_fa_matrix']
        pd_valid_matrix = state['pd_at_fa_valid_matrix']
        metric_label = pd_at_fa_label(self.args.best_fa_budget)

        t = self.current_domain_id
        domain_ids = self.eval_domain_ids
        domain_names = [self.domain_datasets[i] for i in domain_ids]

        print("\n" + "=" * 100)
        print(f" Test Accuracy Matrix Summary (main: {metric_label}; auxiliaries: IoU/PD@0.5/FA@0.5/F1_pixel/F1_obj) ")
        print("=" * 100)
        print("\nCurrent stage row:")
        for did in domain_ids:
            dname = self.domain_datasets[did]
            print(
                f"a_{{{t},{did}}} | {dname:<20s}: "
                f"{metric_label}={R[t, did]:.8f}, "
                f"selected_FA={pd_selected_fa_matrix[t, did]:.8f}, "
                f"idx={int(pd_idx_matrix[t, did])}, "
                f"valid={int(pd_valid_matrix[t, did])}, "
                f"IoU_aux={iou_matrix[t, did]:.8f}, "
                f"PD@0.5={fixed_pd_matrix[t, did]:.8f}, "
                f"FA@0.5={fixed_fa_matrix[t, did]:.8f}, "
                f"Recall={fixed_recall_matrix[t, did]:.6f}, "
                f"Precision={fixed_precision_matrix[t, did]:.6f}, "
                f"F1_pixel={fixed_f1_matrix[t, did]:.6f}, "
                f"Precision_obj={fixed_precision_obj_matrix[t, did]:.6f}, "
                f"F1_obj={fixed_f1_obj_matrix[t, did]:.6f}"
            )

        forgetting_each_domain = {}
        peak_pd_each_domain = {}
        forgetting_list = []
        forgetting_iou_aux_each = {}
        forgetting_iou_aux_list = []
        for did in range(t):
            curr_pd = R[t, did]
            prev_scores = R[did:t, did]
            prev_scores = prev_scores[~np.isnan(prev_scores)]
            if np.isnan(curr_pd) or len(prev_scores) == 0:
                peak_pd_each_domain[did] = None
                forgetting_each_domain[did] = None
            else:
                peak_pd = float(np.max(prev_scores))
                forgetting = max(0.0, peak_pd - float(curr_pd))
                peak_pd_each_domain[did] = peak_pd
                forgetting_each_domain[did] = forgetting
                forgetting_list.append(forgetting)

            curr_iou = iou_matrix[t, did]
            prev_iou = iou_matrix[did:t, did]
            prev_iou = prev_iou[~np.isnan(prev_iou)]
            if np.isnan(curr_iou) or len(prev_iou) == 0:
                forgetting_iou_aux_each[did] = None
            else:
                forgetting_iou = max(0.0, float(np.max(prev_iou)) - float(curr_iou))
                forgetting_iou_aux_each[did] = forgetting_iou
                forgetting_iou_aux_list.append(forgetting_iou)

        current_pd_list = [float(R[t, did]) for did in domain_ids if not np.isnan(R[t, did])]
        current_iou_list = [float(iou_matrix[t, did]) for did in domain_ids if not np.isnan(iou_matrix[t, did])]
        current_fixed_pd_list = [float(fixed_pd_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_pd_matrix[t, did])]
        current_fixed_fa_list = [float(fixed_fa_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_fa_matrix[t, did])]
        current_fixed_recall_list = [float(fixed_recall_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_recall_matrix[t, did])]
        current_fixed_precision_list = [float(fixed_precision_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_precision_matrix[t, did])]
        current_fixed_f1_list = [float(fixed_f1_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_f1_matrix[t, did])]
        current_fixed_recall_obj_list = [float(fixed_recall_obj_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_recall_obj_matrix[t, did])]
        current_fixed_precision_obj_list = [float(fixed_precision_obj_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_precision_obj_matrix[t, did])]
        current_fixed_f1_obj_list = [float(fixed_f1_obj_matrix[t, did]) for did in domain_ids if not np.isnan(fixed_f1_obj_matrix[t, did])]

        avg_pd = float(np.mean(current_pd_list)) if current_pd_list else None
        avg_iou_aux = float(np.mean(current_iou_list)) if current_iou_list else None
        avg_fixed_pd = float(np.mean(current_fixed_pd_list)) if current_fixed_pd_list else None
        avg_fixed_fa = float(np.mean(current_fixed_fa_list)) if current_fixed_fa_list else None
        avg_fixed_recall = float(np.mean(current_fixed_recall_list)) if current_fixed_recall_list else None
        avg_fixed_precision = float(np.mean(current_fixed_precision_list)) if current_fixed_precision_list else None
        avg_fixed_f1 = float(np.mean(current_fixed_f1_list)) if current_fixed_f1_list else None
        avg_fixed_recall_obj = float(np.mean(current_fixed_recall_obj_list)) if current_fixed_recall_obj_list else None
        avg_fixed_precision_obj = float(np.mean(current_fixed_precision_obj_list)) if current_fixed_precision_obj_list else None
        avg_fixed_f1_obj_evaluated = float(np.mean(current_fixed_f1_obj_list)) if current_fixed_f1_obj_list else None
        avg_forgetting_pd = float(np.mean(forgetting_list)) if forgetting_list else None
        avg_forgetting_iou_aux = float(np.mean(forgetting_iou_aux_list)) if forgetting_iou_aux_list else None

        continual_f1 = compute_continual_metrics(
            fixed_f1_obj_matrix,
            stage=t,
            random_baselines=self.fwt_random_baselines,
        )
        avg_fixed_f1_obj = continual_f1['average_f1']
        forgetting_f1_obj = continual_f1['average_forgetting']
        bwt_f1_obj = continual_f1['backward_transfer']
        fwt_f1_obj = continual_f1['forward_transfer']

        bwt_vals = [float(R[t, did] - R[did, did]) for did in range(t) if not np.isnan(R[t, did]) and not np.isnan(R[did, did])]
        bwt_pd = float(np.mean(bwt_vals)) if bwt_vals else None
        bwt_iou_vals = [float(iou_matrix[t, did] - iou_matrix[did, did]) for did in range(t) if not np.isnan(iou_matrix[t, did]) and not np.isnan(iou_matrix[did, did])]
        bwt_iou_aux = float(np.mean(bwt_iou_vals)) if bwt_iou_vals else None

        print("\nPaper Continual Metrics (target-level F1 at probability threshold 0.5):")
        print(f"Avg.F1: {avg_fixed_f1_obj:.4f}" if avg_fixed_f1_obj is not None else "Avg.F1: N/A (missing current-stage cells)")
        print(f"FOR: {forgetting_f1_obj:.4f}" if forgetting_f1_obj is not None else "FOR: N/A (evaluate every stage first)")
        print(f"BWT: {bwt_f1_obj:.4f}" if bwt_f1_obj is not None else "BWT: N/A (evaluate every stage first)")
        print(
            f"FWT: {fwt_f1_obj:.4f}"
            if fwt_f1_obj is not None
            else "FWT: N/A (requires next-domain cells and --fwt-baseline-json)"
        )
        print("\nAuxiliary operating-point metrics:")
        print(f"Average {metric_label}: {avg_pd:.4f}" if avg_pd is not None else f"Average {metric_label}: N/A")
        print(f"Average F1_pixel@0.5: {avg_fixed_f1:.4f}" if avg_fixed_f1 is not None else "Average F1_pixel@0.5: N/A")
        print(f"Average F1_obj@0.5 over explicitly evaluated domains: {avg_fixed_f1_obj_evaluated:.4f}" if avg_fixed_f1_obj_evaluated is not None else "Average F1_obj@0.5 over explicitly evaluated domains: N/A")
        print("=" * 100)

        curves_current_stage = {}
        for did in domain_ids:
            dname = self.domain_datasets[did]
            if dname not in self.domain_metrics:
                continue
            item = self.domain_metrics[dname]
            curves_current_stage[did] = {
                'domain_name': dname,
                'loss': float(item['loss']),
                'IoU': float(item['IoU']),
                'pd_at_fa': float(item['pd_at_fa']),
                'pd_at_fa_idx': int(item['pd_at_fa_idx']),
                'pd_at_fa_selected_fa': float(item['pd_at_fa_selected_fa']),
                'pd_at_fa_valid': bool(item['pd_at_fa_valid']),
                'fixed_idx': int(item['fixed_idx']),
                'fixed_prob_thresh': float(item['fixed_prob_thresh']),
                'fixed_PD': float(item['fixed_PD']),
                'fixed_FA': float(item['fixed_FA']),
                'fixed_recall': float(item['fixed_recall']),
                'fixed_precision': float(item['fixed_precision']),
                'fixed_f1': float(item['fixed_f1']),
                'fixed_recall_obj': float(item['fixed_recall_obj']),
                'fixed_precision_obj': float(item['fixed_precision_obj']),
                'fixed_f1_obj': float(item['fixed_f1_obj']),
                'FA_curve': item['FA_curve'],
                'PD_curve': item['PD_curve'],
                'Recall_curve': item['Recall_curve'],
                'Precision_curve': item['Precision_curve'],
                'F1_curve': item['F1_curve'],
                'Recall_obj_curve': item['Recall_obj_curve'],
                'Precision_obj_curve': item['Precision_obj_curve'],
                'F1_obj_curve': item['F1_obj_curve'],
                'TPR': item['TPR'],
                'FPR': item['FPR'],
            }

        summary = {
            'exp_name': self.exp_name,
            'current_stage': t,
            'fa_budget': float(self.args.best_fa_budget),
            'domain_ids': domain_ids,
            'domain_names': domain_names,
            'eval_domains': self.eval_domain_ids,
            'PD_at_FA_each_domain_current_stage': {did: (float(R[t, did]) if not np.isnan(R[t, did]) else None) for did in domain_ids},
            'PD_at_FA_idx_each_domain_current_stage': {did: (int(pd_idx_matrix[t, did]) if int(pd_idx_matrix[t, did]) >= 0 else None) for did in domain_ids},
            'PD_at_FA_selected_FA_each_domain_current_stage': {did: (float(pd_selected_fa_matrix[t, did]) if not np.isnan(pd_selected_fa_matrix[t, did]) else None) for did in domain_ids},
            'PD_at_FA_valid_each_domain_current_stage': {did: (bool(pd_valid_matrix[t, did]) if int(pd_valid_matrix[t, did]) >= 0 else None) for did in domain_ids},
            'IoU_each_domain_current_stage': {did: (float(iou_matrix[t, did]) if not np.isnan(iou_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_PD_each_domain_current_stage': {did: (float(fixed_pd_matrix[t, did]) if not np.isnan(fixed_pd_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_FA_each_domain_current_stage': {did: (float(fixed_fa_matrix[t, did]) if not np.isnan(fixed_fa_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_Recall_each_domain_current_stage': {did: (float(fixed_recall_matrix[t, did]) if not np.isnan(fixed_recall_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_Precision_each_domain_current_stage': {did: (float(fixed_precision_matrix[t, did]) if not np.isnan(fixed_precision_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_F1_each_domain_current_stage': {did: (float(fixed_f1_matrix[t, did]) if not np.isnan(fixed_f1_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_Recall_obj_each_domain_current_stage': {did: (float(fixed_recall_obj_matrix[t, did]) if not np.isnan(fixed_recall_obj_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_Precision_obj_each_domain_current_stage': {did: (float(fixed_precision_obj_matrix[t, did]) if not np.isnan(fixed_precision_obj_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_F1_obj_each_domain_current_stage': {did: (float(fixed_f1_obj_matrix[t, did]) if not np.isnan(fixed_f1_obj_matrix[t, did]) else None) for did in domain_ids},
            'Fixed_Idx_each_domain_current_stage': {did: (int(fixed_idx_matrix[t, did]) if int(fixed_idx_matrix[t, did]) >= 0 else None) for did in domain_ids},
            'Peak_Test_PD_at_FA_each_historical_domain': peak_pd_each_domain,
            'Forgetting_PD_at_FA_each_domain': forgetting_each_domain,
            'Forgetting_each_domain': continual_f1['forgetting_by_domain'],
            'Forgetting_IoU_aux_each_domain': forgetting_iou_aux_each,
            'Average_PD_at_FA': avg_pd,
            'Average_IoU_aux': avg_iou_aux,
            'Average_IoU': avg_iou_aux,
            'Average_Fixed_PD': avg_fixed_pd,
            'Average_Fixed_FA': avg_fixed_fa,
            'Average_Fixed_Recall': avg_fixed_recall,
            'Average_Fixed_Precision': avg_fixed_precision,
            'Average_Fixed_F1': avg_fixed_f1,
            'Average_Fixed_Recall_obj': avg_fixed_recall_obj,
            'Average_Fixed_Precision_obj': avg_fixed_precision_obj,
            'Average_Fixed_F1_obj': avg_fixed_f1_obj,
            'Average_Fixed_F1_obj_explicit_eval_domains': avg_fixed_f1_obj_evaluated,
            'Average_F1': continual_f1['average_f1'],
            'FOR': continual_f1['average_forgetting'],
            'BWT': continual_f1['backward_transfer'],
            'FWT': continual_f1['forward_transfer'],
            'FOR_F1_obj': continual_f1['average_forgetting'],
            'BWT_F1_obj': continual_f1['backward_transfer'],
            'FWT_F1_obj': continual_f1['forward_transfer'],
            'Forgetting_F1_obj_each_domain': continual_f1['forgetting_by_domain'],
            'BWT_F1_obj_each_domain': continual_f1['bwt_by_domain'],
            'FWT_F1_obj_each_domain': continual_f1['fwt_by_domain'],
            'FWT_random_init_F1_obj_baselines': self.fwt_random_baselines,
            'Average_Forgetting_PD_at_FA': avg_forgetting_pd,
            'Average_Forgetting_IoU_aux': avg_forgetting_iou_aux,
            'BWT_PD_at_FA': bwt_pd,
            'BWT_IoU_aux': bwt_iou_aux,
            'pd_at_fa_matrix': R,
            'pd_at_fa_idx_matrix': pd_idx_matrix,
            'pd_at_fa_selected_fa_matrix': pd_selected_fa_matrix,
            'pd_at_fa_valid_matrix': pd_valid_matrix,
            'iou_matrix': iou_matrix,
            'fixed_pd_matrix': fixed_pd_matrix,
            'fixed_fa_matrix': fixed_fa_matrix,
            'fixed_recall_matrix': fixed_recall_matrix,
            'fixed_precision_matrix': fixed_precision_matrix,
            'fixed_f1_matrix': fixed_f1_matrix,
            'fixed_recall_obj_matrix': fixed_recall_obj_matrix,
            'fixed_precision_obj_matrix': fixed_precision_obj_matrix,
            'fixed_f1_obj_matrix': fixed_f1_obj_matrix,
            'fixed_idx_matrix': fixed_idx_matrix,
            'fixed_rule': 'prob_thresh=0.5 + 8-connectivity + Dthresh=3',
            'fixed_prob_thresh': 0.5,
            'curves_current_stage': curves_current_stage,
            'note': (
                'Avg.F1, FOR, BWT, and FWT follow the paper equations using '
                'target-level F1_obj at probability threshold 0.5. '
                f'{metric_label}, IoU, and pixel-level scores are operating-point auxiliaries.'
            ),
        }

        save_path = os.path.join(self.cl_paths["eval"], f"stage_{t}_{self.args.st_model}_eval_summary.pth")
        torch.save(summary, save_path)
        print(f"\nSummary saved to: {save_path}")
        try:
            save_multidomain_summary(self.args, summary)
        except Exception as e:
            print(f"[Warn] save_multidomain_summary failed: {e}")



def main(args):
    Trainer(args)


if __name__ == "__main__":
    args = parse_args()
    main(args)
