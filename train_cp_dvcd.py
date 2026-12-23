# train_image_replay, 最新版本（可公开版本）
'''replay 版本2'''
"""Train CP-DVCD for one stage of the requested domain order."""

import sys

if __name__ == "__main__" and any(x in sys.argv[1:] for x in ("-h", "--help")):
    from model.parse_args_cp_dvcd import build_parser as _build_help_parser
    _build_help_parser().parse_args(["--help"])
from tqdm import tqdm
from datetime import datetime
import os

_omp_num_threads = os.environ.get("OMP_NUM_THREADS")
if _omp_num_threads is not None:
    try:
        if int(_omp_num_threads) < 1:
            os.environ["OMP_NUM_THREADS"] = "1"
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim

from torch.optim import lr_scheduler
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model.parse_args_cp_dvcd import parse_args
from model.reproducibility import make_generator, seed_everything, seed_worker
from model.load_param_data import load_dataset, load_param
from model.loss import SoftIoULoss
from model.utils import *
from model.continual_image_replay_utils import *
from model.buffer_image_replay import ImageReplayBuffer # 知识回放（图像）
from model.metric import * # 评估指标
from model.model_DNANet import  Res_CBAM_block, DNANet # model
from collections import defaultdict # buffer collect
import sys

def set_bn_eval_temporarily(model):
    """
    Temporarily set only BN layers to eval mode.
    This prevents replay-domain images from updating student BN running statistics,
    while gradients through BN affine parameters are still allowed.
    """
    bn_states = []
    bn_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
    )

    for m in model.modules():
        if isinstance(m, bn_types):
            bn_states.append((m, m.training))
            m.eval()

    return bn_states
def restore_bn_states(bn_states):
    for m, was_training in bn_states:
        m.train(was_training)


def _local_pod_embeddings(feat, scales=(1, 2), eps=1e-6):
    """Build PLOP-style Local POD embeddings from a feature map."""
    embeddings = []
    feat = feat.pow(2)

    for scale in scales:
        h_chunks = torch.chunk(feat, chunks=scale, dim=2)
        for h_chunk in h_chunks:
            w_chunks = torch.chunk(h_chunk, chunks=scale, dim=3)
            for region in w_chunks:
                pod_h = region.mean(dim=3).flatten(1)
                pod_w = region.mean(dim=2).flatten(1)
                embeddings.append(F.normalize(pod_h, p=2, dim=1, eps=eps))
                embeddings.append(F.normalize(pod_w, p=2, dim=1, eps=eps))

    return embeddings

# Local pooled feature loss retained for the reproduced comparison methods.
# def target_aware_pod_loss(feat_student, feat_teacher, label_old,
#                           scales=(1, 2), kernel_size=7):
#     """
#     # Target-aware pooled feature distillation.
#     # Inspired by PLOP Local POD, but only distills the target-neighborhood
#     # region of replay samples so large infrared background clutter does not
#     # dominate old-domain knowledge preservation.
#     """
#     with torch.no_grad():
#         target_mask = (label_old > 0.5).float()
#         pad = kernel_size // 2
#         neighborhood_mask = F.max_pool2d(
#             target_mask, kernel_size=kernel_size, stride=1, padding=pad)
#         neighborhood_mask = F.interpolate(
#             neighborhood_mask,
#             size=feat_student.shape[-2:],
#             mode='nearest')

#     if neighborhood_mask.sum() <= 0:
#         return feat_student.new_tensor(0.0)

#     feat_student = feat_student * neighborhood_mask
#     feat_teacher = feat_teacher.detach() * neighborhood_mask

#     emb_student = _local_pod_embeddings(feat_student, scales=scales)
#     emb_teacher = _local_pod_embeddings(feat_teacher, scales=scales)

#     loss = feat_student.new_tensor(0.0)
#     for student_item, teacher_item in zip(emb_student, emb_teacher):
#         loss = loss + F.mse_loss(student_item, teacher_item)
#     return loss / max(len(emb_student), 1)
def local_pod_loss(feat_student, feat_teacher, scales=(1, 2)):
    """
    Local POD feature distillation without target-neighborhood mask.
    This avoids losing tiny target features after mask downsampling.
    """
    feat_teacher = feat_teacher.detach()

    emb_student = _local_pod_embeddings(feat_student, scales=scales)
    emb_teacher = _local_pod_embeddings(feat_teacher, scales=scales)

    loss = feat_student.new_tensor(0.0)
    for student_item, teacher_item in zip(emb_student, emb_teacher):
        loss = loss + F.mse_loss(student_item, teacher_item)

    return loss / max(len(emb_student), 1)


def build_tdvcd_layer_weights(args):
    public_to_internal = {
        "pool1": "x1_0",
        "pool2": "x2_0",
        "pool3": "x3_0",
        "pool4": "x4_0",
    }
    layers = list(getattr(args, "tdvcd_layers", list(public_to_internal)))
    if len(layers) == 0:
        raise ValueError("tdvcd_layers must contain at least one feature layer")

    weights = getattr(args, "tdvcd_layer_weights", None)
    if weights is None:
        weights = [1.0 / len(layers)] * len(layers)
    elif len(weights) != len(layers):
        raise ValueError(
            f"tdvcd_layer_weights length ({len(weights)}) must match "
            f"tdvcd_layers length ({len(layers)})")

    return {
        public_to_internal[name]: float(weight)
        for name, weight in zip(layers, weights)
    }


def _select_topq_covariance_mask(variation, offdiag_mask, q):
    sensitive = torch.zeros_like(variation)
    num_candidates = int(offdiag_mask.sum().item())
    q = max(0.0, min(1.0, float(q)))
    if num_candidates == 0 or q <= 0.0:
        return sensitive.detach()

    k = max(1, min(num_candidates, int(np.ceil(num_candidates * q))))
    variation_for_topk = variation.detach().masked_fill(~offdiag_mask, -float("inf"))
    topk_idx = torch.topk(variation_for_topk.reshape(-1), k=k, largest=True).indices
    sensitive.reshape(-1)[topk_idx] = 1.0
    return sensitive.detach()


def _select_kmeans_covariance_mask(variation, offdiag_mask, k, fallback_q):
    sensitive = torch.zeros_like(variation)
    values = variation.detach()[offdiag_mask]
    num_candidates = int(values.numel())
    k = int(k)

    if (
        num_candidates == 0
        or k < 2
        or num_candidates < k
        or not torch.isfinite(values).all()
    ):
        return _select_topq_covariance_mask(variation, offdiag_mask, fallback_q)

    unique_values = torch.unique(values, sorted=True)
    if int(unique_values.numel()) < k:
        return _select_topq_covariance_mask(variation, offdiag_mask, fallback_q)

    center_idx = torch.linspace(
        0,
        unique_values.numel() - 1,
        steps=k,
        device=values.device).round().long()
    centers = unique_values[center_idx].clone()

    for _ in range(25):
        distances = (values.view(-1, 1) - centers.view(1, -1)).pow(2)
        assignments = distances.argmin(dim=1)
        new_centers = centers.clone()
        empty_cluster = False

        for cluster_id in range(k):
            members = values[assignments == cluster_id]
            if members.numel() == 0:
                empty_cluster = True
                break
            new_centers[cluster_id] = members.mean()

        if empty_cluster:
            return _select_topq_covariance_mask(variation, offdiag_mask, fallback_q)
        if torch.allclose(new_centers, centers, rtol=0.0, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers

    distances = (values.view(-1, 1) - centers.view(1, -1)).pow(2)
    assignments = distances.argmin(dim=1)
    high_cluster = torch.argsort(centers)[-1]
    high_members = assignments == high_cluster
    if high_members.sum().item() == 0:
        return _select_topq_covariance_mask(variation, offdiag_mask, fallback_q)

    sensitive[offdiag_mask] = high_members.to(dtype=variation.dtype)
    return sensitive.detach()


def tdvcd_loss(
        feat, domain_ids, q=0.2, eps=1e-5, select_mode="kmeans",
        kmeans_k=3, enable_strs=True):
    if feat.dim() != 4:
        raise ValueError(f"T-DVCD expects [B,C,H,W] feature, got shape={tuple(feat.shape)}")

    B, C, _, _ = feat.shape
    if B <= 0 or C <= 1:
        return feat.new_tensor(0.0)

    domain_ids = domain_ids.to(device=feat.device, dtype=torch.long).view(-1)
    if domain_ids.numel() != B:
        raise ValueError(
            f"domain_ids length ({domain_ids.numel()}) must match feature batch size ({B})")

    domains = torch.unique(domain_ids)
    if domains.numel() < 2:
        return feat.new_tensor(0.0)

    x = feat.flatten(2)
    x = (x - x.mean(dim=2, keepdim=True)) / (
        x.var(dim=2, unbiased=False, keepdim=True).add(eps).sqrt())
    cov = torch.bmm(x, x.transpose(1, 2)) / max(x.size(2), 1)

    domain_covs = []
    for domain in domains:
        mask = domain_ids == domain
        if mask.any():
            domain_covs.append(cov[mask].mean(dim=0))
    if len(domain_covs) < 2:
        return feat.new_tensor(0.0)

    domain_covs = torch.stack(domain_covs, dim=0)
    cov_mean = domain_covs.mean(dim=0)
    variation = (domain_covs - cov_mean).pow(2).mean(dim=0)

    offdiag_mask = ~torch.eye(C, dtype=torch.bool, device=feat.device)
    num_candidates = int(offdiag_mask.sum().item())
    if num_candidates == 0:
        return feat.new_tensor(0.0)

    with torch.no_grad():
        select_mode = str(select_mode).lower()
        if select_mode == "kmeans":
            sensitive = _select_kmeans_covariance_mask(
                variation,
                offdiag_mask,
                k=kmeans_k,
                fallback_q=q)
        elif select_mode == "topq":
            sensitive = _select_topq_covariance_mask(variation, offdiag_mask, q)
        else:
            raise ValueError(f"Unknown tdvcd_selection: {select_mode}")

        if enable_strs:
            abs_x = x.detach().abs()
            peakiness = abs_x.amax(dim=2) / (abs_x.mean(dim=2) + eps)
            peakiness = peakiness.mean(dim=0)
            peakiness = (peakiness - peakiness.min()) / (
                peakiness.max() - peakiness.min() + eps)
            preserve_weight = (1.0 - peakiness).clamp(0.0, 1.0)
            w_mask = (
                sensitive
                * preserve_weight.view(C, 1)
                * preserve_weight.view(1, C)
                * offdiag_mask.to(dtype=feat.dtype)
            ).detach()
        else:
            # T-DVCD ablation: retain only high-variation off-diagonal pairs.
            w_mask = (
                sensitive * offdiag_mask.to(dtype=feat.dtype)
            ).detach()
   
    weighted_cov = (cov * w_mask).abs()
    denom = w_mask.abs().sum().clamp_min(eps)
    return (weighted_cov.sum(dim=(1, 2)) / denom).mean() # 取平均

    # # 消融实验
    # w_mask = sensitive * offdiag_mask.to(dtype=feat.dtype)
    # weighted_cov = (cov * w_mask).abs()
    # denom = w_mask.abs().sum().clamp_min(eps)
    # return (weighted_cov.sum(dim=(1, 2)) / denom).mean()
    

    # return (cov * w_mask).abs().sum(dim=(1, 2)).mean() # 原始求和计算的损失 sum


def multilayer_tdvcd_loss(
    features,
    domain_ids,
    layer_weights,
    q=0.2,
    eps=1e-5,
    select_mode="kmeans",
    kmeans_k=3,
    enable_strs=True):
    loss = None
    for layer_name, alpha in layer_weights.items():
        if layer_name not in features:
            raise KeyError(f"T-DVCD feature layer '{layer_name}' not found in model features")
        layer_loss = tdvcd_loss(
            features[layer_name],
            domain_ids,
            q=q,
            eps=eps,
            select_mode=select_mode,
            kmeans_k=kmeans_k,
            enable_strs=enable_strs)
        loss = layer_loss * float(alpha) if loss is None else loss + layer_loss * float(alpha)

    if loss is None:
        first_feat = next(iter(features.values()))
        return first_feat.new_tensor(0.0)
    return loss

class Trainer(object):
    def __init__(self, args, writer):
        # Initial
        self.args = args
        # TensorBoard
        self.writer = writer
        self.global_step = 0
        self.ROC = ROCMetric(1, 10)
        self.mIoU = mIoU(1)

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        use_cuda = torch.cuda.is_available() and args.device != "cpu"
        self.device = torch.device("cuda" if use_cuda else "cpu")

        self.exp_name = build_exp_name(
            args.model,
            args.backbone,
            getattr(args, "contrast_method", None),
            getattr(args, 'exp_name', None))
        self.cl_paths = get_cl_paths(self.exp_name, root_dir=args.output_dir)

        # ===== best.pth 相关状态=====
        # IoU 越大越好；每个 domain 训练期间用验证集 mean_IOU 更新。
        self.best_score = -float("inf")
        self.best_ckpt_path = None

        self.best_selected_fa = float("nan")
        self.best_pd_valid = False
        self.best_epoch = -1
        self.best_fa_budget = getattr(args, "best_fa_budget", 1e-4)

        nb_filter, num_blocks = load_param(args.channel_size, args.backbone)

        # Read image index from TXT
        if args.mode == 'TXT':
            dataset_dir = os.path.join(args.root, args.dataset)
            train_img_ids, valid_img_ids, test_img_ids, valid_txt, test_txt  = load_dataset(args.root, args.dataset, args.split_method)

        # Preprocess and load data
        input_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        # trainset        = TrainSetLoader(dataset_dir,img_id=train_img_ids,base_size=args.base_size,crop_size=args.crop_size,transform=input_transform,suffix=args.suffix)
        # if args.dataset == 'space':
        #     # stride=args.crop_size // 2
        #     trainset = TileTrainSetLoader(dataset_dir,img_id=train_img_ids,crop_size=args.crop_size,
        #         stride=args.crop_size,transform=input_transform,suffix=args.suffix,keep_empty_prob=0.1)
            
        # else:
        trainset = TrainSetLoader(dataset_dir,img_id=train_img_ids,base_size=args.base_size,crop_size=args.crop_size,transform=input_transform,suffix=args.suffix)
                                    # target_aware_prob=0.7,  # 70% 含目标随机裁剪（不居中）
                                    # min_fg_pixels_in_crop=4, # patch 内至少 4 个前景像素，避免只裁到 1 个点
                                    # )
        '''    
        shuffle=False,  # DDP 模型下通常不需要 shuffle, 由 DistributedSampler 控制
        sampler=train_sampler,  # 使用 DistributedSampler 来分配数据
        num_workers=args.workers,  # 可根据需求调整工作进程数
        drop_last=False,  # 不丢弃最后一批数据
        pin_memory=False,  # 是否将数据拷贝到 CUDA 内存
        persistent_workers=False  # 是否持久保留 worker 进程
        '''
        self.train_data = DataLoader(
            dataset=trainset,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.workers,
            drop_last=True,
            pin_memory=use_cuda,
            persistent_workers=(args.workers > 0),
            worker_init_fn=seed_worker,
            generator=make_generator(args.seed))
        # 验证集

        # ===== seen-domain 验证集=====
        # Reuse the same validation loader logic for every public domain name.
        # testing() 会遍历这些已见域验证集，用 mean_seen_PD_at_FA 保存 best.pth。
        self.seen_val_loaders = {}
        # Training-time validation only builds the current-domain loader.
        # Old-domain validation/test sets are reserved for offline evaluation.
        for seen_domain_id in [args.domain_id]:
            seen_dataset = args.domain_datasets[seen_domain_id]
            seen_dataset_dir = os.path.join(args.root, seen_dataset)
            seen_split = load_dataset(args.root, seen_dataset, args.split_method)
            seen_valid_img_ids = seen_split[1]

            # if seen_dataset == 'space':
            #     seen_testset = TileTestSetLoader(
            #         dataset_dir=seen_dataset_dir,
            #         img_id=seen_valid_img_ids,
            #         crop_size=args.crop_size,
            #         stride=args.crop_size, # stride=args.crop_size // 2
            #         transform=input_transform,
            #         suffix=args.suffix)
            # else:
            seen_testset = TestSetLoader(
                seen_dataset_dir,
                img_id=seen_valid_img_ids,
                base_size=args.base_size,
                crop_size=args.crop_size,
                transform=input_transform,
                suffix=args.suffix)

            self.seen_val_loaders[seen_dataset] = make_eval_dataloader(
                seen_testset,
                args,
                shuffle=False,
                num_workers=args.workers,
                drop_last=False,
                pin_memory=False,
                persistent_workers=(args.workers > 0))

        # 每个已见域在当前训练阶段内的验证峰值，用于记录 forgetting 参考。
        self.seen_val_peak_score = {}

        # Choose and load model (this paper is finished by one GPU)
        if args.model   == 'DNANet':
            model       = DNANet(num_classes=1,input_channels=args.in_channels, block=Res_CBAM_block, num_blocks=num_blocks, nb_filter=nb_filter, deep_supervision=args.deep_supervision)
        else:
            raise ValueError(f"Unsupported model: {args.model}")
        model           = model.to(self.device)
        model.apply(weights_init_xavier)
        print("Model Initializing")
        self.model      = model

        # === domain-incremental learning ===
        self.domain_id = args.domain_id  # 领域编号
        self.domain_datasets = args.domain_datasets
        if self.domain_datasets[self.domain_id] != self.args.dataset:
            raise ValueError(
                f"dataset 与 domain_id 不匹配 "
                f"args.dataset={self.args.dataset}, "
                f"domain_datasets[{self.domain_id}]={self.domain_datasets[self.domain_id]}")

        self.buffer = ImageReplayBuffer(
            max_size=args.buffer_size, sampling_strategy='cdar')
        self.teacher_model = None  # 旧模型，用于 KD
        self.replay_distill_weight = args.replay_distill_weight
        self.tdvcd_weight = args.tdvcd_weight
        self.tdvcd_layer_weights = build_tdvcd_layer_weights(args)
        '''replay改进,防止各个域抗遗忘'''
        self.domain_quota_strategy = args.domain_quota_strategy
        self.min_domain_per_level = args.min_domain_per_level
        self.hard_ratio = args.hard_ratio

        # Optimizer and lr scheduling
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        if args.optimizer   == 'Adam':
            self.optimizer  = optim.Adam(trainable_params, lr=args.lr)
        elif args.optimizer == 'Adagrad':
            self.optimizer  = torch.optim.Adagrad(trainable_params, lr=args.lr)
        if args.scheduler   == 'CosineAnnealingLR':
            self.scheduler  = lr_scheduler.CosineAnnealingLR( self.optimizer, T_max=args.epochs, eta_min=args.min_lr)

        # 若非初始域（domain_id > 0），加载 teacher 模型 & buffer
        if self.domain_id > 0:
            # 加载上一域的 best model 作为 teacher
            prev_dataset = args.domain_datasets[self.domain_id - 1]
            teacher_path = resolve_teacher_checkpoint_path(
                self.exp_name, args.model, prev_dataset, self.domain_id - 1,
                args.contrast_method, root_dir=args.output_dir)
            checkpoint = torch.load(teacher_path, map_location='cpu')

            # 1) student 从上一域继续训练
            self.model.load_state_dict(checkpoint['state_dict'], strict=True)
            # Rebuild the replay-buffer structure.
            self.teacher_model = DNANet(num_classes=1,input_channels=args.in_channels, block=Res_CBAM_block, num_blocks=num_blocks, nb_filter=nb_filter, deep_supervision=args.deep_supervision).to(self.device)  
            # load_state_dict 把之前训练好的 model 权重加载到当前 teacher_model 里，让它恢复之前的学习状态。
            self.teacher_model.load_state_dict(checkpoint['state_dict'], strict=True)
            self.teacher_model.eval() # 只用来提供旧域知识（特征蒸馏 + pseudo-label），不参与梯度计算
            for p in self.teacher_model.parameters():
                p.requires_grad = False
            print(f"[OK] Loaded teacher model from {teacher_path}")

            # 加载上一域的 buffer（可选：也可在线构建）
            old_buffer_path = get_buffer_path(
                self.exp_name, self.domain_id - 1, root_dir=args.output_dir)
            if os.path.exists(old_buffer_path):
                self.buffer = torch.load(old_buffer_path, map_location="cpu")
                print(f"[OK] Loaded buffer from {old_buffer_path}, buffer size={len(self.buffer)}, epoch={args.epochs}")
                if len(self.buffer) > 0:
                    first = list(self.buffer.buffer)[0]
                    if isinstance(first, (list, tuple)):
                        print("buffer item len =", len(first))
                    else:
                        print("buffer item type =", type(first))
            else:
                print(f"[NO OK] No buffer found at {old_buffer_path}, starting with empty buffer.")
        
        # 背景复杂度路径
        self.save_dir_plot = os.path.join(self.cl_paths["artifacts"], "image_F1_complexity")
        os.makedirs(self.save_dir_plot, exist_ok=True)  # 确保目录存在

        # 保存每个 epoch 的复杂度值和图像数据
        self.epoch_complexity = [] # 每个 epoch 的复杂度值列表
        
        self.save_feat_dir = os.path.join(self.save_dir_plot, f"domain{self.domain_id}_{args.dataset}_last_epoch_saved")
        os.makedirs(self.save_feat_dir, exist_ok=True)

        # self.save_pack_dir = os.path.join(self.save_feat_dir, "packs")  # 添加 pack 单独存放目录
        # os.makedirs(self.save_pack_dir, exist_ok=True)

        # Last-epoch records: feat/label_old/f1/comp/level/img_id.
        self.last_epoch_records = []
        self._auto_id_counter = 0  # dataset不返回img_id时用

        self.tmp_pack_dir = os.path.join(self.save_feat_dir, "packs_tmp")
        os.makedirs(self.tmp_pack_dir, exist_ok=True)
        self._pack_counter = 0

    def _target_neighborhood_mask(self, labels, kernel_size=7):
        labels = (labels > 0.5).float()
        return F.max_pool2d(labels, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def _binary_entropy_teacher_reliability(self, teacher_logits, eps=1e-6):
        with torch.no_grad():
            p = torch.sigmoid(teacher_logits).clamp(eps, 1.0 - eps)
            entropy = -p * torch.log(p) - (1.0 - p) * torch.log(1.0 - p)
            reliability = 1.0 - entropy / float(np.log(2.0))
            reliability = reliability.clamp(0.0, 1.0)
        return reliability.detach()

    def _weighted_replay_loss(
            self, student_logits, teacher_logits, labels,
            kernel_size=7, eps=1e-6):
        # Optional replay feature-distillation helper.
        # Only distill teacher logits in the replay target-neighborhood region,
        # and down-weight uncertain teacher responses with binary entropy.
        with torch.no_grad():
            omega_tn = self._target_neighborhood_mask(labels, kernel_size=kernel_size)
            rho_t = self._binary_entropy_teacher_reliability(teacher_logits, eps=eps)
            replay_weight = (omega_tn * rho_t).detach()

        diff = (student_logits - teacher_logits.detach()) ** 2
        denom = replay_weight.sum()
        if denom.detach().item() <= eps:
            return diff.sum() * 0.0, replay_weight
        return (diff * replay_weight).sum() / (denom + eps), replay_weight

    def _clear_tmp_pack_files(self):
        if os.path.exists(self.tmp_pack_dir):
            for fn in os.listdir(self.tmp_pack_dir):
                if fn.endswith(".pt"):
                    fp = os.path.join(self.tmp_pack_dir, fn)
                    try:
                        os.remove(fp)
                    except Exception as e:
                        print(f"[Warn] Failed to remove tmp pack: {fp}, err={e}")

    def _collect_buffer_records_from_current_model(self, epoch, tag="best"):
        self.last_epoch_records = []
        self.current_epoch_complexity = []
        self._auto_id_counter = 0
        self._pack_counter = 0
        self._clear_tmp_pack_files()

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                tbar = tqdm(self.train_data, desc=f"Collect buffer candidates ({tag})")
                for batch in tbar:
                    if isinstance(batch, (list, tuple)) and len(batch) == 2:
                        data, labels = batch
                        img_ids = None
                    elif isinstance(batch, (list, tuple)) and len(batch) == 3:
                        data, labels, img_ids = batch
                    else:
                        raise ValueError("TrainSetLoader must return (data, labels) or (data, labels, img_id)")

                    data = data.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)

                    preds = self.model(data)
                    pred_last = preds[-1] if isinstance(preds, list) else preds

                    label_old_for_buffer = (labels.detach().cpu() > 0.5).to(torch.uint8)
                    img_for_complexity = denormalize_image(
                        data,
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                    bg_comp = compute_image_bg_complexity_F3(img_for_complexity)
                    bg_comp_list = bg_comp.detach().cpu().view(-1).tolist()
                    self.current_epoch_complexity.extend(bg_comp_list)

                    f1_b = per_sample_f1_from_logits(pred_last, labels).detach().cpu().tolist()

                    B = data.size(0)
                    if img_ids is None:
                        img_id_list = [f"auto_{self._auto_id_counter + k}" for k in range(B)]
                        self._auto_id_counter += B
                    else:
                        if isinstance(img_ids, (list, tuple)):
                            img_id_list = list(img_ids)
                        else:
                            img_id_list = [str(x) for x in img_ids]

                    pack_path = os.path.join(
                        self.tmp_pack_dir,
                        f"pack_{tag}_epoch{epoch}_{self._pack_counter:06d}.pt")
                    self._pack_counter += 1
                    torch.save({
                        "img": data.detach().cpu(),
                        "label_old": label_old_for_buffer.detach().cpu(),
                        "img_ids": img_id_list
                    }, pack_path)

                    for k in range(B):
                        self.last_epoch_records.append({
                            "img_id": img_id_list[k],
                            "comp": float(bg_comp_list[k]),
                            "f1": float(f1_b[k]),
                            "level": None,
                            "pack_path": pack_path,
                            "pos": int(k),
                            "domain_id": int(self.domain_id)
                        })
        finally:
            self.model.train(was_training)

    def _rebuild_buffer_from_collected_records(self, epoch, tag="best"):
        args = self.args
        if len(self.last_epoch_records) == 0:
            print(f"[Warn] No collected records for {tag}-buffer rebuild, skip.")
            return None

        labels_lv, level_info, cutoffs = split_complexity_into_four_levels(
            self.current_epoch_complexity, n_levels=4)
        print(f"\n[Epoch {epoch}] Buffer rebuild source={tag}, complexity 4-level:")
        for info in level_info:
            print(f"  L{info['level']} {info['name']}: "
                  f"count={info['count']}, range=[{info['min']}, {info['max']}]")

        for rec, lv in zip(self.last_epoch_records, labels_lv):
            rec["level"] = int(lv)

        txt_dir = os.path.join(self.save_feat_dir, "txt_path")
        os.makedirs(txt_dir, exist_ok=True)
        txt_path = os.path.join(txt_dir, f"complexity_level_range_{tag}_epoch_{epoch}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            now = datetime.now().strftime("%Y-%m-%d --%H:%M:%S")
            f.write(f"time:--{now}\n")
            f.write(f"{tag} checkpoint epoch {epoch} complexity 4-level (rank-split)\n")
            for info in level_info:
                f.write(f"L{info['level']} {info['name']}: "
                        f"count={info['count']}, range=[{info['min']}, {info['max']}]\n")
            f.write(f"upper bounds: {cutoffs}\n")

        groups = {0: [], 1: [], 2: [], 3: []}
        for r in self.last_epoch_records:
            groups[r["level"]].append(r)
        for lv in groups:
            groups[lv].sort(key=lambda x: x["f1"], reverse=True)

        old_candidates = list(self.buffer.buffer) if len(self.buffer) > 0 else []

        groups_comb = {0: [], 1: [], 2: [], 3: []}
        for lv in range(4):
            groups_comb[lv].extend(groups[lv])

        for s in old_candidates:
            lv = int(s[3])
            f1 = float(s[4])
            if lv in groups_comb:
                groups_comb[lv].append({"f1": f1, "level": lv})

        ai_stats = compute_difficulty_af1(groups_comb, eps=0.01, use="mean")
        print("\n==== Difficulty coefficient a_i by level (old+current) ====")
        for s in ai_stats:
            print(f"i={s['i']} level={s['level']} count={s['count']} "
                  f"meanlv_F1_i={s['F1']:.6f} a_i={s['a']:.6f}")

        txt_rank_path = os.path.join(txt_dir, f"f1_rank_by_level_{tag}_epoch_{epoch}.txt")
        with open(txt_rank_path, "w", encoding="utf-8") as f:
            now = datetime.now().strftime("%Y-%m-%d --%H:%M:%S")
            f.write(f"time:--{now}\n")
            f.write(f"{tag} checkpoint epoch {epoch} F1 ranking by complexity level\n")
            f.write(f"cutoffs={cutoffs}\n")
            f.write("\n==== Difficulty coefficient ====\n")
            f.write("a_i = 1/(F1_i + 0.01), where meanlv_F1_i is level mean F1\n")
            for s in ai_stats:
                f.write(f"i={s['i']} (level={s['level']}) "
                        f"count={s['count']}  meanlv_F1_i={s['F1']:.6f}  a_i={s['a']:.6f}\n")
            for info in level_info:
                lv = info["level"]
                arr = [r["f1"] for r in groups[lv]]
                mean_f1 = float(np.mean(arr)) if len(arr) else 0.0
                f.write(f"\nL{lv} {info['name']}  count={len(arr)}  meanF1={mean_f1:.6f}  "
                        f"range=[{info['min']},{info['max']}]\n")
                topk = min(200, len(groups[lv]))
                for r in groups[lv][:topk]:
                    f.write(f"  img={r['img_id']}  comp={r['comp']:.6f}  f1={r['f1']:.6f}\n")

        alpha_by_level = {int(s["level"]): float(s["a"]) for s in ai_stats}
        Bi_dict = allocate_Bi_from_alpha(alpha_by_level, B_total=args.buffer_size)
        print(f"\n==== Buffer capacity Bi by complexity level ({tag}) ====")
        print(f"B_total = {args.buffer_size}\n")
        for lv in sorted(Bi_dict.keys()):
            print(f"  L{lv}: Bi={Bi_dict[lv]}")

        selected_meta = []
        left_meta = []
        for lv, Bi in Bi_dict.items():
            bucket = groups[lv]
            sel, rest = mixed_pick_from_sorted_desc(bucket, k=Bi, hard_ratio=self.hard_ratio)
            selected_meta.extend(sel)
            left_meta.extend(rest)
        B_total = sum(Bi_dict.values())
        if len(selected_meta) < B_total:
            left_meta.sort(key=lambda x: x["f1"], reverse=True)
            need = B_total - len(selected_meta)
            selected_meta.extend(left_meta[:need])
        selected_meta = selected_meta[:B_total]

        pack_cache = {}
        new_candidates = []
        for r in selected_meta:
            p = r["pack_path"]
            if p not in pack_cache:
                pack_cache[p] = torch.load(p, map_location="cpu")
            pack = pack_cache[p]
            k = r["pos"]
            img_k = pack["img"][k].clone().contiguous()
            label_old_k = pack["label_old"][k].clone().contiguous()
            new_candidates.append((
                img_k,
                label_old_k,
                r["domain_id"],
                r["level"],
                r["f1"],
                r["comp"],
                r["img_id"],
            ))

        all_candidates = old_candidates + new_candidates
        Bid_dict, ld_stats, actual_Bi_dict = allocate_Bid_from_level_domain(
            candidates=all_candidates,
            Bi_dict=Bi_dict,
            alpha_by_level=alpha_by_level,
            eps=0.01,
            use="mean",
            min_per_domain=self.min_domain_per_level,
            strategy=self.domain_quota_strategy,
            score_name="F1")

        print("\n==== Level capacity after availability adjustment ====")
        for lv in sorted(actual_Bi_dict.keys()):
            src = Bi_dict.get(lv, 0)
            dst = actual_Bi_dict.get(lv, 0)
            print(f"  L{lv}: target_Bi={src}, actual_Bi={dst}")

        print("\n==== Domain quota B_{i,d} in each level ====")
        for lv in sorted(Bid_dict.keys()):
            print(f"  L{lv}:")
            for dom in sorted(Bid_dict[lv].keys()):
                stat = ld_stats[lv][dom]
                print(
                    f"domain={dom}: "
                    f"B_{{{lv},{dom}}}={Bid_dict[lv][dom]}, "
                    f"count={stat['count']}, meanF1={stat['F1']:.6f}, a={stat['a']:.6f}")

        final_selected, leftover_candidates = select_mixed_topk_by_level_domain(
            candidates=all_candidates,
            Bid_dict=Bid_dict,
            hard_ratio=self.hard_ratio)
        target_total = min(sum(actual_Bi_dict.values()), len(all_candidates))
        if len(final_selected) < target_total:
            leftover_candidates.sort(key=lambda x: x[4], reverse=True)
            need = target_total - len(final_selected)
            final_selected.extend(leftover_candidates[:need])
        final_selected = final_selected[:target_total]

        final_selected = [
            (
                s[0].clone().contiguous(),
                s[1].clone().contiguous().to(torch.uint8),
                int(s[2]),
                int(s[3]),
                float(s[4]),
                float(s[5]),
                str(s[6]),
            )
            for s in final_selected]

        domain_stats_txt_path = os.path.join(txt_dir, f"candidate_domain_stats_{tag}_epoch_{epoch}.txt")
        write_candidate_domain_stats_txt(
            save_path=domain_stats_txt_path,
            epoch=epoch,
            old_candidates=old_candidates,
            new_candidates=new_candidates,
            all_candidates=all_candidates,
            final_selected=final_selected,
        )

        self.buffer.reset_from_samples(final_selected)

        print(f"\n[OK] Rebuilt buffer ({tag}-checkpoint-based) size={len(self.buffer)}")
        print(f"\n old_candidates size={len(old_candidates)}, new_candidates size={len(new_candidates)}")

        try:
            print("[OK] Buffer level stats:", self.buffer.get_level_statistics())
            print("[OK] Buffer domain stats:", self.buffer.get_statistics())
        except Exception as e:
            print("!!! Buffer stats failed:", e)

        new_buffer_path = get_buffer_path(
            self.exp_name, self.domain_id, root_dir=self.args.output_dir)
        os.makedirs(os.path.dirname(new_buffer_path), exist_ok=True)
        torch.save(self.buffer, new_buffer_path)
        print(f"[OK] Saved buffer to {new_buffer_path}")

        if getattr(self.args, "debug", False):
            report_buffer_memory(self.buffer)

        file_mb = os.path.getsize(new_buffer_path) / 1024 / 1024
        print(f"buffer file size = {file_mb:.2f} MB")

        self._clear_tmp_pack_files()
        print("[OK] Cleaned temporary pack files")
        return new_buffer_path

    def rebuild_and_save_buffer_from_current_model(self, epoch, tag="best"):
        self._collect_buffer_records_from_current_model(epoch=epoch, tag=tag)
        saved_buffer_path = self._rebuild_buffer_from_collected_records(epoch=epoch, tag=tag)
        self.log_best_buffer_rebuild(epoch=epoch, checkpoint_path=self.best_ckpt_path,
                                     saved_buffer_path=saved_buffer_path, tag=tag)
        return saved_buffer_path

    def log_best_buffer_rebuild(self, epoch, checkpoint_path, saved_buffer_path, tag="best"):
        curr_dataset = self.domain_datasets[self.domain_id]
        msg = (
            f"best_buffer_rebuild=enabled\n"
            f"best_buffer_epoch={epoch}\n"
            f"best_buffer_checkpoint={checkpoint_path}\n"
            f"saved_buffer_path={saved_buffer_path}"
        )
        print(f"\n[{tag}-buffer rebuild]\n{msg}")
        eval_dir = get_cl_paths(
            self.exp_name, root_dir=self.args.output_dir)['eval']
        os.makedirs(eval_dir, exist_ok=True)
        log_path = os.path.join(eval_dir, f"{self.args.model}_{curr_dataset}_current_domain_validation.log")
        now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{now} - best-buffer rebuild\n")
            for line in msg.splitlines():
                f.write(f"  {line}\n")
            f.write("\n")

    # Training
    def training(self, epoch):
        tbar = tqdm(self.train_data)
        self.model.train()
        losses = AverageMeter()

        # batch/epoch 统计
        loss_current_meter = AverageMeter()
        loss_replay_distill_meter = AverageMeter()
        loss_tdvcd_meter = AverageMeter()

        args = self.args
        # self.model.train()

        self.current_epoch_complexity = []
        is_last_epoch = (epoch == self.args.epochs - 1)
        build_buffer_this_epoch = is_last_epoch and (not getattr(self.args, "rebuild_buffer_at_best", False))
        save_last = build_buffer_this_epoch

        if save_last:
            self.last_epoch_records = []
            self._auto_id_counter = 0
            if os.path.exists(self.tmp_pack_dir):
                for fn in os.listdir(self.tmp_pack_dir):
                    if fn.endswith(".pt"):
                        try:
                            os.remove(os.path.join(self.tmp_pack_dir, fn))
                        except Exception:
                            pass
            self._pack_counter = 0

        for i, batch in enumerate(tbar):
            # ===== 取 batch =====
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                data, labels = batch
                img_ids = None
            elif isinstance(batch, (list, tuple)) and len(batch) == 3:
                data, labels, img_ids = batch
            else:
                raise ValueError("TrainSetLoader must return (data, labels) or (data, labels, img_id)")

            data = data.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # ===== current supervised + replay distillation + T-DVCD/STRS =====
            loss_replay_distill = torch.tensor(0.0, device=data.device)
            loss_tdvcd = torch.tensor(0.0, device=data.device)
            replay = None
            if self.domain_id > 0 and len(self.buffer) > 0:
                replay = self.buffer.sample(batch_size=args.replay_batch_size)

            if replay is not None:
                img_old, label_old, domain_ids_old, levels_old = replay
                img_old = img_old.to(self.device, non_blocking=True).float()
                domain_ids_old = domain_ids_old.to(self.device, non_blocking=True).long()
                batch_cur = data.size(0)

                domain_ids_cur = torch.full(
                    (batch_cur,),
                    fill_value=self.domain_id,
                    dtype=torch.long,
                    device=self.device)
                img_all = torch.cat([data, img_old], dim=0)
                domain_ids_all = torch.cat([domain_ids_cur, domain_ids_old], dim=0)

                preds_all, feats_all = self.model(img_all, return_features=True)
                if isinstance(preds_all, tuple):
                    preds_all = preds_all[0]

                if args.deep_supervision == 'True':
                    preds = [pred[:batch_cur] for pred in preds_all]
                    pred_last = preds_all[-1]
                    loss_current = 0.0
                    for pred in preds:
                        loss_current += SoftIoULoss(pred, labels)
                    loss_current /= len(preds)
                else:
                    pred_last = preds_all
                    preds = pred_last[:batch_cur]
                    loss_current = SoftIoULoss(preds, labels)

                pred_old_student = pred_last[batch_cur:]

                with torch.no_grad():
                    teacher_pred_old = self.teacher_model(img_old)
                    if isinstance(teacher_pred_old, tuple):
                        teacher_pred_old = teacher_pred_old[0]
                    if isinstance(teacher_pred_old, list):
                        teacher_pred_old = teacher_pred_old[-1]

                loss_replay_distill = F.mse_loss(
                    pred_old_student,
                    teacher_pred_old.detach())
                loss_tdvcd = multilayer_tdvcd_loss(
                    feats_all,
                    domain_ids_all,
                    self.tdvcd_layer_weights,
                    q=args.tdvcd_topq,
                    eps=args.tdvcd_eps,
                    select_mode=args.tdvcd_selection,
                    kmeans_k=args.tdvcd_clusters,
                    enable_strs=args.enable_strs)
            else:
                if args.deep_supervision == 'True':
                    preds = self.model(data)
                    loss_current = 0.0
                    for pred in preds:
                        loss_current += SoftIoULoss(pred, labels)
                    loss_current /= len(preds)
                else:
                    preds = self.model(data)
                    loss_current = SoftIoULoss(preds, labels)

            # ===== 计算背景复杂度（不参与梯度）=====
            if save_last:
                with torch.no_grad():
                    label_old_for_buffer = (labels.detach().cpu() > 0.5).to(torch.uint8)

                    img_for_complexity = denormalize_image(
                        data,
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                    bg_comp = compute_image_bg_complexity_F3(img_for_complexity)
                    bg_comp_list = bg_comp.detach().cpu().view(-1).tolist()
                    self.current_epoch_complexity.extend(bg_comp_list)

                    pred_last = preds[-1] if isinstance(preds, list) else preds
                    f1_b = per_sample_f1_from_logits(pred_last, labels).detach().cpu().tolist()

                    B = data.size(0)
                    if img_ids is None:
                        img_id_list = [f"auto_{self._auto_id_counter + k}" for k in range(B)]
                        self._auto_id_counter += B
                    else:
                        if isinstance(img_ids, (list, tuple)):
                            img_id_list = list(img_ids)
                        else:
                            img_id_list = [str(x) for x in img_ids]

                    pack_path = os.path.join(self.tmp_pack_dir, f"pack_{self._pack_counter:06d}.pt")
                    self._pack_counter += 1
                    torch.save({
                        "img": data.detach().cpu(),
                        "label_old": label_old_for_buffer.detach().cpu(),
                        "img_ids": img_id_list
                    }, pack_path)

                    for k in range(B):
                        self.last_epoch_records.append({
                            "img_id": img_id_list[k],
                            "comp": float(bg_comp_list[k]),
                            "f1": float(f1_b[k]),
                            "level": None,
                            "pack_path": pack_path,
                            "pos": int(k),
                            "domain_id": int(self.domain_id)
                        })

            # =========================================================
            # Stage A: update model with current supervision, replay
            # prediction distillation, and T-DVCD feature calibration.
            # =========================================================
            loss_total = (
                loss_current
                + self.replay_distill_weight * loss_replay_distill
                + self.tdvcd_weight * loss_tdvcd)

            # =========================================================
            # Stage B: 直接更新模型参数
            # =========================================================
            self.optimizer.zero_grad()
            loss_total.backward()
            self.optimizer.step()

            # ===== 日志统计 =====
            losses.update(loss_total.item(), data.size(0))
            loss_current_meter.update(loss_current.item(), data.size(0))
            loss_replay_distill_meter.update(loss_replay_distill.item(), data.size(0))
            loss_tdvcd_meter.update(loss_tdvcd.item(), data.size(0))

            # batch 级 TensorBoard
            # if self.global_step % 50 == 0:
            #     self.writer.add_scalar('Loss_batch/total', loss_total.item(), self.global_step)
            #     self.writer.add_scalar('Loss_batch/current', loss_current.item(), self.global_step)
            #     self.writer.add_scalar('Loss_batch/replay_distill', loss_replay_distill.item(), self.global_step)
            #     self.writer.add_scalar('Loss_batch/tdvcd', loss_tdvcd.item(), self.global_step)
            if hasattr(self, "optimizer") and self.optimizer is not None:
                self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], self.global_step)

            self.global_step += 1

            desc = (
                f"Epoch {epoch}, total: {losses.avg:.4f}, "
                f"loss_current: {loss_current.item():.4f}, "
                f"loss_replay_distill: {self.replay_distill_weight * loss_replay_distill.item():.4f}, "
                f"loss_tdvcd: {self.tdvcd_weight * loss_tdvcd.item():.4f}"
            )
            tbar.set_description(desc)

        self.train_loss = losses.avg
        self.last_train_loss_total = float(losses.avg)
        self.last_train_loss_current = float(loss_current_meter.avg)
        self.last_train_loss_new_soft = self.last_train_loss_current  # backward-compatible log alias
        self.last_raw_loss_replay_distill = float(loss_replay_distill_meter.avg)
        self.last_raw_loss_tdvcd = float(loss_tdvcd_meter.avg)
        self.last_weighted_loss_replay_distill = float(
            self.replay_distill_weight * loss_replay_distill_meter.avg)
        self.last_weighted_loss_tdvcd = float(
            self.tdvcd_weight * loss_tdvcd_meter.avg)

        # ===== epoch 级 TensorBoard =====
        self.writer.add_scalar('Loss_epoch/total', losses.avg, epoch)
        self.writer.add_scalar('Loss_epoch/current', loss_current_meter.avg, epoch)
        self.writer.add_scalar('Loss_epoch/replay_distill', loss_replay_distill_meter.avg, epoch)
        self.writer.add_scalar('Loss_epoch/tdvcd', loss_tdvcd_meter.avg, epoch)
        self.writer.add_scalar(
            'Weighted_epoch-loss/replay_distill',
            self.replay_distill_weight * loss_replay_distill_meter.avg,
            epoch)
        self.writer.add_scalar(
            'Weighted_epoch-loss/tdvcd',
            self.tdvcd_weight * loss_tdvcd_meter.avg,
            epoch)

        self.writer.flush()

        # =========================================================
        # 下面保持你原来的 last_epoch 逻辑不变
        # =========================================================
        if save_last:
            labels_lv, level_info, cutoffs = split_complexity_into_four_levels(
                self.current_epoch_complexity, n_levels=4)
            print(f"\n[Epoch {epoch}] 背景复杂度四档（按排序均分）:")
            for info in level_info:
                print(f"  L{info['level']} {info['name']}: "
                      f"count={info['count']}, range=[{info['min']}, {info['max']}]")

            for rec, lv in zip(self.last_epoch_records, labels_lv):
                rec["level"] = int(lv)

            txt_dir = os.path.join(self.save_feat_dir, "txt_path")
            os.makedirs(txt_dir, exist_ok=True)
            txt_path = os.path.join(txt_dir, f"complexity_level_range_last_epoch_{epoch}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                now = datetime.now().strftime("%Y-%m-%d --%H:%M:%S")
                f.write(f"time:--{now}\n")
                f.write(f"Last Epoch {epoch} complexity 4-level (rank-split)\n")
                for info in level_info:
                    f.write(f"L{info['level']} {info['name']}: "
                            f"count={info['count']}, range=[{info['min']}, {info['max']}]\n")
                f.write(f"分界点(upper bounds): {cutoffs}\n")

            groups = {0: [], 1: [], 2: [], 3: []}
            for r in self.last_epoch_records:
                groups[r["level"]].append(r)
            for lv in groups:
                groups[lv].sort(key=lambda x: x["f1"], reverse=True)

            old_candidates = list(self.buffer.buffer) if len(self.buffer) > 0 else []

            groups_comb = {0: [], 1: [], 2: [], 3: []}
            for lv in range(4):
                groups_comb[lv].extend(groups[lv])

            for s in old_candidates:
                lv = int(s[3])
                f1 = float(s[4])
                if lv in groups_comb:
                    groups_comb[lv].append({"f1": f1, "level": lv})

            ai_stats = compute_difficulty_af1(groups_comb, eps=0.01, use="mean")
            print("\n==== Difficulty coefficient a_i by level (old+current) ====")
            for s in ai_stats:
                print(f"i={s['i']} level={s['level']} count={s['count']} "
                      f"meanlv_F1_i={s['F1']:.6f} a_i={s['a']:.6f}")

            txt_rank_path = os.path.join(txt_dir, f"f1_rank_by_level_last_epoch_{epoch}.txt")
            with open(txt_rank_path, "w", encoding="utf-8") as f:
                now = datetime.now().strftime("%Y-%m-%d --%H:%M:%S")
                f.write(f"time:--{now}\n")
                f.write(f"Last Epoch {epoch} F1 ranking by complexity level\n")
                f.write(f"cutoffs={cutoffs}\n")
                f.write("\n==== Difficulty coefficient ====\n")
                f.write("a_i = 1/(F1_i + 0.01),  where meanlv_F1_i is level mean F1\n")
                for s in ai_stats:
                    f.write(f"i={s['i']} (level={s['level']}) "
                            f"count={s['count']}  meanlv_F1_i={s['F1']:.6f}  a_i={s['a']:.6f}\n")
                for info in level_info:
                    lv = info["level"]
                    arr = [r["f1"] for r in groups[lv]]
                    mean_f1 = float(np.mean(arr)) if len(arr) else 0.0
                    f.write(f"\nL{lv} {info['name']}  count={len(arr)}  meanF1={mean_f1:.6f}  "
                            f"range=[{info['min']},{info['max']}]\n")
                    topk = min(200, len(groups[lv]))
                    for r in groups[lv][:topk]:
                        f.write(f"  img={r['img_id']}  comp={r['comp']:.6f}  f1={r['f1']:.6f}\n")

            alpha_by_level = {int(s["level"]): float(s["a"]) for s in ai_stats}
            Bi_dict = allocate_Bi_from_alpha(alpha_by_level, B_total=args.buffer_size)
            print("\n==== Buffer capacity Bi by complexity level (last_epoch) ====")
            print(f"B_total = {args.buffer_size}\n")
            for lv in sorted(Bi_dict.keys()):
                print(f"  L{lv}: Bi={Bi_dict[lv]}")

            '''replay 改进：不再纯用高 F1 topk，改成混合选择'''
            selected_meta = []
            left_meta = []
            for lv, Bi in Bi_dict.items():
                bucket = groups[lv]  
                sel, rest = mixed_pick_from_sorted_desc(bucket, k=Bi, hard_ratio=self.hard_ratio)
                selected_meta.extend(sel)
                left_meta.extend(rest)
            # 不足就从剩余全局补齐（保底）
            B_total = sum(Bi_dict.values())
            if len(selected_meta) < B_total:
                left_meta.sort(key=lambda x: x["f1"], reverse=True)
                need = B_total - len(selected_meta)
                selected_meta.extend(left_meta[:need])
            selected_meta = selected_meta[:B_total]


            pack_cache = {}
            new_candidates = []
            for r in selected_meta:
                p = r["pack_path"]
                if p not in pack_cache:
                    pack_cache[p] = torch.load(p)
                pack = pack_cache[p]
                k = r["pos"]
                img_k = pack["img"][k].clone().contiguous()
                label_old_k = pack["label_old"][k].clone().contiguous()
                new_candidates.append((
                    img_k,
                    label_old_k,
                    r["domain_id"],
                    r["level"],
                    r["f1"],
                    r["comp"],
                    r["img_id"],
                ))

            # Rebuild the replay buffer after allocating B_{i,d} by level and domain.
            all_candidates = old_candidates + new_candidates
            # === 先按 level 计算好的 Bi_dict，再在每个 level 内按 domain 分配 B_{i,d} ===
            Bid_dict, ld_stats, actual_Bi_dict = allocate_Bid_from_level_domain(
                candidates=all_candidates,
                Bi_dict=Bi_dict,
                alpha_by_level=alpha_by_level,
                eps=0.01,
                use="mean",
                min_per_domain=self.min_domain_per_level,
                strategy=self.domain_quota_strategy,  # "difficulty" or "equal"
                score_name="F1")

            print("\n==== Level capacity after availability adjustment ====")
            for lv in sorted(actual_Bi_dict.keys()):
                src = Bi_dict.get(lv, 0)
                dst = actual_Bi_dict.get(lv, 0)
                print(f"  L{lv}: target_Bi={src}, actual_Bi={dst}")

            print("\n==== Domain quota B_{i,d} in each level ====")
            for lv in sorted(Bid_dict.keys()):
                print(f"  L{lv}:")
                for dom in sorted(Bid_dict[lv].keys()):
                    stat = ld_stats[lv][dom]
                    print(
                        f"domain={dom}: "
                        f"B_{{{lv},{dom}}}={Bid_dict[lv][dom]}, "
                        f"count={stat['count']}, meanF1={stat['F1']:.6f}, a={stat['a']:.6f}")

            # === 在每个 (level, domain) 小档里做“高 F1 + 低 F1”混合选择 ===
            final_selected, leftover_candidates = select_mixed_topk_by_level_domain(
                candidates=all_candidates,
                Bid_dict=Bid_dict,
                hard_ratio=self.hard_ratio)
            # 保底：若因样本不足未填满，总体再补齐
            target_total = min(sum(actual_Bi_dict.values()), len(all_candidates))
            if len(final_selected) < target_total:
                leftover_candidates.sort(key=lambda x: x[4], reverse=True)
                need = target_total - len(final_selected)
                final_selected.extend(leftover_candidates[:need])
            final_selected = final_selected[:target_total]  # Final buffer contents.


            final_selected = [
                (
                    s[0].clone().contiguous(),
                    s[1].clone().contiguous().to(torch.uint8),
                    int(s[2]),
                    int(s[3]),
                    float(s[4]),
                    float(s[5]),
                    str(s[6]),
                )
                for s in final_selected]

            if len(new_candidates) > 0:
                x = new_candidates[0][0]
                y = new_candidates[0][1]
                print("img is view:", x._base is not None)
                print("label_old is view:", y._base is not None)

            domain_stats_txt_path = os.path.join(txt_dir, f"candidate_domain_stats_last_epoch_{epoch}.txt")
            write_candidate_domain_stats_txt(
                save_path=domain_stats_txt_path,
                epoch=epoch,
                old_candidates=old_candidates,
                new_candidates=new_candidates,
                all_candidates=all_candidates,
                final_selected=final_selected,
            )

            self.buffer.reset_from_samples(final_selected)

            print(f"\n[OK] Rebuilt buffer (last_epoch-based) size={len(self.buffer)}")
            print(f"\n old_candidates size={len(old_candidates)}, new_candidates size={len(new_candidates)}")

            try:
                print("[OK] Buffer level stats:", self.buffer.get_level_statistics())
                print("[OK] Buffer domain stats:", self.buffer.get_statistics())
            except Exception as e:
                print("!!! Buffer stats failed:", e)

            print("\n===== buffer check before save =====")
            print("args.buffer_size =", args.buffer_size)
            print("sum(Bi_dict.values()) =", sum(Bi_dict.values()))
            print("len(final_selected) =", len(final_selected))
            print("len(self.buffer) =", len(self.buffer))
            if len(self.buffer) > 0:
                first = list(self.buffer.buffer)[0]
                print("sample tuple len =", len(first))
                print("img shape =", first[0].shape, first[0].dtype)
                print("label_old shape =", first[1].shape, first[1].dtype)
            print("===================================\n")

            new_buffer_path = get_buffer_path(
                self.exp_name, self.domain_id, root_dir=self.args.output_dir)
            os.makedirs(os.path.dirname(new_buffer_path), exist_ok=True)
            torch.save(self.buffer, new_buffer_path) # torch.save(list(self.buffer.buffer), new_buffer_path)
            print(f"[OK] Saved buffer to {new_buffer_path}")

            if getattr(self.args, "debug", False):
                report_buffer_memory(self.buffer)

            file_mb = os.path.getsize(new_buffer_path) / 1024 / 1024
            print(f"buffer file size = {file_mb:.2f} MB")

            if os.path.exists(self.tmp_pack_dir):
                for fn in os.listdir(self.tmp_pack_dir):
                    if fn.endswith(".pt"):
                        fp = os.path.join(self.tmp_pack_dir, fn)
                        try:
                            os.remove(fp)
                        except Exception as e:
                            print(f"[Warn] Failed to remove tmp pack: {fp}, err={e}")
            print("[OK] Cleaned temporary pack files")

            curr_dataset = self.domain_datasets[self.domain_id]
            saved_ckpt_path = save_domain_model_no_test(
                net=self.model.state_dict(),
                epoch=epoch,
                domain_id=self.domain_id,
                model_name=self.args.model,
                curr_dataset=curr_dataset,
                exp_name=self.exp_name,
                train_loss=self.train_loss,
                root_dir=self.args.output_dir,
            )
            print(f"[OK] Saved final domain model to {saved_ckpt_path}")

        if is_last_epoch and not save_last:
            curr_dataset = self.domain_datasets[self.domain_id]
            saved_ckpt_path = save_domain_model_no_test(
                net=self.model.state_dict(),
                epoch=epoch,
                domain_id=self.domain_id,
                model_name=self.args.model,
                curr_dataset=curr_dataset,
                exp_name=self.exp_name,
                train_loss=self.train_loss,
                root_dir=self.args.output_dir,
            )
            print(f"[OK] Saved final domain model to {saved_ckpt_path}")

        if save_last:
            self.epoch_complexity.append(self.current_epoch_complexity)
            
    def testing(self, epoch):
        """Validate only the current domain during training and save best.pth by current-domain PD@FA<=best_fa_budget."""
        self.model.eval()
        if not hasattr(self, "seen_val_peak_score"):
            self.seen_val_peak_score = {}
        if not hasattr(self, "best_fa_budget"):
            self.best_fa_budget = getattr(self.args, "best_fa_budget", 1e-4)

        seen_results = {}
        curr_dataset = self.domain_datasets[self.domain_id]
        if curr_dataset not in self.seen_val_loaders:
            raise KeyError(f"Current validation loader not found for dataset: {curr_dataset}")
        current_val_loaders = [(curr_dataset, self.seen_val_loaders[curr_dataset])]

        with torch.no_grad():
            for seen_dataset, seen_loader in current_val_loaders:
                tbar = tqdm(seen_loader, desc=f"Val {seen_dataset}")

                # ROC_metric = ROCMetric(1, self.args.ROC_thr)
                # mIoU_metric = mIoU(1)
                Pd_Fa_metric = PD_FA(1, self.args.ROC_thr)
                losses = AverageMeter()

                for batch in tbar:
                    data, labels, original_sizes, _ = unpack_eval_batch(batch)
                    data = data.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                    if original_sizes is not None:
                        original_sizes = original_sizes.to(self.device, non_blocking=True)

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
                    # ROC_metric.update(pred, labels)
                    # mIoU_metric.update(pred, labels)
                    Pd_Fa_metric.update(pred, labels)

                    # _ = mIoU_metric.get()
                    tbar.set_description(
                        f'Epoch %d, Val %s, loss %.4f, best_current_{pd_at_fa_label(self.best_fa_budget)} %.4f'
                        % (epoch, seen_dataset, losses.avg, float(self.best_score))
                    )
                    # tbar.set_description(
                    #     f'Epoch %d, Val %s, best_current_{pd_at_fa_label(self.best_fa_budget)} %.4f'
                    #     % (epoch, seen_dataset, float(self.best_score))
                    # )

                # true_positive_rate, false_positive_rate, recall_curve, precision_curve = ROC_metric.get()
                # _, mean_IOU = mIoU_metric.get()
                FA_curve, PD_curve = Pd_Fa_metric.get(len(seen_loader.dataset))
                recall_obj_curve, precision_obj_curve, f1_obj_curve = Pd_Fa_metric.get_object_metrics()
                fixed_idx = int(round(0.5 * self.args.ROC_thr))
                fixed_idx = max(0, min(fixed_idx, int(self.args.ROC_thr)))
                fixed_recall_obj = float(recall_obj_curve[fixed_idx]) if len(recall_obj_curve) > 0 else 0.0
                fixed_precision_obj = float(precision_obj_curve[fixed_idx]) if len(precision_obj_curve) > 0 else 0.0
                fixed_f1_obj = float(f1_obj_curve[fixed_idx]) if len(f1_obj_curve) > 0 else 0.0
                pd_at_fa, pd_at_fa_idx, pd_at_fa_valid, selected_fa = compute_pd_at_fa(
                    FA_curve, PD_curve, fa_budget=self.best_fa_budget)

                seen_results[seen_dataset] = {
                    'loss': float(losses.avg),
                    # 'iou': float(mean_IOU),
                    'FA_curve': np.asarray(FA_curve, dtype=np.float32),
                    'PD_curve': np.asarray(PD_curve, dtype=np.float32),
                    'Recall_obj_curve': np.asarray(recall_obj_curve, dtype=np.float32),
                    'Precision_obj_curve': np.asarray(precision_obj_curve, dtype=np.float32),
                    'F1_obj_curve': np.asarray(f1_obj_curve, dtype=np.float32),
                    'fixed_recall_obj': float(fixed_recall_obj),
                    'fixed_precision_obj': float(fixed_precision_obj),
                    'fixed_f1_obj': float(fixed_f1_obj),
                    'pd_at_fa': float(pd_at_fa),
                    'pd_at_fa_idx': int(pd_at_fa_idx),
                    'pd_at_fa_valid': bool(pd_at_fa_valid),
                    'pd_at_fa_selected_fa': float(selected_fa),
                    # 'recall': np.asarray(recall_curve, dtype=np.float32),
                    # 'precision': np.asarray(precision_curve, dtype=np.float32),
                    # 'tpr': np.asarray(true_positive_rate, dtype=np.float32),
                    # 'fpr': np.asarray(false_positive_rate, dtype=np.float32),
                }

                if self.writer is not None:
                    self.writer.add_scalar(f'Val_current/{seen_dataset}_loss', float(losses.avg), epoch)
                    # self.writer.add_scalar(f'Val_current/{seen_dataset}_IoU_aux', float(mean_IOU), epoch)
                    self.writer.add_scalar(f'Val_current/{seen_dataset}_{pd_at_fa_tag(self.best_fa_budget)}', float(pd_at_fa), epoch)
                    self.writer.add_scalar(f'Val_current/{seen_dataset}_F1_obj@0.5', float(fixed_f1_obj), epoch)

        mean_seen_PD_at_FA = float(np.mean([v['pd_at_fa'] for v in seen_results.values()])) if seen_results else 0.0
        # mean_seen_IOU_aux = float(np.mean([v['iou'] for v in seen_results.values()])) if seen_results else 0.0
        mean_seen_loss = float(np.mean([v['loss'] for v in seen_results.values()])) if seen_results else 0.0

        curr_result = seen_results[curr_dataset]
        curr_domain_PD_at_FA = curr_result['pd_at_fa']
        # curr_domain_IOU_aux = curr_result['iou']
        curr_domain_loss = curr_result['loss']
        curr_domain_precision_obj = curr_result['fixed_precision_obj']
        curr_domain_f1_obj = curr_result['fixed_f1_obj']


        curr_domain_selected_fa = curr_result['pd_at_fa_selected_fa']
        curr_domain_pd_valid = curr_result['pd_at_fa_valid']
        forgetting_values = []
        for seen_dataset, result in seen_results.items():
            prev_peak = self.seen_val_peak_score.get(seen_dataset, result['pd_at_fa'])
            forgetting = max(0.0, float(prev_peak) - float(result['pd_at_fa']))
            forgetting_values.append(forgetting)
            self.seen_val_peak_score[seen_dataset] = max(float(prev_peak), float(result['pd_at_fa']))
            if self.writer is not None:
                self.writer.add_scalar(f'Val_forgetting_{pd_at_fa_tag(self.best_fa_budget)}/{seen_dataset}', forgetting, epoch)

        # mean_forgetting = float(np.mean(forgetting_values)) if forgetting_values else 0.0

        new_best_score, best_path = save_model_by_score(
            score=curr_domain_PD_at_FA,
            best_score=self.best_score,
            score_name=f'current_domain_{pd_at_fa_tag(self.best_fa_budget)}',
            train_loss=self.train_loss,
            test_loss=mean_seen_loss,
            epoch=epoch,
            net=self.model.state_dict(),
            domain_id=self.domain_id,
            model_name=self.args.model,
            dataset_name=self.args.dataset,
            curr_dataset=curr_dataset,
            exp_name=self.exp_name,
            root_dir=self.args.output_dir,
            current_valid=curr_domain_pd_valid,
            best_valid=self.best_pd_valid,
            extra_metrics={
                'validation_scope': 'current_domain_only',
                'current_domain_PD_at_FA': curr_domain_PD_at_FA,
                # 'current_domain_IOU_aux': curr_domain_IOU_aux,
                'current_domain_loss': curr_domain_loss,
                'current_domain_precision_obj@0.5': curr_domain_precision_obj,
                'current_domain_F1_obj@0.5': curr_domain_f1_obj,
                'fa_budget': self.best_fa_budget,
                'current_domain_selected_FA': curr_domain_selected_fa,
                'current_domain_PD_at_FA_valid': curr_domain_pd_valid,
                'seen_results': seen_results,
            },
        )

        full_best_path = None
        if best_path is not None:
            self.best_score = new_best_score
            self.best_ckpt_path = best_path

            self.best_selected_fa = curr_domain_selected_fa
            self.best_pd_valid = curr_domain_pd_valid
            self.best_epoch = epoch
            # if hasattr(self, 'save_dare_full_checkpoint'):
            #     full_best_path = self.save_dare_full_checkpoint('best', epoch, mean_iou=mean_seen_IOU_aux)
            print(
                f"Saved new best model to {best_path} | "
                f"best_epoch={self.best_epoch} | "
                f"rule={pd_at_fa_label(self.best_fa_budget) if (self.best_pd_valid and self.best_score > 0.0) else 'fallback_min_FA_candidate'} | "
                f"PD={self.best_score:.4f} | "
                f"FA={self.best_selected_fa:.8f}"
            )
            if full_best_path is not None:
                print(f"Saved auxiliary full checkpoint to {full_best_path}")
        else:
            print("No best update.")
        if self.writer is not None:
            self.writer.add_scalar('Val/current_domain_loss', float(curr_domain_loss), epoch)
            self.writer.add_scalar(f'Val/current_domain_{pd_at_fa_tag(self.best_fa_budget)}', float(curr_domain_PD_at_FA), epoch)
            self.writer.add_scalar('Val/current_domain_F1_obj@0.5', float(curr_domain_f1_obj), epoch)
            # self.writer.add_scalar('Val/current_domain_IOU_aux', float(curr_domain_IOU_aux), epoch)
            self.writer.add_scalar('Val/current_domain_selected_FA', float(curr_domain_selected_fa), epoch)
            self.writer.add_scalar('Val/best_selected_FA', float(self.best_selected_fa), epoch)
            self.writer.add_scalar(f'Val/best_current_domain_{pd_at_fa_tag(self.best_fa_budget)}', float(self.best_score), epoch)
            self.writer.flush()

        eval_dir = get_cl_paths(
            self.exp_name, root_dir=self.args.output_dir)['eval']
        seen_log_path = os.path.join(eval_dir, f"{self.args.model}_{curr_dataset}_current_domain_validation.log")
        now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        with open(seen_log_path, 'a', encoding='utf-8') as f:
            f.write(f"{now} - epoch {epoch:04d}\n")
            f.write("  validation_scope=current_domain_only\n")
            for seen_dataset, result in seen_results.items():
                f.write(
                    # f" {seen_dataset}: IoU_aux={result['iou']:.6f}, "
                    f"loss={result['loss']:.6f}, "
                    f"{pd_at_fa_label(self.best_fa_budget)}={result['pd_at_fa']:.6f}, "
                    f"Precision_obj@0.5={result['fixed_precision_obj']:.6f}, "
                    f"F1_obj@0.5={result['fixed_f1_obj']:.6f}, "
                    f"selected_idx={result['pd_at_fa_idx']}, "
                    f"candidate_FA={result['pd_at_fa_selected_fa']:.8f}, "
                    f"valid_flag={int(result['pd_at_fa_valid'])}\n"
                )
            f.write(f"  current_domain_{pd_at_fa_label(self.best_fa_budget)}={curr_domain_PD_at_FA:.6f}\n")
            f.write(f"  current_domain_Precision_obj@0.5={curr_domain_precision_obj:.6f}\n")
            f.write(f"  current_domain_F1_obj@0.5={curr_domain_f1_obj:.6f}\n")
            # f.write(f"  current_domain_IOU_aux={curr_domain_IOU_aux:.6f}\n")
            f.write(f"  current_domain_loss={curr_domain_loss:.6f}\n")
            f.write(f"  train_loss_total={getattr(self, 'last_train_loss_total', self.train_loss):.6f}\n")
            f.write(f"  loss_current={getattr(self, 'last_train_loss_current', 0.0):.6f}\n")
            f.write(f"  weighted_loss_replay_distill={getattr(self, 'last_weighted_loss_replay_distill', 0.0):.6f}\n")
            f.write(f"  weighted_loss_tdvcd={getattr(self, 'last_weighted_loss_tdvcd', 0.0):.6f}\n")
            f.write(f"  replay_distill_weight={self.replay_distill_weight}\n")
            f.write(f"  tdvcd_weight={self.tdvcd_weight}\n")
            f.write(f"  tdvcd_selection={self.args.tdvcd_selection}\n")
            f.write(f"  tdvcd_clusters={self.args.tdvcd_clusters}\n")
            f.write(f"  tdvcd_topq={self.args.tdvcd_topq}\n")
            f.write(f"  strs_enabled={self.args.enable_strs}\n")
            f.write(f"  raw_loss_replay_distill={getattr(self, 'last_raw_loss_replay_distill', 0.0):.6f}\n")
            f.write(f"  raw_loss_tdvcd={getattr(self, 'last_raw_loss_tdvcd', 0.0):.6f}\n")
            f.write(f"  best_current_domain_{pd_at_fa_label(self.best_fa_budget)}={float(self.best_score):.6f}, best_selected_FA={self.best_selected_fa:.8f}\n")
            f.write(f"  best_epoch={self.best_epoch}\n")
            if best_path is not None:
                f.write(f"  saved_best_path={best_path}\n")
            if full_best_path is not None:
                f.write(f"  saved_full_best_path={full_best_path}\n")
            f.write("\n")

        return float(mean_seen_PD_at_FA) # float(mean_seen_loss)


def report_buffer_memory(buffer):
    def fmt(x):
        for u in ["B", "KB", "MB", "GB"]:
            if x < 1024:
                return f"{x:.2f}{u}"
            x /= 1024
        return f"{x:.2f}TB"

    total = 0
    stat = defaultdict(int)

    samples = list(buffer.buffer)
    for s in samples:
        names = ["img", "label_old", "domain_id", "level", "f1", "comp", "img_id"]
        for name, item in zip(names, s):
            if torch.is_tensor(item):
                b = item.numel() * item.element_size()
            else:
                b = sys.getsizeof(item)
            stat[name] += b
            total += b

    print(f"\n[Buffer Memory] num_samples={len(samples)}, total={fmt(total)}")
    if total <= 0:
        return
    for k, v in stat.items():
        print(f"  {k:<10}: {fmt(v)} ({v / total * 100:.2f}%)")

def main(args):
    seed_everything(args.seed)
    method_name = "CP-DVCD"
    save_train_log(args, args.exp_name, root_dir=args.output_dir)
    # exp_name = build_exp_name(args.model, args.backbone, None, # args.backbone args.split_method
    #     getattr(args, 'exp_name', None))
    log_dir = os.path.join(
        str(args.output_dir), args.exp_name, 'tensorboard',
        f"{args.dataset}_domain{args.domain_id}_epoch{args.epochs}",
        f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{args.model}_BufferSize{args.buffer_size}",
        f"_train_batch_size({args.train_batch_size})_replay_batch_size({args.replay_batch_size})",
        f"_{method_name}_KD({args.kd_weight})_T-DVCD({args.tdvcd_weight})",
        f"Sel({args.tdvcd_selection})_K({args.tdvcd_clusters})_Q({args.tdvcd_topq})")
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[TensorBoard] log_dir = {log_dir}")

    trainer = Trainer(args, writer)
    for epoch in range(args.start_epoch, args.epochs):
        trainer.training(epoch)
        trainer.testing(epoch)
        if hasattr(trainer, "scheduler") and trainer.scheduler is not None:  # 防止 scheduler=None 报错
            trainer.scheduler.step()
    if getattr(args, "rebuild_buffer_at_best", False):
        if trainer.best_ckpt_path is not None and os.path.exists(trainer.best_ckpt_path):
            checkpoint = torch.load(trainer.best_ckpt_path, map_location="cpu")
            trainer.model.load_state_dict(checkpoint["state_dict"], strict=True)
            saved_buffer_path = trainer.rebuild_and_save_buffer_from_current_model(
                epoch=trainer.best_epoch,
                tag="best"
            )
            print(f"[OK] Rebuilt buffer from best checkpoint: epoch={trainer.best_epoch}, path={saved_buffer_path}")
        else:
            print("[Warn] No best checkpoint found, skip best-buffer rebuild.")
    print(
        f"[Final Best Model] epoch={trainer.best_epoch} | "
        f"rule={pd_at_fa_label(trainer.best_fa_budget) if (trainer.best_pd_valid and trainer.best_score > 0.0) else 'fallback_min_FA_candidate'} | "
        f"PD={trainer.best_score:.4f} | "
        f"FA={trainer.best_selected_fa:.8f} | "
        f"path={trainer.best_ckpt_path}"
    )
    writer.close()

if __name__ == "__main__":
    args = parse_args()
    main(args)
