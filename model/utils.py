# utils.py
from PIL import Image, ImageOps
import os
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
import random
import numpy as np
import  torch
from torch.nn import init
from datetime import datetime
import hashlib
from skimage import measure
from model.reproducibility import make_generator, seed_worker

'含目标的随机裁剪 (Target-Aware Random Crop): 在线随机裁剪，'
'70% 概率尽量裁到目标, 30% 概率随机裁剪'
'目标质心随机裁剪 (DeepPro-style Target-Centroid Random Crop): 在线随机裁剪，'
'75% 概率围绕目标质心裁剪, 25% 概率随机裁剪'
class TrainSetLoader(Dataset):
    """Iceberg Segmentation dataset."""
    NUM_CLASS = 1

    def __init__(self, dataset_dir, img_id, base_size=512, crop_size=480,
                 transform=None, suffix='.png',
                 target_aware_prob=0.75,
                 min_fg_pixels_in_crop=4,
                 min_scale_long_size=None, # args.cropsize
                 max_target_aware_tries=10): # 10 次裁剪
        super(TrainSetLoader, self).__init__()

        self.transform = transform
        self._items = img_id
        self.masks = dataset_dir + '/' + 'masks'
        self.images = dataset_dir + '/' + 'images'
        self.base_size = base_size
        self.crop_size = crop_size
        self.suffix = suffix

        # 75% DeepPro-style 目标质心裁剪；25% 全随机裁剪
        self.target_aware_prob = float(target_aware_prob)
        # 至少保证 patch 内有这么多前景像素，避免“只擦到 1 个点”
        self.min_fg_pixels_in_crop = int(min_fg_pixels_in_crop)
        self.max_target_aware_tries = int(max_target_aware_tries)

        # 对红外小目标，避免随机缩放把目标缩没
        if min_scale_long_size is None:
            min_scale_long_size = crop_size
        self.min_scale_long_size = int(min_scale_long_size)

    def _sample_random_crop_box(self, w, h, crop_size):
        x1 = random.randint(0, w - crop_size)
        y1 = random.randint(0, h - crop_size)
        return x1, y1

    def _sample_target_aware_crop_box(self, mask, crop_size):
        """
        DeepPro-style target-aware crop:
        choose a target connected component centroid, jitter it, and crop around it.
        """
        w, h = mask.size
        mask_np = np.array(mask, dtype=np.uint8)
        mask_bin = (mask_np > 0).astype(np.uint8)
        label_image = measure.label(mask_bin, connectivity=2)
        props = measure.regionprops(label_image, cache=True)

        if len(props) == 0:
            return self._sample_random_crop_box(w, h, crop_size), False

        max_x = max(0, w - crop_size)
        max_y = max(0, h - crop_size)
        shake_range = max(1, int(crop_size / 6))

        for _ in range(self.max_target_aware_tries):
            target_region = props[random.randint(0, len(props) - 1)]
            cy, cx = target_region.centroid
            jitter_x = random.uniform(-shake_range, shake_range)
            jitter_y = random.uniform(-shake_range, shake_range)
            x1 = int(cx + jitter_x - crop_size / 2)
            y1 = int(cy + jitter_y - crop_size / 2)
            x1 = min(max(x1, 0), max_x)
            y1 = min(max(y1, 0), max_y)

            crop_mask = mask_bin[y1:y1 + crop_size, x1:x1 + crop_size]
            if int((crop_mask > 0).sum()) >= self.min_fg_pixels_in_crop:
                return (x1, y1), True

        return self._sample_random_crop_box(w, h, crop_size), False

    def _sync_transform(self, img, mask):
        crop_size = self.crop_size

        w, h = img.size
        if w < crop_size or h < crop_size:
            padw = max(crop_size - w, 0)
            padh = max(crop_size - h, 0)
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)

        w, h = img.size
        if random.random() < self.target_aware_prob: # 75% 目标质心裁剪 + 25% 普通随机裁剪
            (x1, y1), _ = self._sample_target_aware_crop_box(mask, crop_size)
        else:
            x1, y1 = self._sample_random_crop_box(w, h, crop_size)

        img = img.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        mask = mask.crop((x1, y1, x1 + crop_size, y1 + crop_size))

        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img = img.transpose(Image.TRANSPOSE)
            mask = mask.transpose(Image.TRANSPOSE)

        img, mask = np.array(img), np.array(mask, dtype=np.float32)
        return img, mask

    def __getitem__(self, idx):
        img_id = self._items[idx]
        img_path = os.path.join(self.images, img_id + self.suffix)
        label_path = os.path.join(self.masks, img_id + self.suffix)

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(label_path).convert('L')

        img, mask = self._sync_transform(img, mask)

        if self.transform is not None:
            img = self.transform(img)

        mask = np.array(mask, dtype=np.float32)
        mask = np.expand_dims(mask, axis=0) / 255.0
        return img, torch.from_numpy(mask), img_id

    def __len__(self):
        return len(self._items)

 
# pad-to-32 test dataloader
class TestSetLoader(Dataset):
    """Iceberg Segmentation dataset."""
    NUM_CLASS = 1
 
    def __init__(self, dataset_dir, img_id,transform=None,base_size=512,crop_size=480,suffix='.png'):
        super(TestSetLoader, self).__init__()
        self.transform = transform
        self._items    = img_id
        self.masks     = os.path.join(dataset_dir, 'masks')
        self.images    = os.path.join(dataset_dir, 'images')
        self.base_size = base_size
        self.crop_size = crop_size
        self.suffix    = suffix
 
    def _testval_sync_transform(self, img, mask):
        orig_w, orig_h = img.size
        padw = ((orig_w - 1) // 32 + 1) * 32 - orig_w
        padh = ((orig_h - 1) // 32 + 1) * 32 - orig_h
        if padw > 0 or padh > 0:
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)

        img, mask = np.array(img), np.array(mask, dtype=np.float32)  # img: <class 'mxnet.ndarray.ndarray.NDArray'> (512, 512, 3)
        return img, mask, (orig_h, orig_w)
 
    def __getitem__(self, idx):
        # print('idx:',idx)
        img_id = self._items[idx]  # idx：('../SIRST', 'Misc_70') 成对出现，因为我的workers设置为了2
        img_path   = self.images+'/'+img_id+self.suffix    # img_id的数值正好补了self._image_path在上面定义的2个空
        label_path = self.masks +'/'+img_id+self.suffix
        img  = Image.open(img_path).convert('RGB')  ##由于输入的三通道、单通道图像都有，所以统一转成RGB的三通道，这也符合Unet等网络的期待尺寸
        # mask = Image.open(label_path)
        mask = Image.open(label_path).convert('L')
        # synchronized transform
        img, mask, original_size = self._testval_sync_transform(img, mask)
 
        # general resize, normalize and toTensor
        if self.transform is not None:
            img = self.transform(img)
        # mask -> [1, H, W]
        mask = np.array(mask, dtype=np.float32)
        mask = np.expand_dims(mask, axis=0) / 255.0
 
        # 检查
        # raw_mask = np.array(Image.open(label_path))
        # if raw_mask.ndim != 2:
        #     print("abnormal mask:", img_id, raw_mask.shape)
 
        original_size = torch.tensor(original_size, dtype=torch.long)
        return img, torch.from_numpy(mask), original_size, img_id  # img_id[-1]
 
    def __len__(self):
        return len(self._items)


class SameSizeBatchSampler:
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.batches = []
        self.size_counts = {}
        groups = {}

        for idx, img_id in enumerate(dataset._items):
            img_path = os.path.join(dataset.images, img_id + dataset.suffix)
            with Image.open(img_path) as img:
                w, h = img.size
            key = (h, w)
            groups.setdefault(key, []).append(idx)

        for key, indices in groups.items():
            self.size_counts[key] = len(indices)
            for start in range(0, len(indices), self.batch_size):
                self.batches.append(indices[start:start + self.batch_size])

        print(
            f"[SameSizeBatchSampler] images={len(dataset)}, "
            f"size_groups={len(groups)}, max_batch={self.batch_size}, "
            f"batches={len(self.batches)}"
        )

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def unpack_eval_batch(batch):
    if isinstance(batch, (list, tuple)) and len(batch) == 4:
        data, labels, original_sizes, img_ids = batch
    elif isinstance(batch, (list, tuple)) and len(batch) == 3:
        data, labels, img_ids = batch
        original_sizes = None
    elif isinstance(batch, (list, tuple)) and len(batch) == 2:
        data, labels = batch
        original_sizes = None
        img_ids = None
    else:
        raise ValueError(
            "TestSetLoader must return (data, labels), "
            "(data, labels, img_id), or (data, labels, original_size, img_id)"
        )
    return data, labels, original_sizes, img_ids


def crop_tensor_to_original_size(tensor, original_sizes):
    if original_sizes is None:
        return tensor

    if not torch.is_tensor(original_sizes):
        original_sizes = torch.as_tensor(original_sizes)
    sizes = original_sizes.detach().cpu()
    if sizes.ndim == 1:
        sizes = sizes.view(1, 2)
    if sizes.ndim == 2 and sizes.shape[0] == 2 and sizes.shape[1] != 2:
        sizes = sizes.t()
    if sizes.ndim != 2 or sizes.shape[1] != 2:
        raise ValueError("original_size must have shape [B, 2] or [2].")

    unique_sizes = torch.unique(sizes.long(), dim=0)
    if unique_sizes.size(0) != 1:
        raise ValueError("Mixed original sizes in one eval batch; use batch_size=1 for padded test data.")

    h, w = [int(v) for v in unique_sizes[0].tolist()]
    return tensor[..., :h, :w]


def crop_eval_batch_outputs(outputs, labels, original_sizes):
    if original_sizes is None:
        return outputs, labels

    labels = crop_tensor_to_original_size(labels, original_sizes)
    if isinstance(outputs, list):
        outputs = [crop_tensor_to_original_size(output, original_sizes) for output in outputs]
    elif isinstance(outputs, tuple):
        outputs = tuple(crop_tensor_to_original_size(output, original_sizes) for output in outputs)
    else:
        outputs = crop_tensor_to_original_size(outputs, original_sizes)
    return outputs, labels
 
# 分块-space数据集切块测试集，滑窗切块，重叠率50%，每个patch单独预测，最后再拼接回原图
# class TileTestSetLoader(Dataset):
#     NUM_CLASS = 1
 
#     def __init__(self, dataset_dir, img_id, transform=None,
#                  crop_size=512, stride=256, suffix='.png'):
#         super(TileTestSetLoader, self).__init__()
#         self.transform = transform
#         self._items = img_id
#         self.images = os.path.join(dataset_dir, 'images')
#         self.masks = os.path.join(dataset_dir, 'masks')
#         self.crop_size = crop_size
#         self.stride = stride
#         self.suffix = suffix
 
#         self.patch_items = self._build_patch_index()
 
#     def _make_steps(self, length, window, stride):
#         if length <= window:
#             return [0]
#         steps = list(range(0, length - window + 1, stride))
#         if steps[-1] != length - window:
#             steps.append(length - window)
#         return steps
 
#     def _build_patch_index(self):
#         patch_items = []
 
#         for img_id in self._items:
#             img_path = os.path.join(self.images, img_id + self.suffix)
 
#             with Image.open(img_path) as img:
#                 w, h = img.size
 
#             eff_w = max(w, self.crop_size)
#             eff_h = max(h, self.crop_size)
 
#             xs = self._make_steps(eff_w, self.crop_size, self.stride)
#             ys = self._make_steps(eff_h, self.crop_size, self.stride)
 
#             for y1 in ys:
#                 for x1 in xs:
#                     patch_items.append((img_id, x1, y1))
 
#         print(
#             f"[TileTestSetLoader] images={len(self._items)}, "
#             f"patches={len(patch_items)}, crop={self.crop_size}, stride={self.stride}"
#         )
 
#         return patch_items
 
#     def __getitem__(self, idx):
#         img_id, x1, y1 = self.patch_items[idx]
#         img_path = os.path.join(self.images, img_id + self.suffix)
#         mask_path = os.path.join(self.masks, img_id + self.suffix)
#         img = Image.open(img_path).convert('RGB')
#         mask = Image.open(mask_path).convert('L')
#         crop = self.crop_size
#         w, h = img.size
#         if w < crop or h < crop:
#             padw = max(0, crop - w)
#             padh = max(0, crop - h)
#             img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
#             mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)
#         img = img.crop((x1, y1, x1 + crop, y1 + crop))
#         mask = mask.crop((x1, y1, x1 + crop, y1 + crop))
#         img = np.array(img)
#         mask = np.array(mask, dtype=np.float32)
#         if self.transform is not None:
#             img = self.transform(img)
#         mask = np.expand_dims(mask, axis=0) / 255.0
#         patch_id = f"{img_id}__x{x1}_y{y1}"
#         return img, torch.from_numpy(mask), patch_id
 
#     def __len__(self):
#         return len(self.patch_items)
 
# def eval_batch_size(dataset, args):
#     if isinstance(dataset, TileTestSetLoader):
#         return getattr(args, 'test_batch_size', getattr(args, 'train_batch_size', 1))
#     return 1

def make_eval_dataloader(dataset, args, shuffle=False, num_workers=0,
                         drop_last=False, pin_memory=False,
                         persistent_workers=False):
    batch_size = max(1, int(getattr(args, 'test_batch_size',
                                    getattr(args, 'train_batch_size', 1))))
    generator = make_generator(getattr(args, 'seed', 2027))

    # if isinstance(dataset, TileTestSetLoader):
    #     return DataLoader(
    #         dataset=dataset,
    #         batch_size=batch_size,
    #         shuffle=shuffle,
    #         num_workers=num_workers,
    #         drop_last=drop_last,
    #         pin_memory=pin_memory,
    #         persistent_workers=persistent_workers)

    if isinstance(dataset, TestSetLoader) and batch_size > 1:
        return DataLoader(
            dataset=dataset,
            batch_sampler=SameSizeBatchSampler(dataset, batch_size),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            worker_init_fn=seed_worker,
            generator=generator)

    return DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker,
        generator=generator)


# 测试集test.py中用到
def weights_init_xavier(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        init.xavier_normal(m.weight.data)
 
class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
 
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
 
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
 
def save_ckpt(state, save_path, filename):
    torch.save(state, os.path.join(save_path,filename))
 
 
def build_exp_name(model_name, backbone=None, contrast_method=None, exp_name=None):
    # 如果你手动传了 --exp_name，就直接用手动名字
    if exp_name is not None and str(exp_name).strip() != "":
        return str(exp_name).strip()
    parts = []
    if contrast_method is not None and str(contrast_method).strip() != "":
        parts.append(str(contrast_method).strip())
    parts.append(str(model_name))
    parts.append("Domain-IL") # 域增量学习（domain-incremental learning, Domain-IL）
    if backbone is not None and str(backbone).strip() != "":
        parts.append(str(backbone).strip())
 
    return "_".join(parts)
 
def _resolve_output_root(root_dir):
    """Resolve the portable output root configured by the public CLI."""
    if root_dir is None or str(root_dir).strip() in ("", "result_domain_CL"):
        return os.environ.get("CP_DVCD_OUTPUT_DIR", "outputs")
    return str(root_dir)


def get_cl_paths(exp_name, root_dir="result_domain_CL"):
    root_dir = _resolve_output_root(root_dir)
    exp_name = str(exp_name).strip()
    root = Path(root_dir) / exp_name
    paths = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "buffer": root / "buffer",
        "eval": root / "eval_logs",
        "artifacts": root / "artifacts",
        "args_logs": root / "args_logs",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return {k: str(v) for k, v in paths.items()}
 
def get_domain_checkpoint_path(exp_name, model_name, dataset_name, domain_id, tag="last", root_dir="result_domain_CL"):
     
    return os.path.join(
        get_cl_paths(exp_name, root_dir=root_dir)["checkpoints"],
        f"{model_name}_{dataset_name}_domain{domain_id}_{tag}.pth")
 
def get_buffer_path(exp_name, domain_id, root_dir="result_domain_CL"):
     
    return os.path.join(
        get_cl_paths(exp_name, root_dir = root_dir)["buffer"],
        f"buffer_domain{domain_id}.pt")
 
def resolve_teacher_checkpoint_path(exp_name, model_name, dataset_name, domain_id, contrast_method="ImageReplay", root_dir="result_domain_CL"):
    root_dir = _resolve_output_root(root_dir)
    # 域增量学习默认使用上一域验证集最优模型作为 teacher；last 只作为兼容旧实验的 fallback。
    candidates = [
        get_domain_checkpoint_path(exp_name, model_name, dataset_name, domain_id, tag="best", root_dir=root_dir),
        get_domain_checkpoint_path(exp_name, model_name, dataset_name, domain_id, tag="last", root_dir=root_dir),
        os.path.join(root_dir, f"{contrast_method}_{model_name}_{dataset_name}_domain{domain_id}_best.pth"),
        os.path.join(root_dir, f"{contrast_method}_{model_name}_{dataset_name}_domain{domain_id}_last.pth"),]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Cannot find teacher checkpoint for domain {domain_id}. Tried: {candidates}")
 
def resolve_checkpoint_path(path_like, exp_name=None, root_dir="result_domain_CL"):
    if path_like is None or str(path_like).strip() == "":
        raise ValueError("model_dir is empty.")
 
    path_like = str(path_like)
    root_dir = _resolve_output_root(root_dir)
    candidates = []
    if os.path.isabs(path_like):
        candidates.append(path_like)
    else:
        candidates.append(path_like)
    if exp_name is not None and str(exp_name).strip() != "":
        candidates.append(os.path.join(get_cl_paths(exp_name, root_dir=root_dir)["checkpoints"], path_like))
    if root_dir is not None:
        candidates.append(os.path.join(root_dir, path_like))
 
        candidates.append(os.path.join(root_dir, path_like))
        candidates.append(os.path.join("result", path_like))
 
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Checkpoint not found. Tried: {candidates}")
 
# --保存所有训练参数在train_log.txt文件中-- 接收两个参数，save_dir之前make_dir返回的实验文件夹名
def save_train_log(args, save_dir, root_dir="result_domain_CL"): 
    """
    把训练参数 args 保存成 train_log.txt
    save_dir 现在传入的是实验根目录：
    result_domain_CL/{timestamp}_{exp_name}
    日志会写到：
    result_domain_CL/{timestamp}_{exp_name}/args_logs/train_log.txt
    """
    dict_args = vars(args)
    paths = get_cl_paths(save_dir, root_dir=root_dir)
    log_path = Path(paths["args_logs"]) / f"train_log--{args.dataset}.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"time:--{dt_string}\n")
        for key, value in dict_args.items():
            f.write(f"{key}:--{value}\n")
 
def format_fa_budget(fa_budget):
    return f"{float(fa_budget):g}"
 
 
def pd_at_fa_label(fa_budget):
    return f"PD@FA<={format_fa_budget(fa_budget)}"
 
 
def pd_at_fa_tag(fa_budget):
    tag = format_fa_budget(fa_budget)
    return "PD_at_FA_" + tag.replace("-", "m").replace("+", "").replace(".", "p")
 
 
def compute_pd_at_fa(FA_curve, PD_curve, fa_budget=1e-4):
    FA_curve = np.asarray(FA_curve, dtype=np.float32).reshape(-1)
    PD_curve = np.asarray(PD_curve, dtype=np.float32).reshape(-1)
 
    if FA_curve.shape[0] != PD_curve.shape[0]:
        raise ValueError(f"FA_curve and PD_curve length mismatch: {FA_curve.shape[0]} vs {PD_curve.shape[0]}")
 
    valid = np.isfinite(FA_curve) & np.isfinite(PD_curve)
    if len(FA_curve) > 0:
        valid[0] = False
    if len(FA_curve) > 1:
        valid[-1] = False
 
    valid_idxs = np.where(valid)[0]
    if len(valid_idxs) == 0:
        return 0.0, -1, False, np.nan
 
    budget_idxs = valid_idxs[FA_curve[valid_idxs] <= float(fa_budget)]
 
    if len(budget_idxs) > 0:
        best_idx = int(budget_idxs[np.argmax(PD_curve[budget_idxs])])
        return (
            float(PD_curve[best_idx]),
            best_idx,
            True,
            float(FA_curve[best_idx]),
        )
 
    best_idx = int(valid_idxs[np.argmin(FA_curve[valid_idxs])])
    return (
        float(PD_curve[best_idx]),
        best_idx,
        False,
        float(FA_curve[best_idx]),
    )
 
 
def compute_pixel_f1_curve(recall_curve, precision_curve):
    recall_curve = np.asarray(recall_curve, dtype=np.float32).reshape(-1)
    precision_curve = np.asarray(precision_curve, dtype=np.float32).reshape(-1)
    if recall_curve.shape[0] != precision_curve.shape[0]:
        raise ValueError(
            f"recall_curve and precision_curve length mismatch: "
            f"{recall_curve.shape[0]} vs {precision_curve.shape[0]}"
        )
    denom = recall_curve + precision_curve
    return np.where(denom > 0, 2.0 * recall_curve * precision_curve / denom, 0.0).astype(np.float32)


def save_model_by_score(
    score,
    best_score,
    score_name,
    train_loss,
    test_loss,
    epoch,
    net,
    domain_id,
    model_name,
    dataset_name=None,
    curr_dataset=None,
    exp_name=None,
    root_dir="result_domain_CL",
    extra_metrics=None,
    current_valid=None,
    best_valid=None,
):
    if current_valid is None or best_valid is None:
        should_update = score > best_score
        selection_rule = "score_only"
    else:
        current_valid = bool(current_valid)
        best_valid = bool(best_valid)
        if current_valid and not best_valid:
            should_update = True
        elif (not current_valid) and best_valid:
            should_update = False
        else:
            should_update = score > best_score
        selection_rule = "valid_first_then_score"
 
    if not should_update:
        return best_score, None
    if curr_dataset is None:
        curr_dataset = dataset_name
    if curr_dataset is None:
        raise ValueError("curr_dataset and dataset_name cannot both be None.")
    if exp_name is None or str(exp_name).strip() == "":
        exp_name = build_exp_name(model_name)
 
    ckpt_path = get_domain_checkpoint_path(
        exp_name, model_name, curr_dataset, domain_id, tag="best", root_dir=root_dir)
    save_ckpt(
        {
            "epoch": epoch,
            "state_dict": net,
            "loss": test_loss,
            "train_loss": train_loss,
            "selection_score": float(score),
            "score_name": score_name,
            "selection_valid": None if current_valid is None else bool(current_valid),
            "selection_rule": selection_rule,
            "extra_metrics": extra_metrics if extra_metrics is not None else {},
        },
        save_path=os.path.dirname(ckpt_path),
        filename=os.path.basename(ckpt_path))
    return float(score), ckpt_path
 
 
def save_domain_model_no_test(net, epoch, domain_id, model_name, curr_dataset,
                              exp_name, train_loss=None, root_dir="result_domain_CL"):
    ckpt_path = get_domain_checkpoint_path(
        exp_name, model_name, curr_dataset, domain_id, tag="last", root_dir=root_dir)
    save_ckpt(
        {   'state_dict': net,
            'epoch': epoch,
            'loss': train_loss,
            'mean_IOU': None,},
        save_path=os.path.dirname(ckpt_path),
        filename=os.path.basename(ckpt_path))
    return ckpt_path
 
 
def _array_to_mat_value(value, dtype=np.float32):
    if value is None:
        return np.asarray([], dtype=dtype)
    return np.asarray(value, dtype=dtype)
 
 
def save_result_for_test(dataset_dir, st_model, epochs, mean_IoU=None,
                         best_metrics=None,
                         recall_curve=None,
                         precision_curve=None,
                         fa_curve=None,
                         pd_curve=None,
                         save_dir=None,
                         iou_aux=None,
                         loss=None,
                         fixed_prob_thresh=None,
                         fixed_idx=None,
                         fixed_PD=None,
                         fixed_FA=None,
                         fixed_recall=None,
                         fixed_precision=None,
                         fixed_f1=None,
                         f1_curve=None,
                         fixed_recall_obj=None,
                         fixed_precision_obj=None,
                         fixed_f1_obj=None,
                         recall_obj_curve=None,
                         precision_obj_curve=None,
                         f1_obj_curve=None,
                         pd_at_fa=None,
                         pd_at_fa_idx=None,
                         pd_at_fa_selected_fa=None,
                         pd_at_fa_valid=None,
                         fa_budget=1e-4):
    value_dir = save_dir if save_dir is not None else os.path.join(dataset_dir, 'value_result')
    os.makedirs(value_dir, exist_ok=True)
 
    log_path = os.path.join(value_dir, st_model + '_All_best_metric.log')
 
    def _fmt(v, digits=6):
        if v is None:
            return 'N/A'
        try:
            return f"{float(v):.{digits}f}"
        except Exception:
            return str(v)
 
    def _fmt_array(arr):
        if arr is None:
            return None
        arr = np.asarray(arr).reshape(-1)
        return '   '.join([str(round(float(x), 8)) for x in arr])
 
    if iou_aux is None and mean_IoU is not None:
        iou_aux = mean_IoU
 
    with open(log_path, 'a', encoding='utf-8') as f:
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
 
        f.write(" === Test Metrics === \n")
        f.write(f"{dt_string} - epoch:{epochs:04d}\n")
        f.write(f"IoU_aux-----: {_fmt(iou_aux)}\n")
        if loss is not None:
            f.write(f"loss--------: {_fmt(loss)}\n")
        f.write(f"prob_thresh=0.5 actual: {_fmt(fixed_prob_thresh)}\n")
        f.write(f"PD@0.5-----: {_fmt(fixed_PD)}\n")
        f.write(f"FA@0.5-----: {_fmt(fixed_FA)}\n")
        f.write(f"Recall_pixel@0.5---: {_fmt(fixed_recall)}\n")
        f.write(f"Precision_pixel@0.5: {_fmt(fixed_precision)}\n")
        f.write(f"F1_pixel@0.5-------: {_fmt(fixed_f1)}\n")
        f.write(f"Recall_obj@0.5-----: {_fmt(fixed_recall_obj)}\n")
        f.write(f"Precision_obj@0.5--: {_fmt(fixed_precision_obj)}\n")
        f.write(f"F1_obj@0.5---------: {_fmt(fixed_f1_obj)}\n")
        f.write(f"PD@FA<={fa_budget:g}: {_fmt(pd_at_fa)}\n")
        f.write(f"selected_idx: {pd_at_fa_idx if pd_at_fa_idx is not None else 'N/A'}\n")
        f.write(f"selected_FA : {_fmt(pd_at_fa_selected_fa)}\n")
        f.write(f"valid_flag  : {pd_at_fa_valid if pd_at_fa_valid is not None else 'N/A'}\n")
 
        if best_metrics is not None:
            f.write("[Compatibility metrics]\n")
            for key, value in best_metrics.items():
                f.write(f"{key}: {_fmt(value)}\n")
 
        for label, arr in (
            ('Recall_curve', recall_curve),
            ('Precision_curve', precision_curve),
            ('F1_curve', f1_curve),
            ('Recall_obj_curve', recall_obj_curve),
            ('Precision_obj_curve', precision_obj_curve),
            ('F1_obj_curve', f1_obj_curve),
            ('FA_curve', fa_curve),
            ('PD_curve', pd_curve),
        ):
            arr_str = _fmt_array(arr)
            if arr_str is not None:
                f.write(f"{label}: {arr_str}\n")
        f.write("\n")
    return
 
 
def _prepare_pd_fa_plot_curve(FA_curve, PD_curve, threshold_grid=None):
    """Prepare a readable PD-FA curve for model inspection.
 
    The raw arrays are ordered by threshold. For visualization, we remove the
    threshold=0 degenerate point and sort points by FA so the curve grows from
    low false alarm to high false alarm.
    """
    FA_curve = np.asarray(FA_curve, dtype=np.float32).reshape(-1)
    PD_curve = np.asarray(PD_curve, dtype=np.float32).reshape(-1)
 
    valid = np.isfinite(FA_curve) & np.isfinite(PD_curve)
    valid &= (FA_curve >= 0.0) & (PD_curve >= 0.0)
 
    if threshold_grid is not None:
        threshold_grid = np.asarray(threshold_grid, dtype=np.float32).reshape(-1)
        if threshold_grid.shape[0] == FA_curve.shape[0]:
            valid &= threshold_grid > 0.0
    elif valid.shape[0] > 0:
        valid[0] = False
 
    FA_plot = FA_curve[valid]
    PD_plot = PD_curve[valid]
 
    if FA_plot.size == 0:
        return FA_plot, PD_plot
 
    order = np.argsort(FA_plot)
    return FA_plot[order], PD_plot[order]
 
 
def _auto_pd_fa_xlim(FA_plot, fa_budget=1e-4):
    """Choose an x-axis range that shows the model's effective FA region."""
    FA_plot = np.asarray(FA_plot, dtype=np.float32).reshape(-1)
    positive_fa = FA_plot[np.isfinite(FA_plot) & (FA_plot > 0.0)]
 
    if positive_fa.size == 0:
        return max(float(fa_budget) * 1.2, 1e-4)
 
    high = float(np.percentile(positive_fa, 98))
    high = max(high * 1.08, float(fa_budget) * 1.2, 1e-4)
    return high
 
 
def save_pd_fa_curve(
    save_dir,
    st_model,
    domain_id,
    FA_curve,
    PD_curve,
    threshold_grid=None,
    fa_budget=1e-4,
    pd_at_fa=None,
    selected_idx=None,
    selected_fa=None,
    valid_flag=None,
    roc_thr=None,
    save_mat=True,
):
    import scipy.io as scio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
 
    os.makedirs(save_dir, exist_ok=True)
    FA_curve = np.asarray(FA_curve, dtype=np.float32)
    PD_curve = np.asarray(PD_curve, dtype=np.float32)
    if threshold_grid is None:
        if roc_thr is None:
            threshold_grid = np.arange(len(FA_curve), dtype=np.float32)
        else:
            threshold_grid = np.arange(int(roc_thr) + 1, dtype=np.float32) / float(roc_thr)
    threshold_grid = np.asarray(threshold_grid, dtype=np.float32)
 
    if pd_at_fa is None or selected_idx is None or selected_fa is None or valid_flag is None:
        pd_at_fa, selected_idx, valid_flag, selected_fa = compute_pd_at_fa(
            FA_curve, PD_curve, fa_budget=fa_budget)
 
    bins_tag = roc_thr if roc_thr is not None else max(len(FA_curve) - 1, 0)
    base_name = f"{st_model}_domain{domain_id}_PD_FA_bins{bins_tag}"
    mat_path = os.path.join(save_dir, base_name + '.mat')
    png_path = os.path.join(save_dir, base_name + '.png')
    pdf_path = os.path.join(save_dir, base_name + '.pdf')
    raw_png_path = os.path.join(save_dir, base_name + '_raw_direct.png')
    raw_pdf_path = os.path.join(save_dir, base_name + '_raw_direct.pdf')
    view_png_path = os.path.join(save_dir, base_name + '_model_view.png')
    view_pdf_path = os.path.join(save_dir, base_name + '_model_view.pdf')
 
    if save_mat:
        scio.savemat(
            mat_path,
            {
                'threshold_grid': threshold_grid,
                'FA_curve': FA_curve,
                'PD_curve': PD_curve,
                'fa_budget': np.array([float(fa_budget)], dtype=np.float32),
                'pd_at_fa': np.array([float(pd_at_fa)], dtype=np.float32),
                'selected_idx': np.array([int(selected_idx)], dtype=np.int32),
                'selected_FA': np.array([float(selected_fa)], dtype=np.float32),
                'valid_flag': np.array([int(valid_flag)], dtype=np.int32),
            }
        )
 
    # Raw direct plot: keeps threshold order for debugging only.
    raw_fig, raw_ax = plt.subplots(figsize=(6, 4), dpi=160)
    raw_ax.plot(FA_curve, PD_curve, color='#7f7f7f', linewidth=1.5, label='Raw threshold-order curve')
    raw_ax.axvline(float(fa_budget), color='#d62728', linestyle='--', linewidth=1.2, label=f'FA={fa_budget:g}')
    raw_ax.set_title('Raw PD-FA curve (threshold order)')
    raw_ax.set_xlabel('FA')
    raw_ax.set_ylabel('PD')
    raw_ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.7)
    raw_ax.legend(loc='best', fontsize=8)
    raw_fig.tight_layout()
    raw_fig.savefig(raw_png_path)
    raw_fig.savefig(raw_pdf_path)
    plt.close(raw_fig)
 
    FA_plot, PD_plot = _prepare_pd_fa_plot_curve(FA_curve, PD_curve, threshold_grid)
    x_max = _auto_pd_fa_xlim(FA_plot, fa_budget=fa_budget)
 
    # Model-view plot: removes the threshold=0 degenerate point and sorts by FA.
    fig, ax = plt.subplots(figsize=(6, 4), dpi=160)
    if FA_plot.size > 0:
        ax.plot(FA_plot, PD_plot, color='#1f77b4', linewidth=1.8, marker='o',
                markersize=2.2, label='PD-FA curve')
    else:
        ax.plot([], [], color='#1f77b4', linewidth=1.8, label='PD-FA curve')
    ax.axvline(float(fa_budget), color='#d62728', linestyle='--', linewidth=1.2, label=f'FA={fa_budget:g}')
    if selected_idx is not None and int(selected_idx) >= 0 and np.isfinite(float(selected_fa)):
        ax.scatter([float(selected_fa)], [float(pd_at_fa)], color='#2ca02c', s=36,
                   label=f'PD@FA<={fa_budget:g}={float(pd_at_fa):.4f}', zorder=3)
    ax.set_xlim(left=0.0, right=x_max)
    ax.set_ylim(bottom=0.0, top=1.02)
    ax.set_title('PD-FA curve for model inspection')
    ax.set_xlabel('FA')
    ax.set_ylabel('PD')
    ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.7)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    fig.savefig(view_png_path)
    fig.savefig(view_pdf_path)
    plt.close(fig)
    return mat_path, png_path, pdf_path
 
 
def save_multidomain_summary(args, summary, root_dir=None):
    exp_name = summary.get(
        "exp_name",
        build_exp_name(
            getattr(args, "model", getattr(args, "st_model", "model")),
            getattr(args, "backbone", None),
            getattr(args, "split_method", None),
            getattr(args, "exp_name", None)
        )
    )
 
    save_dir = get_cl_paths(exp_name, root_dir=root_dir)["eval"]
    os.makedirs(save_dir, exist_ok=True)
 
    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d %H:%M:%S")
 
    model_tag = getattr(args, "st_model", getattr(args, "model", "model"))
    log_path = os.path.join(save_dir, f"{model_tag}_evaluation_summary.log")
 
    def fmt(v, digits=4):
        if v is None:
            return "N/A"
        try:
            return f"{float(v):.{digits}f}"
        except Exception:
            return str(v)
 
    def fmt_arr(arr, digits=6):
        if arr is None:
            return "N/A"
        arr = np.asarray(arr).reshape(-1)
        if arr.size == 0:
            return "[]"
        return "[" + ", ".join(f"{float(x):.{digits}f}" for x in arr) + "]"
 
    def summary_get(new_key, old_key=None, default=None):
        if new_key in summary:
            return summary.get(new_key)
        if old_key is not None and old_key in summary:
            return summary.get(old_key)
        return default
 
    domain_ids = summary.get("domain_ids", [])
    domain_names = summary.get("domain_names", [])
    current_stage = summary.get("current_stage", "N/A")
    fa_budget = summary.get("fa_budget", getattr(args, "best_fa_budget", 1e-4))
    metric_label = pd_at_fa_label(fa_budget)
    note = summary.get("note", "")
    curves_current_stage = summary.get("curves_current_stage", {})
 
    pd_each = summary_get("PD_at_FA_each_domain_current_stage", "PD_at_FA_1e4_each_domain_current_stage", {})
    pd_idx_each = summary_get("PD_at_FA_idx_each_domain_current_stage", "PD_at_FA_1e4_idx_each_domain_current_stage", {})
    pd_fa_each = summary_get("PD_at_FA_selected_FA_each_domain_current_stage", "PD_at_FA_1e4_selected_FA_each_domain_current_stage", {})
    pd_valid_each = summary_get("PD_at_FA_valid_each_domain_current_stage", "PD_at_FA_1e4_valid_each_domain_current_stage", {})
    iou_each = summary.get("IoU_each_domain_current_stage", {})
    fixed_pd_each = summary.get("Fixed_PD_each_domain_current_stage", {})
    fixed_fa_each = summary.get("Fixed_FA_each_domain_current_stage", {})
    fixed_f1_each = summary.get("Fixed_F1_each_domain_current_stage", {})
    fixed_f1_obj_each = summary.get("Fixed_F1_obj_each_domain_current_stage", {})
 
    forgetting_f1_each = summary.get(
        "Forgetting_F1_obj_each_domain",
        summary.get("Forgetting_each_domain", {}),
    )
    forgetting_pd_each = summary_get(
        "Forgetting_PD_at_FA_each_domain",
        "Forgetting_PD_at_FA_1e4_each_domain",
        {},
    )
    forgetting_iou_aux_each = summary.get("Forgetting_IoU_aux_each_domain", {})
 
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write("=" * 100 + "\n")
        f.write(f"{dt_string} - Multi-domain Evaluation Summary\n")
        f.write("=" * 100 + "\n")
        f.write(f"Exp name: {summary.get('exp_name', exp_name)}\n")
        f.write(f"Eval domains: {domain_ids}\n")
        f.write(f"Domain names: {domain_names}\n")
        f.write(f"Current stage: {current_stage}\n")
        if note:
            f.write(f"Note: {note}\n")
        f.write("\n")
 
        f.write(f"[Main metric per domain: {metric_label}]\n")
        for d in domain_ids:
            dname = None
            if isinstance(curves_current_stage, dict) and d in curves_current_stage:
                dname = curves_current_stage[d].get("domain_name", None)
            if dname is None and isinstance(domain_names, (list, tuple)) and d < len(domain_names):
                dname = domain_names[d]
            if dname is None:
                dname = f"domain_{d}"
            f.write(
                f"  Domain {d} ({dname}): "
                f"{metric_label}={fmt(pd_each.get(d, None), 4)}, "
                f"selected_idx={pd_idx_each.get(d, 'N/A')}, "
                f"selected_FA={fmt(pd_fa_each.get(d, None), 8)}, "
                f"valid={pd_valid_each.get(d, 'N/A')}, "
                f"IoU_aux={fmt(iou_each.get(d, None), 4)}, "
                f"PD@0.5={fmt(fixed_pd_each.get(d, None), 4)}, "
                f"FA@0.5={fmt(fixed_fa_each.get(d, None), 8)}, "
                f"F1_pixel@0.5={fmt(fixed_f1_each.get(d, None), 6)}, "
                f"F1_obj@0.5={fmt(fixed_f1_obj_each.get(d, None), 6)}\n"
            )
        f.write("\n")
 
        f.write("[PD/FA curves per domain]\n")
        if isinstance(curves_current_stage, dict) and len(curves_current_stage) > 0:
            for d in domain_ids:
                if d not in curves_current_stage:
                    continue
                item = curves_current_stage[d]
                dname = item.get("domain_name", f"domain_{d}")
                f.write(f"  Domain {d} ({dname})\n")
                f.write(f"    loss        = {fmt(item.get('loss', None), 6)}\n")
                f.write(f"    IoU_aux     = {fmt(item.get('IoU', item.get('IoU_aux', None)), 4)}\n")
                f.write(f"    {metric_label}= {fmt(item.get('pd_at_fa', item.get('pd_at_fa_1e4', None)), 4)}\n")
                f.write(
                    f"    selected_FA = {fmt(item.get('pd_at_fa_selected_fa', item.get('pd_at_fa_1e4_selected_fa', None)), 8)}\n"
                )
                f.write(f"    PD_curve    = {fmt_arr(item.get('PD_curve', None), 6)}\n")
                f.write(f"    FA_curve    = {fmt_arr(item.get('FA_curve', None), 6)}\n")
                f.write(f"    F1_curve_pixel = {fmt_arr(item.get('F1_curve', None), 6)}\n")
                f.write(f"    F1_curve_obj   = {fmt_arr(item.get('F1_obj_curve', None), 6)}\n")
        else:
            f.write("  N/A\n")
        f.write("\n")
 
        f.write("[Paper continual-learning metrics based on target-level F1_obj@0.5]\n")
        f.write(f"Avg.F1 = {fmt(summary.get('Average_F1', None), 4)}\n")
        f.write(f"FOR = {fmt(summary.get('FOR', None), 4)}\n")
        f.write(f"BWT = {fmt(summary.get('BWT', None), 4)}\n")
        f.write(f"FWT = {fmt(summary.get('FWT', None), 4)}\n")
        if isinstance(forgetting_f1_each, dict) and len(forgetting_f1_each) > 0:
            for d, v in forgetting_f1_each.items():
                f.write(f"  Domain {d}: F1 forgetting = {fmt(v, 4)}\n")
        else:
            f.write("  Forgetting per domain: N/A\n")
        f.write("\n")

        f.write(f"[Auxiliary operating-point metrics based on {metric_label}]\n")
        f.write(f"Average {metric_label} = {fmt(summary_get('Average_PD_at_FA', 'Average_PD_at_FA_1e4'), 4)}\n")
        f.write(f"Average Forgetting {metric_label} = {fmt(summary_get('Average_Forgetting_PD_at_FA', 'Average_Forgetting_PD_at_FA_1e4'), 4)}\n")
        f.write(f"BWT {metric_label} = {fmt(summary_get('BWT_PD_at_FA', 'BWT_PD_at_FA_1e4'), 4)}\n")
        if isinstance(forgetting_pd_each, dict) and len(forgetting_pd_each) > 0:
            for d, v in forgetting_pd_each.items():
                f.write(f"  Domain {d}: Forgetting {metric_label} = {fmt(v, 4)}\n")
        f.write("\n")
 
        f.write("[Auxiliary IoU metrics]\n")
        f.write(f"Average IoU_aux = {fmt(summary.get('Average_IoU_aux', summary.get('Average_IoU', None)), 4)}\n")
        f.write(f"Average F1_pixel@0.5 = {fmt(summary.get('Average_Fixed_F1', None), 4)}\n")
        f.write(f"Average F1_obj@0.5 = {fmt(summary.get('Average_Fixed_F1_obj', None), 4)}\n")
        f.write(f"Average Forgetting IoU_aux = {fmt(summary.get('Average_Forgetting_IoU_aux', summary.get('Average_Forgetting_IoU', None)), 4)}\n")
        f.write(f"BWT IoU_aux = {fmt(summary.get('BWT_IoU_aux', None), 4)}\n")
        if isinstance(forgetting_iou_aux_each, dict) and len(forgetting_iou_aux_each) > 0:
            for d, v in forgetting_iou_aux_each.items():
                f.write(f"  Domain {d}: Forgetting IoU_aux = {fmt(v, 4)}\n")
        f.write("=" * 100 + "\n\n")
 
 
def make_dir(deep_supervision, dataset, model, contrast_method="ImageReplay", root_dir="result_domain_CL"):
    """
    返回本次实验唯一目录名(run_name)，并提前创建整套目录结构。现在返回的是当前实验根目录，例如：
    result_domain_CL/20260401_153025_BraTS_UNet_wDS
    """
    if isinstance(deep_supervision, str):
        ds_flag = deep_supervision.lower() == "true"
    else:
        ds_flag = bool(deep_supervision)
    ds_tag = "wDS" if ds_flag else "woDS"
    timestamp = datetime.now().strftime("%Y%m-%d__%H-%M-%S")
    method = str(contrast_method).strip() if contrast_method is not None else ""
    if method == "":
        method = "ImageReplay"
    method = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in method)
    run_name = f"{method}_{timestamp}_{dataset}_{model}_{ds_tag}"
    # 统一创建本次实验目录
    get_cl_paths(run_name, root_dir=root_dir)
    return run_name
