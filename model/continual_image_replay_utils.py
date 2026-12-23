# practice_utils_image_replay.py  last epoch
from collections import defaultdict, Counter
from datetime import datetime
import numpy as np
import torch
        
# per-sample IoU（最后epoch来计算每个IoU值）
@torch.no_grad()
def per_sample_iou_from_logits(output, target, thr=0.5, eps=1e-8):
    """
    logits : [B,1,H,W] (没有sigmoid)
    targets: [B,1,H,W] (0/1)
    return : [B] 每张图一个 IoU
    """
    # target: [B,H,W] or [B,1,H,W]
    if target.dim() == 3:
        target = target.unsqueeze(1)
    elif target.dim() == 4:
        # 常见就是 [B,1,H,W]，直接保留
        # 如果你数据是 [B,H,W,1]，也能兜底
        if target.shape[1] != 1 and target.shape[-1] == 1:
            target = target.permute(0, 3, 1, 2).contiguous()     
    target = (target > 0).float()

    prob = torch.sigmoid(output)
    pred = (prob > thr).float()

    inter = (pred * target).sum(dim=(1,2,3))                       # [B]
    union = ((pred + target) > 0).float().sum(dim=(1,2,3))         # [B]
    iou = (inter + eps) / (union + eps)                            
    return iou


@torch.no_grad()
def per_sample_f1_from_logits(output, target, thr=0.5, eps=1e-8):
    """
    logits : [B,1,H,W] (没有 sigmoid)
    targets: [B,1,H,W] (0/1)
    return : [B] 每张图一个 F1 score
    """
    if target.dim() == 3:
        target = target.unsqueeze(1)
    elif target.dim() == 4:
        if target.shape[1] != 1 and target.shape[-1] == 1:
            target = target.permute(0, 3, 1, 2).contiguous()
    else:
        raise ValueError("Unknown target dimension")

    target = (target > 0).float()
    pred = (torch.sigmoid(output) > thr).float()

    tp = (pred * target).sum(dim=(1, 2, 3))
    fp = (pred * (1.0 - target)).sum(dim=(1, 2, 3))
    fn = ((1.0 - pred) * target).sum(dim=(1, 2, 3))
    return (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)

# 返归一化
def denormalize_image(img_tensor, mean, std):
    """
    img_tensor: [B,C,H,W]
    """
    mean = torch.tensor(mean, device=img_tensor.device).view(1, -1, 1, 1)
    std = torch.tensor(std, device=img_tensor.device).view(1, -1, 1, 1)
    return img_tensor * std + mean


# 复杂度计算
def compute_image_bg_complexity_F3(img_tensor, eps=1e-12, use_rgb2gray=True):
    """
    根据公式(3)计算整幅红外图像 / 场景复杂度（像素级）

        F3(S) = - sum_{s=0}^{255} (s - s_bar)^2 * p_s * log(p_s)

    参数:
        img_tensor: torch.Tensor
            [B, C, H, W] 或 [B, H, W]
            可为:
              - ToTensor()后的[0,1]浮点图
              - [0,255]范围的图像
        eps: float
            防止 log(0)
        use_rgb2gray: bool
            若输入为3通道，是否转为灰度图:
              - True: 使用 RGB -> Gray
              - False: 直接取第1通道

    返回:
        complexities: torch.Tensor
            shape [B]，每张图一个复杂度值
    """

    # 统一成 [B, C, H, W]
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(1)

    B, C, H, W = img_tensor.shape
    device = img_tensor.device
    complexities = []

    for b in range(B):
        # 1) 转灰度
        if C == 1:
            gray = img_tensor[b, 0]
        elif C == 3:
            if use_rgb2gray:
                gray = (
                    0.299 * img_tensor[b, 0] +
                    0.587 * img_tensor[b, 1] +
                    0.114 * img_tensor[b, 2]
                )
            else:
                gray = img_tensor[b, 0]
        else:
            gray = img_tensor[b, 0]

        # 2) 拉平成像素序列
        pixels = gray.reshape(-1)

        if pixels.numel() == 0:
            complexities.append(torch.tensor(0.0, device=device))
            continue

        # 3) 映射到灰度级 [0,255]
        # 若经过 ToTensor()，通常值域在 [0,1]
        if pixels.min() >= 0.0 and pixels.max() <= 1.0 + 1e-6:
            pixels = torch.round(pixels * 255.0)
        else:
            pixels = torch.round(pixels)

        pixels = torch.clamp(pixels, 0, 255).long()

        # 4) 统计灰度概率 p_s
        hist = torch.bincount(pixels, minlength=256).float()   # [256]
        p = hist / (hist.sum() + eps)

        # 5) 计算灰度均值 s_bar
        s = torch.arange(256, device=device, dtype=torch.float32)
        s_bar = torch.sum(s * p)

        # 6) 按公式(3)计算 F3
        valid = p > 0
        p_valid = p[valid]
        s_valid = s[valid]

        F3 = -torch.sum((s_valid - s_bar) ** 2 * p_valid * torch.log(p_valid + eps))
        complexities.append(F3)

    return torch.stack(complexities)


# 对单个 epoch 的复杂度值进行排序、分等级
def split_complexity_into_four_levels(epoch_values, n_levels=4):
    """
    对单个 epoch 的复杂度值进行：排序 -> 等分成 n_levels 份（等频分箱）
    输入:
        epoch_values: list[float], 本 epoch 每张图一个图像级复杂度值 F3
    返回:
        labels: np.ndarray shape [N], 每个样本的等级(0~3)，与 epoch_values 原顺序对齐
        level_info: list[dict], 每个等级的范围与数量
        cutoffs: list[float|None], 每档上界（便于写论文/日志）
    """
    names = ["简单背景", "中等复杂背景", "复杂背景", "极端复杂背景"]
    values = np.asarray(epoch_values, dtype=np.float32)
    N = len(values)
    labels = np.full(N, -1, dtype=np.int64)
    if N == 0:
        level_info = [{"level": i, "name": names[i], "count": 0, "min": None, "max": None} for i in range(n_levels)]
        return labels, level_info, [None] * n_levels

    sorted_idx = np.argsort(values)                       # 从小到大排序的索引
    splits = np.array_split(sorted_idx, n_levels)         # 等分成 4 份（尽量均匀）

    level_info = []
    cutoffs = []
    for level, idxs in enumerate(splits):
        if len(idxs) == 0:
            level_info.append({"level": level, "name": names[level], "count": 0, "min": None, "max": None})
            cutoffs.append(None)
            continue
        labels[idxs] = level
        v = values[idxs]
        vmin, vmax = float(v.min()), float(v.max())
        level_info.append({
            "level": level,
            "name": names[level],
            "count": int(len(idxs)),
            "min": vmin,
            "max": vmax})
        cutoffs.append(vmax)  # 该档的上界
    return labels, level_info, cutoffs

# 复杂背景检测难易系数
def compute_difficulty_ai(groups, eps=0.01, use="mean"):
    """
    ai = 1/(IoU_i + eps)
    groups: dict {0:[records],1:[...],2:[...],3:[...]} record 至少包含 "iou"
    use: "mean" 或 "median"
    return: list[dict] 每档统计"""
    # IoU_mean 越低 → a 越大，表示该复杂度等级越难检测（符合你“难易系数”的直觉）
    # 0.01 是平滑项，避免 IoU=0 时爆炸。
    stats = []
    for lv in range(4):
        ious = [r["iou"] for r in groups.get(lv, [])]
        if len(ious) == 0:
            iou_rep = 0.0
        else:
            if use == "median":
                iou_rep = float(np.median(ious))
            else:
                iou_rep = float(np.mean(ious))

        a = 1.0 / (iou_rep + eps)
        stats.append({
            "i": lv,          # 1..4
            "level": lv,          # 0..3
            "count": len(ious),
            "IoU": iou_rep,       # 代表该档的 IoU_i
            "a": a
        })
    return stats


def compute_difficulty_af1(groups, eps=0.01, use="mean"):
    """
    a_i = 1/(F1_i + eps)
    groups: dict {0:[records],1:[...],2:[...],3:[...]} record 至少包含 "f1"
    """
    stats = []
    for lv in range(4):
        f1s = [r["f1"] for r in groups.get(lv, [])]
        if len(f1s) == 0:
            f1_rep = 0.0
        else:
            if use == "median":
                f1_rep = float(np.median(f1s))
            else:
                f1_rep = float(np.mean(f1s))

        a = 1.0 / (f1_rep + eps)
        stats.append({
            "i": lv,
            "level": lv,
            "count": len(f1s),
            "F1": f1_rep,
            "a": a
        })
    return stats

# 根据Btotal和系数ai来分配每个等级的容量Bi
def allocate_Bi_from_alpha(alpha_by_level, B_total):
    """
    alpha_by_level: dict {level: alpha}
    返回: dict {level: Bi}，保证 sum(Bi)=B_total
    """
    levels = sorted(alpha_by_level.keys())
    alphas = np.array([alpha_by_level[lv] for lv in levels], dtype=np.float64)
    alphas = alphas / (alphas.sum() + 1e-12)

    raw = alphas * B_total
    base = np.floor(raw).astype(int)
    remain = int(B_total - base.sum())

    frac = raw - base
    order = np.argsort(-frac)
    for k in range(remain):
        base[order[k]] += 1

    return {lv: int(b) for lv, b in zip(levels, base)}

def allocate_quota_with_caps(weight_dict, cap_dict, total, min_each=0):
    """
    给若干桶分配总配额 total，考虑：
    1) 权重 weight_dict
    2) 每个桶的最大容量 cap_dict
    3) 可选的每桶最小保底 min_each

    返回:
        alloc: dict {key: quota}
    """
    keys = [k for k in sorted(weight_dict.keys()) if cap_dict.get(k, 0) > 0]
    alloc = {k: 0 for k in keys}

    if total <= 0 or len(keys) == 0:
        return alloc

    # Apply an optional minimum allocation before weighted allocation.
    if min_each > 0:
        if total >= len(keys) * min_each:
            for k in keys:
                give = min(min_each, cap_dict[k])
                alloc[k] += give
        else:
            # total 不够给每个桶都保底时：优先分给权重更高的桶
            order = sorted(keys, key=lambda k: (-float(weight_dict[k]), k))
            used = 0
            for k in order:
                if used >= total:
                    break
                if cap_dict[k] > 0:
                    alloc[k] = 1
                    used += 1
            return alloc

    remain = total - sum(alloc.values())

    while remain > 0:
        active = [k for k in keys if alloc[k] < cap_dict[k]]
        if len(active) == 0:
            break

        w = np.array([max(float(weight_dict[k]), 1e-12) for k in active], dtype=np.float64)
        w = w / (w.sum() + 1e-12)

        raw = w * remain
        floor_add = np.floor(raw).astype(int)

        added = 0
        for idx, k in enumerate(active):
            can_add = cap_dict[k] - alloc[k]
            give = min(int(floor_add[idx]), can_add)
            if give > 0:
                alloc[k] += give
                added += give

        remain -= added
        if remain <= 0:
            break

        frac = raw - np.floor(raw)
        order = sorted(range(len(active)), key=lambda i: (-frac[i], -w[i], active[i]))

        progressed = False
        for i in order:
            if remain <= 0:
                break
            k = active[i]
            if alloc[k] < cap_dict[k]:
                alloc[k] += 1
                remain -= 1
                progressed = True

        if not progressed and added == 0:
            # 最后保险：按权重从高到低一个一个补
            order2 = sorted(active, key=lambda k: (-float(weight_dict[k]), k))
            for k in order2:
                if remain <= 0:
                    break
                if alloc[k] < cap_dict[k]:
                    alloc[k] += 1
                    remain -= 1

    return alloc

# 2）如果某个 level 的样本数不够，把 level 配额重新平衡
def adjust_Bi_by_level_capacity(Bi_dict, level_caps, level_weight_dict=None):
    """
    如果某些 level 的可用样本数 < Bi，则把多余配额重分给其它还有容量的 level

    参数:
        Bi_dict:            {level: target_Bi}
        level_caps:         {level: available_count}
        level_weight_dict:  {level: weight}，用于 deficit 重分配时的优先级
    返回:
        actual_Bi_dict:     {level: adjusted_Bi}
    """
    levels = sorted(Bi_dict.keys())
    if level_weight_dict is None:
        level_weight_dict = {lv: 1.0 for lv in levels}

    actual = {}
    for lv in levels:
        actual[lv] = min(int(Bi_dict[lv]), int(level_caps.get(lv, 0)))

    deficit = int(sum(Bi_dict.values()) - sum(actual.values()))

    while deficit > 0:
        active = [lv for lv in levels if actual[lv] < int(level_caps.get(lv, 0))]
        if len(active) == 0:
            break

        order = sorted(
            active,
            key=lambda lv: (
                -float(level_weight_dict.get(lv, 1.0)),
                -(int(level_caps.get(lv, 0)) - int(actual[lv])),
                lv
            )
        )

        progressed = False
        for lv in order:
            if deficit <= 0:
                break
            if actual[lv] < int(level_caps.get(lv, 0)):
                actual[lv] += 1
                deficit -= 1
                progressed = True

        if not progressed:
            break

    return actual

# 3）建立 (level, domain) 小桶，并计算每个小桶的难度
def build_level_domain_pool(candidates):
    """
    candidates 格式:
    (img, label_old, domain_id, level, iou, comp, img_id)
    返回:
        pool[level][domain] = [samples...]
    """
    pool = defaultdict(lambda: defaultdict(list))
    for s in candidates:
        if not isinstance(s, (list, tuple)) or len(s) < 5:
            continue
        dom = int(s[2])
        lv = int(s[3])
        pool[lv][dom].append(s)
    return pool

def compute_domain_alpha_in_level(pool_level, eps=0.01, use="mean", score_name="IoU"):
    """
    pool_level: {domain: [samples...]}

    返回:
        stats[domain] = {
            "count": ...,
            score_name: ...,
            "a": 1/(score+eps)
        }
    """
    stats = {}
    for dom, samples in pool_level.items():
        scores = [float(s[4]) for s in samples]
        if len(scores) == 0:
            score_rep = 0.0
        else:
            if use == "median":
                score_rep = float(np.median(scores))
            else:
                score_rep = float(np.mean(scores))

        a = 1.0 / (score_rep + eps)
        stats[int(dom)] = {
            "count": len(scores),
            score_name: score_rep,
            "score": score_rep,
            "a": a
        }
    return stats

# 4）核心：先 Bi，再算每个 level 下各 domain 的 B_{i,d}
def allocate_Bid_from_level_domain(
    candidates,
    Bi_dict,
    alpha_by_level=None,
    eps=0.01,
    use="mean",
    min_per_domain=1,
    strategy="difficulty",
    score_name="IoU",):
    """
    在每个 level 内，对不同 domain 分配 B_{i,d}

    参数:
        candidates:     all_candidates
        Bi_dict:        {level: Bi}
        alpha_by_level: {level: alpha_i}，用于 level 容量不足时重分配
        min_per_domain: 每个 level 内每个 domain 的最小保底（若容量允许）
        strategy:
            - "difficulty": 按 domain 难度分配，越难分越多
            - "equal":      level 内各 domain 尽量均分

    返回:
        Bid_dict:       {level: {domain: B_{i,d}}}
        ld_stats:       {level: {domain: {"count", score_name, "a"}}}
        actual_Bi_dict: 若 level 样本不够，会返回调整后的 Bi
    """
    pool = build_level_domain_pool(candidates)

    level_caps = {
        lv: sum(len(v) for v in pool.get(lv, {}).values())
        for lv in Bi_dict.keys()
    }

    actual_Bi_dict = adjust_Bi_by_level_capacity(
        Bi_dict=Bi_dict,
        level_caps=level_caps,
        level_weight_dict=alpha_by_level
    )

    Bid_dict = {}
    ld_stats = {}

    for lv in sorted(actual_Bi_dict.keys()):
        Bi = int(actual_Bi_dict[lv])
        dom_pool = pool.get(lv, {})

        if Bi <= 0 or len(dom_pool) == 0:
            Bid_dict[lv] = {}
            ld_stats[lv] = {}
            continue

        dom_stats = compute_domain_alpha_in_level(
            dom_pool,
            eps=eps,
            use=use,
            score_name=score_name)
        ld_stats[lv] = dom_stats

        cap_dict = {int(dom): len(samples) for dom, samples in dom_pool.items()}

        if strategy == "equal":
            weight_dict = {int(dom): 1.0 for dom in dom_pool.keys()}
        else:
            weight_dict = {
                int(dom): max(float(dom_stats[int(dom)]["a"]), 1e-12)
                for dom in dom_pool.keys()
            }

        Bid_dict[lv] = allocate_quota_with_caps(
            weight_dict=weight_dict,
            cap_dict=cap_dict,
            total=Bi,
            min_each=min_per_domain
        )

    return Bid_dict, ld_stats, actual_Bi_dict

# 5) Mixed replay selection: take both high-score and low-score samples.
def mixed_pick_from_sorted_desc(items, k, hard_ratio=0.5):
    """
    items: 已按性能分数从大到小排好
    k: 要选多少
    hard_ratio: 从低分端选择的比例

    返回:
        selected, leftovers
    """
    n = len(items)
    if k <= 0 or n == 0:
        return [], list(items)

    if k >= n:
        return list(items), []

    hard_ratio = float(max(0.0, min(1.0, hard_ratio)))

    k_hard = int(np.floor(k * hard_ratio))
    k_easy = k - k_hard

    chosen = []
    chosen_set = set()

    # Take from the high-score end first.
    for idx in range(min(k_easy, n)):
        chosen.append(idx)
        chosen_set.add(idx)

    # Then take from the low-score end.
    hard_picked = 0
    for idx in range(n - 1, -1, -1):
        if hard_picked >= k_hard:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            hard_picked += 1

    # 若有重叠导致不足，再从中间补
    if len(chosen) < k:
        for idx in range(n):
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
                if len(chosen) >= k:
                    break

    chosen = sorted(chosen)
    selected = [items[idx] for idx in chosen]
    leftovers = [items[idx] for idx in range(n) if idx not in chosen_set]
    return selected, leftovers

# 6）最终选择：按 (level, domain) 配额进行混合选样
def select_mixed_topk_by_level_domain(candidates, Bid_dict, hard_ratio=0.5):
    """
    candidates: list of tuples
      (img, label_old, domain_id, level, score, comp, img_id)

    Bid_dict: {level: {domain: B_{i,d}}}

    返回:
      selected, leftovers
    """
    pool = build_level_domain_pool(candidates)

    # 每个 (level, domain) 小桶内，按性能分数从高到低排序
    for lv in pool:
        for dom in pool[lv]:
            pool[lv][dom].sort(key=lambda x: x[4], reverse=True)

    selected = []
    leftovers = []

    for lv in sorted(Bid_dict.keys()):
        dom_quota = Bid_dict[lv]
        used_domains = set()

        for dom in sorted(dom_quota.keys()):
            used_domains.add(dom)
            quota = int(dom_quota[dom])
            bucket = pool.get(lv, {}).get(dom, [])

            sel, rest = mixed_pick_from_sorted_desc(
                bucket,
                k=quota,
                hard_ratio=hard_ratio
            )
            selected.extend(sel)
            leftovers.extend(rest)

        # 若这个 level 里有未被 quota 覆盖到的 domain，也把它们放进 leftovers
        for dom in pool.get(lv, {}):
            if dom not in used_domains:
                leftovers.extend(pool[lv][dom])

    return selected, leftovers


# 统计候选列表中各 domain 数量
from collections import Counter
def get_domain_stats_from_candidates(candidates, domain_idx=2):
    """
    candidates: list of tuples
      当前默认格式:
      (img, pseudo, domain_id, level, score, comp, img_id)

    return:
      dict, 例如 {0: 120, 1: 80}
    """
    counter = Counter()
    for s in candidates:
        if not isinstance(s, (list, tuple)):
            continue
        if len(s) <= domain_idx:
            continue
        dom = int(s[domain_idx])
        counter[dom] += 1
    return dict(sorted(counter.items(), key=lambda x: x[0]))

# 复杂度等级统计
def get_level_stats_from_candidates(candidates, level_idx=3):
    counter = Counter()
    for s in candidates:
        if not isinstance(s, (list, tuple)):
            continue
        if len(s) <= level_idx:
            continue
        lv = int(s[level_idx])
        counter[lv] += 1
    return dict(sorted(counter.items(), key=lambda x: x[0]))

def write_candidate_domain_stats_txt(save_path, epoch, old_candidates, new_candidates, all_candidates, final_selected=True):
    """
    保存 old/new/all/final_selected 的 domain 分布统计
    """
    old_domain_stats = get_domain_stats_from_candidates(old_candidates, domain_idx=2)
    new_domain_stats = get_domain_stats_from_candidates(new_candidates, domain_idx=2)
    all_domain_stats = get_domain_stats_from_candidates(all_candidates, domain_idx=2)

    old_level_stats = get_level_stats_from_candidates(old_candidates, level_idx=3)
    new_level_stats = get_level_stats_from_candidates(new_candidates, level_idx=3)
    all_level_stats = get_level_stats_from_candidates(all_candidates, level_idx=3)

    with open(save_path, "w", encoding="utf-8") as f:
        now = datetime.now().strftime("%Y-%m-%d —— %H:%M:%S")
        f.write(f"time:--{now}\n")
        f.write(f"Last Epoch {epoch} candidate statistics\n")

        # old_candidates
        f.write("==== old_candidates domain stats and level stats ====\n")
        f.write(f"total={len(old_candidates)}\n")
        if len(old_domain_stats) == 0:
            f.write("domain stats : empty\n")
        else:
            for dom, cnt in old_domain_stats.items():
                f.write(f"domain stats : domain {dom}: {cnt}\n")
        if len(old_level_stats) == 0:
            f.write("level stats : empty\n")
        else:
            for lv, cnt in old_level_stats.items():
                f.write(f"level stats : level {lv}: {cnt}\n")

        # new_candidates
        f.write("\n==== new_candidates domain stats and level stats ====\n")
        f.write(f"total={len(new_candidates)}\n")
        if len(new_domain_stats) == 0:
            f.write("domain stats : empty\n")
        else:
            for dom, cnt in new_domain_stats.items():
                f.write(f"domain stats : domain {dom}: {cnt}\n")
        if len(new_level_stats) == 0:
            f.write("level stats : empty\n")
        else:
            for lv, cnt in new_level_stats.items():
                f.write(f"level stats : level {lv}: {cnt}\n")

        # all_candidates
        f.write("\n==== all_candidates domain stats and level stats ====\n")
        f.write(f"total={len(all_candidates)}\n")
        if len(all_domain_stats) == 0:
            f.write("domain stats : empty\n")
        else:
            for dom, cnt in all_domain_stats.items():
                f.write(f"domain stats : domain {dom}: {cnt}\n")
        if len(all_level_stats) == 0:
            f.write("level stats : empty\n")
        else:
            for lv, cnt in all_level_stats.items():
                f.write(f"level stats : level {lv}: {cnt}\n")

        # final_selected（可选）
        if final_selected is not None:
            final_domain_stats = get_domain_stats_from_candidates(final_selected, domain_idx=2)
            final_level_stats = get_level_stats_from_candidates(final_selected, level_idx=3)

            f.write("\n==== final_selected domain stats and level stats ====\n")
            f.write(f"total={len(final_selected)}\n")
            if len(final_domain_stats) == 0:
                f.write("domain stats : empty\n")
            else:
                for dom, cnt in final_domain_stats.items():
                    f.write(f"domain stats : domain {dom}: {cnt}\n")
            if len(final_level_stats) == 0:
                f.write("level stats : empty\n")
            else:
                for lv, cnt in final_level_stats.items():
                    f.write(f"level stats : level {lv}: {cnt}\n")


# 存储大小
