import  torch
# 原来的
# def SoftIoULoss( pred, target):
#         # Old One
#         pred = torch.sigmoid(pred)
#         smooth = 1

#         # print("pred.shape: ", pred.shape)
#         # print("target.shape: ", target.shape)

#         intersection = pred * target
#         loss = (intersection.sum() + smooth) / (pred.sum() + target.sum() -intersection.sum() + smooth)

#         # loss = (intersection.sum(axis=(1, 2, 3)) + smooth) / \
#         #        (pred.sum(axis=(1, 2, 3)) + target.sum(axis=(1, 2, 3))
#         #         - intersection.sum(axis=(1, 2, 3)) + smooth)

#         loss = 1 - loss.mean()
#         # loss = (1 - loss).mean()

#         return loss

# 改进后的loss函数，针对全空 mask 样本不计算 IoU，避免 IoU loss 强行把模型推向全背景。
def SoftIoULoss(logits, target, smooth=1.0):
    """
    以前写法是全 batch 一起算
    只对含前景的样本计算 SoftIoU。
    对全空 mask 样本不计算 IoU, 避免 IoU loss 强行把模型推向全背景。
    logits: [B, 1, H, W]
    target: [B, 1, H, W]
    Space 这种 1024 大图、小目标、空 patch 多的情况下，原版 SoftIoU 训练久了很容易把模型推成全背景。你 300 轮后 logit 全是 -20 左右，就是这种现象。
    """
    prob = torch.sigmoid(logits)
    target = target.float()

    dims = (1, 2, 3)
    target_sum = target.sum(dim=dims)
    has_fg = target_sum > 0

    # 当前 batch 全是空 mask，则返回 0 loss，但保留计算图
    if not has_fg.any():
        return logits.sum() * 0.0

    prob_fg = prob[has_fg]
    target_fg = target[has_fg]

    intersection = (prob_fg * target_fg).sum(dim=dims)
    union = prob_fg.sum(dim=dims) + target_fg.sum(dim=dims) - intersection

    iou = (intersection + smooth) / (union + smooth)
    loss = 1.0 - iou.mean()

    return loss


# def SoftIoULoss(logits, target, smooth=1.0, empty_weight=0.02):
#     """
#     仍然只用 SoftIoU。

#     含前景样本：算前景 SoftIoU。
#     空标签样本：算背景 SoftIoU，但权重很小，用来压制误检。
#     """
#     prob = torch.sigmoid(logits)
#     target = target.float()

#     dims = (1, 2, 3)
#     target_sum = target.sum(dim=dims)
#     has_fg = target_sum > 0
#     is_empty = ~has_fg

#     loss = logits.sum() * 0.0

#     if has_fg.any():
#         prob_fg = prob[has_fg]
#         target_fg = target[has_fg]

#         inter = (prob_fg * target_fg).sum(dim=dims)
#         union = prob_fg.sum(dim=dims) + target_fg.sum(dim=dims) - inter

#         iou = (inter + smooth) / (union + smooth)
#         loss = loss + (1.0 - iou.mean())

#     if is_empty.any() and empty_weight > 0:
#         prob_bg = 1.0 - prob[is_empty]
#         target_bg = 1.0 - target[is_empty]

#         inter_bg = (prob_bg * target_bg).sum(dim=dims)
#         union_bg = prob_bg.sum(dim=dims) + target_bg.sum(dim=dims) - inter_bg

#         iou_bg = (inter_bg + smooth) / (union_bg + smooth)
#         loss = loss + empty_weight * (1.0 - iou_bg.mean())

#     return loss
