import numpy as np
import torch
from skimage import measure


class ROCMetric():
    """Pixel-level ROC-style counts over a sigmoid threshold grid."""

    def __init__(self, nclass, bins):
        super(ROCMetric, self).__init__()
        self.nclass = nclass
        self.bins = bins
        self.tp_arr = np.zeros(self.bins + 1)
        self.pos_arr = np.zeros(self.bins + 1)
        self.fp_arr = np.zeros(self.bins + 1)
        self.neg_arr = np.zeros(self.bins + 1)
        self.class_pos = np.zeros(self.bins + 1)

    def update(self, preds, labels):
        for iBin in range(self.bins + 1):
            score_thresh = (iBin + 0.0) / self.bins
            i_tp, i_pos, i_fp, i_neg, i_class_pos = cal_tp_pos_fp_neg(
                preds, labels, self.nclass, score_thresh)
            self.tp_arr[iBin] += i_tp
            self.pos_arr[iBin] += i_pos
            self.fp_arr[iBin] += i_fp
            self.neg_arr[iBin] += i_neg
            self.class_pos[iBin] += i_class_pos

    def get(self):
        tp_rates = self.tp_arr / (self.pos_arr + 0.001)
        fp_rates = self.fp_arr / (self.neg_arr + 0.001)
        recall = self.tp_arr / (self.pos_arr + 0.001)
        precision = self.tp_arr / (self.class_pos + 0.001)
        return tp_rates, fp_rates, recall, precision

    def reset(self):
        self.tp_arr = np.zeros(self.bins + 1)
        self.pos_arr = np.zeros(self.bins + 1)
        self.fp_arr = np.zeros(self.bins + 1)
        self.neg_arr = np.zeros(self.bins + 1)
        self.class_pos = np.zeros(self.bins + 1)


class PD_FA():
    """Object-level PD/FA curves over a sigmoid probability threshold grid."""

    def __init__(self, nclass, bins):
        super(PD_FA, self).__init__()
        self.nclass = nclass
        self.bins = bins
        self.FA = np.zeros(self.bins + 1)
        self.PD = np.zeros(self.bins + 1)
        self.target = np.zeros(self.bins + 1)
        self.TP_obj = np.zeros(self.bins + 1)
        self.FP_obj = np.zeros(self.bins + 1)
        self.FN_obj = np.zeros(self.bins + 1)
        self.total_pixels = 0.0

    def update(self, preds, labels):
        if len(labels.shape) == 3:
            labels = labels.unsqueeze(1)
        elif len(labels.shape) != 4:
            raise ValueError("Unknown target dimension")

        if len(preds.shape) == 3:
            preds = preds.unsqueeze(1)
        elif len(preds.shape) != 4:
            raise ValueError("Unknown prediction dimension")

        if preds.shape != labels.shape:
            raise AssertionError("Predict and Label Shape Don't Match")

        batch_size = int(preds.shape[0])
        h = int(preds.shape[-2])
        w = int(preds.shape[-1])
        probs = torch.sigmoid(preds).detach().cpu().numpy()
        label_np = (labels.detach().cpu().numpy() > 0).astype(np.uint8)

        for iBin in range(self.bins + 1):
            score_thresh = iBin / self.bins
            pred_np = (probs > score_thresh).astype(np.uint8)

            for b in range(batch_size):
                pred_img = np.squeeze(pred_np[b]).astype(np.uint8)
                label_img = np.squeeze(label_np[b]).astype(np.uint8)

                image = measure.label(pred_img, connectivity=2)
                coord_image = list(measure.regionprops(image))
                label = measure.label(label_img, connectivity=2)
                coord_label = list(measure.regionprops(label))

                self.target[iBin] += len(coord_label)
                matched_pred_indices = set()
                matched_targets = 0

                for label_region in coord_label:
                    centroid_label = np.asarray(label_region.centroid, dtype=np.float32)
                    best_idx = None
                    best_distance = None

                    for pred_idx, pred_region in enumerate(coord_image):
                        if pred_idx in matched_pred_indices:
                            continue
                        centroid_pred = np.asarray(pred_region.centroid, dtype=np.float32)
                        distance = np.linalg.norm(centroid_pred - centroid_label)
                        if distance < 3 and (best_distance is None or distance < best_distance):
                            best_idx = pred_idx
                            best_distance = distance

                    if best_idx is not None:
                        matched_pred_indices.add(best_idx)
                        matched_targets += 1

                unmatched_predicted_pixels = 0.0
                for pred_idx, pred_region in enumerate(coord_image):
                    if pred_idx not in matched_pred_indices:
                        unmatched_predicted_pixels += float(pred_region.area)

                self.FA[iBin] += unmatched_predicted_pixels
                self.PD[iBin] += matched_targets
                self.TP_obj[iBin] += matched_targets
                self.FP_obj[iBin] += len(coord_image) - len(matched_pred_indices)
                self.FN_obj[iBin] += len(coord_label) - matched_targets

        self.total_pixels += batch_size * h * w

    def get(self, img_num=None):
        Final_FA = self.FA / max(self.total_pixels, 1.0)
        Final_PD = self.PD / np.maximum(self.target, 1e-12)
        return Final_FA, Final_PD

    def get_object_metrics(self):
        recall_obj = self.TP_obj / np.maximum(self.TP_obj + self.FN_obj, 1e-12)
        precision_obj = self.TP_obj / np.maximum(self.TP_obj + self.FP_obj, 1e-12)
        denom = recall_obj + precision_obj
        f1_obj = np.where(
            denom > 0,
            2.0 * recall_obj * precision_obj / np.maximum(denom, 1e-12),
            0.0,
        )
        return recall_obj, precision_obj, f1_obj

    def reset(self):
        self.FA = np.zeros(self.bins + 1)
        self.PD = np.zeros(self.bins + 1)
        self.target = np.zeros(self.bins + 1)
        self.TP_obj = np.zeros(self.bins + 1)
        self.FP_obj = np.zeros(self.bins + 1)
        self.FN_obj = np.zeros(self.bins + 1)
        self.total_pixels = 0.0


class mIoU():
    def __init__(self, nclass):
        super(mIoU, self).__init__()
        self.nclass = nclass
        self.reset()

    def update(self, preds, labels):
        correct, labeled = batch_pix_accuracy(preds, labels)
        inter, union = batch_intersection_union(preds, labels, self.nclass)
        self.total_correct += correct
        self.total_label += labeled
        self.total_inter += inter
        self.total_union += union

    def get(self):
        pixAcc = 1.0 * self.total_correct / (np.spacing(1) + self.total_label)
        IoU = 1.0 * self.total_inter / (np.spacing(1) + self.total_union)
        mIoU = IoU.mean()
        return pixAcc, mIoU

    def reset(self):
        self.total_inter = 0
        self.total_union = 0
        self.total_correct = 0
        self.total_label = 0


def cal_tp_pos_fp_neg(output, target, nclass, score_thresh):
    predict = (torch.sigmoid(output) > score_thresh).float()

    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")

    intersection = predict * ((predict == target).float())

    tp = intersection.sum()
    fp = (predict * ((predict != target).float())).sum()
    tn = ((1 - predict) * ((predict == target).float())).sum()
    fn = (((predict != target).float()) * (1 - predict)).sum()
    pos = tp + fn
    neg = fp + tn
    class_pos = tp + fp

    return tp, pos, fp, neg, class_pos


def batch_pix_accuracy(output, target):
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")

    assert output.shape == target.shape, "Predict and Label Shape Don't Match"
    predict = (output > 0).float()
    pixel_labeled = (target > 0).float().sum()
    pixel_correct = (((predict == target).float()) * ((target > 0)).float()).sum()

    assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
    return pixel_correct, pixel_labeled


def batch_intersection_union(output, target, nclass):
    mini = 1
    maxi = 1
    nbins = 1
    predict = (output > 0).float()
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")
    intersection = predict * ((predict == target).float())

    area_inter, _ = np.histogram(intersection.cpu(), bins=nbins, range=(mini, maxi))
    area_pred, _ = np.histogram(predict.cpu(), bins=nbins, range=(mini, maxi))
    area_lab, _ = np.histogram(target.cpu(), bins=nbins, range=(mini, maxi))
    area_union = area_pred + area_lab - area_inter

    assert (area_inter <= area_union).all(), \
        "Error: Intersection area should be smaller than Union area"
    return area_inter, area_union
