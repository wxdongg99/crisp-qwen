"""Native test metrics via exact tied ranks, with independent sklearn/CRISP replay."""

import numpy as np
import torch
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, roc_auc_score
from unet_utils.au_pro_util import calculate_au_pro, trapezoid
from crisp_qwen.core.io import require


class Metrics:
    def __init__(self, gt, truth, device="cuda"):
        self.gt, self.truth = gt, truth
        self.pos = torch.from_numpy(np.flatnonzero(gt.astype(np.uint8).ravel())).to(device)
        self.neg = torch.from_numpy(np.flatnonzero(gt.astype(np.uint8).ravel() == 0)).to(device)
        self.outside = torch.from_numpy(np.flatnonzero(gt.ravel() == 0)).to(device)
        self.same = len(self.neg) == len(self.outside)
        parts = []
        for i, mask in enumerate(gt):
            index, n = label(mask, structure=np.ones((3, 3), int))
            parts.extend(i * mask.size + np.flatnonzero(index.ravel() == j) for j in range(1, n + 1))
        self.spans = np.cumsum([len(v) for v in parts])[:-1]
        self.ids = torch.from_numpy(np.concatenate(parts)).to(device)
        count = len(self.outside)
        self.indices = np.linspace(0, count - 1, num=100, dtype=int)
        self.thresholds = torch.from_numpy(self.indices).to(device)
        self.fpr = np.r_[1.0, 1.0 - (self.indices + 1) / count][::-1]
        self.limit = 0.3

    def images(self, pred):
        return (
            torch.nn.functional.avg_pool2d(pred[:, None], 21, stride=1, padding=10)
            .amax((1, 2, 3))
            .cpu()
            .numpy()
        )

    def compute(self, pred):
        x = pred.flatten()
        positives = torch.sort(x[self.pos]).values
        negatives = torch.sort(x[self.neg]).values
        tn = torch.searchsorted(negatives, positives)
        tied = torch.searchsorted(negatives, positives, right=True) - tn
        auc = (tn.double() + 0.5 * tied).mean() / len(negatives)
        tp = len(positives) - torch.searchsorted(positives, positives)
        ap = (tp.double() / (tp + len(negatives) - tn)).mean()
        full = negatives if self.same else torch.sort(x[self.outside]).values
        thresholds = full[self.thresholds].cpu().numpy()
        components = np.split(x[self.ids].cpu().numpy(), self.spans)
        pro = np.zeros_like(thresholds, dtype=np.float64)
        for part in components:
            pro += 1.0 - np.searchsorted(np.sort(part), thresholds, side="right") / len(part)
        curve = np.r_[1.0, pro / len(components)][::-1]
        value = trapezoid(self.fpr, curve, x_max=self.limit) / self.limit
        scores = self.images(pred)
        return dict(
            auroc_i=float(roc_auc_score(self.truth, scores)),
            ap_i=float(average_precision_score(self.truth, scores)),
            auroc_p=float(auc),
            ap_p=float(ap),
            pro=float(value),
        )

    def verify(self, pred, actual):
        p = pred.cpu().numpy()
        y = self.gt.flatten().astype(np.uint8)
        image = self.images(pred)
        ref = dict(
            auroc_i=roc_auc_score(self.truth, image),
            ap_i=average_precision_score(self.truth, image),
            auroc_p=roc_auc_score(y, p.ravel()),
            ap_p=average_precision_score(y, p.ravel()),
            pro=calculate_au_pro(list(self.gt), list(p))[0],
        )
        delta = float(max(abs(v - actual[k]) for k, v in ref.items()))
        require(delta < 1e-10, ("metric mismatch", delta, ref, actual))
        print("reference metric max error", delta, flush=True)
