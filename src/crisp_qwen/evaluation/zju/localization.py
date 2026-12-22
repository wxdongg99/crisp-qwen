"""Shared detector cohorts, initialization and evaluation utilities."""

import json
from collections import Counter

import numpy as np
import torch
from PIL import Image
from torch import nn

from crisp_qwen.core.hashing import digest as sha
from crisp_qwen.core.hashing import hash_bytes as pixel_hash
from crisp_qwen.core.metrics import pixel_ap
from crisp_qwen.core.io import require
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT, TRAIN, VALIDATION
from crisp_qwen.core.geometry import IMAGE_SIZE, SIZE
from crisp_qwen.data.spec import REAL_IDS, SPLITS
from crisp_qwen.data.zju.protocol import RENDER_SEEDS, SMALL_AREA

PRIMARY = ("real", "ldm", "qwen", "lora", "tokens", "mix")
PROTOCOLS = {
    "gate": "gate",
    "real_ldm": "supplement",
    "real_lora": "supplement",
    "local_ldm": "blend",
    "local_lora": "blend",
    "size_gate": "size",
}


def rgb(path):
    with Image.open(path) as im:
        require(im.size == IMAGE_SIZE, "Wrong localization image dimensions")
        return np.asarray(im.convert("RGB"))


def mask(path):
    return np.asarray(Image.open(path).convert("L")) > 0


def local_edit(generated, base, region):
    from scipy.ndimage import distance_transform_edt

    # A smooth margin avoids pasting a binary mask edge into the training image.
    distance = distance_transform_edt(~region)
    weight = (0.5 + 0.5 * np.cos(np.pi * np.minimum(distance / 8.0, 1.0)))[..., None]
    return np.rint(generated * weight + base * (1 - weight)).astype(np.uint8)


def training_data(root, mode):
    d = root / "probe"
    support = json.loads((d / "manifest.json").read_text())
    require(len(support) == TRAIN, "Incomplete support cohort")
    material, clean, labels, records = [], [], [], []
    sources = {
        "ldm": "ldm_control",
        "qwen": "qwen_control",
        "lora": "qwen_control",
        "tokens": "ti_control",
    }
    for idx, r in enumerate(support):
        key = r["key"]
        require(
            REAL_IDS[key] == "train" and r["split"] == "support", "Support must come from training IDs"
        )
        m = mask(d / f"pairs/{key}/mask.png")
        b = rgb(d / f"pairs/{key}/base.png")
        require(
            pixel_hash(b) == r["base_sha256"] and pixel_hash(m) == r["mask_sha256"],
            "Changed support pixels or mask",
        )
        for rep, seed in enumerate(RENDER_SEEDS):
            source = mode if mode != "mix" else (("ldm", "lora")[(idx + rep) % 2])
            if mode == "size_gate":
                source = "ldm" if m.mean() > 0.2 else "lora"
            if mode == "gate":
                source = "ldm" if (b.mean(2) < 12).mean() >= 0.5 else "lora"
            if mode in ("real_ldm", "real_lora"):
                source = "real" if (idx + rep) % 2 == 0 else mode[5:]
            if mode in ("local_ldm", "local_lora"):
                source = mode[6:]
            path = (
                root / f"data/pairs/{key}/target.png"
                if source == "real"
                else d / sources[source] / source / str(seed) / (key + ".png")
            )
            mat = rgb(path)
            if mode in ("local_ldm", "local_lora"):
                mat = local_edit(mat, b, m)
            material.append(mat)
            clean.append(b)
            labels.append(m)
            records.append(
                dict(
                    key=key,
                    source=source,
                    render_seed=seed if source != "real" else None,
                    file_sha256=sha(path),
                    image_sha=pixel_hash(mat),
                    base_sha=pixel_hash(b),
                    label_sha=pixel_hash(m),
                )
            )
    return material, clean, labels, records


def test_data(root, *, include_validation=False):
    # Preserve old holdout order for exact replay. Append the generator validation slice before negatives.
    rows = json.loads((root / "data/manifest.json").read_text())
    require(
        len(rows) == len(REAL_IDS) and {r["key"]: r["split"] for r in rows} == REAL_IDS,
        "Changed real split",
    )
    splits = ("holdout", "val") if include_validation else ("holdout",)
    anomalous = [r for split in splits for r in rows if r["split"] == split]
    normal = json.loads((root / "probe/test_normal.json").read_text())
    for group, per_class in (
        (anomalous, sum(len(SPLITS[k]) for k in splits)),
        (normal, len(SPLITS["holdout"])),
    ):
        require(
            Counter(r["label"] for r in group) == {label: per_class for label in CLASSES},
            "Unbalanced test labels",
        )
    require(all(r["key"].startswith(r["label"] + "_") for r in anomalous), "Wrong defect class")
    imgs = []
    gt = []
    classes = []
    for r in anomalous:
        d = root / "data/pairs" / r["key"]
        image = rgb(d / "target.png")
        m = mask(d / "mask.png")
        require(
            r["rgb_sha256"] == pixel_hash(image) and r["mask_sha256"] == pixel_hash(m),
            "Changed held-out pixels or mask",
        )
        imgs.append(image)
        gt.append(m)
        classes.append(r["label"])
    for r in normal:
        image = rgb(root / "probe/test_normal" / (r["base_id"] + ".png"))
        require(
            r["base_sha256"] == pixel_hash(image) and r["origin"] == "normal/test",
            "Wrong normal test source or pixels",
        )
        imgs.append(image)
        gt.append(np.zeros(IMAGE_SIZE, bool))
        classes.append(r["label"])
    return imgs, np.stack(gt), np.array(classes)


def init(module):
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, 0, 0.02)
    if isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)


def tensor(imgs):
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous().cuda().float() / 255.0


@torch.no_grad()
def evaluate(model, images, gt, classes, out):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from unet_utils.au_pro_util import calculate_au_pro

    model.eval()
    test = tensor(images)
    probs = torch.cat([model(x).softmax(dim=1)[:, 1:] for x in test.split(4)])
    image_pred = nn.functional.avg_pool2d(probs, 21, stride=1, padding=10).amax((1, 2, 3)).cpu().numpy()
    scores = probs[:, 0].cpu().numpy()
    require(np.isfinite(scores).all(), "Nonfinite localization scores")
    np.save(out / "scores.npy", scores)
    y = gt.ravel()
    s = scores.ravel()
    f1 = []
    for threshold in np.arange(0.0, 1.001, 0.05):
        pred = s > threshold
        f1.append(float(2 * (pred & y).sum() / max(1, pred.sum() + y.sum())))
    return dict(
        auroc_p=float(roc_auc_score(y, s)),
        ap_p=float(average_precision_score(y, s)),
        f1_p=max(f1),
        pro=float(calculate_au_pro(list(gt), list(scores))[0]),
        auroc_i=float(roc_auc_score(gt.any((1, 2)), image_pred)),
        class_ap={
            c: float(average_precision_score(gt[classes == c].ravel(), scores[classes == c].ravel()))
            for c in sorted(set(classes))
        },
    )


def area_ap(gt, scores):
    """Pool by defect area. The same normal images are negatives in both groups."""
    area = gt.mean((1, 2))
    normals = area == 0
    small = (area > 0) & (area <= SMALL_AREA)
    large = area > SMALL_AREA
    require(gt.shape == scores.shape and normals.any(), "Invalid area evaluation inputs")
    return {
        name: pixel_ap(gt[ids | normals], scores[ids | normals]) if ids.any() else None
        for name, ids in (("small_ap", small), ("large_ap", large))
    }


def check_test(hashes, gt, *, include_validation=False):
    positives = HOLDOUT + (VALIDATION if include_validation else 0)
    require(
        len(hashes) == len(set(hashes)) == positives + HOLDOUT
        and gt.shape == (len(hashes), SIZE, SIZE)
        and gt[:positives].any((1, 2)).all()
        and not gt[positives:].any(),
        "Invalid localization cohort",
    )
