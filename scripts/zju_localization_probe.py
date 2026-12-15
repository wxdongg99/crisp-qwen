"""Train a fixed-budget segmentation probe. No scoring of intermediate checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score
from unet_utils.au_pro_util import calculate_au_pro
from unet_utils.loss import FocalLoss
from unet_utils.model_unet import DiscriminativeSubNetwork


PRIMARY = ("real", "ldm", "qwen", "lora", "tokens", "mix")
PROTOCOLS = {
    "gate": "gate",
    "real_ldm": "supplement",
    "real_lora": "supplement",
    "local_ldm": "blend",
    "local_lora": "blend",
    "size_gate": "size",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb(path):
    with Image.open(path) as im:
        assert im.size == (256, 256)
        return np.asarray(im.convert("RGB"))


def mask(path):
    return np.asarray(Image.open(path).convert("L")) > 0


def pixel_hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def local_edit(generated, base, region):
    # A smooth margin avoids pasting a binary mask edge into the training image.
    distance = distance_transform_edt(~region)
    weight = (0.5 + 0.5 * np.cos(np.pi * np.minimum(distance / 8.0, 1.0)))[..., None]
    return np.rint(generated * weight + base * (1 - weight)).astype(np.uint8)


def training_data(root, mode):
    d = root / "probe"
    support = json.loads((d / "manifest.json").read_text())
    assert len(support) == 24
    material, clean, labels, records = [], [], [], []
    sources = {"ldm": "ldm_control", "qwen": "qwen_control", "lora": "qwen_control", "tokens": "ti_control"}
    for idx, r in enumerate(support):
        key = r["key"]
        assert key[-3:] in ("001", "002", "003", "004", "005", "006") and r["split"] == "support"
        m = mask(d / f"pairs/{key}/mask.png")
        b = rgb(d / f"pairs/{key}/base.png")
        assert pixel_hash(b) == r["base_sha256"] and pixel_hash(m) == r["mask_sha256"]
        for rep, seed in enumerate([42, 43]):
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


def test_data(root):
    anomalous = [
        r for r in json.loads((root / "data/manifest.json").read_text()) if r["split"] == "holdout"
    ]
    normal = json.loads((root / "probe/test_normal.json").read_text())
    assert len(anomalous) == len(normal) == 36
    imgs = []
    gt = []
    classes = []
    for r in anomalous:
        d = root / "data/pairs" / r["key"]
        image = rgb(d / "target.png")
        m = mask(d / "mask.png")
        assert r["rgb_sha256"] == pixel_hash(image) and r["mask_sha256"] == pixel_hash(m)
        imgs.append(image)
        gt.append(m)
        classes.append(r["label"])
    for r in normal:
        image = rgb(root / "probe/test_normal" / (r["base_id"] + ".png"))
        assert r["base_sha256"] == pixel_hash(image) and r["origin"] == "normal/test"
        imgs.append(image)
        gt.append(np.zeros((256, 256), bool))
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
    model.eval()
    test = tensor(images)
    probs = torch.cat([model(x).softmax(dim=1)[:, 1:] for x in test.split(4)])
    image_pred = nn.functional.avg_pool2d(probs, 21, stride=1, padding=10).amax((1, 2, 3)).cpu().numpy()
    scores = probs[:, 0].cpu().numpy()
    assert np.isfinite(scores).all()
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


def run(root, mode, seed):
    out = root / "probe/results" / mode / str(seed)
    if (out / "result.json").is_file():
        raise FileExistsError(out)
    pos, neg, labels, records = training_data(root, mode)
    images, gt, classes = test_data(root)
    test_sha = {pixel_hash(x) for x in images}
    assert len(test_sha) == 72 and all(
        r["image_sha"] not in test_sha and r["base_sha"] not in test_sha for r in records
    )
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64).cuda()
    model.apply(init)
    start_hash = pixel_hash(next(model.parameters()).detach().cpu().numpy())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(optimizer, [16, 18], gamma=0.2)
    focal = FocalLoss()
    x = tensor(pos + neg)
    y = torch.from_numpy(np.stack(labels + [np.zeros_like(m) for m in labels])).float().unsqueeze(1).cuda()
    start = time.monotonic()
    orders = []
    losses = []
    for epoch in range(20):
        order = list(range(48))
        rng.shuffle(order)
        orders.append(order)
        for j in range(0, 48, 4):
            ids = order[j : j + 4]
            ids = ids + [idx + 48 for idx in ids]
            optimizer.zero_grad(set_to_none=True)
            loss = focal(model(x[ids]).softmax(1), y[ids])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        sched.step()
        if epoch in (0, 9, 19):
            print(mode, seed, epoch + 1, len(losses), float(losses[-1]), flush=True)
    train_loss = torch.stack(losses).cpu().tolist()
    assert len(train_loss) == 240 and np.isfinite(train_loss).all()
    torch.save(model.state_dict(), out / "final.pt")
    metrics = evaluate(model, images, gt, classes, out)
    summary = dict(
        mode=mode,
        seed=seed,
        steps=len(train_loss),
        init=start_hash,
        schedule_sha=pixel_hash(np.array(orders)),
        seconds=time.monotonic() - start,
        loss=train_loss,
        records=records,
        checkpoint_sha=sha(out / "final.pt"),
        prediction_sha=sha(out / "scores.npy"),
        protocol_sha=sha(root / "probe/protocol.json"),
        test_sha=sorted(test_sha),
        metrics=metrics,
    )
    if mode in PROTOCOLS:
        kind = PROTOCOLS[mode] + "_protocol"
        summary[kind + "_sha"] = sha(root / "probe" / (kind + ".json"))
    (out / "result.json").write_text(json.dumps(summary, indent=2))
    print("DONE", mode, seed, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("modes", nargs="+", choices=[*PRIMARY, *PROTOCOLS])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 7, 42])
    args = p.parse_args()
    for mode in args.modes:
        for seed in args.seeds:
            run(args.root, mode, seed)
