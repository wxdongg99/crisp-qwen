"""Train a fixed-budget segmentation probe. No scoring of intermediate checkpoints."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from zju_common import digest as sha
from zju_common import hash_bytes as pixel_hash
from zju_common import read, require
from zju_loc_data import PRIMARY, PROTOCOLS, check_test, evaluate, init
from zju_loc_data import mask as mask
from zju_loc_data import rgb as rgb
from zju_loc_data import tensor, test_data, training_data
from zju_protocol import detector_plan

__all__ = ["run", "init", "rgb", "mask", "tensor", "evaluate", "training_data", "test_data"]


def run(root, mode, seed):
    from unet_utils.loss import FocalLoss
    from unet_utils.model_unet import DiscriminativeSubNetwork

    out = root / "probe/results" / mode / str(seed)
    if (out / "result.json").is_file():
        raise FileExistsError(out)
    pos, neg, labels, records = training_data(root, mode)
    images, gt, classes = test_data(root)
    test_sha = {pixel_hash(x) for x in images}
    check_test([pixel_hash(x) for x in images], gt)
    plan = detector_plan(read(root / "probe/protocol.json"), len(pos))
    half = plan["positives_per_batch"]
    require(
        all(r["image_sha"] not in test_sha and r["base_sha"] not in test_sha for r in records),
        "Test pixels found in training",
    )
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64).cuda()
    model.apply(init)
    start_hash = pixel_hash(next(model.parameters()).detach().cpu().numpy())
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    sched = torch.optim.lr_scheduler.MultiStepLR(optimizer, plan["lr_milestones"], gamma=plan["gamma"])
    focal = FocalLoss()
    x = tensor(pos + neg)
    y = (
        torch.from_numpy(np.stack(labels + [np.zeros_like(m) for m in labels]))
        .float()
        .unsqueeze(1)
        .cuda()
    )
    start = time.monotonic()
    orders = []
    losses = []
    for epoch in range(plan["epochs"]):
        order = list(range(len(pos)))
        rng.shuffle(order)
        orders.append(order)
        for j in range(0, len(pos), half):
            ids = order[j : j + half]
            ids = ids + [idx + len(pos) for idx in ids]
            optimizer.zero_grad(set_to_none=True)
            loss = focal(model(x[ids]).softmax(1), y[ids])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        sched.step()
        if epoch in (0, plan["epochs"] // 2 - 1, plan["epochs"] - 1):
            print(mode, seed, epoch + 1, len(losses), float(losses[-1]), flush=True)
    train_loss = torch.stack(losses).cpu().tolist()
    require(
        len(train_loss) == plan["steps"] and np.isfinite(train_loss).all(),
        "Missing or nonfinite training losses",
    )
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("modes", nargs="+", choices=[*PRIMARY, *PROTOCOLS])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 7, 42])
    args = p.parse_args()
    for mode in args.modes:
        for seed in args.seeds:
            run(args.root, mode, seed)
