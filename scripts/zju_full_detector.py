"""Run a fixed final-epoch localization probe on a complete CFG bank."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from zju_full_bank import read, require, SCALES
from zju_maskbank import digest


def deterministic():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _Resize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kernel):
        ctx.save_for_backward(kernel)
        return torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)

    @staticmethod
    def backward(ctx, grad):
        # If Y = W X W^T then dX = W^T dY W. This avoids unordered CUDA
        # scatter-adds and preserves the stock align_corners=True geometry.
        (w,) = ctx.saved_tensors
        return w.T @ (grad @ w), None


class AlignedUpsample(torch.nn.Module):
    """CRISP 2x square bilinear interpolation with a deterministic separable backward."""

    def __init__(self, side):
        super().__init__()
        # Apply the 1D interpolator to a basis to obtain its exact coordinate weights.
        w = torch.nn.functional.interpolate(
            torch.eye(side).unsqueeze(0), size=2 * side, mode="linear", align_corners=True
        )[0].T.contiguous()
        self.register_buffer("kernel", w, persistent=False)

    def forward(self, x):
        n = self.kernel.size(1)
        if x.shape[-2:] != (n, n) or x.dtype != self.kernel.dtype:
            raise ValueError("Expected square FP32 activations from the 256px CRISP decoder")
        return _Resize.apply(x, self.kernel)


def prepare_decoder(net):
    for side, name in zip((8, 16, 32, 64, 128), ("up_b", "up1", "up2", "up3", "up4")):
        layers = getattr(net.decoder_segment, name)
        original = layers[0]
        require(
            isinstance(original, torch.nn.Upsample)
            and original.mode == "bilinear"
            and original.align_corners
            and original.scale_factor == 2.0,
            name,
        )
        layers[0] = AlignedUpsample(side).to(next(net.parameters()).device)


def make_schedule(n, epochs, seed):
    """A full permutation of positive IDs for each epoch, matched across guidance scales."""
    if n % 4:
        raise ValueError("Need four positives per batch")
    rng = random.Random(seed)
    orders = []
    for _ in range(epochs):
        ids = list(range(n))
        rng.shuffle(ids)
        orders.append(ids)
    return np.asarray(orders, dtype=np.int64).reshape(epochs, n // 4, 4)


def gpu_focal(logits, labels):
    """CRISP's binary FocalLoss defaults, with one-hot construction on the logits' device."""
    probs = logits.softmax(1).permute(0, 2, 3, 1).reshape(-1, 2)
    binary = labels.reshape(-1).bool()
    onehot = torch.stack((~binary, binary), dim=1).float().clamp_(1.0e-5, 1.0 - 1.0e-5)
    pt = (onehot * probs).sum(1) + 1.0e-5
    return (-(1.0 - pt).pow(2) * pt.log()).mean()


def check_loss(device):
    from unet_utils.loss import FocalLoss

    rng = torch.Generator().manual_seed(2026)
    logits = torch.randn(8, 2, 64, 64, generator=rng).to(device).requires_grad_()
    target = torch.randint(2, (8, 1, 64, 64), generator=rng).to(device)
    fast = gpu_focal(logits, target)
    ref = FocalLoss()(logits.softmax(1), target.float())
    g, h = (torch.autograd.grad(loss, logits)[0] for loss in (fast, ref))
    torch.testing.assert_close(fast, ref, atol=1.0e-7, rtol=1.0e-6)
    torch.testing.assert_close(g, h, atol=1.0e-8, rtol=1.0e-6)
    return dict(loss_error=float((fast - ref).detach().abs()), gradient_error=float((g - h).abs().max()))


def hash_bytes(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def pixels(p, mode):
    with Image.open(p) as im:
        require(im.size == (256, 256), p)
        return np.array(im.convert(mode))


def dataset(root, scale, test_hashes, test_masks):
    """Read the assembled PNGs, deduplicating normal pixels without reducing exposures."""
    meta = read(root / "sets/verified.json")
    require(meta["protocol_sha"] == digest(root / "protocol.json"), "Changed protocol")
    manifest = root / "sets/manifest.json"
    require(meta["manifest_sha"] == digest(manifest), "Changed manifest")
    rows = read(manifest)
    require(len(rows) == 2000 and len({r["key"] for r in rows}) == 2000, "Unexpected positive count")
    pool = {}
    bases = []
    images = np.empty((2016, 256, 256, 3), dtype=np.uint8)
    masks = np.zeros((2016, 256, 256), dtype=bool)
    for i, r in enumerate(rows):
        d = root / "sets" / f"cfg-{scale}" / "fabric" / r["label"]
        name = str(r["number"]) + ".png"
        img = d / "image" / name
        entry = r["renders"][str(scale)]
        require(digest(img) == entry["file_sha"], img)
        images[i] = pixels(img, "RGB")
        masks[i] = pixels(d / "mask" / name, "L") > 0
        clean = pixels(d / "ori" / name, "RGB")
        require(
            hash_bytes(images[i]) == entry["rgb_sha"] and hash_bytes(masks[i]) == r["mask_sha"], r["key"]
        )
        require(hash_bytes(clean) == r["base_sha"] and masks[i].any(), r["key"])
        require(
            r["base_sha"] not in test_hashes and entry["rgb_sha"] not in test_hashes,
            "Test image in training",
        )
        require(r["mask_sha"] not in test_masks, "Test mask in training")
        index = pool.setdefault(r["base_sha"], len(rows) + len(pool))
        images[index] = clean
        bases.append(index)
    require(
        len(pool) == 16 and set(np.unique(bases, return_counts=True)[1]) == {125},
        "Unexpected negative pool",
    )
    return images, masks, np.array(bases), meta["manifest_sha"]


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    tmp.replace(path)


def check_schedule(plan, opt, sch, completed):
    drops = sum(completed >= m for m in plan["lr_milestones"])
    expected = plan["lr"] * plan["gamma"] ** drops
    require(
        sch.last_epoch == completed
        and all(math.isclose(group["lr"], expected, rel_tol=1e-12) for group in opt.param_groups),
        f"Learning rate schedule mismatch after epoch {completed}",
    )


def finish_epoch(plan, opt, sch, completed):
    sch.step()
    check_schedule(plan, opt, sch, completed)


def train(root, pilot, scale, seed):
    from zju_localization_probe import DiscriminativeSubNetwork, init, test_data, evaluate

    plan = read(root / "protocol.json")
    require(scale in plan["scales"] and seed in plan["seeds"], "Unspecified setting")
    require(
        plan["epochs"] == 20 and plan["batch_size"] == 8 and plan["updates_per_epoch"] == 500,
        "Unexpected schedule",
    )
    dest = root / "localization" / f"cfg-{scale}" / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    done = dest / "result.json"
    if done.exists():
        old = read(done)
        require(
            old["prediction_sha"] == digest(dest / "scores.npy")
            and old["checkpoint_sha"] == digest(dest / "final.pt")
            and old["protocol_sha"] == digest(root / "protocol.json")
            and old["manifest_sha"] == digest(root / "sets/manifest.json"),
            done,
        )
        return
    test, gt, classes = test_data(pilot)
    hashes = [hash_bytes(x) for x in test]
    require(
        len(set(hashes)) == 72 and gt.shape == (72, 256, 256) and int(gt.any((1, 2)).sum()) == 36,
        "Test set mismatch",
    )
    data, mask, bases, manifest_sha = dataset(
        root, scale, set(hashes), {hash_bytes(x) for x in gt if x.any()}
    )
    order = make_schedule(2000, plan["epochs"], seed)
    indices = torch.from_numpy(np.concatenate((order, bases[order]), axis=2)).cuda()
    # Store images once. Each positive ID references its own original normal.
    x = torch.from_numpy(data).permute(0, 3, 1, 2).contiguous().cuda().float().div_(255.0)
    y = torch.from_numpy(mask).cuda()
    del data, mask
    parity = check_loss("cuda")
    torch.manual_seed(seed)
    net = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64).cuda()
    net.apply(init)
    prepare_decoder(net)
    first = hash_bytes(next(net.parameters()).detach().cpu().numpy())
    baseline = read(pilot / f"probe/results/lora/{seed}/result.json")
    require(
        first == baseline["init"] and sorted(hashes) == baseline["test_sha"],
        "Detector initialization or test changed",
    )
    initial = hashlib.sha256()
    for v in net.state_dict().values():
        initial.update(v.detach().cpu().numpy().tobytes())
    signature = dict(
        scale=scale,
        seed=seed,
        init=first,
        full_init=initial.hexdigest(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        resize_backward="separable_fp32",
        schedule_sha=hash_bytes(order),
        pair_sha=hash_bytes(bases),
        test_sha=hashes,
        gt_sha=hash_bytes(gt),
        manifest_sha=manifest_sha,
        protocol_sha=digest(root / "protocol.json"),
    )
    opt = torch.optim.Adam(net.parameters(), lr=plan["lr"])
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, plan["lr_milestones"], gamma=plan["gamma"])
    last = dest / "last.pt"
    losses = []
    rates = []
    completed = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        require(state["signature"] == signature, "Changed run on resume")
        net.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        sch.load_state_dict(state["scheduler"])
        losses, completed, rates = state["loss"], state["epoch"], state["learning_rates"]
        require(len(rates) == completed, last)
        require(
            len(losses) == 500 * completed
            and all(int(v["step"]) == 500 * completed for v in opt.state.values()),
            last,
        )
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    print("start", scale, seed, "epoch", completed, signature["full_init"][:10], parity, flush=True)
    for epoch in range(completed, plan["epochs"]):
        check_schedule(plan, opt, sch, epoch)
        rates.append(opt.param_groups[0]["lr"])
        t = time.monotonic()
        net.train()
        epoch_losses = []
        for ids in indices[epoch].unbind():
            opt.zero_grad(set_to_none=True)
            loss = gpu_focal(net(x.index_select(0, ids)), y.index_select(0, ids))
            loss.backward()
            opt.step()
            epoch_losses.append(loss.detach())
        values = torch.stack(epoch_losses).cpu().tolist()
        require(len(values) == 500 and np.isfinite(values).all(), "Nonfinite training loss")
        losses.extend(values)
        finish_epoch(plan, opt, sch, epoch + 1)
        atomic_save(
            dict(
                signature=signature,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sch.state_dict(),
                learning_rates=rates,
                loss=losses,
                epoch=epoch + 1,
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state(),
            ),
            last,
        )
        print(
            "checkpoint",
            scale,
            seed,
            "epoch",
            epoch + 1,
            "steps",
            len(losses),
            "loss",
            round(float(np.mean(values)), 6),
            "lr",
            rates[-1],
            "next_lr",
            opt.param_groups[0]["lr"],
            "seconds",
            round(time.monotonic() - t, 2),
            "peak_MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
    require(
        len(losses) == 10000
        and len(opt.state) > 0
        and all(int(v["step"]) == 10000 for v in opt.state.values()),
        "Incomplete optimizer",
    )
    check_schedule(plan, opt, sch, plan["epochs"])
    atomic_save(net.state_dict(), dest / "final.pt")
    metrics = evaluate(net, test, gt, classes, dest)
    require(
        all(math.isfinite(float(metrics[k])) for k in ["ap_p", "auroc_p", "f1_p", "pro", "auroc_i"]),
        metrics,
    )
    result = dict(
        **signature,
        steps=len(losses),
        epoch=plan["epochs"],
        learning_rates=rates,
        metrics=metrics,
        parity=parity,
        checkpoint_sha=digest(dest / "final.pt"),
        state_sha=digest(last),
        prediction_sha=digest(dest / "scores.npy"),
    )
    tmp = dest / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(done)
    print("DONE", scale, seed, metrics, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--worker", type=int, choices=[0, 1], required=True)
    args = p.parse_args()
    deterministic()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU per worker")
    plan = read(args.root / "protocol.json")
    jobs = [(s, k) for k in plan["seeds"] for s in SCALES]
    locks = args.root / "locks"
    locks.mkdir(exist_ok=True)
    for scale, seed in jobs[args.worker :: 2] + jobs[1 - args.worker :: 2]:
        with (locks / f"cfg{scale}_seed{seed}").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            train(args.root, args.pilot, scale, seed)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
