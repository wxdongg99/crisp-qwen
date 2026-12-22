"""Run a fixed final-epoch localization probe on a complete CFG bank."""

import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval_checkpoint import Checkpoints
from zju_common import (
    add_worker_selection,
    atomic_json,
    atomic_save,
    deterministic,
    digest,
    hash_bytes,
    read,
    require,
    run_queue,
)
from zju_protocol import (
    DEFAULT_BANK,
    IMAGE_SIZE,
    NORMAL_POOL,
    SIZE,
    bank_plan,
    check_classifier_cohort,
    learning_rate,
    make_schedule,
)
from zju_run import identify
from zju_sets import GeneratedSet, bind_detector, fabric, setting_name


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


def pixels(p, mode):
    with Image.open(p) as im:
        require(im.size == IMAGE_SIZE, p)
        return np.array(im.convert(mode))


def dataset(root, scale, test_hashes, test_masks):
    """Read the assembled PNGs, deduplicating normal pixels without reducing exposures."""
    data_set = GeneratedSet.for_run(root, bank_plan(root / "protocol.json"))
    rows = data_set.rows
    pool = {}
    bases = []
    images = np.empty((len(rows) + NORMAL_POOL, SIZE, SIZE, 3), dtype=np.uint8)
    masks = np.zeros((len(rows) + NORMAL_POOL, SIZE, SIZE), dtype=bool)
    for i, r in enumerate(rows):
        d = fabric(data_set.path, r, scale)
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
    require(len(pool) == NORMAL_POOL, "Unexpected negative pool")
    return images, masks, np.array(bases), data_set.sha


def check_schedule(plan, opt, sch, completed):
    expected = learning_rate(plan, completed)
    require(
        sch.last_epoch == completed
        and all(math.isclose(group["lr"], expected, rel_tol=1e-12) for group in opt.param_groups),
        f"Learning rate schedule mismatch after epoch {completed}",
    )


def finish_epoch(plan, opt, sch, completed):
    sch.step()
    check_schedule(plan, opt, sch, completed)


def prepare_batches(root, plan, scale, seed, hashes, gt):
    data, mask, bases, manifest_sha = dataset(
        root, scale, set(hashes), {hash_bytes(x) for x in gt if x.any()}
    )
    order = make_schedule(plan["positives"], plan["epochs"], seed, plan["positives_per_batch"])
    indices = torch.from_numpy(np.concatenate((order, bases[order]), axis=2)).cuda()
    # Store images once. Each positive ID references its own original normal.
    x = torch.from_numpy(data).permute(0, 3, 1, 2).contiguous().cuda().float().div_(255.0)
    y = torch.from_numpy(mask).cuda()
    del data, mask
    return (
        x,
        y,
        indices,
        dict(schedule_sha=hash_bytes(order), pair_sha=hash_bytes(bases), manifest_sha=manifest_sha),
    )


def init_detector(pilot, seed, hashes, plan):
    from unet_utils.model_unet import DiscriminativeSubNetwork

    from zju_loc_data import init

    torch.manual_seed(seed)
    net = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64).cuda()
    net.apply(init)
    prepare_decoder(net)
    first = hash_bytes(next(net.parameters()).detach().cpu().numpy())
    if "classifier_test" not in plan:
        # Historical runs were paired against a separate pilot model.
        baseline = read(pilot / f"probe/results/lora/{seed}/result.json")
        require(
            first == baseline["init"] and sorted(hashes) == baseline["test_sha"],
            "Detector initialization or test changed",
        )
    initial = hashlib.sha256()
    for v in net.state_dict().values():
        initial.update(v.detach().cpu().numpy().tobytes())
    return net, first, initial.hexdigest()


def restore_detector(last, signature, plan, net, opt, sch):
    per_epoch = plan["updates_per_epoch"]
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
        require(0 < completed <= plan["epochs"] and len(rates) == completed, last)
        check_schedule(plan, opt, sch, completed)
        require(
            len(losses) == per_epoch * completed
            and np.isfinite(losses).all()
            and len(opt.state) == sum(len(group["params"]) for group in opt.param_groups) > 0
            and all(int(v["step"]) == per_epoch * completed for v in opt.state.values()),
            last,
        )
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    return losses, rates, completed


def run_epoch(net, opt, x, y, batches):
    net.train()
    epoch_losses = []
    for ids in batches.unbind():
        opt.zero_grad(set_to_none=True)
        loss = gpu_focal(net(x.index_select(0, ids)), y.index_select(0, ids))
        loss.backward()
        opt.step()
        epoch_losses.append(loss.detach())
    values = torch.stack(epoch_losses).cpu().tolist()
    require(len(values) == len(batches) and np.isfinite(values).all(), "Nonfinite training loss")
    return values


def train_epochs(plan, dest, net, signature, batches, parity):
    x, y, indices = batches
    scale, seed = signature["scale"], signature["seed"]
    opt = torch.optim.Adam(net.parameters(), lr=plan["lr"])
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, plan["lr_milestones"], gamma=plan["gamma"])
    identify(dest, "localization", signature)
    last = dest / "last.pt"
    checkpoints = Checkpoints(last, 1)
    losses, rates, completed = restore_detector(last, signature, plan, net, opt, sch)
    print("start", scale, seed, "epoch", completed, signature["full_init"][:10], parity, flush=True)
    for epoch in range(completed, plan["epochs"]):
        check_schedule(plan, opt, sch, epoch)
        rates.append(opt.param_groups[0]["lr"])
        t = time.monotonic()
        values = run_epoch(net, opt, x, y, indices[epoch])
        losses.extend(values)
        finish_epoch(plan, opt, sch, epoch + 1)
        checkpoints.save(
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
            )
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
        len(losses) == plan["steps"]
        and len(opt.state) > 0
        and all(int(v["step"]) == plan["steps"] for v in opt.state.values()),
        "Incomplete optimizer",
    )
    check_schedule(plan, opt, sch, plan["epochs"])
    return last, losses, rates


def train(root, pilot, scale, seed):
    from zju_loc_data import check_test, evaluate, test_data

    plan = bank_plan(root / "protocol.json")
    require(scale in plan["scales"] and seed in plan["seeds"], "Unspecified setting")
    dest = root / "localization" / setting_name(scale) / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    done = dest / "result.json"
    if done.exists():
        old = read(done)
        require(
            old["prediction_sha"] == digest(dest / "scores.npy")
            and old["checkpoint_sha"] == digest(dest / "final.pt")
            and old["protocol_sha"] == digest(root / "protocol.json")
            and old["manifest_sha"] == GeneratedSet.for_run(root, plan).sha,
            done,
        )
        return
    test, gt, classes = test_data(pilot)
    hashes = [hash_bytes(x) for x in test]
    check_test(hashes, gt)
    check_classifier_cohort(plan, hashes)
    x, y, indices, source = prepare_batches(root, plan, scale, seed, hashes, gt)
    parity = check_loss("cuda")
    net, first, initial = init_detector(pilot, seed, hashes, plan)
    signature = dict(
        scale=scale,
        seed=seed,
        init=first,
        full_init=initial,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        resize_backward="separable_fp32",
        schedule_sha=source["schedule_sha"],
        pair_sha=source["pair_sha"],
        test_sha=hashes,
        gt_sha=hash_bytes(gt),
        manifest_sha=source["manifest_sha"],
        protocol_sha=digest(root / "protocol.json"),
    )
    last, losses, rates = train_epochs(plan, dest, net, signature, (x, y, indices), parity)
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
    atomic_json(done, result)
    print("DONE", scale, seed, metrics, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    add_worker_selection(p)
    p.add_argument("--set", type=Path, dest="source")
    p.add_argument("--protocol", type=Path, default=DEFAULT_BANK)
    p.add_argument(
        "--match-classifier",
        type=Path,
        help="For a named set, bind seeds and test images to prepared classifier inputs instead of pilot results.",
    )
    args = p.parse_args()
    if args.match_classifier and not args.source:
        p.error("--match-classifier requires --set")
    if args.source:
        from zju_common import locked

        with locked(args.root / ".bind.lock", wait=True):
            bind_detector(args.root, args.source, args.protocol, args.match_classifier)
    deterministic()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU per worker")
    plan = bank_plan(args.root / "protocol.json")
    jobs = [(s, k) for k in plan["seeds"] for s in plan["scales"]]

    def worker(scale, seed):
        train(args.root, args.pilot, scale, seed)
        torch.cuda.empty_cache()

    run_queue(
        jobs, args.worker, args.root / "locks", lambda s, k: f"cfg{s}_seed{k}", worker, seed=args.seed
    )


if __name__ == "__main__":
    main()
