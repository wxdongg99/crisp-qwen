"""Paired new_crisp 30/200. Native preprocessing, model, sampler, loss, Adam and selection."""

import argparse
import hashlib
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
from zju_common import atomic_json, atomic_save, digest, hash_bytes, locked, read, require
from zju_full_detector import check_loss, gpu_focal

from compare import BUDGET, CATEGORIES, METHODS, SEEDS
from panel import schedule, seed_all


def native_module(t):
    spec = importlib.util.spec_from_file_location(
        "crisp_" + t, "crisp/train-" + ("classification" if t == "cls" else "localization") + ".py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def model_for(t, classes):
    net = native_module(t)
    if t == "cls":
        file = Path(torch.hub.get_dir()) / "checkpoints" / "resnet34-b627a593.pth"
        require(
            digest(file) == "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f",
            "ResNet34 checkpoint mismatch",
        )
        m = net.resnet34(weights=None)
        m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        m.fc = torch.nn.Linear(m.fc.in_features, classes)
        return m.cuda()
    m = net.DiscriminativeSubNetwork(in_channels=3, out_channels=2).cuda()
    m.apply(net.weights_init)
    return m


def signature(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def pack(c, name, t):
    src = Path("packed") / c / name
    meta = read(src / "index.json")
    require(meta["method"] == name and meta["category"] == c, "Mismatched cache")

    def arr(key):
        p = src / (key + ".npy")
        require(meta["hashes"][p.name] == digest(p), "Input hash mismatch")
        return torch.from_numpy(np.load(p, allow_pickle=False))

    x = arr("positives").float().div_(255.0)
    if t == "cls":
        y = torch.arange(len(meta["labels"])).repeat_interleave(500)
    else:
        normal = arr("normal")
        x = torch.cat((x, normal))
        y = torch.cat((arr("masks"), torch.zeros((len(normal), 1, 256, 256), dtype=torch.bool)))
    return (
        meta,
        x.cuda(),
        y.cuda(),
        arr("real_" + t).cuda(),
        arr("truth_" + t).numpy(),
        arr("gt").numpy() if t == "loc" else None,
    )


def grad_step(m, t, x, y):
    m.zero_grad(set_to_none=False)
    out = m(x)
    loss = torch.nn.functional.cross_entropy(out, y) if t == "cls" else gpu_focal(out, y)
    loss.backward()
    return loss.detach()


def graphs(m, t, x, y):
    # Only forward/backward are captured. Native Adam and milestone updates remain eager.
    initial = {k: v.detach().clone() for k, v in m.state_dict().items()}
    saved = {}
    m.train()
    for n in [8, 4]:
        a = x[:n].clone()
        b = y[:n].clone()
        for _ in range(2):
            grad_step(m, t, a, b)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            loss = grad_step(m, t, a, b)
        g.replay()
        saved[n] = (g, a, b, loss)
    m.load_state_dict(initial)
    return saved


def graph_step(steps, x, y, ids):
    g, a, b, loss = steps[len(ids)]
    torch.index_select(x, 0, ids, out=a)
    torch.index_select(y, 0, ids, out=b)
    g.replay()
    return loss


def predict(g, m, t, x):
    m.eval()
    with torch.no_grad():
        if t == "cls":
            return m(x)
        if not g:
            buf = x[:1].clone()
            for _ in range(2):
                m(buf)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = m(buf).softmax(1)[:, 1]
            g.extend([buf, graph, out])
        buf, graph, out = g
        ret = torch.empty_like(x[:, 0], memory_format=torch.contiguous_format)
        for i, im in enumerate(x):
            buf[0].copy_(im)
            graph.replay()
            ret[i].copy_(out[0])
        return ret


def train(t, c, name, seed):
    root = Path("results") / c / name / t / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    data, x, y, test, truth, gt = pack(c, name, t)
    k = len(data["labels"])
    seed_all(seed)
    m = model_for(t, k)
    init = signature(m)
    epochs, size = BUDGET[t]
    ids = schedule(size, k, t, epochs, len(x) - 2500)
    control = dict(
        seed=seed,
        task=t,
        category=c,
        classes=data["labels"],
        initial=init,
        schedule=hash_bytes(ids),
        epochs=epochs,
        examples=size,
        steps=epochs * math.ceil(size / 8),
        bs=8,
        lr=0.0001,
        gamma=0.2,
        milestones=[int(0.8 * epochs), int(0.9 * epochs)],
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        method=name,
        source=digest(Path("packed") / c / name / "index.json"),
        engine=digest(Path(__file__)),
        program=digest(
            Path("crisp") / ("train-classification.py" if t == "cls" else "train-localization.py")
        ),
    )
    print("plan", control, flush=True)
    if (root / "result.json").is_file():
        require(read(root / "result.json")["run"] == control, "Changed finished run")
        return
    ids = torch.from_numpy(ids).cuda()
    opt = torch.optim.Adam([{"params": m.parameters(), "lr": 1.0e-4}])
    sch = torch.optim.lr_scheduler.MultiStepLR(
        opt, [epochs * 0.8, epochs * 0.9], gamma=0.2, last_epoch=-1
    )
    torch.cuda.synchronize()
    if t == "loc":
        from pixel_metrics import Metrics

        metrics = Metrics(gt, truth)
        print("focal", check_loss("cuda"), flush=True)
    steps = graphs(m, t, x, y)
    require(signature(m) == init, "warmup drift")
    val_graph = []
    start = 0
    history = []
    best = -1
    winner = None
    if (root / "last.pt").is_file():
        saved = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        require(saved["run"] == control, "Resume changed")
        m.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        sch.load_state_dict(saved["sch"])
        history = saved["history"]
        winner = saved["winner"]
        best = winner["selection"]
        start = len(history)
        del saved
        print("restore", start)
    for ep in range(start, epochs):
        begin = time.monotonic()
        m.train()
        lr = opt.param_groups[0]["lr"]
        losses = []
        for batch in ids[ep].split(8):
            losses.append(graph_step(steps, x, y, batch).clone())
            opt.step()
        sch.step()
        mean = float(torch.stack(losses).mean())
        require(math.isfinite(mean), "non-finite loss")
        pred = predict(val_graph, m, t, test)
        if t == "cls":
            logits = pred.cpu().numpy()
            yy = logits.argmax(1)
            correct = int((yy == truth).sum())
            stats = dict(
                correct=correct, n=len(truth), accuracy=correct / len(truth), predicted=yy.tolist()
            )
            select = stats["accuracy"]
        else:
            stats = metrics.compute(pred)
            select = sum(stats[key] for key in ("auroc_i", "auroc_p", "ap_p", "pro"))
            if ep == 0:
                metrics.verify(pred, stats)
        require(math.isfinite(select), "bad test scores")
        row = dict(epoch=ep + 1, lr=lr, train_loss=mean, metrics=stats, selection=select)
        history.append(row)
        if select > best:
            best = select
            winner = row
            atomic_save(m.state_dict(), root / "best.pt")
            np.save(root / "selected.npy", pred.cpu().numpy())
        if ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == epochs:
            print(
                "epoch",
                ep + 1,
                "/",
                epochs,
                "loss",
                round(mean, 6),
                "selection",
                round(select, 5),
                "best",
                winner["epoch"],
                round(best, 5),
                "sec",
                round(time.monotonic() - begin, 2),
                "MiB",
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        if (ep + 1) % (10 if t == "cls" else 50) == 0 and ep + 1 < epochs:
            atomic_save(
                dict(
                    net=m.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    history=history,
                    winner=winner,
                    run=control,
                ),
                root / "last.pt",
            )
    saved = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(saved)
    repeat = predict(val_graph, m, t, test)
    delta = float(
        np.max(np.abs(repeat.cpu().numpy() - np.load(root / "selected.npy", allow_pickle=False)))
    )
    require(delta < 1.0e-6, "replay changed")
    require(max(history, key=lambda r: r["selection"]) == winner, "bad selected epoch")
    if t == "loc":
        metrics.verify(repeat, winner["metrics"])
    else:
        require(repeat.argmax(1).cpu().tolist() == winner["metrics"]["predicted"], "changed prediction")
    atomic_json(
        root / "result.json",
        dict(
            run=control,
            winner=winner,
            history=history,
            replay_max=delta,
            model_sha=digest(root / "best.pt"),
            output_sha=digest(root / "selected.npy"),
        ),
    )
    (root / "last.pt").unlink(missing_ok=True)
    print("DONE", t, c, name, seed, winner["epoch"], winner["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=BUDGET)
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    task, category, method, seed = args.task, args.category, args.method, args.seed
    with locked(Path("logs") / f"{task}-{category}-{method}-{seed}.lock"):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            train(task, category, method, seed)
