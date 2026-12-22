"""Paired new_crisp 30/200. Native preprocessing, model, sampler, loss, Adam and selection."""

import hashlib
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.evaluation.common.checkpoint import Checkpoints, Winner
from crisp_qwen.evaluation.common.losses import check_loss, gpu_focal

from crisp_qwen.evaluation.native.panel import schedule, seed_all
from crisp_qwen.evaluation.native.protocol import classification_scores, selection


def native_module(t, repo=Path("crisp")):
    spec = importlib.util.spec_from_file_location(
        "crisp_" + t, repo / ("train-" + ("classification" if t == "cls" else "localization") + ".py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def model_for(t, classes, repo):
    net = native_module(t, repo)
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


def load_panel(c, name, t, src, samples):
    meta = read(src / "index.json")
    require(meta["method"] == name and meta["category"] == c, "Mismatched cache")

    def arr(key):
        p = src / (key + ".npy")
        require(meta["hashes"][p.name] == digest(p), "Input hash mismatch")
        return torch.from_numpy(np.load(p, allow_pickle=False))

    x = arr("positives").float().div_(255.0)
    if t == "cls":
        y = torch.arange(len(meta["labels"])).repeat_interleave(samples)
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


def graphs(m, t, x, y, size):
    # Only forward/backward are captured. Native Adam and milestone updates remain eager.
    initial = {k: v.detach().clone() for k, v in m.state_dict().items()}
    saved = {}
    m.train()
    for n in sorted({min(size, 8), size % 8} - {0}, reverse=True):
        pick = torch.arange(n, device=x.device) % len(x)
        a = x[pick].clone()
        b = y[pick].clone()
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
            return torch.cat([m(part) for part in x.split(100)])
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


def train(t, c, name, seed, *, root, src, repo, epochs, samples, legacy=False):
    root.mkdir(parents=True, exist_ok=True)
    data, x, y, test, truth, gt = load_panel(c, name, t, src, samples)
    k = len(data["labels"])
    seed_all(seed)
    m = model_for(t, k, repo)
    init = signature(m)
    size = 5 * k * samples if t == "cls" else 500
    ids = schedule(size, k, t, epochs, len(x) - k * samples, samples=samples)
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
        source=digest(src / "index.json"),
        engine=digest(Path(__file__)),
        program=digest(repo / ("train-classification.py" if t == "cls" else "train-localization.py")),
    )
    if not legacy:
        control.update(
            real={key: v for key, v in data["hashes"].items() if key != "positives.npy"},
            conditions=data["conditions"],
            samples=samples,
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
        from crisp_qwen.evaluation.native.metrics import Metrics

        metrics = Metrics(gt, truth)
        print("focal", check_loss("cuda"), flush=True)
    steps = graphs(m, t, x, y, size)
    require(signature(m) == init, "warmup drift")
    val_graph = []
    start = 0
    history = []
    best = Winner()
    checkpoints = Checkpoints(root / "last.pt", 10 if t == "cls" else 50)
    if (root / "last.pt").is_file():
        saved = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if "best_net" not in saved:
            # Old cursors cannot certify an external best after an interruption.
            # Recompute from the sealed initialization, preserving the old cursor.
            require(dict(saved["run"], engine=control["engine"]) == control, "Resume changed")
            backup = root / "last.legacy.pt"
            require(not backup.exists(), "Previous migration already exists")
            checkpoints.path.rename(backup)
            print(
                "Legacy checkpoint lacks winning weights. Restarting this seed from epoch 1.", flush=True
            )
            del saved
        else:
            require(saved["run"] == control, "Resume changed")
            m.load_state_dict(saved["net"])
            opt.load_state_dict(saved["opt"])
            sch.load_state_dict(saved["sch"])
            history = saved["history"]
            best.restore(saved)
            start = len(history)
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["gpu_rng"])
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
            stats = classification_scores(yy, truth)
            select = stats["accuracy"] if legacy else selection(t, stats)
        else:
            stats = metrics.compute(pred)
            select = selection(t, stats)
            if ep == 0:
                metrics.verify(pred, stats)
        require(math.isfinite(select), "bad test scores")
        row = dict(epoch=ep + 1, lr=lr, train_loss=mean, metrics=stats, selection=select)
        history.append(row)
        best.observe(m, row, pred)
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
                best.row["epoch"],
                round(best.row["selection"], 5),
                "sec",
                round(time.monotonic() - begin, 2),
                "MiB",
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        if checkpoints.due(ep + 1, epochs):
            checkpoints.save(
                dict(
                    net=m.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    history=history,
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    run=control,
                    **best.state(),
                )
            )
    winner = best.row
    best.publish(root)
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
