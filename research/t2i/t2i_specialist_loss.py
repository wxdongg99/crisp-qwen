"""Validate specialist routes with matched stored A/B/C masks, posterior seeds and four noise grids."""

import argparse
import time
from pathlib import Path
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, write_csv
from crisp_qwen.generation.qwen.vae import FIX_SHA, resolve_vae, pipeline, default_model
from research.t2i.t2i_dense_probe import activate
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.t2i_loss_draws import SEEDS
from research.t2i.t2i_loss_panel import SIGMA, csv_rows
from research.t2i.t2i_validation import fixed_input, velocity_error
from research.t2i.t2i_specialists import EH, FG, route, WEIGHTS
from research.t2i.t2i_specialist_render import inputs, ready

TIMES = tuple(map(int, SIGMA))
METHODS = ("A", "B", "C", "E", "H")
PROBE = (875, 625, 312, 125)
PROBE_ROUTES = {"A": "base", "B": "800", "C": "800", **{k: route(k, 312) for k in "EFGH"}}


def routed(scores, method):
    return np.stack([scores[route(method, t)][..., j] for j, t in enumerate(TIMES)], axis=-1)


def references(phase, loss):
    tasks = {s["group"]: s for s in read(phase / "inputs/tasks.json") if s["kind"] != "dense"}
    hashes = read(loss / "report/replay.json")["sha"]
    require(len(tasks) == 28 and tasks.keys() == hashes.keys(), "Validation cohort changed")
    return tasks, hashes


def prior(phase, loss, task, hashes):
    g = task["group"]
    f = loss / "repeat" / (g.replace("/", "-") + ".json")
    require(
        digest(f) == hashes[g] and digest(phase / "inputs" / task["path"]) == task["sha"],
        "Changed validation bank",
    )
    rec = read(f)
    require(
        rec["group"] == g
        and rec["panel"] == task["panel"]
        and rec["ids"] == task["ids"][:3]
        and rec["seeds"] == list(SEEDS)
        and not set(rec["ids"]) & set(task["ids"][3:]),
        "Split or seeds changed",
    )
    states = {str(x["step"]): x for x in rec["results"]}
    require(
        all(states[k]["weight"] == task["weights"][k] for k in ("300", "800")), "Reference LoRA drift"
    )
    return np.asarray(states["300"]["loss"]), np.asarray(states["800"]["loss"])


def check_probe(scores, old):
    stable = np.array(PROBE) == np.array(TIMES)
    require(
        stable.sum() == 3
        and scores.shape == old.shape == (4, 3, 4)
        and np.array_equal(scores[..., stable], old[..., stable]),
        "Probe control cells changed",
    )


def replay(args):
    import torch
    from safetensors.torch import load_file
    from diffusers import QwenImage21Pipeline

    root = args.root
    arms = FG if args.methods == "FG" else EH
    items, hashes = references(args.phase, args.loss)
    training_jobs = read(root / "plan/tasks.json")
    jobs = {r["index"]: r for r in read(root / "conditions/jobs.json")["jobs"]}
    probe = args.probe_eh
    require(not probe or arms == FG, "The interval diagnostic requires the F/G run")
    times = PROBE if probe else TIMES
    out = root / ("probe312" if probe else "metrics")
    out.mkdir(exist_ok=True)
    vae = resolve_vae(args.model)
    pipe = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16, text_encoder=None)
    pipe.vae.requires_grad_(False).cuda().eval()
    net = pipe.transformer.requires_grad_(False).cuda().eval()
    activate(pipe, root / "conditions/0" / WEIGHTS)
    todo = [i for i in sorted(jobs) if i % args.shards == args.slot]
    start = time.monotonic()
    with torch.inference_mode():
        while todo:
            progress = False
            for i in list(todo):
                dest = out / f"{i}.json"
                if dest.exists():
                    require(
                        set(read(dest)["weights"])
                        == (set(PROBE_ROUTES.values()) if probe else {"base", *arms}),
                        "Different validation run",
                    )
                    todo.remove(i)
                    continue
                if not ready(root, i, arms):
                    continue
                job = jobs[i]
                task = items[job["group"]]
                ref, b = prior(args.phase, args.loss, task, hashes)
                prompt, adapters, sha = inputs(root, job, arms)
                if probe:
                    extra = {
                        "800": root.parent
                        / training_jobs[i]["source"]
                        / "weights/800"
                        / job["group"]
                        / WEIGHTS,
                        "low": probe / "weights" / f"{i}-low" / WEIGHTS,
                    }
                    for k, path in extra.items():
                        sha[k] = digest(path)
                        adapters[k] = load_file(str(path), device="cuda")
                    require(
                        sha["800"] == task["weights"]["800"]
                        and sha["low"] == read(probe / f"metrics/{i}.json")["weights"]["low"],
                        "Probe weight drift",
                    )
                cache = load_file(str(args.phase / "inputs" / task["path"]))
                require(torch.equal(prompt.cpu(), cache["prompt"]), "Validation text differs")
                masks = cache["masks"][:3].numpy()
                batches = [
                    fixed_input(
                        pipe, masks[j], idx, noise_seed=seed, schedule_indices=[1000 - t for t in times]
                    )
                    for seed in SEEDS
                    for j, idx in enumerate(task["ids"][:3])
                ]
                require(
                    np.allclose(batches[0][2].tolist(), np.asarray(times) / 1000), "Reversed schedule"
                )
                scores = {}
                for k in adapters:
                    copy_adapter(net, adapters[k])
                    m = torch.stack([velocity_error(net, prompt, x).mean(1) for x in batches]).view(
                        4, 3, 4
                    )
                    scores[k] = m.cpu().numpy()
                    require(np.isfinite(scores[k]).all() and (scores[k] > 0).all(), "Invalid MSE")
                    if probe:
                        if k in ("base", "800"):
                            old = ref if k == "base" else b
                        else:
                            source = probe if k == "low" else root
                            old = np.asarray(read(source / f"metrics/{i}.json")["scores"][k])
                        check_probe(scores[k], old)
                    elif k == "base":
                        require(
                            np.array_equal(ref, scores[k]),
                            f"Reference MSE drift {i} {abs(scores[k] - ref).max()}",
                        )
                atomic_json(
                    dest,
                    dict(
                        group=job["group"],
                        index=i,
                        seeds=SEEDS,
                        times=times,
                        device=torch.cuda.get_device_name(),
                        vae=vae.identity,
                        weights=sha,
                        reference=hashes[job["group"]],
                        scores={k: v.tolist() for k, v in scores.items()},
                    ),
                )
                print(
                    time.strftime("%T"),
                    i,
                    job["group"],
                    "probe312" if probe else "primary",
                    *(
                        [scores[k][..., 2].mean() for k in adapters]
                        if probe
                        else [ref.mean(), *(routed(scores, method).mean() for method in args.methods)]
                    ),
                    flush=True,
                )
                progress = True
                todo.remove(i)
            if not todo or not args.watch:
                break
            if not progress:
                require(time.monotonic() - start < 4800, "No further training results")
                time.sleep(8)


def verified_scores(root, item, hashes, ref, arms):
    i, g = item["index"], item["group"]
    rec = read(root / f"metrics/{i}.json")
    require(
        rec["reference"] == hashes[g]
        and set(rec["weights"]) == set(rec["scores"]) == {"base", *arms}
        and rec["vae"]["weights_sha"] == FIX_SHA
        and rec["times"] == list(TIMES)
        and rec["seeds"] == list(SEEDS)
        and rec["group"] == g
        and rec["index"] == i
        and rec["weights"]["base"] == item["weight"],
        "Bad replay",
    )
    for key in arms:
        require(
            digest(root / f"weights/{i}-{key}" / WEIGHTS) == rec["weights"][key],
            "Validation weight drift",
        )
    v = {k: np.asarray(x) for k, x in rec["scores"].items()}
    require(
        np.array_equal(ref, v["base"])
        and all(a.shape == (4, 3, 4) and np.isfinite(a).all() for a in v.values()),
        "Bad reference",
    )
    return v


def rankings(rows):
    """One vote per defect. Include draw and leave-one-product-out stability without refitting."""
    groups = sorted({r["group"] for r in rows})
    products = sorted({g.split("/")[0] for g in groups})
    methods = sorted({r["arm"] for r in rows})
    by = {(r["group"], r["arm"]): r for r in rows}
    require(
        len(by) == len(rows) == len(groups) * len(methods) and "C" in methods, "Unbalanced validation"
    )

    def vector(field):
        return np.array([[by[g, k][field] for k in methods] for g in groups])

    matrix = vector("loss")
    draws = np.stack([vector(f"draw{seed}") for seed in SEEDS])
    require(
        np.isfinite(matrix).all() and np.allclose(matrix, draws.mean(0), atol=1e-12, rtol=0),
        "Noise average drift",
    )
    tags = np.asarray([g.split("/")[0] for g in groups])
    summaries = []
    for label, block in [("all", matrix), *((p, matrix[tags == p]) for p in products)]:
        for rank, j in enumerate(np.argsort(block.mean(0), kind="stable"), 1):
            delta = block[:, j] - block[:, methods.index("C")]
            summaries.append(
                dict(
                    scope=label,
                    rank=rank,
                    arm=methods[j],
                    defects=len(block),
                    loss=block[:, j].mean(),
                    delta_C=delta.mean(),
                    median_delta_C=np.median(delta),
                    lower_C=int((delta < 0).sum()),
                    higher_C=int((delta > 0).sum()),
                    best=int((block[:, j] == block.min(1)).sum()),
                )
            )
    checks = []
    for label, mean in [
        *((f"draw_{s}", d.mean(0)) for s, d in zip(SEEDS, draws)),
        *((f"omit_{p}", matrix[tags != p].mean(0)) for p in products),
    ]:
        checks.append(dict(scope=label, best=methods[mean.argmin()], **dict(zip(methods, mean))))
    return summaries, checks


def leave_image_out(group, scores):
    """Select on two masks and evaluate the third. All noises for one mask stay together."""
    order = sorted(scores)
    losses = np.stack([scores[k] for k in order])
    require(losses.shape == (len(order), 4, 3, 4) and np.isfinite(losses).all(), "Unbalanced masks")
    per_image = losses.mean(axis=(1, 3))
    best = per_image.mean(1).argmin()
    folds = [per_image[:, np.arange(3) != j].mean(1).argmin() for j in range(3)]
    validation = per_image[folds, np.arange(3)]
    return dict(
        group=group,
        best=order[best],
        apparent=per_image[best].mean(),
        **{f"omit_{j + 1}": order[h] for j, h in enumerate(folds)},
        stable=int(len(set(folds)) == 1),
        held=validation.mean(),
        C=per_image[order.index("C")].mean(),
        **{f"held_{j + 1}": x for j, x in enumerate(validation)},
    )


def collect(phase, loss, archive, root, output, eh=None):
    methods = "ABCEFGH" if eh else METHODS
    if eh:
        require(
            digest(root / "plan/tasks.json") == digest(eh / "plan/tasks.json"), "Different parent runs"
        )
    tasks, hashes = references(phase, loss)
    baseline = {
        (r["group"], r["arm"]): float(r["loss"]) for r in csv_rows(archive / "report/validation.csv")
    }
    rows = []
    cross = []
    held = []
    if eh:
        baseline.update(
            {
                (r["group"], r["arm"]): float(r["loss"])
                for r in csv_rows(eh / "report/validation.csv")
                if r["arm"] in "EH"
            }
        )
    for item in read(root / "plan/tasks.json"):
        g = item["group"]
        ref, b = prior(phase, loss, tasks[g], hashes)
        v = verified_scores(eh or root, item, hashes, ref, EH)
        if eh:
            fg = verified_scores(root, item, hashes, ref, FG)
            v.update({k: fg[k] for k in FG})
        full = dict(
            A=ref,
            B=b,
            C=np.where(np.array(TIMES) >= 500, ref, b),
            **{k: routed(v, k) for k in methods[3:]},
        )
        if eh:
            held.append(leave_image_out(g, full))
        for k, x in full.items():
            if k in "ABC" or (eh and k in "EH"):
                require(abs(x.mean() - baseline[g, k]) < 1e-12, "Control MSE changed")
            rows.append(
                dict(
                    group=g,
                    arm=k,
                    loss=x.mean(),
                    **{f"t{t}": x[..., j].mean() for j, t in enumerate(TIMES)},
                    **{f"draw{seed}": y.mean() for seed, y in zip(SEEDS, x)},
                )
            )
        for k, x in v.items():
            cross.append(dict(group=g, arm=k, **{f"t{t}": x[..., j].mean() for j, t in enumerate(TIMES)}))
    if eh:
        write_csv(output / "leave-image-out.csv", held)
        ordering, checks = rankings(rows)
        write_csv(output / "loss-rank.csv", ordering)
        write_csv(output / "loss-sensitivity.csv", checks)
    write_csv(output / "validation.csv", rows)
    write_csv(output / "cross-time.csv", cross)
    write_csv(
        output / "validation-means.csv",
        [
            dict(arm=k, **{n: np.mean([r[n] for r in rows if r["arm"] == k]) for n in list(rows[0])[2:]})
            for k in methods
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "phase", "loss"):
        p.add_argument(arg, type=Path)
    p.add_argument("--model", default=default_model())
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--methods", choices=("EH", "FG"), default="EH")
    p.add_argument("--probe-eh", type=Path, help="Separate t=312 diagnostic using archived E/H states")
    replay(p.parse_args())
