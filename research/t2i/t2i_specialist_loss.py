"""Validate final E and H with matched stored A/B/C masks, posterior seeds and four noise grids."""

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
from research.t2i.t2i_specialists import ARMS, route, WEIGHTS
from research.t2i.t2i_specialist_render import inputs, ready

TIMES = tuple(map(int, SIGMA))
METHODS = ("A", "B", "C", "E", "H")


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


def replay(args):
    import torch
    from safetensors.torch import load_file
    from diffusers import QwenImage21Pipeline

    root = args.root
    items, hashes = references(args.phase, args.loss)
    jobs = {r["index"]: r for r in read(root / "conditions/jobs.json")["jobs"]}
    out = root / "metrics"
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
                    todo.remove(i)
                    continue
                if not ready(root, i):
                    continue
                job = jobs[i]
                task = items[job["group"]]
                ref, _ = prior(args.phase, args.loss, task, hashes)
                prompt, adapters, sha = inputs(root, job)
                cache = load_file(str(args.phase / "inputs" / task["path"]))
                require(torch.equal(prompt.cpu(), cache["prompt"]), "Validation text differs")
                masks = cache["masks"][:3].numpy()
                batches = [
                    fixed_input(pipe, masks[j], idx, noise_seed=seed)
                    for seed in SEEDS
                    for j, idx in enumerate(task["ids"][:3])
                ]
                require(
                    np.allclose(batches[0][2].tolist(), np.asarray(TIMES) / 1000), "Reversed schedule"
                )
                scores = {}
                for k in ["base", *ARMS]:
                    copy_adapter(net, adapters[k])
                    m = torch.stack([velocity_error(net, prompt, x).mean(1) for x in batches]).view(
                        4, 3, 4
                    )
                    scores[k] = m.cpu().numpy()
                    require(np.isfinite(scores[k]).all() and (scores[k] > 0).all(), "Invalid MSE")
                    if k == "base":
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
                        times=TIMES,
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
                    ref.mean(),
                    routed(scores, "E").mean(),
                    routed(scores, "H").mean(),
                    flush=True,
                )
                progress = True
                todo.remove(i)
            if not todo or not args.watch:
                break
            if not progress:
                require(time.monotonic() - start < 4800, "No further training results")
                time.sleep(8)


def collect(phase, loss, archive, root, output):
    tasks, hashes = references(phase, loss)
    baseline = {
        (r["group"], r["arm"]): float(r["loss"]) for r in csv_rows(archive / "report/validation.csv")
    }
    rows = []
    cross = []
    for i, item in enumerate(read(root / "plan/tasks.json")):
        g = item["group"]
        ref, b = prior(phase, loss, tasks[g], hashes)
        rec = read(root / f"metrics/{i}.json")
        require(
            rec["reference"] == hashes[g]
            and rec["vae"]["weights_sha"] == FIX_SHA
            and rec["times"] == list(TIMES)
            and rec["seeds"] == list(SEEDS)
            and rec["group"] == g
            and rec["index"] == i
            and rec["weights"]["base"] == item["weight"],
            "Bad replay",
        )
        for key in ARMS:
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
        full = dict(
            A=ref, B=b, C=np.where(np.array(TIMES) >= 500, ref, b), E=routed(v, "E"), H=routed(v, "H")
        )
        for k, x in full.items():
            if k in "ABC":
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
    write_csv(output / "validation.csv", rows)
    write_csv(output / "cross-time.csv", cross)
    write_csv(
        output / "validation-means.csv",
        [
            dict(arm=k, **{n: np.mean([r[n] for r in rows if r["arm"] == k]) for n in list(rows[0])[2:]})
            for k in METHODS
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
    replay(p.parse_args())
