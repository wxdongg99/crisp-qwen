"""Independent replay on held masks. Every path here requires the sealed training-only decisions."""

from pathlib import Path
import argparse
import time
import numpy as np

from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.io import read, require, atomic_json, staged_dir
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae, FIX_SHA, default_model
from research.t2i.train_t2i_mask import WEIGHTS
from research.t2i.t2i_dense_probe import activate
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.t2i_gain_bank import TIMES, SEEDS
from research.t2i.t2i_validation import fixed_input, velocity_error, references
from research.t2i.t2i_loss_draws import SEEDS as REPLAYS


def verify(root):
    path = root / "locked/seal.json"
    seal = read(path)
    require(
        seal["selector"] == digest(Path(__file__).with_name("t2i_gain_select.py"))
        and seal["manifest"] == digest(root / "bank/plan.json")
        and all(
            seal["protocol"][k] == digest(root / "checks" / k) for k in ("design.txt", "analysis.txt")
        )
        and all(
            seal["files"][k] == digest(root / "locked" / k)
            for k in ("choices.csv", "weights.json", "curve.csv", "times.csv", "cost.csv")
        ),
        "Broken selection seal",
    )
    return digest(path)


def prepare(root, sweep, transfer, model):
    key = verify(root)
    import torch
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import save_file

    vae = resolve_vae(model)
    require(vae.identity["weights_sha"] == FIX_SHA, "VAE drift")
    pipe = pipeline(QwenImage21Pipeline, model, vae, torch.bfloat16, text_encoder=None, transformer=None)
    pipe.vae.requires_grad_(False).cuda().eval()
    jobs = read(root / "bank/plan.json")
    index = {}
    with staged_dir(root / "review/input") as d, torch.inference_mode():
        for job in jobs:
            g = job["group"]
            p = sweep / "inputs/panel" if job["index"] < 10 else transfer / "panels" / g.split("/")[0]
            require(digest(p / "manifest.json") == job["panel"], "Changed input split")
            meta, images, held = references(p)
            ids = held[g]
            require(
                len(ids) == 3
                and set(ids).isdisjoint(job["ids"])
                and all(
                    hash_bytes(images[i]) not in job["pixels"] and meta["rows"][i]["role"] == "evaluation"
                    for i in ids
                ),
                "Support reference overlap",
            )
            data = [fixed_input(pipe, images[i], i, noise_seed=seed) for seed in REPLAYS for i in ids]
            name = str(job["index"]) + ".safetensors"
            records = {
                k: torch.stack(v).contiguous().cpu()
                for k, v in zip(("tokens", "target", "times", "sigma"), zip(*data))
            }
            np.testing.assert_allclose(records["times"][0].numpy(), np.array(TIMES) / 1000)
            save_file(records, str(d / name))
            index[g] = dict(ids=ids, file=name, sha=digest(d / name))
        atomic_json(d / "index.json", dict(seal=key, data=index, vae=vae.identity, seeds=REPLAYS))


def weights(root):
    table = read(root / "locked/weights.json")
    tasks = read(root / "bank/plan.json")
    records = []
    for seed in SEEDS:
        for job in tasks:
            i = job["index"]
            name = f"{seed}-{i}"
            track = table[name]
            expected = range(10 if job["dense"] else 100, 1001, 10 if job["dense"] else 100)
            require(sorted(map(int, track)) == list(expected), "Incomplete trajectory")
            for s in expected:
                if s >= 200:
                    records.append((name, job, s, track[str(s)]))
    return records


def check_record(rec, signature):
    values = np.asarray(rec["loss"])
    require(
        rec["identity"] == signature
        and values.shape == (len(REPLAYS), 3, len(TIMES))
        and np.isfinite(values).all()
        and (values > 0).all(),
        "Mismatched or damaged score",
    )
    return values


def identity(key, name, job, s, sha, index):
    return dict(
        seal=key,
        track=name,
        group=job["group"],
        step=s,
        weight=sha,
        bank=job["sha"],
        validation=index["data"][job["group"]]["sha"],
        times=list(TIMES),
        seeds=list(REPLAYS),
    )


def snapshot(root, name, step):
    return root / "train" / name / "snapshots" / str(step) / WEIGHTS


def replay(root, model, queue, output, *, verifier=verify, inventory=weights, locate=snapshot):
    key = verifier(root)
    import torch
    from safetensors.torch import load_file
    from diffusers import QwenImage21Pipeline

    index = read(root / "review/input/index.json")
    require(
        index["seal"] == key
        and index["seeds"] == list(REPLAYS)
        and index["vae"]["weights_sha"] == FIX_SHA,
        "Unmatched validation cache",
    )
    wanted = queue.read_text().split()
    select = set(wanted)
    tasks = [r for r in inventory(root) if f"{r[0]}/{r[2]}" in select]
    require(0 < len(tasks) == len(wanted) == len(select), "Invalid score shard")
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).to("cuda", dtype=torch.bfloat16).eval()
    out = root / "review" / output
    active = None
    installed = False
    count = 0
    with torch.inference_mode():
        for name, job, s, sha in tasks:
            sig = identity(key, name, job, s, sha, index)
            f = out / name / f"{s}.json"
            if f.exists():
                check_record(read(f), sig)
                continue
            src = locate(root, name, s)
            require(digest(src) == sha, "Unpaired weights")
            if not installed:
                activate(pipe, src)
                installed = True
            copy_adapter(net, load_file(str(src), device="cuda"))
            if active != job["index"]:
                active = job["index"]
                h = index["data"][job["group"]]
                source = root / "bank" / f"{active}.safetensors"
                target = root / "review/input" / h["file"]
                require(digest(source) == job["sha"] and digest(target) == h["sha"], "Unverified inputs")
                prompt = load_file(str(source), device="cuda")["prompt"]
                data = load_file(str(target), device="cuda")
                batches = list(zip(*(data[k] for k in ("tokens", "target", "times", "sigma"))))
            loss = torch.stack([velocity_error(net, prompt, z).mean(1) for z in batches]).reshape(
                len(REPLAYS), 3, len(TIMES)
            )
            rec = dict(identity=sig, loss=loss.cpu().tolist(), device=torch.cuda.get_device_name())
            check_record(rec, sig)
            f.parent.mkdir(exist_ok=True, parents=True)
            atomic_json(f, rec)
            count += 1
            if count % 5 == 0 or count == len(tasks):
                print(time.strftime("%T"), count, len(tasks), name, s, flush=True)
    require(verifier(root) == key, "Input seal changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--model", type=Path, default=default_model())
    cmd = p.add_subparsers(dest="op", required=True)
    prep = cmd.add_parser("prepare")
    prep.add_argument("sweep", type=Path)
    prep.add_argument("transfer", type=Path)
    run = cmd.add_parser("score")
    run.add_argument("queue", type=Path)
    run.add_argument("--output", choices=("main", "replica"), default="main")
    a = p.parse_args()
    if a.op == "prepare":
        prepare(a.root, a.sweep, a.transfer, a.model)
    else:
        replay(a.root, a.model, a.queue, a.output)
