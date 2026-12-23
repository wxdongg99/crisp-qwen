"""Replay the historical product-held-out LAR predictor on the actual new adapters.

The old filters/coefficients and age priors were calibrated on earlier products.
Recover normalization from training probes only and check every archived probability.
This comparator has no influence on Q1-Q3.
"""

import argparse
from pathlib import Path

import numpy as np
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, write_csv, staged_dir
from research.t2i.t2i_dense_analysis import layer_grid
from research.t2i.t2i_dense_probe import activate, collapse, load_support
from research.t2i.t2i_loss_panel import BANDS, FINE, csv_rows
from research.t2i.t2i_loss_position import STEPS, causal, first_crossing, standardized
from research.t2i.t2i_probe import alignment, install
from research.t2i.t2i_validation import predict
from research.t2i.train_t2i_mask import WEIGHTS


def vector(grid):
    bands = collapse(grid, BANDS)
    return (*bands, *FINE), np.r_[list(bands.values()), grid.ravel()]


def archive(lar, group):
    file = lar / "probes" / (group.replace("/", "-") + ".json")
    require(
        digest(file) == read(lar / "sealed/lock.json")["probes"][group], "Historical LAR probes changed"
    )
    return read(file)


def prepare(root, sweep, transfer, lar):
    """Read only the archived training inputs, with their source IDs and hashes."""
    import torch
    from crisp_qwen.core.tensors import atomic_save

    info = {}
    with staged_dir(root / "support") as dest:
        for job in read(root / "bank/plan.json"):
            g, i = job["group"], job["index"]
            base = i < 10
            prod = g.split("/")[0]
            panel = sweep / "inputs/panel" if base else transfer / "panels" / prod
            path = (
                sweep / "staging/probes/probing/training-inputs.pt"
                if base
                else transfer / "jobs" / (prod + ".pt")
            )
            ref = archive(lar, g)
            require(
                digest(path) == ref["cache"]
                and digest(panel / "manifest.json") == job["panel"]
                and read(panel / "manifest.json")["groups"][g]["support"] == job["ids"],
                "Changed support bank",
            )
            raw = torch.load(path, weights_only=True, map_location="cpu")
            inputs = raw.get("alignment", raw)[g]
            require(len(inputs[1]) == ref["images"] == len(job["ids"]), "Missing support probes")
            f = dest / f"{i}.pt"
            atomic_save(inputs, f)
            info[str(i)] = dict(group=g, sha=digest(f), sources=job["ids"], original=ref["cache"])
        atomic_json(dest / "check.json", info)


def measure(root, tracks, run, model, shards, slot):
    import torch
    from diffusers import QwenImage21Pipeline

    weights = read(run / "weights.json")
    jobs = read(root / "bank/plan.json")
    out = run / "lar"
    out.mkdir(exist_ok=True)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).to("cuda", dtype=torch.bfloat16).eval()
    active = False
    with torch.inference_mode():
        for tag in sorted(weights)[slot::shards]:
            i = int(tag.split("-")[1])
            job = jobs[i]
            dest = out / (tag + ".json")
            if dest.exists():
                require(read(dest)["source"] == digest(run / "weights.json"), "Stale LAR")
                continue
            prompt, probes = load_support(root, i, dict(group=job["group"], images=len(job["ids"])))
            rows = []
            for s in range(100, 1001, 100):
                adapter = tracks / "train" / tag / "snapshots" / str(s) / WEIGHTS
                require(digest(adapter) == weights[tag][str(s)], "Wrong LAR weight")
                if not active:
                    activate(pipe, adapter)
                    active = True
                with install(net, adapter) as hooks:
                    for tokens, _, times, _ in probes:
                        predict(net, prompt, tokens, times)
                rows.append(layer_grid(alignment(hooks, len(probes))).tolist())
            atomic_json(
                dest,
                dict(
                    tag=tag,
                    group=job["group"],
                    source=digest(run / "weights.json"),
                    inputs=digest(root / "support/check.json"),
                    code=digest(Path(__file__)),
                    layers=rows,
                ),
            )
            print(tag, job["group"], flush=True)


def frozen_models(lar, history):
    """Reconstruct archived predictors without opening the historical loss panel."""
    files = read(history / "locked/lock.json")["files"]
    for k in ("features.csv", "probabilities.csv"):
        require(digest(history / "locked" / k) == files[k], "Historical model changed")

    def table(k):
        return [x for x in csv_rows(history / "locked" / k) if x["method"] == "layer_screen"]

    coef = table("features.csv")
    probs = table("probabilities.csv")
    groups = sorted(read(lar / "sealed/lock.json")["probes"])
    history_x = []
    for g in groups:
        rows = archive(lar, g)["rows"][1:]
        require([r["step"] for r in rows] == list(range(100, 1001, 100)), "Missing LAR history")
        names, values = zip(*(vector(layer_grid(r["layers"])) for r in rows))
        history_x.append(values)
    x, fields = causal(history_x, names[0])
    result = {}
    for prod in sorted({g.split("/")[0] for g in groups}):
        hold = np.asarray([g.split("/")[0] == prod for g in groups])
        selected = [q for q in coef if q["held_product"] == prod]
        ids = [fields.index(q["feature"]) for q in selected]
        prior = [q for q in probs if q["group"] == np.asarray(groups)[hold][0]]
        require([int(q["step"]) for q in prior] == STEPS.tolist(), "LAR steps changed")
        z = x[~hold][:, :, ids]
        mean = np.nanmean(z, axis=0)
        scale = np.sqrt(np.mean(np.where(np.isfinite(z), z - mean, 0) ** 2, axis=(0, 1)))
        model = dict(
            fields=[fields[i] for i in ids],
            coef=[float(q["coef"]) for q in selected],
            mean=mean,
            scale=np.where(scale > 1e-12, scale, 1.0),
            prior=[float(q["age"]) for q in prior],
        )
        for j in np.flatnonzero(hold):
            ref = [float(q["score"]) for q in probs if q["group"] == groups[j]]
            np.testing.assert_allclose(probability(model, x[j], fields), ref, rtol=0, atol=1e-11)
        result[prod] = model
    return result


def probability(model, x, fields):
    cols = [fields.index(k) for k in model["fields"]]
    z = standardized(x[:, cols], model["mean"], model["scale"])
    return np.clip(model["prior"] + z @ model["coef"], 0, 1)


def decide(root, run, lar, history):
    models = frozen_models(lar, history)
    rows = []
    jobs = read(root / "bank/plan.json")
    for tag in sorted(read(run / "weights.json")):
        seed, i = map(int, tag.split("-"))
        g = jobs[i]["group"]
        z = read(run / f"lar/{tag}.json")
        require(
            z["source"] == digest(run / "weights.json")
            and z["inputs"] == digest(root / "support/check.json")
            and z["tag"] == tag
            and z["group"] == g
            and z["code"] == digest(Path(__file__))
            and len(z["layers"]) == 10,
            "Changed LAR track",
        )
        names, v = zip(*(vector(np.array(grid)) for grid in z["layers"]))
        x, fields = causal([v], names[0])
        p = probability(models[g.split("/")[0]], x[0], fields)
        step = STEPS[first_crossing(p[None])[0]]
        rows.append(
            dict(
                seed=seed,
                group=g,
                selected=step,
                trigger=int((p >= 0.5).any()),
                sha=read(run / "weights.json")[tag][str(step)],
                **{f"p{s}": v for s, v in zip(STEPS, p)},
            )
        )
    write_csv(run / "lar.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    cmds = p.add_subparsers(dest="op", required=True)
    for name, fields in (
        ("prepare", ("sweep", "transfer", "lar")),
        ("decide", ("run", "lar", "history")),
        ("measure", ("tracks", "run", "model")),
    ):
        sub = cmds.add_parser(name)
        for f in fields:
            sub.add_argument(f, type=Path)
    sub.add_argument("--shards", type=int, default=1)
    sub.add_argument("--slot", type=int, default=0)
    args = vars(p.parse_args())
    {"prepare": prepare, "decide": decide, "measure": measure}[args.pop("op")](**args)
