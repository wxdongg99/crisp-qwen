"""Pair the ZJU AdamW and Muon validation sweeps at identical noise and image conditions."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

from zju_common import digest, read, require
from zju_common import write_csv as write_rows
from zju_lfp import FLOW, snapshot_steps
from zju_protocol import LATENT_CHANNELS, TARGET_TOKENS, TRAIN, VALIDATION

FIELDS = ("objective", "global", "foreground", "background")
SCHEDULE = (0, *snapshot_steps(FLOW["steps"]))
REPLAY_STEPS = (FLOW["replay_step"], FLOW["steps"])


def check_configs(a, b):
    expected = dict(momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw")
    if a["optimizer"] != "AdamW" or b != {**a, "optimizer": "Muon", "muon": expected} or a["smoke"]:
        raise ValueError("Unmatched optimizer comparison")


def paired_means(left, right, metric):
    def group(records):
        by_slot = {(r["key"], r["index"], r.get("seed")): float(r[metric]) for r in records}
        if len(by_slot) != len(records) or not by_slot or not all(map(math.isfinite, by_slot.values())):
            raise ValueError("Duplicate, empty or nonfinite metrics")
        return by_slot

    a, b = group(left), group(right)
    if a.keys() != b.keys():
        raise ValueError("Mismatched inputs or noise")
    images = defaultdict(list)
    for slot in a:
        images[slot[0]].append(slot)
    if len({len(v) for v in images.values()}) != 1:
        raise ValueError("Expected balanced draws per image")
    diffs = [mean(b[k] - a[k] for k in slots) for slots in images.values()]
    avg = mean(a.values())
    return dict(
        metric=metric,
        n_images=len(images),
        n_draws=len(a),
        adamw=avg,
        muon=mean(b.values()),
        delta=mean(diffs),
        relative_pct=100 * mean(diffs) / avg,
        wins=sum(d < 0 for d in diffs),
    )


def validation(root, arm, step):
    d = root / arm
    if step == 0:
        return read(d / "base.json")["records"]
    return read(d / f"step-{step:05}" / "validation.json")["metrics"]["records"]


def setup(left, right, arm):
    a, b = [read(root / arm / "config.json") for root in [left, right]]
    check_configs(a, b)
    if (
        a["objective"] != arm
        or a["steps"] != FLOW["steps"]
        or a["validation_indices"] != FLOW["validation_indices"]
    ):
        raise ValueError("Unexpected run")
    if validation(left, arm, 0) != validation(right, arm, 0):
        raise ValueError("Different initial validation")
    for root in [left, right]:
        if (
            digest(root / "features.safetensors") != a["cache_sha"]
            or digest(root / "inputs/views.json") != a["views_sha"]
        ):
            raise ValueError("Cache changed")
    return a


def compare(a):
    output = []
    for arm in ("global", "lfp"):
        cfg = setup(a.adamw, a.muon, arm)
        keys = {r["key"] for r in read(a.muon / "inputs/views.json")["rows"] if r["split"] == "val"}
        slots = {(k, i) for k in keys for i in cfg["validation_indices"]}
        require(len(slots) == 48, "Unexpected validation slots")
        logs = [
            (root / arm / f"step-{a.through:05}/train.jsonl").read_text().splitlines()
            for root in (a.adamw, a.muon)
        ]
        if (
            len(logs[0]) != a.through
            or len(logs[1]) != a.through
            or json.loads(logs[0][0]) != json.loads(logs[1][0])
        ):
            raise ValueError("Incomplete training trace or mismatched first step")
        for line1, line2 in zip(*logs):
            x, y = json.loads(line1), json.loads(line2)
            if any(x[k] != y[k] for k in ("key", "view", "step", "index")):
                raise ValueError("Unpaired training conditions")
        for step in SCHEDULE:
            if step > a.through:
                break
            left, right = [validation(root, arm, step) for root in (a.adamw, a.muon)]
            if {(r["key"], r["index"]) for r in left} != slots:
                raise ValueError("Unexpected validation cases")
            output.extend(dict(arm=arm, step=step, **paired_means(left, right, k)) for k in FIELDS)
            print(arm, step, "Muon vs AdamW (%)", round(output[-4]["relative_pct"], 3))
    write_rows(a.muon / f"paired-{a.through}.csv", output)


def replay(a):
    """Replay both optimizers with old and fresh random noise using stock DiT.forward."""
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from safetensors.torch import load_file

    from zju_flow import FlowStep, model_with_lora

    arm = a.replay
    cfg = setup(a.adamw, a.muon, arm)
    rows = read(a.muon / "inputs/views.json")["rows"]
    train = [i for i, r in enumerate(rows) if r["split"] == "train" and r["view"] == 0]
    val = [i for i, r in enumerate(rows) if r["split"] == "val"]
    require(len(train) == TRAIN and len(val) == VALIDATION, "Incorrect training or validation split")
    bank = load_file(a.muon / "features.safetensors")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(cfg["seed"])
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        cfg["model"], subfolder="scheduler", local_files_only=True
    )
    times = scheduler.timesteps.cuda() / 1000
    sigmas = scheduler.sigmas.to("cuda", torch.bfloat16)
    gen = torch.Generator(device="cuda")
    net, params = model_with_lora(cfg["model"])
    net.eval()
    flow = FlowStep(net, bank, arm)
    all_rows = []
    summary = []
    for step in REPLAY_STEPS:
        blocks = defaultdict(list)
        for method, root in [("AdamW", a.adamw), ("Muon", a.muon)]:
            d = root / arm / f"step-{step:05}"
            if digest(d / "state.pt") != read(d / "validation.json")["state_sha"]:
                raise ValueError("Corrupt training state")
            state = torch.load(d / "state.pt", map_location="cpu", weights_only=True)
            require(
                state["config"] == read(root / arm / "config.json") and state["step"] == step,
                "Checkpoint configuration or step mismatch",
            )
            require(
                state["config"]["optimizer"] == method and state["trainable"].keys() == params.keys(),
                "Optimizer or weight keys changed",
            )
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(state["trainable"][k])
                reference = {(r["key"], r["index"]): r for r in validation(root, arm, step)}
                maxdiff = 0.0
                for name, indices, base, rep in [
                    ("original", val, 700000, 1),
                    ("fresh", val, 900000, 4),
                    ("train", train, 800000, 1),
                ]:
                    records = []
                    for j, i in enumerate(indices):
                        fixed = [
                            bank[k][i : i + 1].cuda() for k in ("condition", "target", "prompt", "mask")
                        ]
                        for repeat in range(rep):
                            for z, t in enumerate(cfg["validation_indices"]):
                                seed = base + repeat * 1000 + j * 4 + z
                                noise = torch.randn(
                                    (1, LATENT_CHANNELS, TARGET_TOKENS),
                                    device="cuda",
                                    dtype=torch.bfloat16,
                                    generator=gen.manual_seed(seed),
                                ).transpose(1, 2)
                                stats = flow.compute(
                                    fixed + [noise, times[t : t + 1], sigmas[t : t + 1]], reference=True
                                )
                                row = dict(
                                    arm=arm,
                                    step=step,
                                    optimizer=method,
                                    split=name,
                                    key=rows[i]["key"],
                                    index=t,
                                    seed=seed,
                                    **dict(zip(FIELDS, stats.tolist())),
                                )
                                if name == "original":
                                    expected = reference[row["key"], t]
                                    maxdiff = max(maxdiff, max(abs(row[k] - expected[k]) for k in FIELDS))
                                records.append(row)
                    if maxdiff > 1e-6:
                        raise ValueError(f"Validation replay difference {maxdiff}")
                    blocks[name].append(records)
                    all_rows.extend(records)
                    print(
                        arm,
                        step,
                        method,
                        name,
                        len(records),
                        mean(r["objective"] for r in records),
                        "max_replay_error",
                        maxdiff,
                        flush=True,
                    )
        for name, subsets in blocks.items():
            for k in FIELDS:
                summary.append(dict(arm=arm, step=step, split=name, **paired_means(*subsets, k)))
    write_rows(a.muon / f"replay-{arm}.csv", all_rows)
    write_rows(a.muon / f"replay-summary-{arm}.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adamw", type=Path, required=True)
    parser.add_argument("--muon", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--through", type=int, choices=SCHEDULE[1:], default=FLOW["steps"])
    mode.add_argument("--replay", choices=["global", "lfp"])
    args = parser.parse_args()
    if args.replay:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        replay(args)
    else:
        compare(args)
