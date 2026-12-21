"""Build verified evaluation inputs and run each seed on one GPU, including both generators."""

from pathlib import Path
import os
import hashlib
import json

from crisp_eval.protocol import EPOCHS, METRICS, selection, check_pair
from experiment_runner import Job
from zju_common import read, require, digest, staged_dir, atomic_json, atomic_text, write_csv


def methods(p):
    return [p.method, "crisp"] if getattr(p, "conditions_from", None) else [p.method]


def tasks(p):
    return ("cls", "loc") if len(p.labels) > 1 else ("loc",)


def jobs(root, p):
    base = root / "eval" / p.method
    yield [
        Job("eval-inputs", "crisp_evaluation.py", (root, "pack"), (base / "inputs",), "crisp", cpu=True)
    ]
    todo = []
    for seed in p.seeds:
        for task in tasks(p):
            out = base / task / str(seed)
            todo.append(
                Job(
                    f"fit-{task}-{seed}",
                    "crisp_evaluation.py",
                    (root, "fit", task, seed),
                    (out,),
                    "crisp",
                    resume=out,
                )
            )
    yield todo


def conditions(root, plan):
    """The pair identity covers the exact ordered normal and mask delivered to the editor."""
    import numpy as np
    from PIL import Image
    from zju_common import hash_bytes
    from zju_pairs import fingerprint, mark
    from crisp_conditions import archived_file

    h = hashlib.sha256()
    for key in plan.labels:
        entries = read(root / "units" / key / "data/manifest.json")
        require(len(entries) == plan.samples, "Incomplete generation bank")
        for i, r in enumerate(entries):
            require(
                (r["category"], r["label"], r["number"]) == (plan.category, key, i),
                "Wrong condition mapping",
            )
            raw = root / "sets" / plan.method / plan.category / key
            with Image.open(raw / "ori" / f"{i:04d}.png") as im, Image.open(
                raw / "mask" / f"{i:04d}.png"
            ) as mask:
                bitmap = np.asarray(mask) > 0
                require(
                    im.size == mask.size == (256, 256)
                    and fingerprint(im) == r["base_sha"]
                    and hash_bytes(bitmap) == r["mask_sha"]
                    and fingerprint(mark(im.convert("RGB"), bitmap)) == r["guide_sha"],
                    f"Changed exported condition {key}/{i}",
                )
            if getattr(plan, "conditions_from", None):
                ref = root / "units/reference" / plan.category / key
                for part, name in (
                    ("image", "reference_image_sha"),
                    ("mask", "reference_mask_sha"),
                    ("ori", "archived_ori_sha"),
                ):
                    require(
                        digest(archived_file(ref / part, f"{i:04d}")) == r[name],
                        f"Changed reference {key}/{part}/{i}",
                    )
            h.update(json.dumps([key, i, r["base_sha"], r["mask_sha"], r["guide_sha"]]).encode())
    return h.hexdigest()


def pack(root, plan):
    from crisp_eval.panel import pack as prepare
    from crisp_conditions import pair_images

    units = root / "units"
    cohort = read(units / "cohort.json")
    positives = sum(
        len(x["holdout"]) + len(x["val"])
        for x in (read(units / k / "data/unit.json") for k in plan.labels)
    )
    expected = (positives, positives + cohort["test_normals"])
    control = conditions(root, plan)
    generated = root / "sets" / plan.method
    base = root / "eval" / plan.method / "inputs"
    with staged_dir(base) as stage:
        sources = {plan.method: generated}
        if getattr(plan, "conditions_from", None):
            reference = units / "reference"
            sources["crisp"] = reference
            sources[plan.method] = stage / "aligned"
            pair_images(
                generated / plan.category,
                reference / plan.category,
                sources[plan.method] / plan.category,
                plan.labels,
            )
        prior = None
        for method, path in sources.items():
            output = stage / method
            prepare(
                plan.category,
                method,
                view=units / "mvtec-input",
                generated=path,
                base=output,
                labels=plan.labels,
                samples=plan.samples,
                expected=expected,
                conditions=control,
            )
            meta = read(output / "index.json")
            if prior:
                other = read(prior / "index.json")
                require(
                    all(meta[n] == other[n] for n in ("test", "holdout", "conditions", "labels")),
                    "Mismatched test panel",
                )
                for name, sha in meta["hashes"].items():
                    if name != "positives.npy":
                        require(sha == other["hashes"][name], f"Unpaired input {name}")
                        (output / name).unlink()
                        os.link(prior / name, output / name)
            prior = output


def validate_result(folder, source, p, method, task, seed):
    data = read(folder / "result.json")
    control = data["run"]
    epochs = getattr(p, "eval_epochs", None) or EPOCHS[task]
    require(
        (
            control["seed"],
            control["category"],
            control["classes"],
            control["method"],
            control["task"],
            control["samples"],
            control["epochs"],
        )
        == (seed, p.category, p.labels, method, task, p.samples, epochs),
        "Misassigned evaluation result",
    )
    meta = read(source / "index.json")
    require(
        digest(source / "index.json") == control["source"]
        and meta["conditions"] == control["conditions"]
        and data["model_sha"] == digest(folder / "best.pt")
        and data["output_sha"] == digest(folder / "selected.npy")
        and data["replay_max"] < 1e-6,
        "Evaluation artifact changed",
    )
    history = data["history"]
    require([r["epoch"] for r in history] == list(range(1, epochs + 1)), "Missing evaluation epochs")
    for row in history:
        scores = row["metrics"]
        require(selection(task, scores) == row["selection"], "Wrong selection rule")
        if task == "cls":
            require(
                scores["n"] == len(meta["holdout"])
                and scores["accuracy"] == scores["correct"] / scores["n"],
                "Classification denominator changed",
            )
    require(max(history, key=lambda r: r["selection"]) == data["winner"], "Not the first highest score")
    return data


def fit(root, p, task, seed):
    import torch
    from crisp_eval.engine import train

    require(task in tasks(p) and seed in p.seeds, "Unplanned evaluation")
    parent = root / "eval" / p.method
    previous = None
    for method in methods(p):
        inputs = parent / "inputs" / method
        folder = parent / task / str(seed) / method
        with torch.cuda.stream(torch.cuda.Stream()):
            train(
                task,
                p.category,
                method,
                seed,
                root=folder,
                src=inputs,
                repo=Path(os.environ["CRISP_REPO"]),
                epochs=getattr(p, "eval_epochs", None) or EPOCHS[task],
                samples=p.samples,
            )
        data = validate_result(folder, inputs, p, method, task, seed)
        if previous:
            check_pair(previous, data["run"])
        previous = data["run"]
        torch.cuda.empty_cache()


def rows_for(root, p):
    base = root / "eval" / p.method
    result = []
    for seed in p.seeds:
        controls = {}
        for method in methods(p):
            selected = {}
            final = {}
            epochs = {}
            meta = read(base / "inputs" / method / "index.json")
            row = dict(
                category=p.category,
                method=method,
                seed=seed,
                defects=len(meta["holdout"]),
                normals=len(meta["test"]) - len(meta["holdout"]),
                selected=selected,
                final=final,
                epochs=epochs,
            )
            for task in tasks(p):
                data = validate_result(
                    base / task / str(seed) / method, base / "inputs" / method, p, method, task, seed
                )
                if task in controls:
                    check_pair(controls[task], data["run"])
                controls[task] = data["run"]
                winner = data["winner"]
                last = data["history"][-1]
                keys = ("accuracy",) if task == "cls" else METRICS
                epochs[task] = winner["epoch"]
                selected.update({key: winner["metrics"][key] for key in keys})
                final.update({key: last["metrics"][key] for key in keys})
                if task == "cls":
                    peak = max(data["history"], key=lambda r: r["metrics"]["accuracy"])
                    row.update(
                        best_global_epoch=peak["epoch"],
                        best_global_accuracy=peak["metrics"]["accuracy"],
                        selected_last_batch=winner["metrics"]["last_batch"],
                    )
            result.append(row)
    return result


def flat(row):
    info = {k: v for k, v in row.items() if k not in ("selected", "final", "epochs")}
    for kind in ("epochs", "selected", "final"):
        info.update({f"{kind}_{k}": v for k, v in row[kind].items()})
    return info


def report(root, p):
    from experiment_batch import aggregate, markdown, runtime_id

    rows = rows_for(root, p)
    cohort = read(root / "units/cohort.json")
    protocol = dict(
        dataset=p.spec["name"],
        seeds=p.seeds,
        method=p.method,
        steps=p.steps,
        render_steps=p.render_steps,
        samples=p.samples,
        scale=p.scale,
        augmentation=p.augmentation,
        projection=p.projection,
        probability=getattr(p, "probability", None),
        min_mask_area=p.min_mask_area,
        paired=len(methods(p)) == 2,
        epochs={t: getattr(p, "eval_epochs", None) or n for t, n in EPOCHS.items()},
        code=runtime_id(p.code),
        spec=p.spec,
        mask_policy=p.mask_policy if hasattr(p, "mask_policy") else "strict",
        dispatch=getattr(p, "dispatch_sha", None),
    )
    summary = aggregate(rows)
    summary_text = markdown(summary)
    lines = [
        f"# {p.spec['name']} · {p.category}",
        "",
        summary_text,
        "",
        f"评测使用 {rows[0]['defects']} 张真实缺陷图，定位另用 {rows[0]['normals']} 张正常图。缺陷图包括生成器诊断样本。",
        "分类存档以原生最后一批准确率选轮，表中 Top-1 按全部真实缺陷图计算。逐种子表另列全样本最高轮。定位按 AUROC-I、AUROC-P、AP-P、PRO 之和选轮，并列取最早一轮。测评数据参与了选轮。",
        "",
        "|缺陷|有效文件|不同掩膜|跳过|复用|生成面积中位数|真实面积中位数|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, r in cohort["mask_inventory"].items():
        lines.append(
            f"|{label}|{r['distinct_files']}|{r['unique_masks']}|{len(r['invalid'])}|{r['reused']}|{r['generated_area']['median']}|{r['real_area']['median']}|"
        )
    if cohort.get("skipped"):
        lines.extend(["", f"因样本不足排除的缺陷及原始张数为 {cohort['skipped']}。"])
    write_csv(root / "native-seeds.csv", [flat(r) for r in rows])
    atomic_json(
        root / "native.json",
        dict(
            category=p.category,
            protocol=protocol,
            rows=rows,
            summary=summary,
            plan_sha=digest(root / "experiment.json"),
            seeds_sha=digest(root / "native-seeds.csv"),
        ),
    )
    atomic_text(root / "REPORT.md", "\n".join(lines) + "\n")
