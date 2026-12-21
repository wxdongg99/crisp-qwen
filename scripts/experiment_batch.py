"""Deterministic, disjoint category assignments for local and multi-host benchmark runs."""

from pathlib import Path
from zju_common import atomic_json, locked, read, require
from dataset_spec import component, profile


def categories(args):
    spec = profile(args.dataset or "zju")
    require(spec["layout"] != "zju" and not args.category, "Select a product dataset with --categories")
    names = [n for word in args.categories for n in word.split(",")]
    if names == ["all"]:
        import os

        base = args.root or os.environ.get(spec["root_env"])
        require(base, "Set the dataset root for category discovery")
        names = sorted(
            p.name
            for p in Path(base).iterdir()
            if (p / "test").is_dir() and (p / "ground_truth").is_dir()
        )
    require(
        names and "all" not in names and len(set(map(component, names))) == len(names),
        "Invalid category list",
    )
    return names


def partition(root, names, worker, dry):
    parts = worker.split("/")
    require(
        len(parts) == 2 and all(p.isdecimal() for p in parts), "Use --worker INDEX/COUNT (zero-based)"
    )
    i, n = map(int, parts)
    require(0 <= i < n <= len(names), "Worker index/count out of bounds")
    assignments = [names[j::n] for j in range(n)]
    if not dry:
        path = root / "batch.json"
        with locked(root / ".batch.lock"):
            plan = dict(categories=names, assignments=assignments)
            if path.exists():
                require(read(path) == plan, "Batch membership or worker count changed")
            else:
                atomic_json(path, plan)
    return assignments[i]


def aggregate(rows):
    """Average categories within each seed first. Single-class products contribute localization only."""
    from statistics import mean, stdev
    from math import isfinite

    require(rows, "Empty evaluation")
    by_key = {(r["method"], r["category"], r["seed"]): r for r in rows}
    names = list(dict.fromkeys(r["method"] for r in rows))
    products = sorted({r["category"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    require(
        len(rows) == len(by_key) == len(names) * len(products) * len(seeds),
        "Incomplete or duplicate seed/arm panel",
    )
    for cat in products:
        cols = by_key[names[0], cat, seeds[0]]["selected"].keys()
        require(
            cols
            and all(
                by_key[m, cat, s][table].keys() == cols
                for m in names
                for s in seeds
                for table in ("selected", "final")
            ),
            "Metric coverage changed",
        )

    def summarize(values):
        require(all(isfinite(x) for x in values), "Invalid metric")
        return dict(
            mean=mean(values),
            sd=stdev(values) if len(seeds) > 1 else None,
            per_seed=dict(zip(map(str, seeds), values)),
        )

    result = {}
    for name in names:
        result[name] = {}
        for phase in ("selected", "final"):
            scores = {}
            for key in sorted({k for r in rows for k in r[phase]}):
                included = [cat for cat in products if key in by_key[name, cat, seeds[0]][phase]]
                macro = [mean(by_key[name, cat, s][phase][key] for cat in included) for s in seeds]
                scores[key] = dict(categories=len(included), **summarize(macro))
            result[name][phase] = scores
    if "crisp" in names and len(names) == 2:
        candidate = next(k for k in names if k != "crisp")
        delta = {}
        for phase in ("selected", "final"):
            delta[phase] = {}
            for metric, r in result[candidate][phase].items():
                ref = result["crisp"][phase][metric]["per_seed"]
                delta[phase][metric] = dict(
                    categories=r["categories"],
                    **summarize([v - ref[s] for s, v in r["per_seed"].items()]),
                )
        result[f"{candidate} − crisp"] = delta
    return result


def markdown(metrics):
    from crisp_eval.protocol import METRICS

    lines = [
        "单位为 %，差值为百分点。先按品类等权，再报告跨种子均值与样本标准差。单类品类不参加分类。",
        "",
        "|方法|轮次|Top-1|AUROC-I|AP-I|AUROC-P|AP-P|PRO|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, phases in metrics.items():
        for phase, values in phases.items():
            cells = []
            for key in ("accuracy", *METRICS):
                if key not in values:
                    cells.append("—")
                    continue
                x = values[key]
                cells.append(
                    f"{100 * x['mean']:.2f}" + (f" ± {100 * x['sd']:.2f}" if x["sd"] is not None else "")
                )
            lines.append(
                "|" + "|".join([name, "原生选轮" if phase == "selected" else "末轮", *cells]) + "|"
            )
    return "\n".join(lines)


def checksum(payload):
    import hashlib
    import json

    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_bundle(path, payload):
    atomic_json(path, dict(payload=payload, sha256=checksum(payload)))


def package(root, index):
    """An explicit, portable worker result. Original predictions stay on the producing machine."""
    from zju_common import digest

    batch = read(root / "batch.json")
    runs = {}
    rows = []
    protocol = None
    for name in batch["assignments"][index]:
        path = root / name
        receipt = read(path / "workflow/report.json")
        for file in ("native.json", "native-seeds.csv", "REPORT.md"):
            require(
                receipt["files"].get(str(path / file)) == digest(path / file), "Unsigned category report"
            )
        data = read(path / "native.json")
        require(
            data["category"] == name
            and receipt["plan_sha"] == data["plan_sha"] == digest(path / "experiment.json")
            and data["seeds_sha"] == digest(path / "native-seeds.csv"),
            "Mismatched category report",
        )
        require(protocol is None or protocol == data["protocol"], "Different protocols in one worker")
        protocol = data["protocol"]
        rows.extend(data["rows"])
        runs[name] = digest(path / "native.json")
    dest = root / f"worker-{index}.json"
    write_bundle(dest, dict(batch, index=index, protocol=protocol, runs=runs, rows=rows))
    return dest


def collect(root, files):
    from zju_common import atomic_text, write_csv
    from crisp_eval.workflow import flat

    runs = {}
    rows = []
    protocol = None
    indices = set()
    layout = None
    for path in files:
        info = read(path)
        item = info["payload"]
        require(info["sha256"] == checksum(item), "Changed worker result")
        parts = item["assignments"]
        names = item["categories"]
        require(
            parts
            and len(set(names)) == len(names)
            and parts == [names[j :: len(parts)] for j in range(len(parts))],
            "Invalid category partition",
        )
        require(layout is None or layout == parts, "Incompatible batches")
        layout = parts
        idx = item["index"]
        require(idx in range(len(parts)) and idx not in indices, "Repeated or unknown worker")
        indices.add(idx)
        require(
            set(item["runs"]) == set(parts[idx]) == {r["category"] for r in item["rows"]},
            "Worker returned wrong categories",
        )
        require(
            protocol is None or protocol == item["protocol"],
            "Workers used different evaluation protocols or code",
        )
        protocol = item["protocol"]
        runs.update(item["runs"])
        rows.extend(item["rows"])
    require(layout and len(indices) == len(layout), "Missing workers")
    expected = {protocol["method"]} | ({"crisp"} if protocol["paired"] else set())
    require(
        {r["method"] for r in rows} == expected and {r["seed"] for r in rows} == set(protocol["seeds"]),
        "Wrong methods or seeds",
    )
    rows.sort(key=lambda r: (r["category"], r["method"], r["seed"]))
    metrics = aggregate(rows)
    root.mkdir(parents=True, exist_ok=True)
    prior = root / "summary.json"
    if prior.is_file():
        require(read(prior)["runs"] == runs, "Refusing to replace a different collection")
    flat_rows = [flat(r) for r in rows]
    columns = list(dict.fromkeys(k for r in flat_rows for k in r))
    write_csv(root / "summary-seeds.csv", [{k: r.get(k) for k in columns} for r in flat_rows])
    atomic_text(
        root / "SUMMARY.md",
        f"# {protocol['dataset']} · {len(runs)} 个品类\n\n"
        + markdown(metrics)
        + "\n\n原生选轮使用测评数据，结果属于选轮集成绩。逐品类与逐种子结果见 summary-seeds.csv。\n",
    )
    atomic_json(prior, dict(protocol=protocol, runs=runs, metrics=metrics))


PORTABLE = (
    "method",
    "steps",
    "samples",
    "render_steps",
    "batch",
    "scale",
    "augmentation",
    "projection",
    "probability",
    "mask_policy",
    "min_mask_area",
    "skip_unsupported",
    "label_policy",
    "seeds",
    "eval_epochs",
    "labels",
)


def runtime_id(code):
    """An unrelated dirty file is recorded locally but need not match across machines."""
    return {name: {k: v for k, v in entry.items() if k != "dirty"} for name, entry in code.items()}


def export_dispatch(args, names, plans):
    count = args.export_workers
    require(0 < count <= len(names), "Set --export-workers between 1 and the number of categories")
    sample = plans[0]
    settings = {k: getattr(sample, k, None) for k in PORTABLE}
    settings.update(labels=args.labels, label_policy=args.label_policy)
    payload = dict(
        settings=settings,
        spec=sample.spec,
        categories=names,
        workers=count,
        assignments=[names[i::count] for i in range(count)],
        code=runtime_id(sample.code),
        groups={p.category: p.labels for p in plans},
        paired=bool(args.conditions_from),
    )
    target = args.run / "dispatch.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        require(
            read(target).get("sha256") == checksum(payload),
            "Dispatch already exists with different settings",
        )
    write_bundle(target, payload)
    print(f"Wrote {target} for {count} workers")


def apply_dispatch(args):
    from experiment_runner import revisions

    source = read(args.plan)
    payload = source["payload"]
    require(checksum(payload) == source["sha256"], "Changed dispatch file")
    require(
        not args.categories and not args.category and not args.export_workers and not args.collect,
        "The dispatch already names its categories",
    )
    args.dataset = args.dataset or payload["spec"]["name"]
    require(profile(args.dataset) == payload["spec"], "Dataset profile changed")
    require(runtime_id(revisions()) == payload["code"], "Code differs from the exported job plan")
    require(args.worker.split("/")[-1] == str(payload["workers"]), "Use the worker count in the dispatch")
    require(bool(args.conditions_from) == payload["paired"], "Use the same archive mode on all hosts")
    for key in PORTABLE:
        value = payload["settings"][key]
        require(
            getattr(args, key) is None or getattr(args, key) == value,
            f"Changed dispatched setting: {key}",
        )
        setattr(args, key, value)
    args.categories = payload["categories"]
    args.dispatch_sha = source["sha256"]
    return payload["groups"]
