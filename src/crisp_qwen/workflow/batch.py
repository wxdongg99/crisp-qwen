"""Deterministic, disjoint category assignments for local and multi-host benchmark runs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from crisp_qwen.core.hashing import checksum as checksum
from crisp_qwen.core.io import ROOT, atomic_json, locked, read, require
from crisp_qwen.core.reports import aggregate as aggregate, markdown as markdown, flat, runtime_id
from crisp_qwen.data.spec import component, profile
from crisp_qwen.workflow.settings import PORTABLE
from crisp_qwen.workflow.integrity import INTERNAL
from crisp_qwen.workflow.receipts import verify_outputs
from crisp_qwen.workflow.collection import RECEIPT, seal, verify_batch, write_bundle as write_bundle
from crisp_qwen.workflow.comparability import comparable, provenance, version_table


def categories(args):
    spec = profile(args.dataset or "zju")
    from crisp_qwen.workflow.registry import resolve

    dataset = resolve(spec).dataset
    require(
        hasattr(dataset, "discover") and not args.category, "Select a product dataset with --categories"
    )
    names = [n for word in args.categories for n in word.split(",")]
    if names == ["all"]:
        import os

        base = args.root or os.environ.get(spec["root_env"])
        require(base, "Set the dataset root for category discovery")
        names = dataset.discover(Path(base), spec)
    require(
        names
        and not (set(names) & (INTERNAL | {"all", "batch.json", "workflow", "experiment.json"}))
        and len(set(map(component, names))) == len(names),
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


def package(root, index, *, failures=None, allow_mixed=False):
    """An explicit, portable worker result. Original predictions stay on the producing machine."""
    from crisp_qwen.core.hashing import digest

    batch = read(root / "batch.json")
    runs = {}
    versions = {}
    bindings = {}
    rows = []
    protocol = None
    for name in batch["assignments"][index]:
        if name in (failures or {}):
            continue
        path = root / name
        outputs = [path / file for file in ("native.json", "native-seeds.csv", "REPORT.md")]
        receipt = verify_outputs(path, "report", "report", outputs)
        bindings[name] = dict(report=digest(path / "workflow/report.json"), plan=receipt["plan_sha"])
        data = read(path / "native.json")
        require(
            data["category"] == name
            and receipt["plan_sha"] == data["plan_sha"] == digest(path / "experiment.json")
            and data["seeds_sha"] == digest(path / "native-seeds.csv"),
            "Mismatched category report",
        )
        plan = read(path / "experiment.json")
        current = data["protocol"]
        if plan.get("version") == 3:
            require(current["code"] == runtime_id(plan["code"]), "Report code differs from plan")
            versions[name] = provenance(path)
            current = dict(
                current,
                batch=plan["batch"],
                skip_unsupported=bool(plan.get("skip_unsupported")),
                label_policy=plan.get("label_policy", {}),
                jpeg_codec=plan["jpeg_codec"],
            )
        current = comparable(current, versions, allow_mixed)
        require(protocol is None or protocol == current, "Different protocols or snapshots in one worker")
        protocol = current
        rows.extend(data["rows"])
        runs[name] = digest(path / "native.json")
    dest = root / f"worker-{index}.json"
    write_bundle(
        dest,
        dict(
            batch,
            index=index,
            protocol=protocol,
            runs=runs,
            rows=rows,
            failures=failures or {},
            versions=versions,
            bindings=bindings,
        ),
    )
    return dest


def combine(files, allow_partial, allow_mixed):
    """Authenticate the worker assignment and reduce only a complete method/seed panel."""

    runs = {}
    versions = {}
    bindings = {}
    rows = []
    protocol = None
    workers = {}
    layout = None
    for path in files:
        info = read(path)
        item = info["payload"]
        require(info["sha256"] == checksum(item), "Changed worker result")
        parts = item["assignments"]
        names = item["categories"]
        require(
            parts
            and names
            and len(parts) <= len(names)
            and len(set(map(component, names))) == len(names)
            and parts == [names[j :: len(parts)] for j in range(len(parts))],
            "Invalid category partition",
        )
        require(layout is None or layout == parts, "Incompatible batches")
        layout = parts
        idx = item["index"]
        require(idx in range(len(parts)) and str(idx) not in workers, "Repeated or unknown worker")
        workers[str(idx)] = info["sha256"]
        failed = set(item.get("failures", {}))
        require(failed.issubset(parts[idx]), "Wrong failure partition")
        require(
            set(item["runs"]) == set(parts[idx]) - failed == {r["category"] for r in item["rows"]},
            "Worker returned wrong categories",
        )
        if failed and not item["runs"]:
            continue
        if "bindings" in item:
            require(set(item["bindings"]) == set(item["runs"]), "Missing report bindings")
            bindings.update(item["bindings"])
        incoming = item.get("versions", {})
        require(not incoming or set(incoming) == set(item["runs"]), "Missing category snapshots")
        require(not runs or bool(incoming) == bool(versions), "Cannot mix legacy and versioned bundles")
        versions.update(incoming)
        current = comparable(item["protocol"], versions, allow_mixed)
        require(
            protocol is None or protocol == current, "Workers used different evaluation protocols or code"
        )
        protocol = current
        runs.update(item["runs"])
        rows.extend(item["rows"])
    missing = sorted({n for part in layout or [] for n in part} - runs.keys())
    require(
        layout and (allow_partial or (not missing and len(workers) == len(layout))),
        f"Missing workers or categories: {missing}",
    )
    require(rows and protocol, "No successful categories to collect")
    expected = {protocol["method"]} | ({"crisp"} if protocol["paired"] else set())
    require(
        {r["method"] for r in rows} == expected and {r["seed"] for r in rows} == set(protocol["seeds"]),
        "Wrong methods or seeds",
    )
    rows.sort(key=lambda r: (r["category"], r["method"], r["seed"]))
    metrics = aggregate(rows, classification_primary=protocol.get("classification_primary"))
    summary = dict(protocol=protocol, runs=runs, metrics=metrics, missing=missing, versions=versions)
    return summary, rows, workers, bindings


def collect(root, files, *, allow_partial=False, allow_mixed=False):
    summary, rows, workers, bindings = combine(files, allow_partial, allow_mixed)
    missing = summary["missing"]
    root.mkdir(parents=True, exist_ok=True)
    prefix = "partial-" if missing else ""
    prior = root / (prefix + "summary.json")
    marker = root / (prefix + RECEIPT)
    if marker.exists() or marker.is_symlink():
        receipt = verify_batch(root, prefix)
        require(
            receipt["workers"] == workers and receipt["bindings"] == bindings,
            "Changed worker bundle or category receipt",
        )
        require(read(prior) == summary, "Refusing to replace a different collection")
        return
    # Pre-receipt collections may exist already. Compare all bytes before publishing anything.
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        write_summary(stage, prefix, summary, rows)
        for item in stage.iterdir():
            target = root / item.name
            require(
                not target.exists() or target.read_bytes() == item.read_bytes(),
                f"Changed summary file {target.name}",
            )
        for item in list(stage.iterdir()):
            if not (root / item.name).exists():
                item.replace(root / item.name)
    seal(root, prefix, workers, summary, bindings)


def write_summary(root, prefix, summary, rows):
    from crisp_qwen.core.io import atomic_text, write_csv

    missing = summary["missing"]
    flat_rows = [flat(r) for r in rows]
    columns = list(dict.fromkeys(k for r in flat_rows for k in r))
    write_csv(root / (prefix + "summary-seeds.csv"), [{k: r.get(k) for k in columns} for r in flat_rows])
    atomic_text(
        root / (prefix + "SUMMARY.md"),
        f"# {summary['protocol']['dataset']} · {len(summary['runs'])} 个品类\n\n"
        + (f"**部分结果** 缺少品类 {missing}。\n\n" if missing else "")
        + markdown(summary["metrics"])
        + version_table(summary["versions"])
        + "\n\n原生选轮使用测评数据，结果属于选轮集成绩。逐品类与逐种子结果见对应的逐种子 CSV。\n",
    )
    atomic_json(root / (prefix + "summary.json"), summary)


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
        snapshot_id=sample.snapshot_id,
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
    from crisp_qwen.workflow.snapshot import export

    export(args.run)
    write_bundle(target, payload)
    print(f"Wrote {target} for {count} workers")


def apply_dispatch(args):
    from crisp_qwen.workflow.provenance import revisions

    source = read(args.plan)
    payload = source["payload"]
    require(checksum(payload) == source["sha256"], "Changed dispatch file")
    require(
        not args.categories and not args.category and not args.export_workers and not args.collect,
        "The dispatch already names its categories",
    )
    bundled = "profile.json" if (ROOT / "profile.json").is_file() else payload["spec"]["name"]
    if args.dataset and args.dataset.endswith(".json") and Path(args.dataset).is_file():
        require(read(args.dataset) == payload["spec"], "Explicit dataset differs from dispatch")
    args.dataset = args.dataset or bundled
    require(profile(args.dataset) == payload["spec"], "Dataset profile changed")
    require(runtime_id(revisions()) == payload["code"], "Code differs from the exported job plan")
    require(args.worker.split("/")[-1] == str(payload["workers"]), "Use the worker count in the dispatch")
    require(bool(args.conditions_from) == payload["paired"], "Use the same archive mode on all hosts")
    require(
        set(payload["settings"]) == set(PORTABLE), "Dispatch options differ from the registered settings"
    )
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
