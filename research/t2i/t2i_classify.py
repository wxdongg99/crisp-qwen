"""Evaluate T2I policies using native CRISP data, fixed Img2Img LoRAs and paired classifier seeds."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, JpegImagePlugin

from research.t2i.t2i_matched import ARMS
from crisp_qwen.evaluation.native.protocol import check_pair
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.images import fingerprint, mark
from crisp_qwen.data.export import render_records
from crisp_qwen.generation.qwen.vae import FIX_SHA


def match_slots(left, right):
    """Both masks may differ. The seed that produced them, their destination, and editor must agree."""
    fields = (
        "key",
        "category",
        "label",
        "number",
        "base",
        "base_file_sha",
        "base_sha",
        "seed",
        "mask_seed",
        "caption",
    )

    def identities(rows):
        return [tuple(row[f] for f in fields) for row in rows]

    one = identities(left)
    require(one and one == identities(right), "Mismatched image conditions")
    for name in ("key", "seed", "mask_seed"):
        require(len({r[name] for r in left}) == len(left), f"Repeated {name}")
    require([r["number"] for r in left] == list(range(len(left))), "Slot gap")
    return hashlib.sha256(json.dumps(one).encode()).hexdigest()


def render_files(root, key, arm, plan, rows):
    data = root / "conditions" / key / arm
    parts = root / "render" / key / arm
    runs = sorted(
        [p for p in parts.iterdir() if p.is_dir() and p.name.isdecimal()], key=lambda p: int(p.name)
    )
    spec = plan["groups"][key]
    cfg = plan["edit"]
    require(len(rows) == plan["mask"]["count"] and runs, "Incomplete bank")
    order = []
    for i, run in enumerate(runs):
        launch = read(run / "launch.json")
        require(
            run.name == str(i)
            and read(run / "run.json")["revision"] == plan["revision"]
            and launch["weight_sha"] == spec["img_sha"]
            and launch["unit_sha"] == spec["unit_sha"] == digest(data / "unit.json")
            and launch["adapter_kind"] == "lora"
            and launch["guidance"] == "global"
            and launch["vae"]["weights_sha"] == FIX_SHA
            and launch["batch"] == cfg["batch"]
            and launch["steps"] == cfg["steps"]
            and launch["scales"] == [cfg["cfg"]]
            and launch["negative"] == ""
            and len(launch["keys"]) % cfg["batch"] == 0,
            f"Unexpected deployment {run}",
        )
        order.extend(launch["keys"])
    require(order == [r["key"] for r in rows], "Changed edit batch order")
    return list(render_records(runs, rows, data, f"cfg-{cfg['cfg']:g}"))


def convert(record, output, reference):
    """Keep lossless generated files. Match the previous classifier's JPEG encoding once."""
    r, file, base = record
    stem = f"{r['number']:04d}"
    target = output / "image" / (stem + ".jpg")
    mask = base.parent / "mask.png"
    with Image.open(base) as orig, Image.open(mask) as region, Image.open(
        base.parent / "guide.png"
    ) as guide:
        m = np.asarray(region) > 0
        require(
            fingerprint(orig) == r["base_sha"]
            and hash_bytes(m) == r["mask_sha"]
            and fingerprint(guide) == r["guide_sha"] == fingerprint(mark(orig, m)),
            "Unpaired guide",
        )
        base_rgb = np.asarray(orig.convert("RGB"), dtype=np.float32)
    with Image.open(file) as im:
        require(
            im.size == (256, 256) and im.format == "PNG" and im.mode in ("RGB", "RGBA"),
            "Bad generated PNG",
        )
        rgb = im.convert("RGB")
        pic = np.asarray(rgb, dtype=np.float32)
        rgb.save(target, quality=75, subsampling=2)
    with Image.open(reference / (stem + ".jpg")) as ref, Image.open(target) as result:
        require(
            ref.quantization == result.quantization
            and JpegImagePlugin.get_sampling(ref) == JpegImagePlugin.get_sampling(result),
            "JPEG mismatch",
        )
    for src, kind in [(mask, "mask"), (file, "png"), (base, "ori")]:
        os.link(src, output / kind / (stem + ".png"))
    change = np.abs(pic - base_rgb).mean(2)
    magenta = np.minimum(pic[:, :, 0], pic[:, :, 2]) - pic[:, :, 1] > 25
    return dict(
        key=r["key"],
        image_sha=digest(file),
        jpeg_sha=digest(target),
        mask_sha=r["mask_sha"],
        inside=float(change[m].mean()),
        outside=float(change[~m].mean()),
        magenta=int(magenta.sum()),
    )


def export(root, previous, key, arms=ARMS):
    plan = read(root / "protocol.json")
    by_arm = {a: read(root / "conditions" / key / a / "manifest.json") for a in ARMS}
    pairing = match_slots(*by_arm.values())
    for a in arms:
        records = render_files(root, key, a, plan, by_arm[a])
        folder = root / "images" / a / key
        with staged_dir(folder) as output:
            for kind in ("image", "mask", "png", "ori"):
                (output / kind).mkdir()
            ref = previous / "baseline" / key / "image"
            with ThreadPoolExecutor(4) as pool:
                info = list(pool.map(lambda item: convert(item, output, ref), records))
            atomic_json(output / "edits.json", dict(pairing=pairing, arm=a, group=key, records=info))
        print(key, a, len(info), len({r["image_sha"] for r in info}), flush=True)


def pack(root, previous, c, arm):
    from crisp_qwen.evaluation.native.panel import data_for, raw
    from unet_utils.data_loader import MVTec_classification_test
    import torch

    probe = read(root / "checks/probes.json")[c]
    labels = probe["labels"]
    n = read(root / "protocol.json")["mask"]["count"]
    view = previous / "inputs" / c / "mvtec-input"
    folder = root / "images" / arm
    args = SimpleNamespace(mvtec_path=str(view), generated_data_path=str(folder))
    train, _, _ = data_for(c, args, labels, n)
    test = MVTec_classification_test(args, c, labels)
    require(
        [str(Path(p).relative_to(view)) for p in test.img_paths] == probe["holdout"], "Moved test panel"
    )
    paired = {}
    for i, label in enumerate(labels):
        source = folder / c / label
        edits = read(source / "edits.json")
        paired[label] = edits["pairing"]
        require(
            edits["arm"] == arm and edits["group"] == c + "/" + label and len(edits["records"]) == n,
            "Wrong edit bank",
        )
        for j, r in enumerate(edits["records"]):
            path = Path(train.img_paths[i * n + j])
            require(
                path == source / "image" / f"{j:04d}.jpg" and digest(path) == r["jpeg_sha"],
                "Wrong train slot",
            )
    x = np.stack([raw(path) for path in train.img_paths])
    for j in [*range(0, len(x), n), len(x) - 1]:
        data, y = train[j]
        require(
            y == j // n and torch.equal(data, torch.from_numpy(x[j]).float() / 255), "Loader mismatch"
        )
    real, truth = zip(*(test[j] for j in range(len(test))))
    require(
        not set(map(hash_bytes, x))
        & {hash_bytes((v.numpy() * 255).round().astype(np.uint8)) for v in real},
        "Real image in train",
    )
    dest = root / "packed" / c / arm
    with staged_dir(dest) as output:
        for f, v in (
            ("positives", x),
            ("real_cls", torch.stack(real).numpy()),
            ("truth_cls", np.array(truth)),
        ):
            np.save(output / (f + ".npy"), np.ascontiguousarray(v))
        hashes = {f.name: digest(f) for f in sorted(output.glob("*.npy"))}
        require(
            all(hashes[f] == sha for f, sha in probe["hashes"].items()),
            "Historical test pixels or labels changed",
        )
        atomic_json(
            output / "index.json",
            dict(
                category=c,
                method=arm,
                labels=labels,
                hashes=hashes,
                holdout=probe["holdout"],
                conditions=paired,
                samples=n,
            ),
        )
    return read(dest / "index.json")


def classifier(root, previous, c, seed, arm):
    import torch
    from crisp_qwen.evaluation.native.engine import train, native_module
    from crisp_qwen.evaluation.native.workflow import validate_result

    cfg = read(root / "protocol.json")
    require(seed in cfg["classification"]["seeds"], "Unknown seed")
    data = root / "packed" / c / arm
    src = root / "crisp"
    result = root / "results" / c / arm / str(seed)
    task = SimpleNamespace(
        category=c,
        labels=read(root / "checks/probes.json")[c]["labels"],
        samples=cfg["mask"]["count"],
        eval_epochs=cfg["classification"]["epochs"],
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        train(
            "cls",
            c,
            arm,
            seed,
            root=result,
            src=data,
            repo=src,
            epochs=task.eval_epochs,
            samples=task.samples,
        )
        stats = validate_result(result, data, task, arm, "cls", seed)
        native = native_module("cls", src)
        model = native.resnet34(weights=None, num_classes=len(task.labels))
        model.load_state_dict(torch.load(result / "best.pt", map_location="cpu", weights_only=True))
        with torch.no_grad():
            score = float(
                native.test(
                    SimpleNamespace(mvtec_path=str(previous / "inputs" / c / "mvtec-input")),
                    c,
                    model.cuda().eval(),
                    task.labels,
                )
            )
        require(abs(score - stats["winner"]["metrics"]["accuracy"]) < 1e-6, "Native replay differs")
        atomic_json(
            result / "native.json",
            dict(accuracy=score, model_sha=stats["model_sha"], result_sha=digest(result / "result.json")),
        )
        return stats["run"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cmd = cli.add_subparsers(dest="action", required=True)
    cmd.add_parser("export").add_argument("group")
    cmd.add_parser("pack").add_argument("category")
    fit = cmd.add_parser("fit")
    fit.add_argument("category")
    fit.add_argument("seed", type=int)
    args = cli.parse_args()
    if args.action == "export":
        export(args.root, args.previous, args.group)
    elif args.action == "pack":
        a, b = (pack(args.root, args.previous, args.category, arm) for arm in ARMS)
        require(
            a["conditions"] == b["conditions"]
            and a["hashes"]["positives.npy"] != b["hashes"]["positives.npy"],
            "Unpaired or identical training images",
        )
    else:
        import torch

        controls = []
        for arm in ARMS:
            controls.append(classifier(args.root, args.previous, args.category, args.seed, arm))
            torch.cuda.empty_cache()
        check_pair(*controls)
        print("Paired classification verified", args.category, args.seed, flush=True)
