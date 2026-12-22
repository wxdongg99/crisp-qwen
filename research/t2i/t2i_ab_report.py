"""Recompute paired Top-1, epoch histories, recalls and mask statistics from sealed runs."""

import argparse
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from research.t2i.t2i_classify import match_slots
from research.t2i.t2i_matched import ARMS, selection
from crisp_qwen.evaluation.native.protocol import check_pair, classification_scores
from crisp_qwen.evaluation.native.workflow import validate_result
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, staged_dir, write_csv


def compare(truth, left, right, ids):
    """All counts refer to the same panel. The sign of the difference is always A minus B."""
    require(
        len(ids) > 0 and len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < len(truth),
        "Invalid subset",
    )
    require(left.shape == right.shape == truth.shape, "Misaligned predictions")
    a = (truth == left)[ids]
    b = (truth == right)[ids]
    ca, cb = int(a.sum()), int(b.sum())
    return dict(
        n=len(ids),
        correct_A=ca,
        correct_B=cb,
        only_A=int((a & ~b).sum()),
        only_B=int((b & ~a).sum()),
        A=100 * ca / len(ids),
        B=100 * cb / len(ids),
        difference=100 * (ca - cb) / len(ids),
    )


def summaries(pairs, categories, seeds):
    result = []
    for rule in dict.fromkeys(r["rule"] for r in pairs):
        selected = [r for r in pairs if r["rule"] == rule]
        by = {(r["category"], r["seed"]): r for r in selected}
        require(
            len(selected) == len(by) and set(by) == {(c, s) for c in categories for s in seeds},
            "Incomplete pairs",
        )
        for c in [*categories, "macro"]:
            group = categories if c == "macro" else [c]
            a, b = ([mean(by[k, s][arm] for k in group) for s in seeds] for arm in ARMS)
            delta = [u - v for u, v in zip(a, b)]
            result.append(
                dict(
                    rule=rule,
                    category=c,
                    A=mean(a),
                    sd_A=stdev(a),
                    B=mean(b),
                    sd_B=stdev(b),
                    difference=mean(delta),
                    sd_difference=stdev(delta),
                    wins=sum(x > 1e-10 for x in delta),
                    ties=sum(abs(x) < 1e-10 for x in delta),
                    losses=sum(x < -1e-10 for x in delta),
                )
            )
    return result


def run_result(root, c, a, s, plan, probe, truth):
    task = SimpleNamespace(
        category=c,
        labels=probe["labels"],
        samples=plan["mask"]["count"],
        eval_epochs=plan["classification"]["epochs"],
    )
    folder = root / "results" / c / a / str(s)
    run = validate_result(folder, root / "packed" / c / a, task, a, "cls", s)
    target = run["winner"]["metrics"]
    check = read(folder / "native.json")
    require(
        check["model_sha"] == run["model_sha"]
        and check["result_sha"] == digest(folder / "result.json")
        and abs(check["accuracy"] - target["accuracy"]) < 1.0e-6,
        "Native classifier replay failed",
    )
    preds = np.load(folder / "selected.npy", allow_pickle=False)
    require(
        preds.shape == (len(truth), len(task.labels))
        and np.isfinite(preds).all()
        and preds.argmax(1).tolist() == target["predicted"],
        "Changed predictions",
    )
    for r in run["history"]:
        m = r["metrics"]
        y = np.array(m["predicted"])
        require(
            ((y >= 0) & (y < len(task.labels))).all() and classification_scores(y, truth) == m,
            "Score mismatch",
        )
    return run


def verify_shapes(folder, info, rows):
    n = len(rows)
    with np.load(folder / "shapes.npz", allow_pickle=False) as saved:
        match, distance = saved["match"], saved["distance"]
        require(
            saved["seeds"].tolist() == [row["mask_seed"] for row in rows]
            and match.shape == (n,)
            and distance.shape == (n, n)
            and np.isnan(distance.diagonal()).all()
            and np.array_equal(distance, distance.T, equal_nan=True),
            "Wrong shape panel",
        )
        pairs = distance[np.triu_indices(n, 1)]
        require(
            len(pairs) == info["pairs"]
            and np.all((0 <= pairs) & (pairs <= 1))
            and np.all((0 <= match) & (match <= 1))
            and abs(float(pairs.mean()) - info["diversity"]) < 1e-12
            and abs(float(match.mean()) - info["match"]) < 1e-12,
            "Changed averages",
        )


def mask_stats(root, key, plan):
    slots, samples = selection(root, key, plan, True)
    src = root / "conditions" / key
    first = read(root / "masks" / key / "selected.json")["rounds"][0]
    data = {a: read(src / a / "manifest.json") for a in ARMS}
    pairing = match_slots(*data.values())
    shas = {}
    results = []
    for a in ARMS:
        p = root / "receipts" / key / a
        info = read(p / "shapes.json")
        require(
            info["source"] == digest(src / a / "manifest.json")
            and info["data"] == digest(p / "shapes.npz"),
            "Changed mask stats",
        )
        verify_shapes(p, info, data[a])
        files = root / "images" / a / key
        edits = read(files / "edits.json")
        require(
            edits["pairing"] == pairing
            and len(edits["records"]) == len(data[a]) == info["n"] == len(slots),
            "Slot mismatch",
        )
        x = edits["records"]
        shas[a] = [r["image_sha"] for r in x]
        for i, (r, e) in enumerate(zip(data[a], x)):
            slot = slots[i]
            candidate = samples[slot["offset"]][a][slot["index"]]
            require(
                r["mask_seed"] == slot["seed"]
                and candidate["pixels"] == r["mask_sha"]
                and digest(files / "mask" / f"{i:04d}.png") == candidate["mask_sha"]
                and e["key"] == r["key"]
                and digest(files / "png" / f"{i:04d}.png") == e["image_sha"]
                and digest(files / "image" / f"{i:04d}.jpg") == e["jpeg_sha"]
                and r["mask_sha"] == e["mask_sha"],
                "Changed generated image",
            )
        rows = [v for d in samples.values() for v in d[a]]
        results.append(
            dict(
                group=key,
                arm=a,
                step=plan["groups"][key]["weights"][a]["step"],
                attempts=len(rows),
                passed=sum(r["valid"] for r in rows),
                first_valid=first["passed"][a],
                first_joint=first["joint"],
                used=len(x),
                unique_masks=info["unique"],
                area_pct=info["median_pct"],
                match=info["match"],
                pairs=info["pairs"],
                diversity=info["diversity"],
                unique_png=len(set(shas[a])),
                magenta_over_0_1pct=sum(v["magenta"] > 0.001 * 256**2 for v in x),
                inside=mean(v["inside"] for v in x),
                outside=mean(v["outside"] for v in x),
            )
        )
    for r in results:
        r["same_mask"] = sum(m["mask_sha"] == n["mask_sha"] for m, n in zip(*data.values()))
        r["same_png"] = sum(m == n for m, n in zip(*shas.values()))
    return results, pairing


def report(root, out):
    plan = read(root / "protocol.json")
    probes = read(root / "checks/probes.json")
    seeds = plan["classification"]["seeds"]
    trials, epochs, defects, files, masks = [], [], [], [], []
    for c, probe in probes.items():
        bound = {}
        for label in probe["labels"]:
            stats, bound[label] = mask_stats(root, f"{c}/{label}", plan)
            masks.extend(stats)
        for a in ARMS:
            folder = root / "packed" / c / a
            inputs = read(folder / "index.json")
            require(
                inputs["conditions"] == bound
                and inputs["holdout"] == probe["holdout"]
                and inputs["labels"] == probe["labels"],
                "Different panel",
            )
            require(
                all(digest(folder / f) == sha for f, sha in inputs["hashes"].items())
                and all(inputs["hashes"][f] == sha for f, sha in probe["hashes"].items()),
                "Changed data",
            )
        truth = np.load(root / "packed" / c / "A/truth_cls.npy", allow_pickle=False)
        all_ids = list(range(len(truth)))
        require(sorted(probe["include"] + probe["exclude"]) == all_ids, "Wrong holdout partition")
        for s in seeds:
            runs = [run_result(root, c, a, s, plan, probe, truth) for a in ARMS]
            check_pair(*(x["run"] for x in runs))
            for a, run in zip(ARMS, runs):
                for row in run["history"]:
                    epochs.append(
                        dict(
                            category=c,
                            arm=a,
                            seed=s,
                            epoch=row["epoch"],
                            loss=row["train_loss"],
                            lr=row["lr"],
                            correct=row["metrics"]["correct"],
                            n=len(truth),
                            selected=int(row["epoch"] == run["winner"]["epoch"]),
                        )
                    )
            for rule in ("selected", "final", "final_excluding_generator_validation"):
                ids = probe["include"] if rule.startswith("final_") else all_ids
                left, right = [r["winner"] if rule == "selected" else r["history"][-1] for r in runs]
                a, b = (np.array(v["metrics"]["predicted"]) for v in (left, right))
                header = dict(
                    category=c, seed=s, rule=rule, epoch_A=left["epoch"], epoch_B=right["epoch"]
                )
                trials.append(dict(**header, **compare(truth, a, b, ids)))
                names = probe["labels"]
                for j, name in enumerate(names):
                    idx = [i for i in ids if truth[i] == j]
                    defects.append(dict(**header, defect=name, **compare(truth, a, b, idx)))
                if ids == all_ids:
                    for i in ids:
                        files.append(
                            dict(
                                **header,
                                file=probe["holdout"][i],
                                generator_val=int(i in probe["exclude"]),
                                truth=names[truth[i]],
                                pred_A=names[a[i]],
                                pred_B=names[b[i]],
                            )
                        )
    with staged_dir(out) as stage:
        for name, rows in [
            ("summary", summaries(trials, list(probes), seeds)),
            ("paired", trials),
            ("epochs", epochs),
            ("defects", defects),
            ("predictions", files),
            ("masks", masks),
        ]:
            write_csv(stage / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.root, args.out)
