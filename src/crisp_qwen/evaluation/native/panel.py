"""Cache the native new_crisp datasets in their original index order, keyed by a frozen class list."""

import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from unet_utils.data_loader import (
    MVTec_Anomaly_Detection,
    MVTec_classification_test,
    MVTec_classification_train,
    MVTecDRAEMTestDataset_partial,
)
from crisp_qwen.core.io import atomic_json, require, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes


cv2.setNumThreads(0)


def data_for(c, args, labels, samples):
    train = MVTec_classification_train(args, c)
    n = train.length
    require(
        set(labels) == set(train.anomaly_names) and n == len(labels) * samples and len(train) == 5 * n,
        "Unexpected class training count",
    )
    dataset = MVTec_Anomaly_Detection(args, c, length=500)
    require(set(dataset.anomaly_names) == set(labels), "bad names")
    reindex = [dataset.anomaly_names.index(k) for k in labels]
    dataset.img_paths = [dataset.img_paths[i] for i in reindex]
    dataset.mask_paths = [dataset.mask_paths[i] for i in reindex]
    dataset.anomaly_names = labels
    require(
        all(len(x) == samples for x in dataset.img_paths + dataset.mask_paths),
        "Wrong sample count per defect",
    )
    train.img_paths = sum(dataset.img_paths, [])
    train.labels = [i for i in range(len(labels)) for _ in range(samples)]
    train.anomaly_names = labels
    return train, dataset, labels


def raw(im):
    with Image.open(im) as x:
        require(x.size == (256, 256), im)
        return np.array(x.convert("RGB")).transpose(2, 0, 1)


def pack(c, m, *, view, generated, base, labels, samples, expected, conditions=None):
    a = SimpleNamespace(mvtec_path=str(view), generated_data_path=str(generated))
    train, dataset, labels = data_for(c, a, labels, samples)
    total = len(labels) * samples
    masks = sum(dataset.mask_paths, [])
    test = MVTec_classification_test(a, c, labels)
    det = MVTecDRAEMTestDataset_partial(str(Path(a.mvtec_path) / c / "test"), resize_shape=[256, 256])
    det.images.sort(key=lambda path: (Path(path).parent.name, Path(path).name))
    require((len(test), len(det)) == expected, (c, len(test), len(det), expected))
    with staged_dir(base) as temp:

        def output(name, arr):
            np.save(temp / (name + ".npy"), np.ascontiguousarray(arr))

        normal = torch.stack(
            [dataset.loader(Image.open(p).convert("RGB")) for p in dataset.good_files]
        ).numpy()
        output("normal", normal)
        positives = np.stack([raw(p) for p in train.img_paths])
        masks = np.stack([(np.array(Image.open(p).convert("L")) > 127) for p in masks])[:, None]
        require(
            masks.shape == (total, 1, 256, 256) and masks.reshape(total, -1).any(1).all(), "Empty masks"
        )
        for j in sorted({0, total - 1, *range(0, total, samples)}):
            x, y = train[j]
            require(
                torch.equal(x, torch.from_numpy(positives[j]).float() / 255) and y == j // samples,
                "bad pixels",
            )
            require(
                torch.equal(
                    (dataset.loader(Image.open(dataset.mask_paths[y][j % samples]).convert("L")) > 0.5),
                    torch.from_numpy(masks[j]),
                ),
                "bad mask",
            )
        output("positives", positives)
        output("masks", masks)
        data = [test[i] for i in range(len(test))]
        output("real_cls", torch.stack([x for x, y in data]).numpy())
        output("truth_cls", np.array([y for x, y in data]))
        loc = [det[i] for i in range(len(det))]
        output("real_loc", np.stack([r["image"][[2, 1, 0]] for r in loc]))
        output("gt", np.stack([r["mask"][0] for r in loc]))
        output("truth_loc", np.array([int(r["has_anomaly"][0]) for r in loc]))
        require(sum(int(r["has_anomaly"][0]) for r in loc) == len(test), "wrong test positives")
        require(
            set(test.img_paths) == {p for p in det.images if Path(p).parent.name != "good"},
            "cls and loc images differ",
        )
        h = {p.name: digest(p) for p in sorted(temp.glob("*.npy"))}
        require(
            not set(map(hash_bytes, positives))
            & set(hash_bytes((x.numpy() * 255).round().astype(np.uint8)) for x, _ in data),
            "real image in training",
        )
        proof = dict(
            category=c,
            method=m,
            labels=labels,
            hashes=h,
            holdout=[str(Path(x).relative_to(a.mvtec_path)) for x in test.img_paths],
            test=[str(Path(x).relative_to(a.mvtec_path)) for x in det.images],
        )
        if conditions is not None:
            proof.update(conditions=conditions, samples=samples)
        atomic_json(temp / "index.json", proof)
    print(c, m, "verified", train.length, len(test), len(det), len(normal), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def schedule(n, k, task, epochs, normal, workers=16, batch=8, samples=500):
    # DataLoader first draws the worker base seed, then RandomSampler draws one shuffle seed.
    result = []
    for e in range(epochs):
        base = int(torch.empty((), dtype=torch.int64).random_())
        order = list(torch.utils.data.RandomSampler(range(n)))
        if task == "cls":
            ids = np.array(order, dtype="int64") % (n // 5)
        else:
            rngs = [random.Random(base + i) for i in range(workers)]
            ids = []
            for j, idx in enumerate(order):
                r = rngs[(j // batch) % workers]
                ids.append(
                    k * samples + idx % normal
                    if r.random() > 0.5
                    else r.randint(0, k - 1) * samples + idx % samples
                )
            ids = np.array(ids, dtype="int64")
        # Iterating the non-shuffled test loader also draws a base seed.
        torch.empty((), dtype=torch.int64).random_()
        result.append(ids)
    return np.stack(result)
