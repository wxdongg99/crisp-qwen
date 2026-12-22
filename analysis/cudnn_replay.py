"""Measure the sensitivity of fixed final classifiers to cuDNN TF32 permission."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.models import resnet34

from crisp_qwen.evaluation.zju.panels import final_outputs, test_groups
from crisp_qwen.evaluation.zju.engine import layout, normalized, predict
from crisp_qwen.core.tensors import deterministic
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv
from crisp_qwen.data.zju.cohort_ids import CLASSES


def replay(run, test, rows, enabled):
    rec = read(run / "result.json")
    _, _, official = final_outputs(run, rec, rows)
    file = run / "final.pt"
    require(digest(file) == rec["final_sha"], "Changed final weights")
    model = resnet34(weights=None, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    model = layout(model)
    try:
        outputs = {}
        for allow in (True, False):
            torch.backends.cudnn.allow_tf32 = allow
            logits = predict(model, test, rows)
            require(np.isfinite(logits).all(), "Non-finite logits")
            outputs[allow] = logits
    finally:
        torch.backends.cudnn.allow_tf32 = enabled
    require(np.array_equal(official, outputs[enabled].argmax(1)), "Could not reproduce official labels")
    return outputs


def compare(root, methods, out):
    deterministic()
    enabled = torch.backends.cudnn.allow_tf32
    print("Original cuDNN TF32 permission", enabled, "matmul", torch.backends.cuda.matmul.allow_tf32)
    results = []
    signature = None
    for method in methods:
        base = root / "eval" / method / "cls"
        files = base / "inputs"
        proof = read(base / "verified.json")
        require(proof["source_manifest_sha256"] == digest(files / "manifest.json"), "Unverified inputs")
        hashes = read(files / "manifest.json")["files"]
        for file in ["test.npy", "test_rows.json"]:
            require(digest(files / file) == hashes[file], "Changed test data")
        current = (proof["paired_seeds"], hashes["test.npy"], hashes["test_rows.json"])
        require(signature is None or signature == current, "Unpaired seeds or pixels")
        signature = current
        test = normalized(np.load(files / "test.npy", allow_pickle=False))
        rows = read(files / "test_rows.json")
        for seed in proof["paired_seeds"]:
            scores = replay(base / "runs" / method / str(seed), test, rows, enabled)
            ids = test_groups(rows)["primary"]
            truth = np.array([CLASSES.index(rows[i]["label"]) for i in ids])
            on, off = (scores[k][ids].argmax(1) for k in (True, False))
            changed = [rows[ids[j]]["key"] for j in np.flatnonzero(on != off)]
            entry = dict(
                method=method,
                seed=seed,
                n=len(ids),
                official_allows_tf32=enabled,
                allowed_correct=int((truth == on).sum()),
                disabled_correct=int((truth == off).sum()),
                flips=len(changed),
                images=" ".join(changed),
            )
            print(entry, flush=True)
            results.append(entry)
    write_csv(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    compare(**vars(p.parse_args()))
