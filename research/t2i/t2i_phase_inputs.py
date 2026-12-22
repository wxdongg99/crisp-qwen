"""Export only the masks, prompts and checkpoint digests required to replay the noise study."""

import argparse
from pathlib import Path
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json
from research.t2i.t2i_loss_draws import inputs
from research.t2i.t2i_loss_panel import Archive
from research.t2i.t2i_dense_probe import load_support


def prepare(sweep, transfer, dense, out):
    from safetensors.torch import save_file
    import torch

    archive = Archive(dense)
    cases = read(archive.file("plan.json"))["cases"]
    tasks = []
    for root, key in ((sweep, "sweep"), (transfer, "transfer")):
        protocol = read(root / "protocol.json")
        for i, g in enumerate(protocol["labels"]):
            sha, raw, ids, hashes, prompt = inputs(root, protocol, g, i)
            panel = root / "panels" / g.split("/")[0] if key == "transfer" else root / "inputs/panel"
            support = read(panel / "manifest.json")["groups"][g]["support"]
            require(len(support) >= 3 and len(ids) == 3, "Need three probes per split")
            indices = ids + support[:3]
            slug = g.replace("/", "-")
            path = out / (slug + ".safetensors")
            save_file({"prompt": prompt.contiguous(), "masks": torch.from_numpy(raw[indices])}, str(path))
            common = dict(group=g, panel=sha, ids=indices, path=path.name, sha=digest(path))
            tasks.append(dict(**common, kind=key, weights=hashes))
            for j, case in enumerate(cases):
                if g != case["group"]:
                    continue
                target = dense / f"after/{j}.npy"
                check = read(target.with_suffix(".json"))
                require(digest(target) == check["sha"] and check["group"] == g, "Mismatch in dense masks")
                archive.file("support/check.json")
                other = load_support(dense, j, case, device="cpu")[0]
                require(
                    sha == case["panel"]
                    and check["ids"] == ids
                    and np.array_equal(raw[ids], np.load(target))
                    and torch.equal(prompt, other),
                    "Different dense reference or text",
                )
                weights = {
                    s: read(archive.file(f"traces/weights/{g}/{s}/stage.json"))["sha"]
                    for s in range(10, 1001, 10)
                }
                tasks.append(dict(**common, kind="dense", weights=weights))
    require(len(tasks) == 32 and len(set(t["group"] for t in tasks)) == 28, "Missing task")
    # Spread dense cases over worker slots.
    tasks.sort(key=lambda r: r["kind"] != "dense")
    atomic_json(out / "tasks.json", tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sweep", "transfer", "dense", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(**vars(args))
