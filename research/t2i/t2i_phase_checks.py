"""Black-mask control, endpoint movement, and optional cross-device checks on identical adapters."""

import argparse
from pathlib import Path

import numpy as np
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv
from research.t2i.t2i_phase_replay import COLUMNS


def blank(masks):
    """All-zero reconstruction error normalized by area is exactly one. Split it into bands."""
    axis = np.fft.fftfreq(256, 1 / 256)
    low = axis[:, None] ** 2 + axis[None, :] ** 2 < 16**2
    energy = abs(np.fft.fft2(masks, norm="ortho")) ** 2
    return (energy * low).sum((1, 2)) / masks.sum((1, 2))


def records(work, other=None):
    from safetensors import safe_open
    from research.t2i.t2i_phase_geometry import divergence
    from research.t2i.t2i_loss_panel import SIGMA

    for i, task in enumerate(read(work / "inputs/tasks.json")):
        if task["kind"] == "dense":
            continue
        f = work / "inputs" / task["path"]
        require(digest(f) == task["sha"], "Inputs changed")
        with safe_open(str(f), framework="numpy") as tensor:
            masks = tensor.get_tensor("masks")
        black = blank(masks[:3]).mean()

        def unpack(root):
            dest = root / "data" / str(i)
            meta = read(dest / "full.json")
            require(
                meta["task"] == task
                and meta["sha"] == digest(dest / "maps.npz")
                and list(map(str, meta["times"])) == list(SIGMA)
                and meta["cols"] == list(COLUMNS),
                "Changed device replay",
            )
            with np.load(dest / "maps.npz") as z:
                scores = z["metrics"].astype(float)
            steps = meta["steps"]
            if steps[:2] == [0, 0]:
                # Earlier sweep receipts also included the frozen base under key 0.
                require(np.array_equal(scores[0], scores[1]), "Duplicate base changed")
                steps, scores = steps[1:], scores[1:]
            require(steps == list(range(0, 1001, 100)), "Incomplete controls")
            return scores

        series = unpack(work)
        replica = unpack(other) if other is not None else None
        for j, t in enumerate(SIGMA):
            x = series[:, :, j]
            hold = x[:, :3].mean(1)
            train = x[:, 3:].mean(1)
            row = dict(
                group=task["group"],
                t=t,
                blank_low=black,
                low=hold[5, 6],
                high=hold[5, 7],
                iou=hold[5, 1],
                iou50=hold[5, 3],
                zero_images=int((x[5, :3, 1] == 0).sum()),
            )
            for mode, values in (("val", hold), ("train", train)):
                for k in ("mse", "low16", "high16"):
                    v = values[:, COLUMNS.index(k)]
                    row[mode + "_" + k] = 100 * (v[-1] / v[2] - 1)
            for cut in (8, 16, 32):
                for side in ("low", "high"):
                    column = side + str(cut)
                    row["min_" + column] = 100 * (hold[2:, COLUMNS.index(column)].argmin() + 2)
            if other is not None:
                y = replica[:, :, j]

                def check(m):
                    return divergence(m[2:, :3, 0].mean(1), m[2:, 3:, 0].mean(1), 1, 0.02)

                row.update(
                    device_delta=abs(x[2:, :3, 0].mean(1) / y[2:, :3, 0].mean(1) - 1).mean(),
                    device_iou=abs(x[5, :3, 1].mean() - y[5, :3, 1].mean()),
                    same_event=int(check(y) == check(x)),
                    same_flag=int((check(y) is None) == (check(x) is None)),
                )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--other", type=Path)
    a = p.parse_args()
    write_csv(a.out / "controls.csv", list(records(a.work, a.other)))
