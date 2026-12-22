"""One atomic checkpoint per training cursor. Unsealed exports never supply a winner."""

import time
from dataclasses import dataclass, field

from crisp_qwen.core.tensors import atomic_save
from crisp_qwen.core.io import atomic_target, require


def cpu_state(net):
    return {k: v.detach().to(device="cpu", copy=True) for k, v in net.state_dict().items()}


@dataclass
class Checkpoints:
    path: object
    every: int
    seconds: int = 300
    timestamp: float = field(default_factory=time.monotonic)

    def due(self, epoch, total):
        return (
            epoch == total or epoch % self.every == 0 or time.monotonic() - self.timestamp >= self.seconds
        )

    def save(self, state):
        atomic_save(state, self.path)
        self.timestamp = time.monotonic()


class Winner:
    """Keep the first highest-scoring epoch, including its predictions, on the host."""

    def __init__(self):
        self.row = self.weights = self.outputs = None

    def observe(self, net, row, outputs):
        if self.row is None or row["selection"] > self.row["selection"]:
            self.weights = cpu_state(net)
            self.outputs = outputs.detach().to(device="cpu", copy=True)
            self.row = row

    def state(self):
        return dict(winner=self.row, best_net=self.weights, best_outputs=self.outputs)

    def restore(self, saved):
        require(
            saved["winner"] == max(saved["history"], key=lambda r: r["selection"]),
            "Invalid winning epoch",
        )
        self.row = saved["winner"]
        self.weights = saved["best_net"]
        self.outputs = saved["best_outputs"]
        require(
            self.weights.keys() == saved["net"].keys() and self.outputs.isfinite().all(),
            "Invalid selected state",
        )

    def publish(self, root):
        import numpy as np

        atomic_save(self.weights, root / "best.pt")
        with atomic_target(root / "selected.npy") as tmp, tmp.open("wb") as f:
            np.save(f, self.outputs.numpy(), allow_pickle=False)
