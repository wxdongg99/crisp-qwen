"""One atomic checkpoint per training cursor. Unsealed exports never supply a winner."""

import time
from pathlib import Path
from dataclasses import dataclass, field

from crisp_qwen.core.tensors import atomic_save
from crisp_qwen.core.io import require


def cpu_state(net):
    return {k: v.detach().to(device="cpu", copy=True) for k, v in net.state_dict().items()}


@dataclass
class Checkpoints:
    path: Path
    every: int
    seconds: int = 300
    timestamp: float = field(default_factory=time.monotonic)

    def due(self, epoch, total):
        return (
            epoch == total or epoch % self.every == 0 or time.monotonic() - self.timestamp >= self.seconds
        )

    def load_selected(self, control):
        """An old loose best.pt can represent an epoch beyond the saved optimizer."""
        import torch

        if not self.path.exists():
            return None
        saved = torch.load(self.path, map_location="cpu", weights_only=False)
        if "best_net" in saved:
            require(saved["run"] == control and "best_outputs" in saved, "Resume changed")
            return saved
        require(dict(saved["run"], engine=control["engine"]) == control, "Resume changed")
        backup = self.path.with_suffix(".legacy.pt")
        require(not backup.exists(), "Previous migration already exists")
        self.path.rename(backup)
        print("Legacy checkpoint lacks winning weights. Restarting this seed from epoch 1.", flush=True)
        return None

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
        from crisp_qwen.evaluation.common.replay import save_array

        atomic_save(self.weights, root / "best.pt")
        save_array(root / "selected.npy", self.outputs.numpy())
