"""The only composition root. Components expose declarations, never training state."""

from dataclasses import dataclass
from importlib import import_module
from functools import cached_property
from crisp_qwen.generation.spec import Independent, Routed
from crisp_qwen.workflow.executors.local import Runner
from crisp_qwen.core.io import require


@dataclass(frozen=True)
class Components:
    dataset_module: str
    generator: type
    evaluator_module: str
    scripts: tuple
    executor: type = Runner

    @cached_property
    def dataset(self):
        return import_module("crisp_qwen.data." + self.dataset_module)

    @cached_property
    def evaluator(self):
        return import_module("crisp_qwen.evaluation." + self.evaluator_module + ".spec")

    def modules(self):
        return (self.dataset.__name__, self.evaluator.__name__)


EDITOR = ("zju_lfp", "cache_zju_lfp", "train_zju_lfp", "verify_lfp_training", "zju_cfg")
LAYOUTS = {
    "zju": Components(
        "adapters.fabric",
        Routed,
        "zju",
        EDITOR
        + (
            "zju_pairs",
            "zju_maskbank",
            "zju_probe_data",
            "check_zju_cohort",
            "zju_sets",
            "zju_classification",
            "train_zju_classifier",
            "zju_full_detector",
            "verify_zju_classifier",
            "verify_zju_full",
            "summarize_zju_mixed",
        ),
    ),
    "anomalydiffusion": Components(
        "adapters.product", Independent, "native", EDITOR + ("anomaly_data", "crisp_evaluation")
    ),
}


def resolve(spec):
    name = spec["layout"]
    require(name in LAYOUTS, f"No registered workflow for {name}")
    return LAYOUTS[name]
