"""The only composition root. Components expose declarations, never training state."""

from dataclasses import dataclass, replace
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
    executor: type = Runner

    @cached_property
    def dataset(self):
        return import_module("crisp_qwen.data." + self.dataset_module)

    @cached_property
    def evaluator(self):
        return import_module("crisp_qwen.evaluation." + self.evaluator_module + ".spec")

    @property
    def scripts(self):
        """Each component lists its own entry points, so combinations need no extra bookkeeping."""
        return tuple(
            sorted(
                {
                    *self.dataset.SCRIPTS,
                    *self.generator.scripts,
                    *self.evaluator.SCRIPTS,
                    *getattr(self.executor, "scripts", ()),
                }
            )
        )

    def modules(self):
        return (
            self.dataset.__name__,
            self.evaluator.__name__,
            self.generator.__module__,
            self.executor.__module__,
        )


GENERATORS = dict(independent=Independent, routed=Routed)
EVALUATORS = ("native", "zju")
EXECUTORS = dict(local=Runner)
LAYOUTS = {
    "zju": Components("adapters.fabric", Routed, "zju"),
    "anomalydiffusion": Components("adapters.product", Independent, "native"),
}


def resolve(spec):
    require(spec["layout"] in LAYOUTS, f"No registered workflow for {spec['layout']}")
    parts = LAYOUTS[spec["layout"]]
    generator, evaluator = spec.get("generator"), spec.get("evaluator")
    require(generator in (None, *GENERATORS), f"Unknown generator {generator}. Choose {list(GENERATORS)}")
    require(evaluator in (None, *EVALUATORS), f"Unknown evaluator {evaluator}. Choose {EVALUATORS}")
    executor = spec.get("executor")
    require(executor is None or executor in EXECUTORS, f"Unknown executor {executor}")
    selected = replace(
        parts,
        executor=EXECUTORS[executor] if executor else parts.executor,
        generator=GENERATORS[generator] if generator else parts.generator,
        evaluator_module=evaluator or parts.evaluator_module,
    )
    for impl in (selected.generator, selected.evaluator):
        required = getattr(impl, "dataset_module", selected.dataset_module)
        require(
            required == selected.dataset_module,
            f"{impl.__name__} requires {required}, incompatible with {spec['layout']}",
        )
    return selected
