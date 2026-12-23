"""The only composition root. Components expose declarations, never training state."""

from dataclasses import dataclass, replace
from importlib import import_module
from functools import cached_property
from typing import Protocol, Type
from crisp_qwen.generation.spec import Independent, Routed
from crisp_qwen.workflow.executors.local import Runner
from crisp_qwen.core.io import require


class Dataset(Protocol):
    UNIT_FORMAT: str
    SCRIPTS: tuple

    def units(self, root, plan): ...
    def jobs(self, ctx): ...
    def configure(self, config, args, *, initial, current): ...


class Generator(Protocol):
    unit_format: str
    scripts: tuple

    def cache(self): ...
    def train(self): ...
    def render(self): ...


class Evaluator(Protocol):
    unit_format: str
    SCRIPTS: tuple

    def configure(self, config, args, *, current): ...
    def initialize(self, state, plan, retry): ...
    def evaluate(self, ctx): ...
    def report(self, ctx): ...


class Executor(Protocol):
    def group(self, stage, jobs): ...
    def pending(self, stage, job): ...
    def record(self, job): ...


@dataclass(frozen=True)
class Components:
    dataset_module: str
    generator: Type[Generator]
    evaluator_module: str
    executor: Type[Executor] = Runner

    @cached_property
    def dataset(self) -> Dataset:
        return import_module("crisp_qwen.data." + self.dataset_module)

    @cached_property
    def evaluator(self) -> Evaluator:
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
    provided = getattr(selected.dataset, "UNIT_FORMAT", None)
    require(
        isinstance(provided, str) and provided.strip(),
        f"Missing dataset unit format for {spec['layout']}",
    )
    for impl in (selected.generator, selected.evaluator):
        required = getattr(impl, "unit_format", None)
        require(
            isinstance(required, str) and required == provided,
            f"Invalid unit format for {impl.__name__}: expected {provided!r}, got {required!r}",
        )
    return selected
