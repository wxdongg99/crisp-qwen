"""Stage barriers delegate job definitions to the selected components."""

from crisp_qwen.core.io import require
from crisp_qwen.workflow.registry import resolve


class Experiment:
    def __init__(self, runner, plan):
        self.runner, self.p = runner, plan
        self.root = runner.root
        self.state = runner.state
        self.units = self.root / "units"
        self.dest = self.root / "sets" / plan.method
        self.scores = self.root / "eval" / plan.method
        parts = resolve(plan.spec)
        self.jobs = parts.dataset.units(self.root, plan)
        self.evaluator = parts.evaluator
        generator = parts.generator(self)
        self.stages = {
            "data": tuple(parts.dataset.jobs(self)),
            "cache": tuple(generator.cache()),
            "train": tuple(generator.train()),
            "render": tuple(generator.render()),
            "eval": tuple(self.evaluator.evaluate(self)),
            "report": tuple(self.evaluator.report(self)),
        }
        declared = {name + ".py" for name in parts.scripts}
        for groups in self.stages.values():
            for group in groups:
                for job in group:
                    require(
                        job.runtime == "native" or job.script in declared,
                        f"Undeclared task script: {job.script}",
                    )

    def process(self, stage):
        for group in self.stages[stage]:
            self.runner.group(stage, group)
