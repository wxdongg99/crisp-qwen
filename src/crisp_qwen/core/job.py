"""A subprocess task in the source checkout or its frozen copy."""

import os
import sys
from pathlib import Path
from dataclasses import dataclass
from crisp_qwen.core.io import ROOT


@dataclass(frozen=True)
class Job:
    key: str
    script: str
    args: tuple
    outputs: tuple
    runtime: str = "qwen"
    cpu: bool = False
    resume: Path = None

    def command(self, gpu):
        env = dict(
            os.environ,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES="" if self.cpu else str(gpu),
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        cwd = ROOT
        script = ROOT / "scripts" / self.script
        exe = env.get("QWEN_PYTHON", sys.executable)
        paths = [ROOT / "src"]
        if self.runtime != "qwen":
            exe = env.get("CRISP_PYTHON", "$CRISP_PYTHON")
            repo = Path(env.get("CRISP_REPO", "$CRISP_REPO"))
            if self.runtime == "lfp":
                cwd = Path(env.get("CRISP_RUN", "$CRISP_RUN"))
                paths = [ROOT / "src", repo, cwd, Path(env.get("TAMING_REPO", "$TAMING_REPO"))]
            elif self.runtime == "native":
                script = repo / self.script
                paths = [repo]
            else:
                paths.append(repo)
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
        return [exe, "-B", str(script), *map(str, self.args)], cwd, env
