"""Replay every held-out noise draw and isolate the learned LFP residual at fixed weights."""

import argparse
import json
import os
from pathlib import Path

import torch
from diffusers import QwenImage21Transformer2DModel
from safetensors.torch import load_file

from zju_common import digest, read
from zju_flow import METRICS, FlowInputs, FlowStep, validate_flow
from zju_pattern import validation_rows
from zju_protocol import TAIL_COUNT, TARGET_TOKENS, VALIDATION
from zju_tail import TailLoader, add_coverage


@torch.no_grad()
def replay(checkpoint):
    root = checkpoint.parent.parent
    config = read(checkpoint.parent / "config.json")
    receipt = read(checkpoint / "validation.json")
    views = root / "inputs/views.json"
    features = root / "features.safetensors"
    if config.get("tune") != "tail" or not config["spatial"] or config["smoke"]:
        raise ValueError("Expected a trained spatial DiT")
    if digest(views) != config["views_sha"] or digest(features) != config["cache_sha"]:
        raise ValueError("Features changed")
    pattern = config.get("pattern")
    compact = config.get("storage") == "compact"
    resume = checkpoint / ("resume.pt" if compact else "state.pt")
    latest = (checkpoint.parent / "latest").read_text().strip()
    if compact and (receipt["run_id"] != config["run_id"] or receipt["pattern"] != pattern):
        raise ValueError("Checkpoint and run identity differ")
    if (not compact or resume.exists() or latest == checkpoint.name) and digest(resume) != receipt[
        "state_sha"
    ]:
        raise ValueError("Changed optimizer snapshot")
    rows = read(views)["rows"]
    bank = load_file(str(features))
    net = QwenImage21Transformer2DModel.from_pretrained(
        config["model"], subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    TailLoader(net, config).load(checkpoint, receipt)
    net.requires_grad_(False).cuda().eval()
    flow = FlowStep(net, bank, config["objective"])
    data = FlowInputs(config["model"], bank)
    indices = config["validation_indices"]
    panel = validation_rows(rows, pattern)
    if len(receipt["metrics"]["records"]) != len(panel) * len(indices):
        raise ValueError("Incomplete validation panel")
    active = []

    def count(module, args, kwargs):
        h = kwargs["hidden_states"]
        i = len(rows) - VALIDATION + panel[len(active) // len(indices)][0]
        m = bank["mask"][i : i + 1].cuda()
        y = add_coverage(h, m, net.lfp_projection)
        x = h[:, -TARGET_TOKENS:]
        active.append(
            torch.stack(
                [
                    (x != y[:, -TARGET_TOKENS:]).sum(),
                    (m > 0).sum() * x.size(-1),
                    x.float().square().mean().sqrt(),
                ]
            )
        )

    handle = net.transformer_blocks[-TAIL_COUNT].register_forward_pre_hook(count, with_kwargs=True)
    try:
        on = validate_flow(flow, data, rows, indices, pattern)
    finally:
        handle.remove()
    if on != receipt["metrics"]:
        raise ValueError("Checkpoint did not reproduce the recorded validation")
    stats = torch.stack(active)
    proj = net.lfp_projection.weight
    projection_rms = float(proj.square().mean().sqrt())
    if projection_rms == 0 or projection_rms != receipt["projection_rms"]:
        raise ValueError("Unexpected projection norm")
    # Temporarily disable only the residual. Foreground and background still use the true mask.
    proj.zero_()
    off = validate_flow(flow, data, rows, indices, pattern)
    return dict(
        adapter_sha=receipt["adapter_sha"],
        step=receipt["step"],
        validation_count=len(on["records"]),
        exact_replay=True,
        projection_rms=projection_rms,
        input_rms=float(stats[:, 2].mean()),
        changed_fraction_in_support=float(stats[:, 0].sum() / stats[:, 1].sum()),
        on=on["mean"],
        off=off["mean"],
        on_minus_off={k: on["mean"][k] - off["mean"][k] for k in METRICS},
        off_records=off["records"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    result = replay(args.checkpoint)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print({k: v for k, v in result.items() if k != "off_records"})
