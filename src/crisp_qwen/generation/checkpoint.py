"""Optimizer, adapter and RNG checkpoints."""

import json
from crisp_qwen.core.io import read
from crisp_qwen.core.io import atomic_json, staged_dir, atomic_text
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.records import latest


def snapshot(path, net, params, opt, step, config, metrics, history, base=None):
    import torch

    from crisp_qwen.generation.adapters.registry import storage
    from crisp_qwen.generation.adapters.compact import retire_previous

    dest = path / f"step-{step:05}"
    compact = config.get("storage") == "compact"
    latest = path / "latest"
    previous = path / latest.read_text().strip() if compact and latest.exists() else None
    codec = storage(config)
    with staged_dir(dest) as tmp:
        state_file = tmp / ("resume.pt" if compact else "state.pt")
        adapter = tmp / codec.filename
        trainable = codec.save(net, params, adapter, base, config)
        state = dict(
            config=config,
            step=step,
            trainable=trainable,
            optimizer=opt.state_dict(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
        )
        torch.save(state, state_file)
        receipt = dict(
            step=step,
            metrics=metrics,
            adapter_sha=digest(adapter),
            state_sha=digest(state_file),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            history_length=len(history),
        )
        receipt.update(codec.extra_receipt(tmp))
        if compact:
            # Check the on-disk table before promoting it and rotating the prior optimizer.
            saved = torch.load(state_file, weights_only=True, map_location="cpu", mmap=True)
            if (
                saved["config"] != config
                or saved["step"] != step
                or saved["trainable"].keys() != params.keys()
                or len(saved["optimizer"]["state"]) != len(params)
                or any(int(v["step"]) != step for v in saved["optimizer"]["state"].values())
            ):
                raise ValueError("Incomplete rolling resume")
            del saved
            receipt.update(run_id=config["run_id"], pattern=config.get("pattern"), storage="compact")
        if "lfp_projection.weight" in params:
            receipt["projection_rms"] = (
                params["lfp_projection.weight"].detach().square().mean().sqrt().item()
            )
        (tmp / "validation.json").write_text(json.dumps(receipt, indent=2))
        (tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
    atomic_text(latest, dest.name)
    atomic_json(
        path / "result.json", dict(snapshot=dest.name, validation_sha=digest(dest / "validation.json"))
    )
    if compact:
        retire_previous(path, previous, dest, config["run_id"])
    print("saved", dest.name, receipt["adapter_sha"][:12], metrics["mean"], flush=True)


def restore(path, config, params, opt):
    import torch

    from crisp_qwen.generation.adapters.registry import restore_weights, storage

    d = latest(path)
    receipt = read(d / "validation.json")
    compact = config.get("storage") == "compact"
    state_file = d / ("resume.pt" if compact else "state.pt")
    if compact and not state_file.exists():
        raise ValueError("Only the original run's latest compact checkpoint supports training resume")
    if digest(state_file) != receipt["state_sha"]:
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    if state["config"] != config or state["step"] != receipt["step"]:
        raise ValueError("Changed schedule, cached data, weights or training configuration")
    restore_weights(d, state, params, receipt)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    history = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
    step = state["step"]
    if (
        step != len(history)
        or step != receipt["step"]
        or any(r["step"] != i for i, r in enumerate(history, 1))
    ):
        raise ValueError("Inconsistent step history")
    storage(config).check_steps(state, history)
    return history
