"""Versioned run identity, snapshot publication and crash-safe image receipts."""

import json
import os
from pathlib import Path
from uuid import uuid4

from zju_common import atomic_json, atomic_target, atomic_text, digest, read, require, staged_dir
from zju_protocol import IMAGE_SIZE
from zju_routes import verify_route


def identify(root, kind, identity, legacy=None, resume=False):
    """Preserve old receipts. Validate the frozen identity before adopting a legacy run."""
    path = root / "run.json"
    spec = dict(version=1, kind=kind, identity=identity)
    if kind == "render" and "adapter_kind" in identity:
        spec.update(
            version=2,
            adapter=identity["adapter_kind"],
            guidance=identity["guidance"],
            vae=identity["vae"],
        )
    if kind == "train" and "vae" in identity:
        spec.update(version=2, adapter=identity["tune"], vae=identity["vae"])
    if legacy:
        old = root / legacy
        if resume:
            require(old.is_file() and read(old) == identity, f"Missing or changed {old}")
        else:
            atomic_json(old, identity)
    if path.exists():
        saved = read(path)
        require(all(saved.get(k) == v for k, v in spec.items()), f"Incompatible run {root}")
    else:
        import subprocess

        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).parent,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        atomic_json(path, dict(spec, revision=revision))


def latest(root):
    pointer = (root / "latest").read_text().strip()
    require(
        Path(pointer).name == pointer and pointer.startswith("step-") and pointer[5:].isdigit(),
        "Invalid checkpoint pointer",
    )
    return root / pointer


class ImageRun:
    """One writer per run. Committed images are immutable. Retry only missing slots."""

    def __init__(self, root, identity, resume, expected):
        self.root = root
        self.ledger = root / "records.jsonl"
        self.expected = expected  # relative path -> required record fields
        self.done = set()
        if not resume and root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=True, exist_ok=True)
        identify(root, "render", identity, "launch.json", resume)
        result = root / "result.json"
        if result.exists():
            seal = read(result)
            require(
                seal["count"] == len(expected) and digest(self.ledger) == seal["records_sha"],
                "Changed completed ledger",
            )
        if self.ledger.exists():
            for row in self._records():
                rel = image_path(row)
                require(rel not in self.done, f"Duplicate record: {rel}")
                self._check(rel, row)
                require(digest(root / rel) == row["sha256"], f"Changed image: {rel}")
                self.done.add(rel)

    def _records(self):
        # Only an unterminated final record can be a torn append. Preserve it before recovery.
        data = self.ledger.read_bytes()
        if data and not data.endswith(b"\n"):
            start = data.rfind(b"\n") + 1
            try:
                json.loads(data[start:])
            except (ValueError, UnicodeError):
                self.ledger.with_suffix(f".partial-{uuid4().hex}").write_bytes(data[start:])
                data = data[:start]
            else:
                data += b"\n"
            atomic_text(self.ledger, data.decode())
        return map(json.loads, data.splitlines())

    def _check(self, rel, record):
        require(
            rel in self.expected and all(record.get(k) == v for k, v in self.expected[rel].items()),
            f"Unexpected render metadata: {rel}",
        )

    def save(self, image, record):
        rel = image_path(record)
        self._check(rel, record)
        if rel in self.done:
            return
        require(image.size == IMAGE_SIZE, "Unexpected image dimensions")
        path = self.root / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        with atomic_target(path) as tmp:
            image.save(tmp, format="PNG")
            if path.exists():
                # Never adopt unverified pixels or silently destroy the interrupted writer's file.
                path.rename(path.with_suffix(f".orphan-{uuid4().hex}"))
        with self.ledger.open("a") as f:
            print(json.dumps(dict(record, sha256=digest(path))), file=f)
            f.flush()
            os.fsync(f.fileno())
        self.done.add(rel)

    def parity(self, target, diff):
        path = self.root / "parity.json"
        parity = dict(max_abs=diff, steps=2, scale=3)
        if target is not None:
            checked = read(path).get("targets", {}) if path.exists() else {}
            checked[target] = diff
            parity.update(targets=checked, max_abs=max(checked.values()))
        atomic_json(path, parity)

    def finish(self):
        require(self.done == self.expected.keys(), "Missing render slots")
        atomic_json(
            self.root / "result.json", dict(count=len(self.done), records_sha=digest(self.ledger))
        )


def image_path(row):
    key = row["key"]
    if "setting" in row:
        part = Path(row["setting"])
    elif "mode" in row:
        part = Path(row["mode"]) / str(row["seed"])
    else:
        part = Path(row["cfg"] if "cfg" in row else f"cfg-{row['scale']:g}")
    require(
        bool(key) and Path(key).name == key and not part.is_absolute() and ".." not in part.parts,
        "Invalid image slot",
    )
    return part / (key + ".png")


def render_kind(spec):
    """Only v1 receipts use structural type inference."""
    if "adapter_kind" in spec:
        require(spec["guidance"] in ("global", "regional"), "Unsupported guidance")
        return spec["adapter_kind"], spec["guidance"]
    if isinstance(spec["scales"], dict):
        return "tail", "regional"
    return ("tokens" if spec.get("tokens") else "lora"), "global"


def verify_render_files(root, spec, ledger):
    """A v2 launch is incomplete until both metadata and completion receipts exist."""
    typed = "adapter_kind" in spec
    header, seal = root / "run.json", root / "result.json"
    if typed:
        for path in (header, seal, ledger):
            require(path.is_file(), f"Incomplete render: missing {path}")
    if header.is_file():
        meta = read(header)
        require(
            meta.get("version") == (2 if typed else 1)
            and meta.get("kind") == "render"
            and meta.get("identity") == spec,
            "Incompatible render header",
        )
        if typed:
            require(
                meta.get("adapter") == spec["adapter_kind"]
                and meta.get("guidance") == spec["guidance"]
                and meta.get("vae") == spec["vae"],
                "Inconsistent typed render metadata",
            )
    if seal.is_file():
        result = read(seal)
        if typed:
            require(result.get("count") == len(spec["keys"]) * len(spec["scales"]), "Incomplete render")
        require(result.get("records_sha") == digest(ledger), "Changed render ledger")


def verified_records(root, spec, by_key):
    """Validate paired inputs, sampler calls, routing, ledger coverage and PNG bytes."""
    ledger = root / "records.jsonl"
    verify_render_files(root, spec, ledger)
    _, guidance = render_kind(spec)
    regional = guidance == "regional"
    settings = set(spec["scales"]) if regional else {f"cfg-{s:g}" for s in spec["scales"]}
    expected = {(k, s) for k in spec["keys"] for s in settings}
    require(len(expected) == len(spec["keys"]) * len(spec["scales"]) > 0, "Invalid launch slots")
    parity = None
    if regional:
        parity = read(root / "parity.json")
        require(parity["max_abs"] == 0, "Regional sampler mismatch")
    for line in ledger.read_text().splitlines():
        rec = json.loads(line)
        if "adapter_kind" in spec:
            require(
                rec.get("setting") == (rec["cfg"] if regional else f"cfg-{rec['scale']:g}"),
                "Setting mismatch",
            )
        key, rel = rec["key"], image_path(rec)
        slot = key, rel.parent.name
        require(slot in expected and key in by_key, f"Duplicate or unexpected slot {slot}")
        expected.remove(slot)
        row = by_key[key]
        require(
            all(rec[k] == row[k] for k in ("seed", "guide_sha", "mask_sha")), f"Unpaired sample {key}"
        )
        if regional:
            require(rec["base_sha"] == row["base_sha"], key)
        else:
            require(rec["calls"] == [spec["steps"]] * (2 if rec["scale"] > 1 else 1), key)
        verify_route(spec.get("routes"), row.get("label"), rec, parity)
        require(digest(root / rel) == rec["sha256"], root / rel)
        yield rec, root / rel
    require(not expected, f"Incomplete render in {root}: {len(expected)} missing")


def snapshot(path, net, params, opt, step, config, metrics, history, base=None):
    import torch

    from zju_adapters import storage
    from zju_compact import retire_previous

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

    from zju_adapters import restore_weights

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
    if len(opt.state) != len(params) or any(int(v["step"]) != step for v in opt.state.values()):
        raise ValueError("Incomplete optimizer state")
    return history
