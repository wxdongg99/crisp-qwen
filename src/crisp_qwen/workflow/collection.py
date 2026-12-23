"""A commit marker for a collected panel. No absolute paths or external worker files are needed."""

from pathlib import Path

from crisp_qwen.core.hashing import checksum, digest
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.workflow.integrity import validate

RECEIPT = "batch-receipt.json"
OUTPUTS = ("summary.json", "summary-seeds.csv", "SUMMARY.md")


def write_bundle(path, payload):
    atomic_json(path, dict(payload=payload, sha256=checksum(payload)))


def seal(root, prefix, workers, summary, bindings):
    """Publish last. Keep worker identities portable, and bind local inputs if present."""
    paths = [prefix + k for k in OUTPUTS]
    for idx in workers:
        for name in (f"settings-{idx}.json", f"worker-{idx}.json"):
            if (root / name).is_file():
                paths.append(name)
    if (root / "batch.json").is_file():
        paths.append("batch.json")
        for name in summary["runs"]:
            if (root / name / "experiment.json").is_file():
                paths.extend(
                    f"{name}/{k}"
                    for k in (
                        "experiment.json",
                        "workflow/report.json",
                        "native.json",
                        "native-seeds.csv",
                        "REPORT.md",
                    )
                )
    payload = dict(
        version=1,
        complete=not summary["missing"],
        runs=summary["runs"],
        missing=summary["missing"],
        workers=workers,
        bindings=bindings,
        files={name: digest(root / name) for name in paths},
    )
    if (root / "code").is_dir():
        payload["snapshot_id"] = validate(root / "code")["id"]
    write_bundle(root / (prefix + RECEIPT), payload)


def verify_batch(root, prefix=""):
    path = root / (prefix + RECEIPT)
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe {path.name}")
    try:
        data = read(path)
        p = data["payload"]
        require(checksum(p) == data["sha256"] and p["version"] == 1, "Checksum or format mismatch")
        require(
            p["complete"] is (not prefix) and bool(p["missing"]) == bool(prefix), "Wrong coverage status"
        )
        require(
            p["runs"] and p["workers"] and {prefix + k for k in OUTPUTS} <= p["files"].keys(),
            "Incomplete receipt",
        )
        for name, sha in p["files"].items():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid receipt path")
            require(digest(root / name) == sha, f"Changed file {name}")
        if "snapshot_id" in p:
            validate(root / "code", p["snapshot_id"])
        summary = read(root / (prefix + "summary.json"))
        require(
            p["runs"] == summary["runs"] and p["missing"] == summary["missing"],
            "Summary membership changed",
        )
        return p
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid {path.name}: {exc}") from exc
