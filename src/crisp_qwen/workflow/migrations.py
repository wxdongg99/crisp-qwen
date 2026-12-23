"""Read historical plans without changing them. Keep old receipts tied to the exact plan bytes."""

from crisp_qwen.workflow.integrity import differing, validate, version_tree

from datetime import datetime, timezone
from crisp_qwen.core.io import ROOT, read, require, atomic_text
from crisp_qwen.core.hashing import digest


def migrate(saved):
    if saved is None:
        return None
    v = saved.get("version", 2 if "code" in saved else 1)
    require(v in (1, 2, 3), "Unsupported experiment version")
    if v == 3:
        require(saved["snapshot_id"] == saved["code"]["snapshot"]["id"], "Changed snapshot ID")
    return saved


def authenticate(config, saved, metadata, args, retry, *, verify_only=False):
    frozen = metadata.get("snapshot", {}).get("id")
    if frozen:
        from crisp_qwen.data.masks.archive import codec

        config["version"] = 3
        config["jpeg_codec"] = codec()
        config["snapshot_id"] = frozen
        config["code"] = saved["code"] if saved and saved.get("snapshot_id") == frozen else metadata
        config.setdefault("code_history", [])
        if saved and args.refresh_code and not verify_only:
            require(saved.get("version") == 3, "Cannot refresh a legacy plan")
            require(not saved.get("dispatch_sha"), "Cannot refresh a dispatched experiment")
            before = version_tree(args.run, saved["snapshot_id"])
            old, new = validate(before, saved["snapshot_id"])["files"], validate(ROOT)["files"]
            changed = differing(dict(config, code=saved["code"], snapshot_id=saved["snapshot_id"]), saved)
            require(not changed, f"Refresh cannot change experiment settings: {changed}")
            if before.name != ROOT.name:
                config["code_history"] = saved["code_history"] + [
                    dict(
                        previous=before.name,
                        current=frozen,
                        previous_sha=digest(args.run / "experiment.json"),
                        changed=differing(old, new),
                        stages=list(args.stages),
                        at=datetime.now(timezone.utc).isoformat(),
                    )
                ]
            return
    elif not saved or "code" in saved:
        config["code"] = metadata
    changed = differing(saved or {}, config)
    require(
        saved is None or retry or not changed,
        f"Experiment settings or source revision changed: {changed}. Use a new run directory.",
    )


def verify_receipt(path, receipt):
    plan = read(path)
    versions = {digest(path): plan.get("snapshot_id")}
    for item in plan.get("code_history", []):
        versions[item["previous_sha"]] = item["previous"]
    require(
        receipt["plan_sha"] in versions and receipt.get("snapshot_id") == versions[receipt["plan_sha"]],
        "Changed experiment plan or task snapshot",
    )


def annotate(root):
    path = root / "REPORT.md"
    plan = read(root / "experiment.json")
    lines = ["", "## 代码快照", ""]
    by_stage = {}
    for f in sorted((root / "workflow").glob("*.json")):
        v = read(f)
        if v.get("snapshot_id"):
            by_stage.setdefault(v["stage"], set()).add(v["snapshot_id"])
    by_stage["report"] = {plan["snapshot_id"]}
    lines.extend(f"- {stage} " + ", ".join(sorted(keys)) for stage, keys in by_stage.items())
    atomic_text(path, path.read_text() + "\n".join(lines) + "\n")
