"""Check the exact outputs of a task without initializing a scheduler or a GPU."""

from crisp_qwen.core.io import read, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.workflow.integrity import differing, output_map
from crisp_qwen.workflow.migrations import verify_receipt


def files(paths, root):
    """Sign immutable outputs, including the contents behind image symlinks."""
    result = {}
    for path in paths:
        entries = sorted(path.rglob("*")) if path.is_dir() else [path]
        n = 0
        for f in entries:
            if f.is_dir() or f.name.endswith(".lock"):
                continue
            result[str(f.relative_to(root))] = digest(f)
            n += 1
        require(n, f"Missing outputs: {path}")
    return result


def report_claim(root):
    """A marker or published report demands validation, never authorizes a shortcut."""
    marker = root / "workflow/report.json"
    return (
        marker.exists()
        or marker.is_symlink()
        or (root / "REPORT.md").exists()
        or (root / "native.json").exists()
    )


def verify_outputs(root, stage, key, outputs):
    path = root / "workflow" / (key + ".json")
    plan = root / "experiment.json"
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe receipt {path}")
    try:
        rec = read(path)
        require(
            isinstance(rec, dict) and isinstance(rec.get("files"), dict),
            "Expected an object with output hashes",
        )
        if plan.is_file():
            saved = read(plan)
            if saved.get("version") == 3:
                require(rec.get("stage") == stage, f"Expected stage {stage}")
                require(rec.get("plan_sha") and rec.get("snapshot_id"), "Missing plan_sha or snapshot_id")
                if stage == "report":
                    require(
                        rec["plan_sha"] == digest(plan) and rec["snapshot_id"] == saved["snapshot_id"],
                        "Report does not match the current plan_sha or snapshot_id",
                    )
            if "plan_sha" in rec:
                verify_receipt(plan, rec)
        else:
            require(stage != "report" and "plan_sha" not in rec, "Missing experiment.json")
        changed = differing(output_map(root, rec), files(outputs, root))
        require(not changed, f"Changed outputs of {key}: {changed[:3]}")
        return rec
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ValueError(f"Invalid receipt {path}: {exc}") from exc


def verify_job(root, stage, job):
    return verify_outputs(root, stage, job.key, job.outputs)


def verify_history(workflow, *, complete):
    """No scheduling, log rotation, execution, or creation of missing outputs."""
    for stage, groups in workflow.stages.items():
        if stage == "report" and complete:
            continue
        for group in groups:
            for job in group:
                if complete or (workflow.state / (job.key + ".json")).exists():
                    verify_job(workflow.root, stage, job)
