"""Require matching protocols. Keep stage snapshots visible even for an explicit generation comparison."""

from crisp_qwen.core.hashing import checksum
from crisp_qwen.core.io import read, require
from crisp_qwen.workflow.integrity import validate, version_tree
from crisp_qwen.workflow.migrations import verify_receipt

# Only these files can differ in an opt-in cross-generation comparison. Unknown dependencies stay protected.
GENERATOR = (
    "src/crisp_qwen/generation/",
    "scripts/zju_cfg.py",
    "scripts/zju_lfp.py",
    "scripts/cache_zju_lfp.py",
    "scripts/train_zju_lfp.py",
    "scripts/verify_lfp_training.py",
)


def fixed_code(files):
    return checksum({k: v for k, v in files.items() if not k.startswith(GENERATOR)})


def provenance(root):
    plan = root / "experiment.json"
    data = read(plan)
    by_stage = {}
    checks = {}
    for path in sorted((root / "workflow").glob("*.json")):
        row = read(path)
        if not row.get("stage"):
            continue
        verify_receipt(plan, row)
        key = row["snapshot_id"]
        if key not in checks:
            checks[key] = fixed_code(validate(version_tree(root, key), key)["files"])
        by_stage.setdefault(row["stage"], set()).add(key)
    require(
        by_stage.get("report") == {data["snapshot_id"]} and by_stage.get("eval"),
        "Missing evaluation provenance",
    )
    return dict(
        stages={stage: sorted(ids) for stage, ids in by_stage.items()}, fixed=sorted(set(checks.values()))
    )


def comparable(protocol, versions, allow_mixed):
    """Normalise for the comparison only. Never rewrite a category report or a dispatch."""
    if not versions:
        return protocol
    if not allow_mixed:
        require(
            len({checksum(r["stages"]) for r in versions.values()}) == 1,
            "Different category snapshots. Review them before --allow-mixed-generation.",
        )
        return protocol
    fixed = {key for r in versions.values() for key in r["fixed"]}
    require(
        len(fixed) == 1 and all(len(r["fixed"]) == 1 for r in versions.values()),
        "Non-generation code differs between snapshots",
    )
    return dict(protocol, code={"non_generation": next(iter(fixed))})


def version_table(versions):
    if not versions:
        return ""
    lines = ["", "## 各品类实际运行的快照", ""]
    if len({checksum(v["stages"]) for v in versions.values()}) > 1:
        lines.extend(["**跨版本汇总**　已显式允许生成代码差异。数据、评测、调度及共享代码哈希一致。", ""])
    for category, info in versions.items():
        stages = {}
        for stage, ids in info["stages"].items():
            for key in ids:
                stages.setdefault(key, []).append(stage)
        for key, values in stages.items():
            lines.append(f"- {category} · {', '.join(values)} · `{key}`")
    return "\n".join(lines) + "\n"
