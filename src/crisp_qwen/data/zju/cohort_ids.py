"""Constants for the frozen four-class cohort."""

from crisp_qwen.data.spec import ZJU, SPLITS

CLASSES = ZJU["labels"]
TRAIN = len(CLASSES) * len(SPLITS["train"])
VALIDATION = len(CLASSES) * len(SPLITS["val"])
HOLDOUT = len(CLASSES) * len(SPLITS["holdout"])
NORMALS_PER_PATTERN = ZJU["normals_per_label"]
NORMAL_POOL = NORMALS_PER_PATTERN * len(CLASSES)


def prompt_for(label):
    return ZJU["prompt"].format(label=label, category=ZJU["category"])
