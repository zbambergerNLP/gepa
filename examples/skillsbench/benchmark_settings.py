"""Keep SkillsBench's fixed protocol separate from shared experiment control."""

from pathlib import Path

DEFAULT_SKILLSBENCH_ROOT = Path.home() / ".cache" / "gepa" / "skillsbench"
HARNESS_VERSION = "skillsbench-benchflow-v1"
SPLIT_POLICY = "sha256-v1-task-id-60-20-20"
SPLIT_SEED = 0
SPLIT_FRACTIONS = {"train": 0.6, "val": 0.2}
TEST_REPETITIONS = 3
METRIC_NAME = "pass_at_1"
SKILL_LIST_KIND = "skill_list"
SEED_INSTRUCTION = (
    "Solve the task in the sandbox. Read the task files before you change anything. "
    "Use a listed skill when it matches the task: read its SKILL.md first and follow it. "
    "Check your result against the task's requirements before you finish."
)
