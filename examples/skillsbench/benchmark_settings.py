"""Keep SkillsBench's fixed protocol separate from shared experiment control."""

from pathlib import Path

from examples.common.experiment_models import DEEPSEEK_V4_1_FLASH_1214_MODEL

# SkillsBench alone defaults to the 1214 checkpoint for both the agent and the proposer.
DEFAULT_MODEL = DEEPSEEK_V4_1_FLASH_1214_MODEL
DEFAULT_SKILLSBENCH_ROOT = Path.home() / ".cache" / "gepa" / "skillsbench"
HARNESS_VERSION = "skillsbench-benchflow-v1"
SPLIT_POLICY = "sha256-v1-task-id-60-20-20"
SPLIT_SEED = 0
SPLIT_FRACTIONS = {"train": 0.6, "val": 0.2}
# Tasks that cannot run in this harness. They leave their split after the split, so every other task keeps its split.
EXCLUDED_TASKS = {
    "drone-planning-control": (
        "its docker-compose.yaml sets network_mode, so BenchFlow cannot block the cloud metadata endpoints "
        "and refuses to start the sandbox"
    ),
    "fix-build-google-auto": (
        "the OpenHands install builds the caio wheel from source, and its Rust setup tries to write under "
        "/dev/null/.cache, so the install fails before the agent starts"
    ),
    "flink-query": "its Dockerfile downloads Flink 1.20.3 from dlcdn.apache.org, which returns 404",
    "glm-lake-mendota": (
        "its image is x86_64 only; on an arm64 host the OpenHands install needs a Rust build, which fails"
    ),
    "pddl-tpp-planning": (
        "its Dockerfile puts /root/.local/bin on PATH; the non-root agent cannot search /root, so the "
        "OpenHands tmux check gets PermissionError and the agent stops before it starts"
    ),
    "python-scala-translation": (
        "its Dockerfile runs an x86_64 coursier binary, which fails under Rosetta on an arm64 host"
    ),
}
TEST_REPETITIONS = 3
METRIC_NAME = "pass_at_1"
SKILL_LIST_KIND = "skill_list"
# The default reflection prompt asks for an instruction, so the skills component needs its own.
SKILL_LIST_REFLECTION_PROMPT = """I gave an assistant the following list of skills to use for a task.
Each line names one skill. `@task` stands for the task's own skills.
```
<curr_param>
```

The following are task inputs, the assistant's work and feedback on each task.
`library_skills` lists every skill name you can use. `task_skills` lists the task's own skills.
```
<side_info>
```

Your task is to write a new skill list for the assistant.

Write one skill name per line, in order of importance. Use only names from `library_skills`, or `@task`.
The first word of each line is the skill name. Text after it on the same line is a comment.
Do not write instructions, explanations or headings: lines that do not start with a skill name are ignored.
Keep the list short. Each listed skill costs the assistant context.

Provide the new skill list within ``` blocks."""
SEED_INSTRUCTION = (
    "Solve the task in the sandbox. Read the task files before you change anything. "
    "Use a listed skill when it matches the task: read its SKILL.md first and follow it. "
    "Check your result against the task's requirements before you finish."
)
