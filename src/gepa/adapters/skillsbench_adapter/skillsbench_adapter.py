"""Optimize an agent instruction and an ordered skill list on SkillsBench through the BenchFlow CLI.

SkillsBench tasks each ship their own skills, a Docker environment and a pytest
verifier with a binary reward. A candidate has two components:

- ``instruction``: one text that BenchFlow appends to every task prompt.
- ``skills`` (optional): an ordered list of skill names, one per line. The
  token ``@task`` stands for the task's own skills. Any skill from the pinned
  SkillsBench checkout can be added, and skills can be dropped or reordered.

Skills load the way Claude Code, Codex, Antigravity and Devin load them: the
prompt carries only a short listing (name, description and the path of the
SKILL.md file), in the candidate's order and inside a character budget. The
agent reads a SKILL.md body only when it decides to use that skill. The skill
folders are mounted at ``/skills`` with ``bench eval run --skills-dir``, which
replaces the task's own skills.

BenchFlow runs in its own environment (``uv tool install benchflow``), so GEPA
calls the ``bench`` executable through a subprocess.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.strategies.text_limits import clip_text

logger = logging.getLogger(__name__)

COMPONENT_NAME = "instruction"
SKILLS_COMPONENT = "skills"
TASK_SKILLS_TOKEN = "@task"
SKILLS_SANDBOX_DIR = "/skills"
SKILLSBENCH_REPO = "benchflow-ai/skillsbench"
# Commit of benchflow-ai/skillsbench main on 2026-12-15. Pin it so scores stay comparable.
SKILLSBENCH_COMMIT = "c4fd665ad7221c9071263668fd77adf6ad3703d7"


class SkillsBenchTask(TypedDict):
    task_id: str


class SkillsBenchOutput(TypedDict):
    task_id: str
    reward: float | None
    error: str | None
    rollout_dir: str
    elapsed_seconds: float
    skills: list[str]
    unknown_skills: list[str]


class SkillsBenchTrajectory(TypedDict):
    task_id: str
    reward: float | None
    error: str | None
    task_prompt: str
    failed_tests: list[str]
    agent_trace: str
    n_tool_calls: int | None
    n_skill_invocations: int | None
    task_skills: list[str]
    skills: list[str]
    unknown_skills: list[str]


class SkillsBenchExecutionError(RuntimeError):
    """SkillsBench evaluation evidence is incomplete or out of order."""


Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _run_subprocess(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False)


@dataclass(frozen=True)
class Skill:
    """One skill folder: its name, its frontmatter description, its folder on the host and its task."""

    name: str
    description: str
    path: Path
    task: str = ""

    def label(self, task_id: str) -> str:
        """Name the skill for reports, with its source task when it comes from another task."""
        return self.name if self.task in ("", task_id) else f"{self.name} (from {self.task})"


class SkillLibrary:
    """Every skill folder of every task in a SkillsBench ``tasks`` folder.

    A few skill names occur in several tasks with different content. A task
    always gets its own copy of such a skill. Other tasks get the copy of the
    first task in sorted order.
    """

    def __init__(self, tasks_dir: Path):
        self.task_skills: dict[str, dict[str, Skill]] = {}
        self.skills: dict[str, Skill] = {}
        for task_dir in sorted(p for p in Path(tasks_dir).iterdir() if p.is_dir()):
            own: dict[str, Skill] = {}
            skills_dir = task_dir / "environment" / "skills"
            if skills_dir.is_dir():
                for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
                    skill = Skill(skill_md.parent.name, _read_description(skill_md), skill_md.parent, task_dir.name)
                    own[skill.name] = skill
                    self.skills.setdefault(skill.name, skill)
            self.task_skills[task_dir.name] = own

    def resolve(self, task_id: str, names: Sequence[str]) -> tuple[list[Skill], list[str]]:
        """Expand ``@task``, drop repeated names and look up each skill for one task.

        Returns:
            The skills in order, and the names that match no skill.
        """
        if task_id not in self.task_skills:
            raise ValueError(f"Unknown SkillsBench task: {task_id!r}")
        own = self.task_skills[task_id]
        expanded: list[str] = []
        for name in names:
            expanded += sorted(own) if name == TASK_SKILLS_TOKEN else [name]
        skills: list[Skill] = []
        unknown: list[str] = []
        seen: set[str] = set()
        for name in expanded:
            if name in seen:
                continue
            seen.add(name)
            skill = own.get(name) or self.skills.get(name)
            if skill is None:
                unknown.append(name)
            else:
                skills.append(skill)
        return skills, unknown


_LIST_MARKER = re.compile(r"^(?:[-*+]|\d+[.)])\s*")
_NAME_PUNCTUATION = "`*\"':,"


def parse_skill_list(text: str) -> list[str]:
    """Read skill names from the ``skills`` component, one per line.

    Blank lines and lines that start with ``#`` are ignored. A leading bullet
    (``-``, ``*`` or ``+``) or number (``1.`` or ``1)``) is allowed. Backticks,
    bold marks, quotes and a trailing colon or comma around the name are
    removed. Text after the first word of a line is a comment.
    """
    names = []
    for line in text.splitlines():
        entry = _LIST_MARKER.sub("", line.strip(), count=1).strip()
        if not entry or entry.startswith("#"):
            continue
        name = entry.split()[0].strip(_NAME_PUNCTUATION)
        if name:
            names.append(name)
    return names


def _more_skills_note(count: int) -> str:
    return f"- {count} more skill(s) are not listed. List {SKILLS_SANDBOX_DIR} to see them."


def render_skill_listing(skills: Sequence[Skill], budget_chars: int, description_chars: int) -> str:
    """Render the ordered skill listing that goes into the task prompt.

    The format follows Claude Code and Codex: one line per skill with its name
    and description. Each description is cut to ``description_chars``. When a
    line would pass ``budget_chars``, the skill is listed by name and path only.
    When that line does not fit either, the listing ends with a note that says
    how many skills are not listed. The listing stays within ``budget_chars``
    unless the budget is smaller than the header and that note.
    """
    if not skills:
        return ""
    lines = [
        "## Skills",
        f"The following skills are available. Each skill is a folder under {SKILLS_SANDBOX_DIR} "
        "with a SKILL.md file. Read the SKILL.md of a skill before you use it.",
    ]
    used = sum(len(line) + 1 for line in lines)
    for index, skill in enumerate(skills):
        path = f"{SKILLS_SANDBOX_DIR}/{skill.name}/SKILL.md"
        description = " ".join(skill.description.split())
        if len(description) > description_chars:
            cut = description_chars - 3
            description = description[:cut].rstrip() + "..." if cut > 0 else description[: max(description_chars, 0)]
        short = f"- {skill.name} ({path})"
        full = f"- {skill.name}: {description} ({path})" if description else short
        # Keep room for the note about the skills after this one.
        rest = len(skills) - index - 1
        reserve = len(_more_skills_note(rest)) + 1 if rest else 0
        line = next((c for c in (full, short) if used + len(c) + 1 + reserve <= budget_chars), None)
        if line is None:
            lines.append(_more_skills_note(len(skills) - index))
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


@dataclass
class SkillsBenchConfig:
    """Settings for each ``bench eval run`` call.

    Attributes:
        agent: BenchFlow agent name, for example ``openhands`` or ``oracle``.
        model: Model id for the agent.
        jobs_dir: Folder where BenchFlow writes job results.
        skillsbench_root: Local clone of SkillsBench, checked out at ``source_ref``.
        sandbox: BenchFlow sandbox backend.
        concurrency: Most trials that one ``bench eval run`` call runs at the same time.
        parallel_jobs: Most ``bench eval run`` calls at the same time. Tasks with
            the same skills share one call, so up to ``parallel_jobs * concurrency``
            trials can run at the same time.
        source_ref: Commit that ``skillsbench_root`` must have checked out.
        bench_executable: Path or name of the BenchFlow CLI.
        max_cost_usd: Optional budget for each ``bench eval run`` call.
        skills_budget_chars: Most characters of the skill listing in the prompt. Skills
            that do not fit lose their description, and then their line. The
            default is the Codex budget.
        skill_description_chars: Most characters of one skill description in the listing.
        agent_env: Agent environment variables, each sent as ``--agent-env KEY=VALUE``. OpenHands
            takes its reasoning effort this way (``LLM_REASONING_EFFORT``).
        extra_args: More arguments for ``bench eval run``. Do not repeat the flags the adapter sets
            (``--jobs-dir``, ``--job-name``, ``--include``, ``--skill-mode``, ``--skills-dir``): the last
            value wins, and the adapter reads results from its own job folder.
        max_trace_chars: Character limit for the agent trace in reflection feedback.
        missing_result_retries: How many more ``bench eval run`` calls a task gets when BenchFlow
            writes no result for it, for example when Docker does not answer, or when its sandbox
            failed before the agent started (an unscored result with no tool calls, model tokens,
            model reply, verifier result or agent timing, for example a failed image build). A task
            also runs again when BenchFlow marked every attempt "retried" and so kept none. A task
            that still has no result scores 0.0, and its output and trajectory carry BenchFlow's
            error as the error. An attempt that BenchFlow retried scores 0.0, even with a reward. When an
            earlier attempt that BenchFlow retried reached the agent, the task does not run again: it
            scores 0.0, and reflection gets that attempt's trace.
    """

    agent: str
    model: str | None
    jobs_dir: Path
    skillsbench_root: Path
    sandbox: str = "docker"
    concurrency: int = 4
    parallel_jobs: int = 4
    source_ref: str = SKILLSBENCH_COMMIT
    bench_executable: str = "bench"
    max_cost_usd: float | None = None
    skills_budget_chars: int = 8_000
    skill_description_chars: int = 1_024
    agent_env: dict[str, str] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    max_trace_chars: int = 12_000
    missing_result_retries: int = 1


@dataclass
class _Group:
    """Tasks that get the same skills, so they share one ``bench eval run`` call."""

    skills: list[Skill]
    task_ids: list[str] = field(default_factory=list)


class SkillsBenchAdapter(GEPAAdapter[SkillsBenchTask, SkillsBenchTrajectory, SkillsBenchOutput]):
    """Run SkillsBench tasks with a candidate instruction and an ordered skill list."""

    def __init__(self, config: SkillsBenchConfig, runner: Runner = _run_subprocess):
        self.config = config
        self._runner = runner
        root = Path(config.skillsbench_root)
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        if head != config.source_ref:
            raise ValueError(f"SkillsBench checkout {root} is at {head or 'no commit'}, not {config.source_ref}.")
        self.tasks_dir = root / "tasks"
        self.library = SkillLibrary(self.tasks_dir)

    def build_command(self, task_ids: Sequence[str], extra_instruction: str, job_name: str, skills_dir: Path | None):
        cfg = self.config
        command = [
            cfg.bench_executable,
            "eval",
            "run",
            "--tasks-dir",
            str(self.tasks_dir),
            "--agent",
            cfg.agent,
            "--sandbox",
            cfg.sandbox,
            "--concurrency",
            str(min(cfg.concurrency, len(task_ids))),
            "--jobs-dir",
            str(cfg.jobs_dir),
            "--job-name",
            job_name,
            "--quiet",
        ]
        if skills_dir is None:
            command += ["--skill-mode", "no-skill"]
        else:
            command += ["--skill-mode", "with-skill", "--skills-dir", str(skills_dir)]
        if cfg.model:
            command += ["--model", cfg.model]
        if extra_instruction.strip():
            command += ["--extra-instruction", extra_instruction]
        if cfg.max_cost_usd is not None:
            command += ["--max-cost-usd", str(cfg.max_cost_usd)]
        for key, value in cfg.agent_env.items():
            command += ["--agent-env", f"{key}={value}"]
        for task_id in task_ids:
            command += ["--include", task_id]
        return command + list(cfg.extra_args)

    def evaluate(
        self,
        batch: list[SkillsBenchTask],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[SkillsBenchTrajectory, SkillsBenchOutput]:
        if set(candidate) not in ({COMPONENT_NAME}, {COMPONENT_NAME, SKILLS_COMPONENT}):
            raise ValueError(
                f"SkillsBench candidates need {COMPONENT_NAME!r} and may have {SKILLS_COMPONENT!r}: {sorted(candidate)}"
            )
        task_ids = [item["task_id"] for item in batch]
        if not task_ids:
            return EvaluationBatch(outputs=[], scores=[], trajectories=[] if capture_traces else None)

        # Without a skills component every task keeps its own skills.
        names = parse_skill_list(candidate.get(SKILLS_COMPONENT, TASK_SKILLS_TOKEN))
        groups: dict[tuple[Path, ...], _Group] = {}
        unknown: dict[str, list[str]] = {}
        for task_id in dict.fromkeys(task_ids):
            skills, unknown[task_id] = self.library.resolve(task_id, names)
            groups.setdefault(tuple(s.path for s in skills), _Group(skills)).task_ids.append(task_id)

        instruction = candidate[COMPONENT_NAME]
        group_list = list(groups.values())
        with ThreadPoolExecutor(max_workers=max(1, min(self.config.parallel_jobs, len(group_list)))) as pool:
            found = pool.map(lambda group: self._run_group(group, instruction), group_list)
        rollouts: dict[str, tuple[Path | str, list[Skill]]] = {}
        for group, group_rollouts in zip(group_list, found, strict=True):
            for task_id, rollout_dir in group_rollouts.items():
                rollouts[task_id] = (rollout_dir, group.skills)

        outputs: list[SkillsBenchOutput] = []
        scores: list[float] = []
        trajectories: list[SkillsBenchTrajectory] = []
        for task_id in task_ids:
            rollout_dir, skills = rollouts[task_id]
            if isinstance(rollout_dir, str):
                # BenchFlow wrote no result, or the sandbox failed before the agent, so the task counts as failed.
                outputs.append(
                    {
                        "task_id": task_id,
                        "reward": None,
                        "error": rollout_dir,
                        "rollout_dir": "",
                        "elapsed_seconds": 0.0,
                        "skills": [s.label(task_id) for s in skills],
                        "unknown_skills": unknown[task_id],
                    }
                )
                scores.append(0.0)
                if capture_traces:
                    trajectories.append(self._missing_trajectory(task_id, rollout_dir, skills, unknown[task_id]))
                continue
            result = json.loads((rollout_dir / "result.json").read_text())
            reward = (result.get("rewards") or {}).get("reward")
            error = _result_error(result)
            if _benchflow_retried(rollout_dir, task_id):
                # BenchFlow does not count a retried attempt, and its later attempt failed before it gave a
                # score. So the task scores 0.0 as in BenchFlow's summary. This attempt still gives reflection
                # the trace and error of the agent's work, and the note says why the reward does not count.
                reward = None
                error = f"{error}\n{_RETRIED_NOTE}" if error else _RETRIED_NOTE
            outputs.append(
                {
                    "task_id": task_id,
                    "reward": reward,
                    "error": error,
                    "rollout_dir": str(rollout_dir),
                    "elapsed_seconds": _elapsed_seconds(result),
                    "skills": [s.label(task_id) for s in skills],
                    "unknown_skills": unknown[task_id],
                }
            )
            # BenchFlow's official rule: a trial counts only when it was scored and passed.
            scores.append(float(reward) if reward is not None else 0.0)
            if capture_traces:
                trajectories.append(
                    self._trajectory(task_id, rollout_dir, result, reward, error, skills, unknown[task_id])
                )
        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
            # A repeated task id runs once, so count each task once.
            num_metric_calls=len(set(task_ids)),
        )

    def _run_group(self, group: _Group, instruction: str) -> dict[str, Path | str]:
        """Run one group and return each task's rollout folder, or the error when there is no usable result."""
        job_name = f"gepa-{uuid.uuid4().hex[:12]}"
        skills_dir = Path(self.config.jobs_dir) / f"{job_name}.skills" if group.skills else None
        try:
            if skills_dir is not None:
                for skill in group.skills:
                    shutil.copytree(skill.path, skills_dir / skill.name)
                # BenchFlow's own with-skill mode mounts the whole bundled folder, so also copy the
                # files next to the skills (for example a shared reference.md) from each source task.
                # When two source tasks have a file of the same name, the first in skill order wins.
                for root in dict.fromkeys(skill.path.parent for skill in group.skills):
                    for item in sorted(root.iterdir()):
                        target = skills_dir / item.name
                        if (item / "SKILL.md").is_file() or target.exists():
                            continue
                        if item.is_dir():
                            shutil.copytree(item, target)
                        else:
                            shutil.copy2(item, target)
            listing = render_skill_listing(
                group.skills, self.config.skills_budget_chars, self.config.skill_description_chars
            )
            extra_instruction = "\n\n".join(part for part in (instruction.strip(), listing) if part)
            found: dict[str, Path | str] = {}
            pending = list(group.task_ids)
            for attempt in range(max(0, self.config.missing_result_retries) + 1):
                name = job_name if attempt == 0 else f"{job_name}-retry{attempt}"
                completed = self._runner(self.build_command(pending, extra_instruction, name, skills_dir))
                job_dir = Path(self.config.jobs_dir) / name
                for task_id in pending:
                    found[task_id] = self._find_rollout(job_dir, task_id, completed)
                pending = [task_id for task_id in pending if isinstance(found[task_id], str)]
                if not pending:
                    break
                logger.warning(
                    "SkillsBench attempt %d got no usable result for %s: %s",
                    attempt + 1,
                    ", ".join(pending),
                    found[pending[0]],
                )
            return found
        finally:
            # BenchFlow uploads the copy into the sandbox, so the host copy is not needed after the run.
            if skills_dir is not None:
                shutil.rmtree(skills_dir, ignore_errors=True)

    @staticmethod
    def _find_rollout(job_dir: Path, task_id: str, completed: subprocess.CompletedProcess) -> Path | str:
        """Return BenchFlow's final attempt, else the newest one, that reached the agent; or an error message."""
        matches = sorted(p.parent for p in job_dir.glob(f"{task_id}__*/result.json"))
        detail = clip_text((completed.stderr or "") + (completed.stdout or ""), 2_000, head_and_tail=True)
        if not matches:
            return (
                f"BenchFlow wrote no result for task {task_id!r} in {job_dir} "
                f"(exit code {completed.returncode}): {detail}"
            )
        # Retries write more rollout folders. Use BenchFlow's "final" attempt, then the newest one, that
        # reached the agent, because a later start failure would hide what the agent did (for example an
        # out-of-memory kill).
        newest_first = sorted(
            matches,
            key=lambda p: (_attempt_decision(p) == "final", (p / "result.json").stat().st_mtime),
            reverse=True,
        )
        results = [json.loads((p / "result.json").read_text()) for p in newest_first]
        if all(_attempt_decision(p) == "retried" for p in newest_first):
            # BenchFlow retried every attempt but kept none, so it stopped before the task finished.
            return (
                f"BenchFlow stopped before it kept an attempt of task {task_id!r} in {job_dir} "
                f"(exit code {completed.returncode}): {detail}"
            )
        for rollout_dir, result in zip(newest_first, results, strict=True):
            if not _sandbox_failed_before_agent(result):
                return rollout_dir
        # No attempt reached the agent, so another attempt gives it no second chance at the task.
        error = clip_text(_result_error(results[0]) or "no error recorded", 2_000, head_and_tail=True)
        return (
            f"BenchFlow could not start task {task_id!r} in {job_dir} "
            f"({results[0].get('error_category') or 'no category'}): {error}"
        )

    def _missing_trajectory(
        self, task_id: str, error: str, skills: Sequence[Skill], unknown: list[str]
    ) -> SkillsBenchTrajectory:
        return {
            "task_id": task_id,
            "reward": None,
            "error": error,
            "task_prompt": "",
            "failed_tests": [],
            "agent_trace": "",
            "n_tool_calls": None,
            "n_skill_invocations": None,
            "task_skills": sorted(self.library.task_skills[task_id]),
            "skills": [s.label(task_id) for s in skills],
            "unknown_skills": unknown,
        }

    def _trajectory(
        self,
        task_id: str,
        rollout_dir: Path,
        result: Mapping[str, Any],
        reward: float | None,
        error: Any,
        skills: Sequence[Skill],
        unknown: list[str],
    ) -> SkillsBenchTrajectory:
        return {
            "task_id": task_id,
            "reward": reward,
            "error": None if error is None else str(error),
            "task_prompt": _read_task_prompt(rollout_dir),
            "failed_tests": _read_failed_tests(rollout_dir),
            "agent_trace": clip_text(_read_agent_trace(rollout_dir), self.config.max_trace_chars, head_and_tail=True),
            "n_tool_calls": result.get("n_tool_calls"),
            "n_skill_invocations": result.get("n_skill_invocations"),
            "task_skills": sorted(self.library.task_skills[task_id]),
            "skills": [s.label(task_id) for s in skills],
            "unknown_skills": unknown,
        }

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[SkillsBenchTrajectory, SkillsBenchOutput],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        if not components_to_update or not set(components_to_update) <= set(candidate):
            raise ValueError(f"Unknown SkillsBench components: {components_to_update}")
        if eval_batch.trajectories is None:
            raise RuntimeError("SkillsBench reflection requires capture_traces=True")

        dataset: dict[str, list[dict[str, Any]]] = {}
        # Name the source task of a skill name that several tasks ship with different content.
        counts = Counter(name for own in self.library.task_skills.values() for name in own)
        library = ", ".join(
            name if counts[name] == 1 else f"{name} (from {skill.task})"
            for name, skill in sorted(self.library.skills.items())
        )
        for component in components_to_update:
            records = []
            for trajectory in eval_batch.trajectories:
                inputs: dict[str, Any] = {
                    "task_id": trajectory["task_id"],
                    "task_prompt": trajectory["task_prompt"],
                    "skills_listed": trajectory["skills"],
                }
                if component == SKILLS_COMPONENT:
                    inputs["task_skills"] = trajectory["task_skills"]
                    inputs["library_skills"] = library
                records.append(
                    {
                        "Inputs": inputs,
                        "Generated Outputs": trajectory["agent_trace"],
                        "Feedback": _feedback(trajectory),
                    }
                )
            dataset[component] = records
        return dataset


def _feedback(trajectory: SkillsBenchTrajectory) -> str:
    reward = trajectory["reward"]
    if reward is None:
        lines = ["The task was not scored, so it counts as failed."]
    elif reward >= 1.0:
        lines = ["The task passed: every verifier test passed."]
    else:
        lines = [f"The task failed with reward {reward}."]
    if trajectory["error"]:
        lines.append(f"Error: {trajectory['error']}")
    if trajectory["failed_tests"]:
        lines.append("Failed verifier tests:")
        lines += [f"- {test}" for test in trajectory["failed_tests"]]
    lines.append(
        f"The agent made {trajectory['n_tool_calls']} tool calls "
        f"and {trajectory['n_skill_invocations']} skill invocations."
    )
    lines.append(f"Skills listed, in order: {', '.join(trajectory['skills']) or 'none'}.")
    if trajectory["unknown_skills"]:
        lines.append(f"These skill names match no skill and were ignored: {', '.join(trajectory['unknown_skills'])}.")
    return "\n".join(lines)


_AGENT_WORK_FIELDS = ("n_input_tokens", "n_output_tokens", "n_cache_read_tokens", "total_tokens")


_RETRIED_NOTE = (
    "BenchFlow retried this attempt, so its reward does not count. "
    "The later attempt failed before it gave a score (for example, the sandbox did not start)."
)


def _attempt_decision(rollout_dir: Path) -> str | None:
    """Return BenchFlow's decision for an attempt ("final" or "retried"), or None without a record."""
    try:
        return json.loads((rollout_dir / "attempt-decision.json").read_text()).get("decision")
    except (OSError, ValueError, AttributeError):
        return None


def _benchflow_retried(rollout_dir: Path, task_id: str) -> bool:
    """Return True when BenchFlow retried this attempt, so it is not the trial's final result."""
    decision = _attempt_decision(rollout_dir)
    if decision is not None:
        return decision == "retried"
    # Without a decision record, a newer rollout of the task shows that BenchFlow tried again.
    mtime = (rollout_dir / "result.json").stat().st_mtime
    return any(f.stat().st_mtime > mtime for f in rollout_dir.parent.glob(f"{task_id}__*/result.json"))


def _sandbox_failed_before_agent(result: Mapping[str, Any]) -> bool:
    """Return True for an unscored trial with no tool call, tokens, model reply, verifier result or agent timing."""
    if result.get("rewards") is not None or result.get("n_tool_calls"):
        return False
    # The verifier runs only after the agent phase. BenchFlow times agent_setup once an ACP agent connects,
    # and agent_execution once a scripted agent (oracle, nop) ran. Scripted agents leave no tool calls or
    # tokens, so these fields are the only sign that they ran.
    timing = result.get("timing") or {}
    if (
        result.get("verifier_error")
        or result.get("verifier_status")
        or "agent_setup" in timing
        or "agent_execution" in timing
    ):
        return False
    agent_result = result.get("agent_result") or {}
    if any(result.get(field) or agent_result.get(field) for field in _AGENT_WORK_FIELDS):
        return False
    outcome = result.get("agent_outcome") or {}
    return not (outcome.get("http_status_counts") or outcome.get("last_http_status"))


def _result_error(result: Mapping[str, Any]) -> str | None:
    """Return the trial error, with a plain note when the kernel killed a process for memory."""
    error = result.get("error") or result.get("verifier_error")
    if (result.get("transport_error_info") or {}).get("oom_kills"):
        note = "The sandbox ran out of memory: the kernel killed a process at the task's memory limit."
        return f"{error}\n{note}" if error else note
    return None if error is None else str(error)


def _elapsed_seconds(result: Mapping[str, Any]) -> float:
    """Return the trial wall time from BenchFlow's ISO timestamps, or 0.0 when it is missing."""
    try:
        start = datetime.fromisoformat(str(result["started_at"]))
        finish = datetime.fromisoformat(str(result["finished_at"]))
    except (KeyError, ValueError):
        return 0.0
    elapsed = (finish - start).total_seconds()
    return elapsed if math.isfinite(elapsed) and elapsed >= 0 else 0.0


def _read_description(skill_md: Path) -> str:
    """Read the ``description`` field of a SKILL.md YAML frontmatter block.

    Handles plain, single-quoted and double-quoted values (also when they
    continue on indented lines), and folded (``>``) and literal (``|``)
    blocks. Line breaks become spaces, because the listing joins them.
    """
    lines = skill_md.read_text(errors="replace").splitlines()
    if not lines or lines[0].strip() != "---":
        return ""
    frontmatter = []
    for line in lines[1:]:
        if line.strip() == "---":
            break
        frontmatter.append(line)
    for index, line in enumerate(frontmatter):
        if not line.startswith("description:"):
            continue
        value = line.partition(":")[2].strip()
        continuation = []
        for next_line in frontmatter[index + 1 :]:
            if next_line.strip() and not next_line[:1].isspace():
                break
            continuation.append(next_line.strip())
        if value[:1] in (">", "|"):
            value = ""
        quoted = value[:1] in ('"', "'")
        if quoted and len(value) >= 2 and value[-1] == value[0]:
            return _unquote(value)
        value = " ".join(part for part in (value, *continuation) if part)
        return _unquote(value) if quoted else value
    return ""


def _unquote(value: str) -> str:
    """Remove the YAML quotes around a value, if it has matching ones."""
    if len(value) < 2 or value[0] != value[-1] or value[0] not in ('"', "'"):
        return value
    if value[0] == "'":
        return value[1:-1].replace("''", "'")
    try:
        return str(json.loads(value))
    except json.JSONDecodeError:
        return value[1:-1]


def _read_task_prompt(rollout_dir: Path) -> str:
    path = rollout_dir / "prompts.json"
    if not path.exists():
        return ""
    prompts = json.loads(path.read_text())
    return clip_text("\n\n".join(str(p) for p in prompts), 4_000, head_and_tail=True)


def _read_failed_tests(rollout_dir: Path) -> list[str]:
    path = rollout_dir / "verifier" / "ctrf.json"
    if not path.exists():
        return []
    tests = json.loads(path.read_text()).get("results", {}).get("tests", [])
    failed = []
    for test in tests:
        if test.get("status") in ("passed", "skipped"):
            continue
        message = test.get("message") or test.get("trace") or ""
        failed.append(f"{test.get('name')}: {clip_text(str(message), 600, head_and_tail=True)}".rstrip(": "))
    return failed


def _read_agent_trace(rollout_dir: Path) -> str:
    path = rollout_dir / "agent" / "acp_trajectory.jsonl"
    if not path.exists():
        path = rollout_dir / "trajectory" / "acp_trajectory.jsonl"
    if not path.exists():
        return ""
    lines = []
    for raw in path.read_text().splitlines():
        if raw.strip():
            lines.append(clip_text(raw, 1_500, head_and_tail=True))
    return "\n".join(lines)
