"""Optimize one shared agent instruction on SkillsBench through the BenchFlow CLI.

SkillsBench tasks each ship their own skills, a Docker environment and a pytest
verifier with a binary reward. Of about 200 task skills, almost all belong to a
single task, so this adapter keeps the skills fixed and optimizes one text that
BenchFlow appends to every task prompt with ``--extra-instruction``.

BenchFlow runs in its own environment (``uv tool install benchflow``), so GEPA
calls the ``bench`` executable through a subprocess.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.strategies.text_limits import clip_text

COMPONENT_NAME = "instruction"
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


class SkillsBenchTrajectory(TypedDict):
    task_id: str
    reward: float | None
    error: str | None
    task_prompt: str
    failed_tests: list[str]
    agent_trace: str
    n_tool_calls: int | None
    n_skill_invocations: int | None


class SkillsBenchExecutionError(RuntimeError):
    """BenchFlow did not produce a result for a requested task."""


Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _run_subprocess(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False)


@dataclass
class SkillsBenchConfig:
    """Settings for each ``bench run`` call.

    Attributes:
        agent: BenchFlow agent name, for example ``claude`` or ``codex``.
        model: Model id for the agent.
        jobs_dir: Folder where BenchFlow writes job results.
        sandbox: BenchFlow sandbox backend.
        concurrency: Trials that run at the same time.
        task_skills: Install each task's own skills for the agent.
        source_repo: GitHub repository of the tasks.
        source_ref: Commit of the tasks.
        source_path: Folder of the tasks in the repository.
        bench_executable: Path or name of the BenchFlow CLI.
        max_cost_usd: Optional budget for each ``bench run`` call.
        extra_args: More arguments for ``bench run``.
        max_trace_chars: Character limit for the agent trace in reflection feedback.
    """

    agent: str
    model: str | None
    jobs_dir: Path
    sandbox: str = "docker"
    concurrency: int = 4
    task_skills: bool = True
    source_repo: str = SKILLSBENCH_REPO
    source_ref: str = SKILLSBENCH_COMMIT
    source_path: str = "tasks"
    bench_executable: str = "bench"
    max_cost_usd: float | None = None
    extra_args: list[str] = field(default_factory=list)
    max_trace_chars: int = 12_000


class SkillsBenchAdapter(GEPAAdapter[SkillsBenchTask, SkillsBenchTrajectory, SkillsBenchOutput]):
    """Run SkillsBench tasks with a candidate ``instruction`` appended to each task prompt."""

    def __init__(self, config: SkillsBenchConfig, runner: Runner = _run_subprocess):
        self.config = config
        self._runner = runner

    def build_command(self, task_ids: Sequence[str], instruction: str, job_name: str) -> list[str]:
        cfg = self.config
        command = [
            cfg.bench_executable,
            "run",
            "--source-repo",
            cfg.source_repo,
            "--source-path",
            cfg.source_path,
            "--source-ref",
            cfg.source_ref,
            "--agent",
            cfg.agent,
            "--sandbox",
            cfg.sandbox,
            "--concurrency",
            str(cfg.concurrency),
            "--jobs-dir",
            str(cfg.jobs_dir),
            "--job-name",
            job_name,
            "--task-skills" if cfg.task_skills else "--no-task-skills",
            "--quiet",
        ]
        if cfg.model:
            command += ["--model", cfg.model]
        if instruction.strip():
            command += ["--extra-instruction", instruction]
        if cfg.max_cost_usd is not None:
            command += ["--max-cost-usd", str(cfg.max_cost_usd)]
        for task_id in task_ids:
            command += ["--include", task_id]
        return command + list(cfg.extra_args)

    def evaluate(
        self,
        batch: list[SkillsBenchTask],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[SkillsBenchTrajectory, SkillsBenchOutput]:
        if set(candidate) != {COMPONENT_NAME}:
            raise ValueError(f"SkillsBench candidates must have exactly one component: {COMPONENT_NAME!r}")
        task_ids = [item["task_id"] for item in batch]
        if not task_ids:
            return EvaluationBatch(outputs=[], scores=[], trajectories=[] if capture_traces else None)

        job_name = f"gepa-{uuid.uuid4().hex[:12]}"
        unique_ids = list(dict.fromkeys(task_ids))
        completed = self._runner(self.build_command(unique_ids, candidate[COMPONENT_NAME], job_name))
        job_dir = Path(self.config.jobs_dir) / job_name
        rollouts = {task_id: self._find_rollout(job_dir, task_id, completed) for task_id in unique_ids}

        outputs: list[SkillsBenchOutput] = []
        scores: list[float] = []
        trajectories: list[SkillsBenchTrajectory] = []
        for task_id in task_ids:
            rollout_dir = rollouts[task_id]
            result = json.loads((rollout_dir / "result.json").read_text())
            reward = (result.get("rewards") or {}).get("reward")
            error = result.get("error") or result.get("verifier_error")
            outputs.append(
                {
                    "task_id": task_id,
                    "reward": reward,
                    "error": None if error is None else str(error),
                    "rollout_dir": str(rollout_dir),
                }
            )
            # BenchFlow's official rule: a trial counts only when it was scored and passed.
            scores.append(float(reward) if reward is not None else 0.0)
            if capture_traces:
                trajectories.append(self._trajectory(task_id, rollout_dir, result, reward, error))
        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
            num_metric_calls=len(task_ids),
        )

    @staticmethod
    def _find_rollout(job_dir: Path, task_id: str, completed: subprocess.CompletedProcess) -> Path:
        matches = sorted(p.parent for p in job_dir.glob(f"{task_id}__*/result.json"))
        if not matches:
            detail = clip_text((completed.stderr or "") + (completed.stdout or ""), 2_000, head_and_tail=True)
            raise SkillsBenchExecutionError(
                f"BenchFlow wrote no result for task {task_id!r} in {job_dir} "
                f"(exit code {completed.returncode}): {detail}"
            )
        # Retries write more rollout folders; the newest one holds the final attempt.
        return max(matches, key=lambda p: (p / "result.json").stat().st_mtime)

    def _trajectory(
        self,
        task_id: str,
        rollout_dir: Path,
        result: Mapping[str, Any],
        reward: float | None,
        error: Any,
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
        }

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[SkillsBenchTrajectory, SkillsBenchOutput],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        if set(components_to_update) != {COMPONENT_NAME}:
            raise ValueError(f"Unknown SkillsBench components: {components_to_update}")
        if eval_batch.trajectories is None:
            raise RuntimeError("SkillsBench reflection requires capture_traces=True")

        records = []
        for trajectory in eval_batch.trajectories:
            records.append(
                {
                    "Inputs": {"task_id": trajectory["task_id"], "task_prompt": trajectory["task_prompt"]},
                    "Generated Outputs": trajectory["agent_trace"],
                    "Feedback": _feedback(trajectory),
                }
            )
        return {COMPONENT_NAME: records}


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
    return "\n".join(lines)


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
