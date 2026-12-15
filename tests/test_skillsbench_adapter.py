import json
import os
import subprocess
from pathlib import Path

import pytest

from gepa.adapters.skillsbench_adapter import (
    SKILLSBENCH_COMMIT,
    SkillsBenchAdapter,
    SkillsBenchConfig,
    SkillsBenchExecutionError,
)


def _value_after(command, flag):
    return [command[i + 1] for i, item in enumerate(command) if item == flag]


def _write_rollout(job_dir: Path, task_id: str, reward, tests=(), error=None, suffix="abc123"):
    rollout = job_dir / f"{task_id}__{suffix}"
    (rollout / "verifier").mkdir(parents=True)
    (rollout / "agent").mkdir()
    result = {
        "task_name": task_id,
        "rewards": None if reward is None else {"reward": reward},
        "error": error,
        "verifier_error": None,
        "n_tool_calls": 7,
        "n_skill_invocations": 2,
    }
    (rollout / "result.json").write_text(json.dumps(result))
    (rollout / "prompts.json").write_text(json.dumps([f"Solve {task_id}."]))
    ctrf = {"results": {"tests": [{"name": name, "status": status, "message": msg} for name, status, msg in tests]}}
    (rollout / "verifier" / "ctrf.json").write_text(json.dumps(ctrf))
    (rollout / "agent" / "acp_trajectory.jsonl").write_text(json.dumps({"type": "tool_call", "tool": "bash"}) + "\n")


class FakeBench:
    def __init__(self, jobs_dir: Path, rollouts):
        self.jobs_dir = jobs_dir
        self.rollouts = rollouts
        self.commands = []

    def __call__(self, command):
        self.commands.append(command)
        job_dir = self.jobs_dir / _value_after(command, "--job-name")[0]
        for task_id in _value_after(command, "--include"):
            if task_id in self.rollouts:
                _write_rollout(job_dir, task_id, **self.rollouts[task_id])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="boom")


def _adapter(tmp_path, rollouts):
    bench = FakeBench(tmp_path, rollouts)
    config = SkillsBenchConfig(agent="claude", model="claude-sonnet-5-5", jobs_dir=tmp_path)
    return SkillsBenchAdapter(config, runner=bench), bench


def test_command_passes_candidate_as_extra_instruction(tmp_path):
    adapter, bench = _adapter(tmp_path, {"a": {"reward": 1.0}, "b": {"reward": 0.0}})
    adapter.evaluate([{"task_id": "a"}, {"task_id": "b"}], {"instruction": "Read the skills first."})

    command = bench.commands[0]
    assert command[:2] == ["bench", "run"]
    assert _value_after(command, "--extra-instruction") == ["Read the skills first."]
    assert _value_after(command, "--include") == ["a", "b"]
    assert _value_after(command, "--source-ref") == [SKILLSBENCH_COMMIT]
    assert _value_after(command, "--sandbox") == ["docker"]
    assert _value_after(command, "--model") == ["claude-sonnet-5-5"]
    assert "--task-skills" in command


def test_empty_instruction_runs_the_unchanged_benchmark(tmp_path):
    adapter, bench = _adapter(tmp_path, {"a": {"reward": 1.0}})
    adapter.evaluate([{"task_id": "a"}], {"instruction": "  "})
    assert "--extra-instruction" not in bench.commands[0]


def test_scores_follow_batch_order_and_unscored_tasks_count_as_zero(tmp_path):
    adapter, _ = _adapter(
        tmp_path,
        {"a": {"reward": 1.0}, "b": {"reward": None, "error": "agent timed out"}},
    )
    result = adapter.evaluate([{"task_id": "b"}, {"task_id": "a"}, {"task_id": "b"}], {"instruction": "x"})

    assert result.scores == [0.0, 1.0, 0.0]
    assert [o["task_id"] for o in result.outputs] == ["b", "a", "b"]
    assert result.outputs[0]["error"] == "agent timed out"
    assert result.trajectories is None
    assert result.num_metric_calls == 3


def test_retried_task_scores_the_newest_attempt(tmp_path):
    def run_with_retry(command):
        job_dir = tmp_path / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=1.0, suffix="final")
        _write_rollout(job_dir, "a", reward=0.0, error="sandbox lost", suffix="retried")
        older = job_dir / "a__retried" / "result.json"
        os.utime(older, (1_000_000, 1_000_000))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    config = SkillsBenchConfig(agent="claude", model="claude-sonnet-5-5", jobs_dir=tmp_path)
    adapter = SkillsBenchAdapter(config, runner=run_with_retry)
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})

    assert result.scores == [1.0]
    assert result.outputs[0]["error"] is None


def test_missing_result_raises_with_bench_output(tmp_path):
    adapter, _ = _adapter(tmp_path, {"a": {"reward": 1.0}})
    with pytest.raises(SkillsBenchExecutionError, match="'missing'.*boom"):
        adapter.evaluate([{"task_id": "a"}, {"task_id": "missing"}], {"instruction": "x"})


def test_candidate_must_have_only_the_instruction_component(tmp_path):
    adapter, _ = _adapter(tmp_path, {})
    with pytest.raises(ValueError, match="instruction"):
        adapter.evaluate([{"task_id": "a"}], {"system_prompt": "x"})


def test_reflective_dataset_reports_failed_tests_and_trace(tmp_path):
    adapter, _ = _adapter(
        tmp_path,
        {
            "a": {
                "reward": 0.0,
                "tests": [
                    ("test_outputs.py::test_file_exists", "passed", ""),
                    ("test_outputs.py::test_values", "failed", "assert 3 == 4"),
                ],
            }
        },
    )
    candidate = {"instruction": "x"}
    result = adapter.evaluate([{"task_id": "a"}], candidate, capture_traces=True)
    dataset = adapter.make_reflective_dataset(candidate, result, ["instruction"])

    (record,) = dataset["instruction"]
    assert record["Inputs"] == {"task_id": "a", "task_prompt": "Solve a."}
    assert "tool_call" in record["Generated Outputs"]
    assert "failed with reward 0.0" in record["Feedback"]
    assert "test_outputs.py::test_values: assert 3 == 4" in record["Feedback"]
    assert "test_file_exists" not in record["Feedback"]
    assert "7 tool calls and 2 skill invocations" in record["Feedback"]


def test_reflective_dataset_requires_traces(tmp_path):
    adapter, _ = _adapter(tmp_path, {"a": {"reward": 1.0}})
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    with pytest.raises(RuntimeError, match="capture_traces"):
        adapter.make_reflective_dataset({"instruction": "x"}, result, ["instruction"])
