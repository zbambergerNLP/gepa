import json
import os
import subprocess
from pathlib import Path

import pytest

from gepa.adapters.skillsbench_adapter import (
    SkillsBenchAdapter,
    SkillsBenchConfig,
)
from gepa.adapters.skillsbench_adapter.skillsbench_adapter import (
    Skill,
    _read_description,
    parse_skill_list,
    render_skill_listing,
)

# Task "a" has skills alpha and beta, "b" has its own alpha and gamma, "c" has no skills.
SKILLS = {
    "a": {"alpha": "Alpha from a.", "beta": '"Beta: quoted, with a colon."'},
    "b": {"alpha": "Alpha from b.", "gamma": "Gamma."},
    "c": {},
}


def _value_after(command, flag):
    return [command[i + 1] for i, item in enumerate(command) if item == flag]


def _make_skillsbench(root: Path) -> str:
    for task_id, skills in SKILLS.items():
        skills_dir = root / "tasks" / task_id / "environment" / "skills"
        skills_dir.mkdir(parents=True)
        for name, description in skills.items():
            (skills_dir / name).mkdir()
            (skills_dir / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\nBody.\n")
        (skills_dir / "README.md").write_text(f"Not a skill, from {task_id}.")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "tasks"], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def skillsbench(tmp_path):
    root = tmp_path / "skillsbench"
    return root, _make_skillsbench(root)


def _write_rollout(job_dir: Path, task_id: str, reward, tests=(), error=None, suffix="abc123", n_tool_calls=7, **extra):
    rollout = job_dir / f"{task_id}__{suffix}"
    (rollout / "verifier").mkdir(parents=True)
    (rollout / "agent").mkdir()
    result = {
        "task_name": task_id,
        "rewards": None if reward is None else {"reward": reward},
        "error": error,
        "verifier_error": None,
        "n_tool_calls": n_tool_calls,
        "n_skill_invocations": 2,
        "started_at": "2026-12-15T10:00:00.000000",
        "finished_at": "2026-12-15T10:00:42.500000",
        **extra,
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
        self.mounted = {}
        self.files = {}
        self.readme = {}

    def __call__(self, command):
        self.commands.append(command)
        job_dir = self.jobs_dir / _value_after(command, "--job-name")[0]
        for skills_dir in _value_after(command, "--skills-dir"):
            for task_id in _value_after(command, "--include"):
                self.mounted[task_id] = {
                    p.parent.name: p.read_text() for p in sorted(Path(skills_dir).glob("*/SKILL.md"))
                }
                self.files[task_id] = sorted(p.name for p in Path(skills_dir).iterdir())
                self.readme[task_id] = (Path(skills_dir) / "README.md").read_text()
        for task_id in _value_after(command, "--include"):
            if task_id in self.rollouts:
                _write_rollout(job_dir, task_id, **self.rollouts[task_id])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="boom")

    def command_for(self, task_id):
        (command,) = [c for c in self.commands if task_id in _value_after(c, "--include")]
        return command


def _adapter(tmp_path, skillsbench, rollouts, **config):
    root, head = skillsbench
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    bench = FakeBench(jobs, rollouts)
    settings = SkillsBenchConfig(
        agent="openhands", model="claude-sonnet-5-5", jobs_dir=jobs, skillsbench_root=root, source_ref=head, **config
    )
    return SkillsBenchAdapter(settings, runner=bench), bench


def test_instruction_only_candidate_keeps_each_task_skills(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {t: {"reward": 1.0} for t in SKILLS})
    adapter.evaluate([{"task_id": t} for t in SKILLS], {"instruction": "Read the skills first."})

    # Each task has its own skill set, so each runs in its own job.
    assert len(bench.commands) == 3
    command = bench.command_for("a")
    assert command[:3] == ["bench", "eval", "run"]
    assert _value_after(command, "--tasks-dir") == [str(skillsbench[0] / "tasks")]
    assert _value_after(command, "--skill-mode") == ["with-skill"]
    assert _value_after(command, "--sandbox") == ["docker"]
    assert _value_after(command, "--model") == ["claude-sonnet-5-5"]
    (extra,) = _value_after(command, "--extra-instruction")
    assert extra.startswith("Read the skills first.\n\n## Skills\n")
    assert "- alpha: Alpha from a. (/skills/alpha/SKILL.md)" in extra
    assert "- beta: Beta: quoted, with a colon. (/skills/beta/SKILL.md)" in extra
    assert bench.mounted["a"] == {"alpha": bench.mounted["a"]["alpha"], "beta": bench.mounted["a"]["beta"]}
    assert "Alpha from b." in bench.mounted["b"]["alpha"]
    # Like BenchFlow's own with-skill mode, files next to the skills are mounted too.
    assert bench.files["a"] == ["README.md", "alpha", "beta"]
    assert bench.readme["a"] == "Not a skill, from a."

    no_skills = bench.command_for("c")
    assert _value_after(no_skills, "--skill-mode") == ["no-skill"]
    assert "--skills-dir" not in no_skills
    assert _value_after(no_skills, "--extra-instruction") == ["Read the skills first."]


def test_skill_order_unknown_names_and_task_copy_resolution(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {"a": {"reward": 1.0}, "b": {"reward": 0.0}})
    candidate = {"instruction": "", "skills": "# best first\n- gamma\n\nnope  because\nalpha\ngamma\n"}
    result = adapter.evaluate([{"task_id": "a"}, {"task_id": "b"}], candidate)

    # Task "a" gets gamma from "b" and its own alpha; "b" gets its own copies.
    assert [o["skills"] for o in result.outputs] == [["gamma (from b)", "alpha"], ["gamma", "alpha"]]
    assert [o["unknown_skills"] for o in result.outputs] == [["nope"], ["nope"]]
    assert len(bench.commands) == 2
    assert "Alpha from a." in bench.mounted["a"]["alpha"]
    assert "Alpha from b." in bench.mounted["b"]["alpha"]
    (extra,) = _value_after(bench.command_for("a"), "--extra-instruction")
    assert extra.index("- gamma") < extra.index("- alpha")
    # Both source tasks have a README.md; the first source in skill order wins.
    assert bench.readme["a"] == "Not a skill, from b."


def test_task_without_its_own_copy_gets_the_first_task_copy(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {"c": {"reward": 1.0}})
    result = adapter.evaluate([{"task_id": "c"}], {"instruction": "", "skills": "alpha"})

    assert "Alpha from a." in bench.mounted["c"]["alpha"]
    assert result.outputs[0]["skills"] == ["alpha (from a)"]


def test_copied_skills_are_removed_after_the_run(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {"a": {"reward": 1.0}})
    adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    (skills_dir,) = _value_after(bench.commands[0], "--skills-dir")
    assert bench.mounted["a"]
    assert not Path(skills_dir).exists()

    # The copy is also removed when BenchFlow writes no result.
    result = adapter.evaluate([{"task_id": "b"}], {"instruction": "x"})
    assert result.scores == [0.0]
    assert list((tmp_path / "jobs").glob("*.skills")) == []


def test_tasks_with_the_same_skills_share_one_job(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {t: {"reward": 1.0} for t in SKILLS})
    adapter.evaluate([{"task_id": t} for t in SKILLS], {"instruction": "x", "skills": "gamma"})

    (command,) = bench.commands
    assert _value_after(command, "--include") == ["a", "b", "c"]
    assert _value_after(command, "--concurrency") == ["3"]


def test_empty_skill_list_runs_without_skills(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {"a": {"reward": 1.0}})
    adapter.evaluate([{"task_id": "a"}], {"instruction": "  ", "skills": ""})

    (command,) = bench.commands
    assert _value_after(command, "--skill-mode") == ["no-skill"]
    assert "--extra-instruction" not in command


def test_parse_skill_list():
    assert parse_skill_list("- a\n* b: why\n#c\n\n  @task\na\n") == ["a", "b", "@task", "a"]
    text = "1. `c` first\n2) **d**: reason\n+ 'e'\n10. \"f\",\n-g\n- **\n"
    assert parse_skill_list(text) == ["c", "d", "e", "f", "g"]


def test_listing_respects_description_and_total_budgets():
    skills = [Skill("one", "x" * 50, Path()), Skill("two", "short", Path()), Skill("three", "", Path())]
    listing = render_skill_listing(skills, budget_chars=10_000, description_chars=10)
    assert "- one: xxxxxxx... (/skills/one/SKILL.md)" in listing
    assert "- three (/skills/three/SKILL.md)" in listing
    # A cut shorter than the ellipsis never gives a longer description.
    assert "- one: x (/skills/one/SKILL.md)" in render_skill_listing(skills[:1], 10_000, 1)
    assert "- one (/skills/one/SKILL.md)" in render_skill_listing(skills[:1], 10_000, 0)

    # Every budget gives a listing within the budget, with the skills in order.
    header = len(render_skill_listing(skills[:1], 10_000, 10).rsplit("\n", 1)[0])
    for budget in range(header + 60, len(listing) + 2):
        tight = render_skill_listing(skills, budget_chars=budget, description_chars=10)
        assert len(tight) <= budget
        shown = [line.split()[1].rstrip(":") for line in tight.splitlines()[2:] if "/skills/" in line]
        assert shown == ["one", "two", "three"][: len(shown)]
        assert ("more skill(s) are not listed" in tight) == (len(shown) < 3)

    # A description goes first, then the whole line, and a note counts the skills that are left.
    listings = [render_skill_listing(skills, budget, 10) for budget in range(header, len(listing) + 2)]
    note = "- 2 more skill(s) are not listed. List /skills to see them."
    assert any("- one: xxxxxxx..." in text and note in text for text in listings)
    assert any("- one (/skills/one/SKILL.md)" in text and note in text for text in listings)
    assert render_skill_listing([], 100, 10) == ""


@pytest.mark.parametrize(
    ("frontmatter", "expected"),
    [
        ("description: Plain text.", "Plain text."),
        ("description: >\n  Folded text\n  on two lines.\nname: x", "Folded text on two lines."),
        ("description: |-\n  Literal text.\n\n  Second part.", "Literal text. Second part."),
        ("description: Plain text\n  that continues.\nlicense: MIT", "Plain text that continues."),
        ("description: 'It''s quoted.'", "It's quoted."),
        ('description: "Double\n  quoted."\nname: x', "Double quoted."),
        ("description: 'Single\n  quoted.'", "Single quoted."),
        ("name: x", ""),
    ],
)
def test_read_description(tmp_path, frontmatter, expected):
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(f"---\n{frontmatter}\n---\ndescription: not frontmatter\n")
    assert _read_description(skill_md) == expected


def test_checkout_must_match_the_pinned_commit(tmp_path, skillsbench):
    root, _ = skillsbench
    config = SkillsBenchConfig(
        agent="oracle", model=None, jobs_dir=tmp_path, skillsbench_root=root, source_ref="0" * 40
    )
    with pytest.raises(ValueError, match="not 0000"):
        SkillsBenchAdapter(config)


def test_scores_follow_batch_order_and_unscored_tasks_count_as_zero(tmp_path, skillsbench):
    adapter, _ = _adapter(
        tmp_path, skillsbench, {"a": {"reward": 1.0}, "b": {"reward": None, "error": "agent timed out"}}
    )
    result = adapter.evaluate([{"task_id": "b"}, {"task_id": "a"}, {"task_id": "b"}], {"instruction": "x"})

    assert result.scores == [0.0, 1.0, 0.0]
    assert [o["task_id"] for o in result.outputs] == ["b", "a", "b"]
    assert result.outputs[0]["error"] == "agent timed out"
    assert result.outputs[0]["elapsed_seconds"] == 42.5
    assert result.trajectories is None
    # The repeated task runs once, so it uses the budget once.
    assert result.num_metric_calls == 2


def test_retried_task_scores_the_newest_attempt(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})

    def run_with_retry(command):
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=1.0, suffix="final")
        _write_rollout(job_dir, "a", reward=0.0, error="sandbox lost", suffix="retried")
        older = job_dir / "a__retried" / "result.json"
        os.utime(older, (1_000_000, 1_000_000))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = run_with_retry
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})

    assert result.scores == [1.0]
    assert result.outputs[0]["error"] is None


def test_missing_result_is_retried_then_scored_zero_with_bench_output(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {"a": {"reward": 1.0}})
    candidate = {"instruction": "x", "skills": "gamma"}
    result = adapter.evaluate([{"task_id": "a"}, {"task_id": "b"}], candidate, capture_traces=True)

    # Both tasks share one job; only "b" runs again, in a job of its own.
    assert [_value_after(c, "--include") for c in bench.commands] == [["a", "b"], ["b"]]
    (first,) = _value_after(bench.commands[0], "--job-name")
    assert _value_after(bench.commands[1], "--job-name") == [f"{first}-retry1"]
    assert _value_after(bench.commands[1], "--concurrency") == ["1"]
    assert result.scores == [1.0, 0.0]
    assert result.num_metric_calls == 2
    missing = result.outputs[1]
    assert missing["reward"] is None and missing["rollout_dir"] == ""
    assert missing["error"] is not None and "'b'" in missing["error"] and "boom" in missing["error"]
    assert result.trajectories is not None
    assert result.trajectories[1]["error"] == missing["error"]
    dataset = adapter.make_reflective_dataset(candidate, result, ["instruction"])
    assert "boom" in dataset["instruction"][1]["Feedback"]


def test_retry_that_writes_a_result_is_scored(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})
    calls = []

    def flaky(command):
        calls.append(command)
        if len(calls) == 2:
            job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
            _write_rollout(job_dir, "a", reward=1.0)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="docker info timed out")

    adapter._runner = flaky
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(calls) == 2
    assert result.scores == [1.0]
    assert result.outputs[0]["error"] is None


def test_sandbox_failure_before_the_agent_is_retried(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})
    calls = []

    def build_fails_once(command):
        calls.append(command)
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        if len(calls) == 1:
            error = "RuntimeError: Docker compose command failed"
            _write_rollout(job_dir, "a", reward=None, error=error, n_tool_calls=0, error_category="other")
        else:
            _write_rollout(job_dir, "a", reward=1.0)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = build_fails_once
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(calls) == 2
    assert result.scores == [1.0]


def test_sandbox_failure_that_repeats_scores_zero_with_its_error(tmp_path, skillsbench):
    error = "ExecTimeoutError: Command timed out after 10 seconds"
    rollouts = {"a": {"reward": None, "error": error, "n_tool_calls": 0, "error_category": "infra_failure"}}
    adapter, bench = _adapter(tmp_path, skillsbench, rollouts)
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(bench.commands) == 2
    assert result.scores == [0.0]
    assert result.outputs[0]["rollout_dir"] == ""
    assert "could not start task 'a'" in result.outputs[0]["error"]
    assert "infra_failure" in result.outputs[0]["error"] and error in result.outputs[0]["error"]


@pytest.mark.parametrize(
    "rollout",
    [
        # The agent worked, then the run failed: a retry would give it a second chance.
        {"reward": None, "error": "Process closed stdout (rc=137)", "n_tool_calls": 17},
        # The model answered without a tool call.
        {"reward": None, "error": "verifier crashed", "n_tool_calls": 0, "agent_result": {"n_input_tokens": 900}},
        {"reward": None, "error": "verifier crashed", "n_tool_calls": 0, "n_input_tokens": 900},
        {"reward": None, "error": "verifier crashed", "n_tool_calls": 0, "n_cache_read_tokens": 900},
        {"reward": None, "error": "verifier crashed", "n_tool_calls": 0, "agent_outcome": {"last_http_status": 200}},
        # The verifier ran or the agent was set up, for example a scripted agent (oracle, nop) with no tokens.
        {"reward": None, "n_tool_calls": 0, "verifier_error": "VerifierTimeoutError: verifier timed out"},
        {"reward": None, "n_tool_calls": 0, "verifier_status": "error"},
        {"reward": None, "n_tool_calls": 0, "timing": {"agent_setup": 3.0}},
        {"reward": None, "n_tool_calls": 0, "timing": {"agent_execution": 1.0}},
        # A scored trial is final, even with no tool calls.
        {"reward": 0.0, "n_tool_calls": 0},
    ],
)
def test_trial_after_the_agent_started_is_not_retried(tmp_path, skillsbench, rollout):
    adapter, bench = _adapter(tmp_path, skillsbench, {"a": rollout})
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(bench.commands) == 1
    assert result.outputs[0]["rollout_dir"] != ""


def test_startup_failure_after_an_attempt_where_the_agent_worked_is_not_retried(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})
    calls = []

    def oom_then_startup_failure(command):
        calls.append(command)
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(
            job_dir, "a", reward=None, error="rc=137", suffix="worked", transport_error_info={"oom_kills": 1}
        )
        os.utime(job_dir / "a__worked" / "result.json", (1_000_000, 1_000_000))
        _write_rollout(job_dir, "a", reward=None, error="ACP initialize timed out", n_tool_calls=0, suffix="late")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = oom_then_startup_failure
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    # BenchFlow's own retry already gave the agent its attempt, so the adapter does not run the task again.
    assert len(calls) == 1
    assert result.scores == [0.0]
    # The later start failure does not hide the attempt where the agent worked.
    assert result.outputs[0]["rollout_dir"].endswith("a__worked")
    assert "ran out of memory" in result.outputs[0]["error"]


def test_rewarded_attempt_that_benchflow_retried_scores_zero(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})

    def idle_then_startup_failure(command):
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=1.0, error="agent went idle", suffix="retried")
        os.utime(job_dir / "a__retried" / "result.json", (1_000_000, 1_000_000))
        _write_rollout(job_dir, "a", reward=None, error="ExecTimeoutError", n_tool_calls=0, suffix="final")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = idle_then_startup_failure
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    # BenchFlow's final attempt has no reward, so the task scores 0.0, but reflection sees the agent's work.
    assert result.scores == [0.0]
    assert result.outputs[0]["reward"] is None
    assert result.outputs[0]["rollout_dir"].endswith("a__retried")
    assert result.outputs[0]["error"].startswith("agent went idle\nBenchFlow retried this attempt")


def test_job_that_always_stops_after_a_retried_attempt_keeps_benchflow_output(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})

    def always_killed(command):
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="retried")
        (job_dir / "a__retried" / "attempt-decision.json").write_text(json.dumps({"decision": "retried"}))
        return subprocess.CompletedProcess(command, 137, stdout="", stderr="bench: killed by host OOM")

    adapter._runner = always_killed
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert result.scores == [0.0]
    assert "stopped before it kept an attempt" in result.outputs[0]["error"]
    assert "killed by host OOM" in result.outputs[0]["error"]


def test_job_that_stopped_after_a_retried_attempt_is_run_again(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})
    calls = []

    def retried_then_killed_then_scored(command):
        calls.append(command)
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        if len(calls) == 1:
            _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="retried")
            (job_dir / "a__retried" / "attempt-decision.json").write_text(json.dumps({"decision": "retried"}))
            (job_dir / "a__killed").mkdir()  # BenchFlow stopped before this attempt wrote result.json.
        else:
            _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="second")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = retried_then_killed_then_scored
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    # BenchFlow kept no attempt, so the task runs again instead of scoring 0.0.
    assert len(calls) == 2
    assert result.scores == [1.0]
    assert result.outputs[0]["rollout_dir"].endswith("a__second")


def test_retried_attempt_then_scored_final_attempt_keeps_the_final_reward(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})
    calls = []

    def retried_then_final(command):
        calls.append(command)
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=0.0, error="agent went idle", suffix="retried")
        (job_dir / "a__retried" / "attempt-decision.json").write_text(json.dumps({"decision": "retried"}))
        os.utime(job_dir / "a__retried" / "result.json", (1_000_000, 1_000_000))
        _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="final")
        (job_dir / "a__final" / "attempt-decision.json").write_text(json.dumps({"decision": "final"}))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = retried_then_final
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(calls) == 1
    assert result.scores == [1.0]
    assert result.outputs[0]["rollout_dir"].endswith("a__final")
    assert result.outputs[0]["error"] is None


def test_decision_record_marks_a_rewarded_attempt_retried_even_when_it_is_newer(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})

    def worked_then_startup_failure(command):
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=None, error="ACP initialize timed out", suffix="final", n_tool_calls=0)
        (job_dir / "a__final" / "attempt-decision.json").write_text(json.dumps({"decision": "final"}))
        os.utime(job_dir / "a__final" / "result.json", (1_000_000, 1_000_000))
        # The retried attempt has the newer mtime, so only the decision record shows that it does not count.
        _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="worked")
        (job_dir / "a__worked" / "attempt-decision.json").write_text(json.dumps({"decision": "retried"}))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = worked_then_startup_failure
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert result.scores == [0.0]
    assert result.outputs[0]["rollout_dir"].endswith("a__worked")
    assert "BenchFlow retried this attempt" in result.outputs[0]["error"]


def test_final_attempt_keeps_its_reward_when_a_retried_attempt_is_newer(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})

    def final_older_than_retried(command):
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="final")
        (job_dir / "a__final" / "attempt-decision.json").write_text(json.dumps({"decision": "final"}))
        os.utime(job_dir / "a__final" / "result.json", (1_000_000, 1_000_000))
        _write_rollout(job_dir, "a", reward=0.0, error="agent went idle", suffix="retried")
        (job_dir / "a__retried" / "attempt-decision.json").write_text(json.dumps({"decision": "retried"}))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = final_older_than_retried
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert result.scores == [1.0]
    assert result.outputs[0]["rollout_dir"].endswith("a__final")


def test_attempt_that_benchflow_marked_final_keeps_its_reward(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})

    def final_attempt(command):
        job_dir = adapter.config.jobs_dir / _value_after(command, "--job-name")[0]
        _write_rollout(job_dir, "a", reward=1.0, error=None, suffix="final")
        (job_dir / "a__final" / "attempt-decision.json").write_text(json.dumps({"decision": "final"}))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    adapter._runner = final_attempt
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert result.scores == [1.0]
    assert result.outputs[0]["error"] is None


def test_long_startup_error_is_clipped(tmp_path, skillsbench):
    log = "build step\n" * 20_000
    adapter, _ = _adapter(tmp_path, skillsbench, {"a": {"reward": None, "error": log, "n_tool_calls": 0}})
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(result.outputs[0]["error"]) < 3_000


def test_startup_failure_without_an_error_says_so(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {"a": {"reward": None, "n_tool_calls": 0}})
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert result.outputs[0]["error"].endswith("(no category): no error recorded")


def test_out_of_memory_kill_is_named_in_the_error(tmp_path, skillsbench):
    rollout = {
        "reward": None,
        "error": "Process closed stdout (rc=137)",
        "transport_error_info": {"oom_kills": 1},
    }
    adapter, _ = _adapter(
        tmp_path, skillsbench, {"a": rollout, "b": {"reward": 0.0, "transport_error_info": {"oom_kills": 2}}}
    )
    result = adapter.evaluate([{"task_id": "a"}, {"task_id": "b"}], {"instruction": "x"}, capture_traces=True)
    note = "The sandbox ran out of memory: the kernel killed a process at the task's memory limit."
    assert result.outputs[0]["error"] == f"Process closed stdout (rc=137)\n{note}"
    assert result.outputs[1]["error"] == note
    assert result.trajectories is not None and result.trajectories[0]["error"] == result.outputs[0]["error"]


def test_no_retries_when_disabled(tmp_path, skillsbench):
    adapter, bench = _adapter(tmp_path, skillsbench, {}, missing_result_retries=0)
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    assert len(bench.commands) == 1
    assert result.scores == [0.0]


def test_unknown_task_and_components_are_rejected(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {})
    with pytest.raises(ValueError, match="instruction"):
        adapter.evaluate([{"task_id": "a"}], {"system_prompt": "x"})
    with pytest.raises(ValueError, match="Unknown SkillsBench task"):
        adapter.evaluate([{"task_id": "zzz"}], {"instruction": "x"})


def test_reflective_dataset_reports_failed_tests_trace_and_skills(tmp_path, skillsbench):
    adapter, _ = _adapter(
        tmp_path,
        skillsbench,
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
    candidate = {"instruction": "x", "skills": "@task\nnope"}
    result = adapter.evaluate([{"task_id": "a"}], candidate, capture_traces=True)
    dataset = adapter.make_reflective_dataset(candidate, result, ["instruction", "skills"])

    (record,) = dataset["instruction"]
    assert record["Inputs"] == {"task_id": "a", "task_prompt": "Solve a.", "skills_listed": ["alpha", "beta"]}
    assert "tool_call" in record["Generated Outputs"]
    feedback = record["Feedback"]
    assert "failed with reward 0.0" in feedback
    assert "test_outputs.py::test_values: assert 3 == 4" in feedback
    assert "test_file_exists" not in feedback
    assert "7 tool calls and 2 skill invocations" in feedback
    assert "Skills listed, in order: alpha, beta." in feedback
    assert "match no skill and were ignored: nope." in feedback

    (skills_record,) = dataset["skills"]
    assert skills_record["Inputs"]["task_skills"] == ["alpha", "beta"]
    assert skills_record["Inputs"]["library_skills"] == "alpha (from a), beta, gamma"


def test_reflective_dataset_requires_traces(tmp_path, skillsbench):
    adapter, _ = _adapter(tmp_path, skillsbench, {"a": {"reward": 1.0}})
    result = adapter.evaluate([{"task_id": "a"}], {"instruction": "x"})
    with pytest.raises(RuntimeError, match="capture_traces"):
        adapter.make_reflective_dataset({"instruction": "x"}, result, ["instruction"])
