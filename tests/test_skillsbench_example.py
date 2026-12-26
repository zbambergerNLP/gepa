import importlib
import json
import os
import random
from dataclasses import replace
from pathlib import Path

import pytest

from examples.common import benchmark_runner
from examples.common.benchmark_runner import build_parser, resolve_models, validate_definition
from examples.common.experiment_models import (
    DEEPSEEK_V4_1_FLASH_1214_MODEL,
    DEEPSEEK_V4_1_FLASH_MODEL,
    QWEN3_8_27B_MODEL,
)
from examples.common.react_v2 import build_react_v2_strategy
from examples.skillsbench import main as skillsbench
from gepa.adapters.skillsbench_adapter import SkillsBenchAdapter
from gepa.core.adapter import EvaluationBatch
from gepa.strategies.forest_constants import BROAD_EDIT_TOOL_SET
from tests.test_skillsbench_adapter import FakeBench, _make_skillsbench, _value_after

BENCH_1214_MODEL = "openai/deepseek-ai/DeepSeek-V4.1-Flash-1214"
AGENT_ENV_1214 = {"LLM_BASE_URL": "https://api.deepinfra.com/v1/openai", "LLM_REASONING_EFFORT": "high"}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    # BenchFlow sends the agent requests to DeepInfra with OPENAI_API_KEY, so both hold the same test key.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BENCHFLOW_DOTENV_PATH", raising=False)
    # setenv first, so the teardown removes what build_benchmark adds.
    monkeypatch.setenv("BENCHFLOW_RESTRICTED_WEB_MODELS", "")
    monkeypatch.delenv("BENCHFLOW_RESTRICTED_WEB_MODELS")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-deepinfra-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-deepinfra-key")
    root = tmp_path / "skillsbench"
    head = _make_skillsbench(root)
    for task_id in "abcde":
        (root / "tasks" / task_id).mkdir(exist_ok=True)
        (root / "tasks" / task_id / "task.md").write_text(f"Task {task_id}.")
    # A folder with no task.md is not a task.
    (root / "tasks" / "notes" / "environment").mkdir(parents=True)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    bench = FakeBench(jobs, {t: {"reward": 1.0 if t != "b" else 0.0} for t in "abcde"})
    monkeypatch.setattr(
        skillsbench,
        "SkillsBenchAdapter",
        lambda config: SkillsBenchAdapter(replace(config, source_ref=head), runner=bench),
    )

    argv = [
        "--run-dir",
        str(tmp_path / "run"),
        "--skillsbench-root",
        str(root),
        "--jobs-dir",
        str(jobs),
        "--allow-api-calls",
    ]

    def build(*extra):
        args = build_parser("skillsbench", skillsbench.add_arguments).parse_args([*argv, *extra])
        return skillsbench.build_benchmark(args, resolve_models(args))

    build.argv = argv
    return build, bench


def test_split_is_fixed_disjoint_and_complete():
    ids = [f"task-{i}" for i in range(87)]
    splits = skillsbench.split_tasks(ids)
    assert [len(splits[s]) for s in ("train", "val", "test")] == [52, 17, 18]
    assert sorted(t for s in splits.values() for t in s) == sorted(ids)
    assert skillsbench.split_tasks(list(reversed(ids))) == splits


def test_definition_edits_only_the_instruction_and_has_only_real_tasks(harness):
    build, _ = harness
    definition = build()
    validate_definition(definition)
    assert set(definition.seed_candidate) == {"instruction"}
    assert definition.component_kinds == {"instruction": "system_prompt"}
    assert definition.runtime["fixed_skill_list"] == "@task"
    records = definition.trainset + definition.valset + definition.testset
    assert sorted(r["task_id"] for r in records) == list("abcde")
    assert definition.source["splits"] == skillsbench.split_tasks(list("abcde"))


def test_excluded_tasks_leave_their_split_and_the_rest_keep_theirs(harness, monkeypatch):
    build, _ = harness
    monkeypatch.setattr(skillsbench, "EXCLUDED_TASKS", {"b": "broken image", "z": "not in the checkout"})
    definition = build()
    full = skillsbench.split_tasks(list("abcde"))
    assert definition.source["splits"] == {split: [t for t in ids if t != "b"] for split, ids in full.items()}
    records = definition.trainset + definition.valset + definition.testset
    assert sorted(r["task_id"] for r in records) == list("acde")
    # Only the exclusions that touch this checkout go into the run contract.
    assert definition.source["excluded_tasks"] == {"b": "broken image"}


def test_shipped_exclusions_name_real_reasons():
    assert skillsbench.EXCLUDED_TASKS
    assert all(isinstance(reason, str) and reason for reason in skillsbench.EXCLUDED_TASKS.values())


def test_deepinfra_agent_may_run_restricted_web_tasks(harness, monkeypatch):
    build, _ = harness
    definition = build()
    assert definition.runtime["restricted_web_model"] == BENCH_1214_MODEL
    assert os.environ["BENCHFLOW_RESTRICTED_WEB_MODELS"] == BENCH_1214_MODEL
    # A second build and an operator's own entries keep one copy of each model.
    monkeypatch.setenv("BENCHFLOW_RESTRICTED_WEB_MODELS", "openai/other," + BENCH_1214_MODEL)
    build()
    assert os.environ["BENCHFLOW_RESTRICTED_WEB_MODELS"] == "openai/other," + BENCH_1214_MODEL
    monkeypatch.setenv("BENCHFLOW_RESTRICTED_WEB_MODELS", "openai/other")
    build()
    assert os.environ["BENCHFLOW_RESTRICTED_WEB_MODELS"] == "openai/other," + BENCH_1214_MODEL
    # BenchFlow also accepts whitespace between names, so a spaced list keeps one copy too.
    monkeypatch.setenv("BENCHFLOW_RESTRICTED_WEB_MODELS", "openai/other " + BENCH_1214_MODEL)
    build()
    assert os.environ["BENCHFLOW_RESTRICTED_WEB_MODELS"] == "openai/other " + BENCH_1214_MODEL


@pytest.mark.parametrize(
    "extra",
    [("--model", QWEN3_8_27B_MODEL, "--reflection-model", QWEN3_8_27B_MODEL), ("--agent", "oracle")],
)
def test_other_agents_get_no_restricted_web_override(harness, extra):
    build, _ = harness
    definition = build(*extra)
    assert definition.runtime["restricted_web_model"] is None
    assert "BENCHFLOW_RESTRICTED_WEB_MODELS" not in os.environ


def test_default_agent_and_proposer_use_deepseek_1214(harness):
    build, bench = harness
    args = build_parser("skillsbench", skillsbench.add_arguments).parse_args(["--allow-api-calls"])
    models = resolve_models(args)
    assert models.solver_model == models.proposer_model == DEEPSEEK_V4_1_FLASH_1214_MODEL
    assert models.proposer_api_base is None
    template_kwargs = models.proposer_kwargs["extra_body"]["chat_template_kwargs"]
    assert template_kwargs == {"thinking": True, "reasoning_effort": 75}
    definition = build()
    assert definition.runtime["agent_model"] == DEEPSEEK_V4_1_FLASH_1214_MODEL
    record = (definition.trainset + definition.valset + definition.testset)[0]
    definition.adapter.evaluate([record], definition.seed_candidate)
    # BenchFlow has no deepinfra provider: the agent uses DeepInfra's OpenAI-compatible API.
    assert _value_after(bench.commands[0], "--model") == [BENCH_1214_MODEL]
    assert not any(arg.startswith("deepinfra/") for arg in bench.commands[0])
    assert definition.runtime["bench_model"] == BENCH_1214_MODEL
    # OpenHands has no BenchFlow effort option; it reads its own LLM_REASONING_EFFORT setting.
    assert sorted(_value_after(bench.commands[0], "--agent-env")) == [
        "LLM_BASE_URL=https://api.deepinfra.com/v1/openai",
        "LLM_REASONING_EFFORT=high",
    ]
    assert definition.runtime["agent_env"] == AGENT_ENV_1214


def test_agent_reasoning_effort_reaches_openhands(harness):
    build, bench = harness
    definition = build("--agent-reasoning-effort", "none")
    record = (definition.trainset + definition.valset + definition.testset)[0]
    definition.adapter.evaluate([record], definition.seed_candidate)
    assert "LLM_REASONING_EFFORT=none" in _value_after(bench.commands[0], "--agent-env")
    assert definition.runtime["agent_env"] == {**AGENT_ENV_1214, "LLM_REASONING_EFFORT": "none"}


def test_explicit_default_reasoning_effort_keeps_the_run_identity(harness):
    build, _ = harness
    assert build("--agent-reasoning-effort", "high").runtime["agent_env"] == AGENT_ENV_1214


@pytest.mark.parametrize(
    "extra",
    [
        ("--agent", "oracle"),
        ("--agent", "nop"),
        ("--model", QWEN3_8_27B_MODEL, "--reflection-model", DEEPSEEK_V4_1_FLASH_MODEL),
    ],
)
def test_agent_reasoning_effort_is_refused_where_it_would_not_be_sent(harness, extra):
    build, _ = harness
    with pytest.raises(ValueError, match="--agent-reasoning-effort applies only"):
        build(*extra, "--agent-reasoning-effort", "none")


def test_agent_reasoning_effort_rejects_unknown_levels():
    with pytest.raises(SystemExit):
        build_parser("skillsbench", skillsbench.add_arguments).parse_args(["--agent-reasoning-effort", "minimal"])


def test_other_agent_models_get_no_agent_env(harness):
    build, bench = harness
    definition = build("--model", QWEN3_8_27B_MODEL, "--reflection-model", DEEPSEEK_V4_1_FLASH_MODEL)
    assert definition.runtime["agent_env"] == {}
    assert definition.runtime["bench_model"] == QWEN3_8_27B_MODEL
    record = (definition.trainset + definition.valset + definition.testset)[0]
    definition.adapter.evaluate([record], definition.seed_candidate)
    assert "--agent-env" not in bench.commands[0]


def test_run_contract_records_only_what_the_agent_gets(harness, monkeypatch):
    build, _ = harness
    definition = build()
    seen = {}

    def capture(args, definition, models, identity, conditions):
        seen.update(identity=identity, models=models)
        return 0

    monkeypatch.setattr(benchmark_runner, "_execute_stages", capture)
    assert skillsbench.main(build.argv) == 0
    solver = seen["identity"]["solver"]
    assert solver["model"] == DEEPSEEK_V4_1_FLASH_1214_MODEL
    # No temperature, top_p, seed or chat-template settings reach the OpenHands agent.
    assert solver["kwargs"] == {}
    assert seen["identity"]["runtime"]["agent_env"] == AGENT_ENV_1214
    assert seen["identity"]["runtime"]["bench_model"] == BENCH_1214_MODEL
    assert "provider defaults" in seen["identity"]["runtime"]["agent_sampling"]
    # The proposer still gets the full settings, including the seed it now sends.
    proposer = seen["models"].proposer_kwargs
    assert proposer["seed"] == 0 and proposer["allowed_openai_params"] == ["seed"]
    assert proposer["temperature"] == 1.0 and proposer["top_p"] == 0.95
    assert definition.runtime["agent_env"] == seen["identity"]["runtime"]["agent_env"]


def _capture_stages(monkeypatch):
    seen = {}

    def capture(args, definition, models, identity, conditions):
        seen.update(identity=identity, models=models)
        return 0

    monkeypatch.setattr(benchmark_runner, "_execute_stages", capture)
    return seen


def test_hosted_default_needs_allow_api_calls(harness, monkeypatch):
    build, bench = harness
    seen = _capture_stages(monkeypatch)
    argv = [arg for arg in build.argv if arg != "--allow-api-calls"]
    for mode in ("optimize", "baseline"):
        with pytest.raises(ValueError, match="requires --allow-api-calls"):
            skillsbench.main([*argv, "--mode", mode])
    # The proposer of an oracle optimization run still calls the hosted model.
    with pytest.raises(ValueError, match="requires --allow-api-calls"):
        skillsbench.main([*argv, "--agent", "oracle"])
    assert not seen and not bench.commands


@pytest.mark.parametrize("agent", ["oracle", "nop"])
def test_oracle_baseline_runs_without_allow_api_calls(harness, monkeypatch, agent):
    build, _ = harness
    seen = _capture_stages(monkeypatch)
    argv = [arg for arg in build.argv if arg != "--allow-api-calls"]
    assert skillsbench.main([*argv, "--agent", agent, "--mode", "baseline"]) == 0
    assert seen["identity"]["runtime"]["agent_model"] is None


@pytest.mark.parametrize("benchmark", ["hotpotqa", "skillsbench"])
def test_shared_runner_gates_hosted_models_and_registers_their_price(benchmark, tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr(benchmark_runner, "register_hosted_model_prices", lambda: registered.append(True))
    add_arguments = importlib.import_module(f"examples.{benchmark}.main").add_arguments
    parser = build_parser(benchmark, add_arguments)
    hosted = ["--run-dir", str(tmp_path), "--model", DEEPSEEK_V4_1_FLASH_1214_MODEL]
    hosted += ["--reflection-model", DEEPSEEK_V4_1_FLASH_1214_MODEL]
    with pytest.raises(ValueError, match="requires --allow-api-calls"):
        resolve_models(parser.parse_args(hosted))
    assert resolve_models(parser.parse_args([*hosted, "--allow-api-calls"])).proposer_model == (
        DEEPSEEK_V4_1_FLASH_1214_MODEL
    )
    assert registered == [True]
    # Local vLLM models need no flag and register no price.
    local = ["--run-dir", str(tmp_path), "--model", QWEN3_8_27B_MODEL, "--reflection-model", DEEPSEEK_V4_1_FLASH_MODEL]
    assert resolve_models(parser.parse_args(local)).solver_model == QWEN3_8_27B_MODEL
    assert registered == [True]


@pytest.mark.parametrize("benchmark", ["hotpotqa", "appworld", "taubench", "terminalbench", "obliqbench"])
def test_other_benchmarks_keep_the_qwen_and_old_deepseek_defaults(benchmark):
    add_arguments = importlib.import_module(f"examples.{benchmark}.main").add_arguments
    args = build_parser(benchmark, add_arguments).parse_args([])
    assert (args.model, args.reflection_model) == (QWEN3_8_27B_MODEL, DEEPSEEK_V4_1_FLASH_MODEL)
    assert args.early_stopping_patience is None


def test_skillsbench_turns_early_stopping_on_by_default():
    args = build_parser("skillsbench", skillsbench.add_arguments).parse_args([])
    assert args.early_stopping_patience == 10


def test_api_profile_accepts_the_skillsbench_default_pair(tmp_path, monkeypatch):
    def reached_profile(path):
        raise RuntimeError("profile reached")

    monkeypatch.setattr(benchmark_runner, "load_profile", reached_profile)
    parser = build_parser("skillsbench", skillsbench.add_arguments)
    args = parser.parse_args(["--api-profile", str(tmp_path / "p.json"), "--allow-api-calls"])
    with pytest.raises(RuntimeError, match="profile reached"):
        resolve_models(args)
    args = parser.parse_args(
        ["--api-profile", str(tmp_path / "p.json"), "--allow-api-calls", "--model", QWEN3_8_27B_MODEL]
    )
    with pytest.raises(ValueError, match="API profile owns model"):
        resolve_models(args)


@pytest.mark.parametrize("agent", ["oracle", "nop"])
def test_oracle_agent_sends_no_model(harness, agent):
    build, bench = harness
    definition = build("--agent", agent)
    assert definition.runtime["agent_model"] is None
    adapter = definition.adapter
    record = (definition.trainset + definition.valset + definition.testset)[0]
    adapter.evaluate([record], definition.seed_candidate)
    assert "--model" not in bench.commands[0]
    assert _value_after(bench.commands[0], "--agent") == [agent]
    assert definition.runtime["agent_env"] == {}


def test_wrapper_checks_split_and_record_drift(harness):
    build, _ = harness
    definition = build()
    adapter = definition.adapter
    records = definition.trainset + definition.valset + definition.testset
    other = next(r for r in records if r["split"] != records[0]["split"])
    adapter.set_evaluation_context(split=records[0]["split"], repetition=0, seed=0)
    with pytest.raises(ValueError, match="split"):
        adapter.evaluate([other], definition.seed_candidate)
    with pytest.raises(ValueError, match="drift"):
        adapter.evaluate([{**records[0], "task_id": "x"}], definition.seed_candidate)


def test_padded_training_duplicates_get_fresh_jobs(harness):
    build, bench = harness
    definition = build()
    adapter = definition.adapter
    train = definition.trainset[0]
    adapter.set_evaluation_context(split="train", repetition=0, seed=0)
    result = adapter.evaluate([train, train], definition.seed_candidate)
    assert len(bench.commands) == 2
    assert [o["id"] for o in result.outputs] == [train["id"], train["id"]]
    assert result.num_metric_calls == 2
    assert all(o["elapsed_seconds"] == 42.5 for o in result.outputs)


def test_duplicates_outside_training_are_rejected(harness):
    build, _ = harness
    definition = build()
    adapter = definition.adapter
    record = (definition.valset + definition.testset)[0]
    adapter.set_evaluation_context(split=record["split"], repetition=0, seed=0)
    with pytest.raises(ValueError, match="padded training"):
        adapter.evaluate([record, record], definition.seed_candidate)


def test_summary_reports_mean_over_repetitions(harness):
    build, _ = harness
    definition = build()
    records = definition.trainset + definition.valset + definition.testset
    ids = [{"id": r["id"]} for r in records]
    runs = [
        EvaluationBatch(outputs=ids, scores=[1.0] * len(ids)),
        EvaluationBatch(outputs=ids, scores=[0.0] * len(ids)),
    ]
    summary = definition.adapter.summarize_evaluation(records, runs)
    assert summary["pass_at_1"] == 0.5
    assert summary["repetition_pass_at_1"] == [1.0, 0.0]
    assert summary["repetitions"] == 2
    with pytest.raises(ValueError, match="reordered"):
        definition.adapter.summarize_evaluation(records, [EvaluationBatch(outputs=ids[::-1] + [{}], scores=[1.0])])


@pytest.mark.parametrize(
    "candidate",
    [{}, {"skills": "@task"}, {"instruction": "Work.", "skills": "@task"}, {"instruction": "Work.", "extra": "x"}],
)
def test_candidate_with_other_keys_stops_before_a_task_runs(harness, candidate):
    build, bench = harness
    definition = build()
    with pytest.raises(ValueError, match="must contain only 'instruction'"):
        definition.adapter.evaluate([definition.trainset[0]], candidate)
    assert bench.commands == []


@pytest.mark.parametrize("condition", ["vanilla", "react_v2"])
def test_run_optimizes_only_the_instruction_and_records_the_fixed_skills(harness, monkeypatch, condition):
    build, _ = harness
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise _StopOptimizeError

    monkeypatch.setattr(benchmark_runner, "optimize", capture)
    with pytest.raises(_StopOptimizeError):
        skillsbench.main([*build.argv, "--mode", "optimize", "--condition", condition, "--max-metric-calls", "10"])
    assert set(seen["seed_candidate"]) == {"instruction"}
    assert seen["reflection_prompt_template"] is None
    contract = json.loads((Path(build.argv[1]) / condition / "benchmark-run-contract.json").read_text())
    assert contract["identity"]["runtime"]["fixed_skill_list"] == "@task"
    assert contract["optimizer"]["component_kinds"] == {"instruction": "system_prompt"}


@pytest.mark.parametrize("level", [1, 2])
def test_forest_strategy_accepts_the_seed(harness, level):
    build, _ = harness
    definition = build()
    strategy, _ = build_react_v2_strategy(
        reflection_model="openai/gpt-5-mini",
        task_model=definition.runtime["agent_model"] or "openai/gpt-5-mini",
        lm_kwargs={},
        level=level,
        edit_tool_set=BROAD_EDIT_TOOL_SET,
        template_family="auto",
        component_kinds=definition.component_kinds,
        templates=definition.templates,
        rng=random.Random(0),
    )
    strategy.validate_candidate(definition.seed_candidate)


def test_bench_model_maps_only_deepinfra_routes():
    assert skillsbench.bench_model(DEEPSEEK_V4_1_FLASH_1214_MODEL) == BENCH_1214_MODEL
    assert skillsbench.bench_model(QWEN3_8_27B_MODEL) == QWEN3_8_27B_MODEL
    assert skillsbench.bench_model("openai/gpt-5-mini") == "openai/gpt-5-mini"


@pytest.mark.parametrize("agent", ["codex-acp", "opencode", "claude-agent-acp", "pi-acp"])
def test_deepinfra_agent_must_be_openhands(harness, agent):
    build, bench = harness
    with pytest.raises(ValueError, match="only with --agent openhands"):
        build("--agent", agent)
    assert not bench.commands


def test_openhands_rejects_a_deepinfra_model_without_a_base_url(harness):
    build, _ = harness
    args = build_parser("skillsbench", skillsbench.add_arguments).parse_args(build.argv)
    # The shared pair check rejects this model first; this guard stops it too if that check changes.
    models = replace(resolve_models(args), solver_model="deepinfra/x/y")
    with pytest.raises(ValueError, match="only with --agent openhands"):
        skillsbench.build_benchmark(args, models)


@pytest.mark.parametrize("agent", ["oracle", "nop"])
def test_oracle_needs_no_deepinfra_settings(harness, monkeypatch, agent):
    build, _ = harness
    monkeypatch.delenv("DEEPINFRA_API_KEY")
    monkeypatch.delenv("OPENAI_API_KEY")
    Path(".env").write_text("OPENAI_API_KEY=from-dotenv\n")
    definition = build("--agent", agent, "--mode", "baseline", "--max-cost-usd", "1.5")
    assert definition.runtime["agent_model"] is None
    assert definition.runtime["max_cost_usd_per_job"] == 1.5


def test_deepinfra_agent_refuses_a_different_openai_key(harness, monkeypatch):
    build, _ = harness
    monkeypatch.setenv("DEEPINFRA_API_KEY", "secret-deepinfra-value")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-openai-value")
    with pytest.raises(ValueError, match="must equal DEEPINFRA_API_KEY") as error:
        build()
    assert "secret-deepinfra-value" not in str(error.value)
    assert "secret-openai-value" not in str(error.value)


def test_deepinfra_agent_needs_the_deepinfra_key(harness, monkeypatch):
    build, _ = harness
    monkeypatch.delenv("DEEPINFRA_API_KEY")
    with pytest.raises(ValueError, match="DEEPINFRA_API_KEY must be set"):
        build()


def test_deepinfra_agent_accepts_equal_keys(harness):
    build, _ = harness
    assert build().runtime["bench_model"] == BENCH_1214_MODEL


@pytest.mark.parametrize("named", [False, True])
def test_deepinfra_agent_refuses_a_dotenv_openai_key(harness, monkeypatch, tmp_path, named):
    build, _ = harness
    dotenv = tmp_path / ("custom.env" if named else ".env")
    dotenv.write_text("# comment\nexport OPENAI_API_KEY=secret-dotenv-value\n")
    if named:
        monkeypatch.setenv("BENCHFLOW_DOTENV_PATH", str(dotenv))
    with pytest.raises(ValueError, match="sets OPENAI_API_KEY") as error:
        build()
    assert "secret-dotenv-value" not in str(error.value)


def test_deepinfra_agent_refuses_a_cost_cap(harness):
    build, _ = harness
    with pytest.raises(ValueError, match="--max-cost-usd"):
        build("--max-cost-usd", "2")


def test_deepinfra_agent_refuses_a_dotenv_redirect(harness, tmp_path):
    build, bench = harness
    (tmp_path / "other.env").write_text("OPENAI_API_KEY=secret-dotenv-value\n")
    (tmp_path / ".env").write_text("export BENCHFLOW_DOTENV_PATH=other.env\n")
    with pytest.raises(ValueError, match="BENCHFLOW_DOTENV_PATH") as error:
        build()
    assert "secret-dotenv-value" not in str(error.value)
    assert not bench.commands


class _StopOptimizeError(Exception):
    pass


def test_level_one_react_v2_control_gets_its_own_run_directory(harness, monkeypatch):
    """Run the matched level-1 control through the SkillsBench entry point beside default react_v2."""
    build, _ = harness
    seen = []

    def capture(**kwargs):
        seen.append(kwargs)
        raise _StopOptimizeError

    monkeypatch.setattr(benchmark_runner, "optimize", capture)
    base = [*build.argv, "--mode", "optimize", "--condition", "react_v2", "--max-metric-calls", "10"]
    for extra in ([], ["--reflection-level", "1"]):
        with pytest.raises(_StopOptimizeError):
            skillsbench.main([*base, *extra])
    root = Path(build.argv[1])
    default = json.loads((root / "react_v2" / "benchmark-run-contract.json").read_text())
    level_one = json.loads((root / "react_v2-level1" / "benchmark-run-contract.json").read_text())
    assert "run_label" not in default and default["optimizer"]["reflection_level"] == 2
    assert level_one["run_label"] == "react_v2-level1"
    assert level_one["optimizer"]["reflection_level"] == 1
    assert [Path(kwargs["run_dir"]).name for kwargs in seen] == ["react_v2", "react_v2-level1"]


@pytest.mark.parametrize(
    "condition",
    [
        "vanilla",
        "counterfactual",
        "react_v2",
        "react_v2_random",
        "react_v2_free_vs",
        "react_v2_free_vs_rewrite",
        "react_v2_free_vs_whole",
        "react_v2_counterfactual",
    ],
)
def test_only_forest_conditions_skip_the_benchmark_reflection_prompt(harness, monkeypatch, condition):
    """The runner passes a benchmark's own reflection prompt to every condition that does not write its own."""
    build, _ = harness
    seen = {}
    expected = {"instruction": "Rewrite <curr_param> after reading <side_info>."}
    build_benchmark = skillsbench.build_benchmark
    monkeypatch.setattr(
        skillsbench,
        "build_benchmark",
        lambda args, models: replace(build_benchmark(args, models), reflection_prompt_templates=expected),
    )

    def capture(**kwargs):
        seen.update(kwargs)
        raise _StopOptimizeError

    monkeypatch.setattr(benchmark_runner, "optimize", capture)
    with pytest.raises(_StopOptimizeError):
        skillsbench.main([*build.argv, "--mode", "optimize", "--condition", condition, "--max-metric-calls", "10"])
    contract = next((Path(build.argv[1]) / condition).glob("benchmark-run-contract.json")).read_text()
    if condition in {"vanilla", "counterfactual", "react_v2_free_vs_rewrite", "react_v2_free_vs_whole"}:
        # The two rewrite arms render vanilla's prompt, so they get the same template.
        template = seen["reflection_prompt_template"]
        assert template == expected
        assert "reflection_prompt_templates" in contract
        assert ("custom_direction_sha256" in contract) == (condition == "counterfactual")
    else:
        # FOREST strategies write their own prompts, so the run contract stays as before.
        assert seen["reflection_prompt_template"] is None
        assert "reflection_prompt_templates" not in contract
