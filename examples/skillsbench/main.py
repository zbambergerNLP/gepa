"""Run SkillsBench through the shared GEPA/FOREST benchmark lifecycle.

GEPA edits two components: the agent instruction and the ordered skill list
that BenchFlow mounts at ``/skills``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from examples.common.benchmark_runner import run_cli
from examples.common.benchmark_types import BenchmarkDefinition, BenchmarkModels
from examples.common.experiment_models import DEEPSEEK_V4_1_FLASH_1214_MODEL
from examples.common.react_v2 import resolve_template_family, structured_prompt
from examples.skillsbench.benchmark_settings import (
    DEFAULT_MODEL,
    DEFAULT_SKILLSBENCH_ROOT,
    EXCLUDED_TASKS,
    HARNESS_VERSION,
    METRIC_NAME,
    SEED_INSTRUCTION,
    SKILL_LIST_KIND,
    SKILL_LIST_REFLECTION_PROMPT,
    SPLIT_FRACTIONS,
    SPLIT_POLICY,
    SPLIT_SEED,
    TEST_REPETITIONS,
)
from examples.skillsbench.shared_adapter import SharedSkillsBenchAdapter
from gepa.adapters.skillsbench_adapter import SKILLSBENCH_COMMIT, SkillsBenchAdapter, SkillsBenchConfig
from gepa.adapters.skillsbench_adapter.skillsbench_adapter import SKILLS_COMPONENT, TASK_SKILLS_TOKEN
from gepa.strategies.document_template import VerbatimPromptTemplate

COMPONENT = "instruction"
# BenchFlow's scripted agents: they run without a model and send no model requests.
SCRIPTED_AGENTS = frozenset({"oracle", "nop"})
DEEPINFRA_OPENAI_BASE = "https://api.deepinfra.com/v1/openai"
# BenchFlow sends OpenHands only --model and --agent-env. BenchFlow has no deepinfra provider and does
# not pass an inherited LLM_BASE_URL, so the DeepInfra base URL goes here. agent_env() adds the effort.
OPENHANDS_AGENT_ENV = {DEEPSEEK_V4_1_FLASH_1214_MODEL: {"LLM_BASE_URL": DEEPINFRA_OPENAI_BASE}}
# OpenHands takes no ACP effort option, so the reasoning effort goes through its own LLM_REASONING_EFFORT
# setting. These are the levels BenchFlow passes to OpenHands. One live call per level on one prompt
# (December 16, 2026): DeepSeek-V4.1-Flash-1214 on DeepInfra gave about 5,000 reasoning tokens at low and at
# high, and 0 at none. medium and xhigh were not measured.
AGENT_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")
DEFAULT_AGENT_REASONING_EFFORT = "high"
RESTRICTED_WEB_MODELS_ENV = "BENCHFLOW_RESTRICTED_WEB_MODELS"
AGENT_SAMPLING = "provider defaults: BenchFlow sends the agent no temperature, top_p, seed or max_tokens"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the BenchFlow agent, sandbox and SkillsBench checkout settings."""
    parser.set_defaults(model=DEFAULT_MODEL, reflection_model=DEFAULT_MODEL)
    parser.add_argument("--skillsbench-root", type=Path, default=DEFAULT_SKILLSBENCH_ROOT)
    parser.add_argument(
        "--agent",
        default="openhands",
        help="BenchFlow agent, for example openhands, or oracle or nop (scripted, no model requests)",
    )
    parser.add_argument("--sandbox", default="docker")
    parser.add_argument("--jobs-dir", type=Path, help="Defaults to RUN_DIR/benchflow")
    parser.add_argument("--bench-executable", default="bench")
    parser.add_argument("--parallel-jobs", type=int, default=4, help="Most BenchFlow jobs at the same time")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Budget for each BenchFlow job")
    parser.add_argument("--skills-budget-chars", type=int, default=8_000)
    parser.add_argument(
        "--agent-reasoning-effort",
        choices=AGENT_REASONING_EFFORTS,
        help=(
            f"LLM_REASONING_EFFORT for an OpenHands agent on {DEEPSEEK_V4_1_FLASH_1214_MODEL} (default "
            f"{DEFAULT_AGENT_REASONING_EFFORT}); none turns thinking off. Refused for any other agent or model"
        ),
    )


def split_tasks(task_ids: list[str]) -> dict[str, list[str]]:
    """Split task IDs 60/20/20 in a fixed order from a SHA-256 of the seed and the ID."""
    ordered = sorted(task_ids, key=lambda task_id: hashlib.sha256(f"{SPLIT_SEED}:{task_id}".encode()).hexdigest())
    train_end = int(len(ordered) * SPLIT_FRACTIONS["train"])
    val_end = train_end + int(len(ordered) * SPLIT_FRACTIONS["val"])
    return {"train": ordered[:train_end], "val": ordered[train_end:val_end], "test": ordered[val_end:]}


def bench_model(model: str) -> str:
    """Return the model ID that BenchFlow gets for a solver model.

    BenchFlow has no deepinfra provider. A ``deepinfra/X`` model goes to DeepInfra's
    OpenAI-compatible API as ``openai/X``, with the base URL in the agent environment.
    """
    prefix = "deepinfra/"
    return "openai/" + model[len(prefix) :] if model.startswith(prefix) else model


def agent_env(args: argparse.Namespace, models: BenchmarkModels) -> dict[str, str]:
    """Return the environment variables that carry the agent's model settings."""
    if args.agent != "openhands" or models.solver_model not in OPENHANDS_AGENT_ENV:
        if args.agent_reasoning_effort is not None:
            raise ValueError(
                "--agent-reasoning-effort applies only to --agent openhands with a model in "
                f"{sorted(OPENHANDS_AGENT_ENV)}; this run would not send it"
            )
        return {}
    effort = args.agent_reasoning_effort or DEFAULT_AGENT_REASONING_EFFORT
    return {**OPENHANDS_AGENT_ENV[models.solver_model], "LLM_REASONING_EFFORT": effort}


def allow_restricted_web_model(model: str) -> None:
    """Let BenchFlow run tasks that restrict web access with a DeepInfra agent model.

    BenchFlow refuses such tasks for a model that is not on its first-party list, because it cannot
    confirm that the provider has no hosted web search. DeepInfra's OpenAI-compatible API has no hosted
    web search or retrieval, so the model goes into BENCHFLOW_RESTRICTED_WEB_MODELS. The bench
    subprocess inherits it, and BenchFlow records the override in each job's config.json.
    """
    # BenchFlow splits the value on commas and whitespace.
    current = [name for name in re.split(r"[,\s]+", os.environ.get(RESTRICTED_WEB_MODELS_ENV, "")) if name]
    if model not in current:
        os.environ[RESTRICTED_WEB_MODELS_ENV] = ",".join([*current, model])


def configure_models(args: argparse.Namespace, models: BenchmarkModels) -> BenchmarkModels:
    """Record no solver request settings: the agent gets only the model and its agent environment."""
    return replace(models, solver_kwargs={})


def model_calls(args: argparse.Namespace) -> bool:
    """Return False for a scripted-agent baseline (oracle or nop): it sends no model request."""
    return not (args.agent in SCRIPTED_AGENTS and args.mode == "baseline")


def _dotenv_defines(path: Path, key: str) -> bool:
    """Return True when a .env file assigns ``key``, read the way a plain KEY=VALUE reader does."""
    if not path.is_file():
        return False
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" in line and not line.startswith("#") and line.split("=", 1)[0].strip() == key:
            return True
    return False


def check_deepinfra_agent(args: argparse.Namespace, models: BenchmarkModels) -> None:
    """Refuse an agent run that BenchFlow would not send to DeepInfra with the DeepInfra key.

    BenchFlow has no deepinfra provider. Only OpenHands reads the DeepInfra base URL from the agent
    environment, and BenchFlow authenticates the agent with OPENAI_API_KEY, which it reads from
    ./.env (or BENCHFLOW_DOTENV_PATH) before the process environment. BenchFlow also copies ./.env into
    its environment, so a BENCHFLOW_DOTENV_PATH set in ./.env redirects it to a second file; only an
    exported BENCHFLOW_DOTENV_PATH is accepted. No key value is put in a message.
    """
    if args.agent in SCRIPTED_AGENTS or not models.solver_model.startswith("deepinfra/"):
        return
    if args.agent != "openhands" or models.solver_model not in OPENHANDS_AGENT_ENV:
        raise ValueError(
            f"BenchFlow sends {models.solver_model} to DeepInfra only with --agent openhands and a model in "
            f"{sorted(OPENHANDS_AGENT_ENV)}; other agents or models would go to api.openai.com"
        )
    if args.max_cost_usd is not None:
        raise ValueError(
            "--max-cost-usd does not work with a DeepInfra agent: BenchFlow has no price for it and stops "
            "after the first rollout"
        )
    deepinfra_key = os.environ.get("DEEPINFRA_API_KEY")
    if not deepinfra_key:
        raise ValueError("DEEPINFRA_API_KEY must be set for a DeepInfra agent")
    if not hmac.compare_digest(os.environ.get("OPENAI_API_KEY", "").encode(), deepinfra_key.encode()):
        raise ValueError(
            "OPENAI_API_KEY must equal DEEPINFRA_API_KEY: BenchFlow sends the agent requests to DeepInfra "
            "with OPENAI_API_KEY"
        )
    exported_path = os.environ.get("BENCHFLOW_DOTENV_PATH")
    if not exported_path and _dotenv_defines(Path(".env"), "BENCHFLOW_DOTENV_PATH"):
        raise ValueError(
            ".env sets BENCHFLOW_DOTENV_PATH, which points BenchFlow at a file this check does not read; "
            "export BENCHFLOW_DOTENV_PATH instead or remove it from .env"
        )
    dotenv = Path(exported_path or ".env")
    if _dotenv_defines(dotenv, "OPENAI_API_KEY"):
        raise ValueError(
            f"{dotenv} sets OPENAI_API_KEY, and BenchFlow reads it before the exported key; remove it from that file"
        )


def build_benchmark(args: argparse.Namespace, models: BenchmarkModels) -> BenchmarkDefinition:
    """Bind the pinned task list, the BenchFlow harness and both editable components."""
    if args.parallel_jobs < 1 or args.skills_budget_chars < 1:
        raise ValueError("--parallel-jobs and --skills-budget-chars must be positive")
    check_deepinfra_agent(args, models)
    scripted = args.agent in SCRIPTED_AGENTS
    env = agent_env(args, models)
    deepinfra_agent = args.agent == "openhands" and models.solver_model.startswith("deepinfra/")
    restricted_web_model = bench_model(models.solver_model) if deepinfra_agent else None
    if restricted_web_model:
        allow_restricted_web_model(restricted_web_model)
    adapter = SkillsBenchAdapter(
        SkillsBenchConfig(
            agent=args.agent,
            model=None if scripted else bench_model(models.solver_model),
            jobs_dir=args.jobs_dir or args.run_dir / "benchflow",
            skillsbench_root=args.skillsbench_root,
            sandbox=args.sandbox,
            concurrency=args.max_workers,
            parallel_jobs=args.parallel_jobs,
            bench_executable=args.bench_executable,
            max_cost_usd=args.max_cost_usd,
            skills_budget_chars=args.skills_budget_chars,
            agent_env=env,
        )
    )
    task_ids = sorted(task for task in adapter.library.task_skills if (adapter.tasks_dir / task / "task.md").is_file())
    splits = {split: [t for t in ids if t not in EXCLUDED_TASKS] for split, ids in split_tasks(task_ids).items()}
    records: dict[str, list[dict[str, Any]]] = {
        split: [
            {"id": "skillsbench:" + task_id, "task_id": task_id, "split": split, "source_ref": SKILLSBENCH_COMMIT}
            for task_id in ids
        ]
        for split, ids in splits.items()
    }
    family = resolve_template_family(args.template_family, models.solver_model)
    return BenchmarkDefinition(
        name="skillsbench",
        adapter=SharedSkillsBenchAdapter(adapter, [record for split in records.values() for record in split]),
        seed_candidate={COMPONENT: structured_prompt(SEED_INSTRUCTION, family), SKILLS_COMPONENT: TASK_SKILLS_TOKEN},
        trainset=records["train"],
        valset=records["val"],
        testset=records["test"],
        source={
            "repository": "benchflow-ai/skillsbench",
            "commit": SKILLSBENCH_COMMIT,
            "split_policy": SPLIT_POLICY,
            "split_seed": SPLIT_SEED,
            "splits": splits,
            "excluded_tasks": {task: EXCLUDED_TASKS[task] for task in task_ids if task in EXCLUDED_TASKS},
            "skill_count": len(adapter.library.skills),
        },
        runtime={
            "harness": HARNESS_VERSION,
            "agent": args.agent,
            "agent_model": None if scripted else models.solver_model,
            "bench_model": None if scripted else bench_model(models.solver_model),
            "agent_env": env,
            "agent_sampling": None if scripted else AGENT_SAMPLING,
            "restricted_web_model": restricted_web_model,
            "sandbox": args.sandbox,
            # Upper bound: each distinct skill set is its own job, so with @task every job has one trial.
            "max_trials_per_job": args.max_workers,
            "parallel_jobs": args.parallel_jobs,
            "max_cost_usd_per_job": args.max_cost_usd,
            "skills_budget_chars": args.skills_budget_chars,
            "skill_loading": "name_and_description_listing_in_extra_instruction_files_at_/skills",
            "attempts_per_task_per_repetition": 1,
            "repeat_seed_policy": "fresh BenchFlow job per repetition; BenchFlow has no request seed",
            "timing": "BenchFlow result.json finished_at minus started_at",
        },
        metric_name=METRIC_NAME,
        test_repetitions=TEST_REPETITIONS,
        component_kinds={COMPONENT: "system_prompt", SKILLS_COMPONENT: SKILL_LIST_KIND},
        templates={SKILL_LIST_KIND: VerbatimPromptTemplate()},
        reflection_prompt_templates={SKILLS_COMPONENT: SKILL_LIST_REFLECTION_PROMPT},
    )


def main(argv: list[str] | None = None) -> int:
    """Route the entrypoint into the shared runner."""
    return run_cli(
        benchmark_name="skillsbench",
        build_benchmark=build_benchmark,
        add_arguments=add_arguments,
        argv=argv,
        configure_models=configure_models,
        model_calls=model_calls,
    )


if __name__ == "__main__":
    raise SystemExit(main())
