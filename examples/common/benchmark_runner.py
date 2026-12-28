"""Run comparable vanilla GEPA and FOREST experiments on benchmark adapters."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, cast

from examples.common.artifacts import atomic_json, digest
from examples.common.benchmark_pilot import OptimizerPilotEvidence
from examples.common.benchmark_settings import (
    DEFAULT_MAX_METRIC_CALLS,
    DEFAULT_MAX_WORKERS,
    DEFAULT_PILOT_SIZE,
    DEFAULT_SEED,
)
from examples.common.benchmark_types import BenchmarkBuilder, BenchmarkDefinition, BenchmarkModels
from examples.common.benchmark_variants import (
    DIRECTED_CONDITIONS,
    FOREST_CONDITIONS,
    add_variant_arguments,
    optimizer_budget,
    proposal_strategies,
    run_label,
    selected_conditions,
    variant_settings,
)
from examples.common.clustered_minibatches import (
    CLUSTERED_MINIBATCH_SIZE,
    ClusteredFailureBatchSampler,
    clustered_minibatch_policy,
)
from examples.common.continuation import PAUSED_EXIT_CODE, POLICY, AllocationPause, TaskWindows, check_pause, pause_due
from examples.common.experiment_models import (
    DEFAULT_PROPOSER_MODEL,
    DEFAULT_SOLVER_MODEL,
    experiment_model_version,
    register_hosted_model_prices,
)
from examples.common.model_settings import resolve_benchmark_lm_kwargs, validate_benchmark_model_pair
from examples.common.provider_retries import PROVIDER_RETRY_POLICY, provider_retry_kwargs
from examples.common.react_v2 import (
    benchmark_data_identity,
    build_react_v2_strategy,
    file_sha256,
    resolve_template_family,
)
from examples.local_api.profile import API_BASE, load_credential, load_profile, role_kwargs, verify_routes
from gepa import optimize
from gepa.core.adapter import EvaluationBatch, ProposalFn
from gepa.core.callbacks import GEPACallback
from gepa.lm import LM
from gepa.lm_constants import PROVIDER_ATTEMPT_LOG, PROVIDER_RETRY_KEY
from gepa.proposer.reflective_mutation.counterfactual import (
    CounterfactualReflectionLM,
    counterfactual_policy_contract,
)
from gepa.proposer.reflective_mutation.counterfactual_direction import CounterfactualDirectionReflectionLM
from gepa.proposer.reflective_mutation.free_direction import (
    FreeDirectionReflectionLM,
    FreeDirectionRewriteReflectionLM,
    FreeDirectionWholeReflectionLM,
)
from gepa.proposer.reflective_mutation.three_role import ThreeRoleReflectionLM
from gepa.response_journal import stable_api_base_identity
from gepa.strategies.action_space import (
    ActionSelector,
    RandomActionSelector,
    VerbalizedActionSelector,
    stateless_selector_policy_contract,
)
from gepa.strategies.batch_sampler import IndependentEpochShuffledBatchSampler
from gepa.strategies.document_template import TEMPLATE_FAMILIES
from gepa.strategies.forest_constants import (
    BROAD_EDIT_TOOL_SET,
    DEFAULT_REFLECTION_MINIBATCH_SIZE,
    OPTIMIZER_ROLE,
    SOLVER_ROLE,
)
from gepa.strategies.intervention import SEMANTIC_ACTIONS, StatelessActionConstraint
from gepa.utils.stop_condition import MaxCandidateProposalsStopper, NoImprovementStopper

RUN_CONTRACT_FILENAME = "benchmark-run-contract.json"
# Level-1 FOREST arms whose Controller menu replaces the fixed catalog.
DIRECTED_STRATEGIES: dict[str, type[ThreeRoleReflectionLM]] = {
    "react_v2_free_vs": FreeDirectionReflectionLM,
    "react_v2_free_vs_rewrite": FreeDirectionRewriteReflectionLM,
    "react_v2_free_vs_whole": FreeDirectionWholeReflectionLM,
    "react_v2_counterfactual": CounterfactualDirectionReflectionLM,
}
# Directed arms whose edit is vanilla's instruction-proposal call, so they render vanilla's templates.
VANILLA_PROMPT_CONDITIONS = {"react_v2_free_vs_rewrite", "react_v2_free_vs_whole"}
TemplateFamily = Literal["generic", "openai", "anthropic", "google", "alibaba"]


def implementation_identity(benchmark_name: str) -> dict[str, Any]:
    """Fingerprint the shared engine, benchmark harness and installed model transport."""
    root = Path(__file__).resolve().parents[2]
    files = (
        sorted((root / "src" / "gepa").rglob("*.py"))
        + sorted((root / "examples" / "common").glob("*.py"))
        + sorted((root / "examples" / benchmark_name).glob("*.py"))
        + sorted((root / "examples" / benchmark_name).glob("proposals/*/*.py"))
        + sorted((root / "examples" / benchmark_name).glob("proposals/*/identity.json"))
        + sorted((root / "examples" / benchmark_name).glob("proposals/*/environment.json"))
        + sorted((root / "examples" / "local_api").glob("*.py"))
    )
    return {
        "source_sha256": digest([[str(path.relative_to(root)), file_sha256(path)] for path in files]),
        "lock_sha256": file_sha256(root / "uv.lock"),
        "python": platform.python_version(),
        "litellm": version("litellm"),
    }


def build_parser(
    benchmark_name: str, add_arguments: Callable[[argparse.ArgumentParser], None]
) -> argparse.ArgumentParser:
    """Build the shared CLI and let the benchmark add only its own settings.

    Args:
        benchmark_name: Stable benchmark identifier.
        add_arguments: Callback adding data and harness configuration flags.

    Returns:
        A parser with consistent solver, proposer and evaluation conventions.
    """
    parser = argparse.ArgumentParser(description=f"Vanilla GEPA and FOREST on {benchmark_name}")
    parser.set_defaults(_benchmark_name=benchmark_name)
    parser.add_argument("--model", "--solver-model", dest="model", default=DEFAULT_SOLVER_MODEL)
    parser.add_argument(
        "--reflection-model", "--proposer-model", dest="reflection_model", default=DEFAULT_PROPOSER_MODEL
    )
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--solver-api-base", default=None)
    parser.add_argument("--reflection-api-base", default=None)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs") / benchmark_name)
    parser.add_argument("--api-profile", type=Path, help="Frozen OpenRouter routes for local execution")
    parser.add_argument("--env-file", type=Path, help="Dotenv containing OPENROUTER_API_KEY; only that key is loaded")
    parser.add_argument("--allow-api-calls", action="store_true", help="Explicitly permit a hosted benchmark run")
    add_variant_arguments(parser)
    parser.add_argument("--mode", choices=("optimize", "pilot", "optimizer-pilot", "baseline"), default="optimize")
    parser.add_argument("--max-metric-calls", type=int, default=DEFAULT_MAX_METRIC_CALLS)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        help="Stop after this many optimizer iterations in a row without a better validation score; the metric-call "
        "budget still applies. A resumed run starts the count again. optimizer-pilot ignores it",
    )
    parser.add_argument("--reflection-minibatch-size", type=int, default=DEFAULT_REFLECTION_MINIBATCH_SIZE)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--pilot-size", type=int, default=DEFAULT_PILOT_SIZE)
    parser.add_argument("--pilot-proposals", type=int, default=1, help="Training-only optimizer-pilot iteration limit")
    parser.add_argument(
        "--template-family", default="auto", choices=("auto", "generic", "openai", "anthropic", "google", "alibaba")
    )
    parser.add_argument("--wandb-project", default=None, help="Write offline W&B optimization logs")
    parser.add_argument("--wandb-entity", default=None)
    add_arguments(parser)
    # A benchmark may set its own default pair; the API profile check compares against it.
    parser.set_defaults(_default_models=(parser.get_default("model"), parser.get_default("reflection_model")))
    return parser


def resolve_models(args: argparse.Namespace, *, model_calls: bool = True) -> BenchmarkModels:
    """Resolve the shared model pair with independently selectable endpoints.

    Args:
        args: Parsed shared command-line arguments.
        model_calls: Whether the run sends model requests. A run without them, such as a
            reference-solution baseline, does not need --allow-api-calls for a hosted model.

    Returns:
        Pinned model identities and independent request dictionaries.
    """
    if getattr(args, "api_profile", None) is not None:
        if not args.allow_api_calls:
            raise ValueError(
                "Hosted benchmark execution requires --allow-api-calls; use local_api.cli check for connection checks"
            )
        default_models = getattr(args, "_default_models", (DEFAULT_SOLVER_MODEL, DEFAULT_PROPOSER_MODEL))
        if any((args.api_base, args.solver_api_base, args.reflection_api_base)) or (
            (args.model, args.reflection_model) != default_models
        ):
            raise ValueError("The API profile owns model and endpoint settings; do not combine model/base overrides")
        if os.environ.get("GEPA_JEV_HANDOFF_DIR"):
            raise ValueError("Local API runs cannot use a Della Jev mailbox")
        profile = load_profile(args.api_profile)
        load_credential(args.env_file)
        verify_routes(
            profile, ("solver", "proposer", "tau") if args._benchmark_name == "taubench" else ("solver", "proposer")
        )
        if args._benchmark_name == "decisionbench" and not {"response_format", "structured_outputs"} <= set(
            profile["roles"]["solver"]["supported_parameters"]
        ):
            raise ValueError("DecisionBench requires a solver route supporting structured JSON-schema responses")
        if args._benchmark_name == "terminalbench" and "seed" not in profile["roles"]["solver"]["supported_parameters"]:
            raise ValueError("Terminal-Bench requires solver seed support for its fixed repetition protocol")
        args._api_profile = profile
        return BenchmarkModels(
            solver_model="openrouter/" + profile["roles"]["solver"]["model_id"],
            proposer_model="openrouter/" + profile["roles"]["proposer"]["model_id"],
            solver_api_base=API_BASE,
            proposer_api_base=API_BASE,
            solver_kwargs={
                **role_kwargs(profile, "solver"),
                **provider_retry_kwargs(args.run_dir / PROVIDER_ATTEMPT_LOG, SOLVER_ROLE),
            },
            proposer_kwargs=role_kwargs(profile, "proposer"),
        )
    if getattr(args, "env_file", None) is not None:
        raise ValueError("--env-file is only supported with --api-profile")
    validate_benchmark_model_pair(args.model, args.reflection_model)
    hosted = any(not model.startswith("hosted_vllm/") for model in (args.model, args.reflection_model))
    if hosted and model_calls and not args.allow_api_calls:
        raise ValueError("Hosted benchmark execution requires --allow-api-calls")
    if hosted:
        register_hosted_model_prices()
    solver_base = args.solver_api_base or args.api_base
    proposer_base = args.reflection_api_base or args.api_base
    return BenchmarkModels(
        solver_model=args.model,
        proposer_model=args.reflection_model,
        solver_api_base=solver_base,
        proposer_api_base=proposer_base,
        solver_kwargs={
            **resolve_benchmark_lm_kwargs(args.model, solver_base, role=SOLVER_ROLE),
            **provider_retry_kwargs(args.run_dir / PROVIDER_ATTEMPT_LOG, SOLVER_ROLE),
        },
        proposer_kwargs=resolve_benchmark_lm_kwargs(args.reflection_model, proposer_base, role=OPTIMIZER_ROLE),
    )


def validate_definition(definition: BenchmarkDefinition) -> None:
    """Reject missing data, duplicate IDs and overlap before any model work.

    Args:
        definition: Full benchmark configuration before optional prefix limits.

    Raises:
        ValueError: The benchmark cannot support a disjoint, identified evaluation.
    """
    if not definition.name or not definition.source or not definition.runtime or not definition.metric_name:
        raise ValueError("Benchmark name, immutable data source, runtime and metric must be recorded.")
    if not definition.seed_candidate or any(
        not isinstance(v, str) or not v.strip() for v in definition.seed_candidate.values()
    ):
        raise ValueError("Each editable seed component must contain its actual harness instructions.")
    if not isinstance(definition.test_repetitions, int) or definition.test_repetitions < 1:
        raise ValueError("Test repetitions must be a positive integer.")
    if definition.max_candidate_proposals is not None and (
        type(definition.max_candidate_proposals) is not int or definition.max_candidate_proposals < 1
    ):
        raise ValueError("The candidate proposal budget must be a positive integer.")
    seen: set[str] = set()
    for name, records in (("train", definition.trainset), ("val", definition.valset), ("test", definition.testset)):
        if not records:
            raise ValueError(f"The {name} split must not be empty.")
        ids = [str(record.get("id", "")) for record in records]
        if any(not item for item in ids) or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"The {name} split has missing, duplicate or overlapping example IDs.")
        seen.update(ids)
    if definition.component_kinds and set(definition.component_kinds) != set(definition.seed_candidate):
        raise ValueError("Component kinds must cover the exact editable prompt components.")
    # A benchmark may add another component kind only with its own explicit template for it.
    if set(definition.component_kinds.values()) - {"system_prompt", *definition.templates}:
        raise ValueError(
            "Agent and chatbot benchmarks may optimize only system prompts and kinds with their own template."
        )
    json.dumps(
        {"source": definition.source, "runtime": definition.runtime, "optimizer_runtime": definition.optimizer_runtime},
        allow_nan=False,
    )


def ensure_contract(directory: Path, filename: str, contract: dict[str, Any]) -> None:
    """Persist exact settings or refuse to reuse results from a different run.

    Args:
        directory: Directory owning the configuration and its artifacts.
        filename: Contract filename.
        contract: Material settings, including ordered data content fingerprints.

    Raises:
        ValueError: Existing settings or untracked execution artifacts conflict.
    """
    normalized = json.loads(json.dumps(contract, sort_keys=True, allow_nan=False))
    path = directory / filename
    if path.exists():
        if json.loads(path.read_text()) != normalized:
            raise ValueError(f"Benchmark configuration or data changed in {directory}; use a new run directory.")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"Existing artifacts in {directory} have no matching {filename}.")
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(path, normalized)


def validate_evaluation(evaluation: EvaluationBatch, count: int, capture_traces: bool = False) -> None:
    """Reject partial or unscored evaluations and invalid per-example timings.

    Args:
        evaluation: Adapter result with one entry per requested example.
        count: Exact expected number of examples.
        capture_traces: Whether optimizer reflection requested trajectories.

    Raises:
        ValueError: Results are incomplete, non-finite or lack episode timing.
    """
    if len(evaluation.outputs) != count or len(evaluation.scores) != count:
        raise ValueError("Benchmark evaluation returned incomplete outputs or scores.")
    if capture_traces and (evaluation.trajectories is None or len(evaluation.trajectories) != count):
        raise ValueError("Reflective evaluation requires one trajectory per example.")
    for output, score in zip(evaluation.outputs, evaluation.scores, strict=True):
        if not isinstance(score, int | float) or not math.isfinite(score):
            raise ValueError("Every benchmark example needs a finite official score.")
        seconds = output.get("elapsed_seconds") if isinstance(output, dict) else None
        if not isinstance(seconds, int | float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Every benchmark output needs a finite, nonnegative elapsed_seconds duration.")
    json.dumps(evaluation.outputs, allow_nan=False)


class RecordedAdapter:
    """Observe task execution without changing the benchmark's solver or reward."""

    def __init__(self, definition: BenchmarkDefinition, directory: Path, seed: int):
        """Keep the official adapter and the exact split membership for logging."""
        self.definition = definition
        self.directory = directory
        self.seed = seed
        self.repetition = 0
        self.phase: str | None = None
        self.propose_new_texts: ProposalFn | None = None
        self._train_ids = {str(row["id"]) for row in definition.trainset}
        self._val_ids = {str(row["id"]) for row in definition.valset}
        policy = definition.runtime.get("task_continuation")
        self.windows = TaskWindows(directory, policy["width"]) if policy else None

    def evaluate(self, batch: list[dict], candidate: dict[str, str], capture_traces: bool = False) -> EvaluationBatch:
        """Record episode latency separately from concurrent batch throughput."""
        ids = {str(row["id"]) for row in batch}
        phase = self.phase
        if phase is None:
            if ids <= self._train_ids:
                phase = "train"
            elif ids <= self._val_ids:
                phase = "val"
            else:
                raise ValueError("Optimization tried to evaluate records outside the training/validation splits.")
        set_context = getattr(self.definition.adapter, "set_evaluation_context", None)
        if set_context is not None:
            set_context(split=phase, repetition=self.repetition, seed=self.seed + self.repetition)
        started = time.perf_counter()
        if self.windows is None:
            evaluated = self.definition.adapter.evaluate(batch, deepcopy(candidate), capture_traces=capture_traces)
            elapsed = time.perf_counter() - started
        else:
            evaluated, elapsed = self.windows.evaluate(
                self.definition.adapter,
                batch,
                deepcopy(candidate),
                capture_traces,
                [phase, self.repetition, self.seed],
                validate_evaluation,
            )
        validate_evaluation(evaluated, len(batch), capture_traces)
        self.last_batch_elapsed = elapsed
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "task-timings.jsonl").open("a") as stream:
            for record, output, score in zip(batch, evaluated.outputs, evaluated.scores, strict=True):
                stream.write(
                    json.dumps(
                        {
                            "id": str(record["id"]),
                            "split": phase,
                            "repetition": self.repetition,
                            "candidate_sha256": digest(candidate),
                            "score": score,
                            "elapsed_seconds": output["elapsed_seconds"],
                            "error": output.get("error"),
                            "batch_elapsed_seconds": elapsed,
                            "batch_count": len(batch),
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
        return evaluated

    def make_reflective_dataset(
        self, candidate: dict, eval_batch: EvaluationBatch, components_to_update: list[str]
    ) -> Any:
        """Forward the benchmark's real trace-to-feedback mapping unchanged."""
        return self.definition.adapter.make_reflective_dataset(candidate, eval_batch, components_to_update)

    def get_adapter_state(self) -> dict[str, Any]:
        """Preserve optional upstream state in GEPA checkpoints."""
        getter = getattr(self.definition.adapter, "get_adapter_state", None)
        state = deepcopy(getter()) if getter is not None else {}
        return {"adapter": state, "continuation": self.windows.get_state()} if self.windows else state

    def set_adapter_state(self, state: dict[str, Any]) -> None:
        """Restore upstream state when the official adapter exposes that hook."""
        if self.windows and state:
            self.windows.set_state(state["continuation"])
            state = state["adapter"]
        setter = getattr(self.definition.adapter, "set_adapter_state", None)
        if setter is not None:
            setter(deepcopy(state))
        elif state:
            raise ValueError("Stored benchmark state cannot be restored by this adapter.")


def evaluate_candidate(
    definition: BenchmarkDefinition,
    candidate: dict[str, str],
    records: list[dict],
    directory: Path,
    identity: dict[str, Any],
    *,
    split: str,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate a fixed candidate with reusable, verified per-repetition evidence.

    Args:
        definition: Benchmark and official adapter.
        candidate: Frozen harness prompts.
        records: Exact ordered examples for this evaluation.
        directory: Evaluation evidence directory.
        identity: Model, data and harness settings common to compared methods.
        split: Training pilot or held-out test label.
        repetitions: Number of independent benchmark-protocol trials.
        seed: Fixed seed shared across method arms.

    Returns:
        Scores, benchmark-specific aggregate metrics, latency and throughput.
    """
    contract = {
        "schema_version": 1,
        "identity": identity,
        "candidate": candidate,
        "records_sha256": digest(records),
        "ids": [str(row["id"]) for row in records],
        "split": split,
        "repetitions": repetitions,
        "seed": seed,
    }
    ensure_contract(directory, "evaluation-contract.json", contract)
    batches: list[EvaluationBatch] = []
    total_elapsed = 0.0
    observer = RecordedAdapter(definition, directory, seed)
    observer.phase = split
    for repetition in range(repetitions):
        path = directory / f"repetition-{repetition:03d}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            payload = saved["payload"]
            if saved.get("sha256") != digest(payload) or payload.get("contract_sha256") != digest(contract):
                raise ValueError(f"Stored evaluation evidence changed: {path}")
            if payload.get("repetition") != repetition:
                raise ValueError("Stored evaluation has a different repetition index.")
            evaluated = EvaluationBatch(
                outputs=payload["outputs"],
                scores=payload["scores"],
                objective_scores=payload.get("objective_scores"),
            )
            validate_evaluation(evaluated, len(records))
            elapsed = payload["elapsed_seconds"]
            if not isinstance(elapsed, int | float) or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Stored evaluation batch duration is invalid.")
        else:
            observer.repetition = repetition
            if observer.windows:
                observer.windows.scope, observer.windows.ordinal = f"repetition-{repetition}", 0
            started = time.perf_counter()
            evaluated = observer.evaluate(records, candidate)
            elapsed = observer.last_batch_elapsed if observer.windows else time.perf_counter() - started
            payload = {
                "contract_sha256": digest(contract),
                "repetition": repetition,
                "outputs": evaluated.outputs,
                "scores": evaluated.scores,
                "objective_scores": evaluated.objective_scores,
                "elapsed_seconds": elapsed,
            }
            atomic_json(path, {"sha256": digest(payload), "payload": payload})
        batches.append(evaluated)
        total_elapsed += elapsed
    durations = [output["elapsed_seconds"] for batch in batches for output in batch.outputs]
    scores = [float(score) for batch in batches for score in batch.scores]
    summarize = getattr(definition.adapter, "summarize_evaluation", None)
    metrics = (
        summarize(records, batches) if summarize is not None else {definition.metric_name: statistics.fmean(scores)}
    )
    summary = {
        "schema_version": 1,
        "candidate_sha256": digest(candidate),
        "example_count": len(records),
        "repetitions": repetitions,
        "mean_score": statistics.fmean(scores),
        "metrics": metrics,
        "repetition_mean_scores": [statistics.fmean(batch.scores) for batch in batches],
        "timing": {
            "attempt_count": len(durations),
            "mean_seconds": statistics.fmean(durations),
            "median_seconds": statistics.median(durations),
            "p95_seconds": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
            "failed_attempts": sum(bool(output.get("error")) for batch in batches for output in batch.outputs),
            "recorded_batch_seconds": total_elapsed,
            "tasks_per_hour": len(durations) * 3600 / total_elapsed,
        },
    }
    json.dumps(summary, allow_nan=False)
    atomic_json(directory / "summary.json", summary)
    return summary


def _starting_baseline(
    definition: BenchmarkDefinition,
    root: Path,
    identity: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Share the initial harness result across matched methods and budgets."""
    key = digest({"identity": identity, "candidate": definition.seed_candidate, "seed": seed})
    directory = root.parent / "benchmark-baselines" / definition.name / key
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / f".{key}.lock").open("a") as lock:
        # Wait for a matched run that evaluates the same baseline, then reuse its saved repetitions.
        # Repeat the waiting message so that a stuck holder shows in the log.
        started = last_message = None
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                now = time.monotonic()
                started = now if started is None else started
                if last_message is None or now - last_message >= 600:
                    print(
                        f"Waiting {int((now - started) / 60)} min for another run to finish "
                        f"the shared starting baseline {key}.",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_message = now
                time.sleep(1)
        return evaluate_candidate(
            definition,
            definition.seed_candidate,
            definition.testset,
            directory,
            identity,
            split="test",
            repetitions=definition.test_repetitions,
            seed=seed,
        )


def _run_condition(
    definition: BenchmarkDefinition,
    models: BenchmarkModels,
    args: argparse.Namespace,
    identity: dict[str, Any],
    condition: str,
) -> dict[str, Any]:
    """Hold one exclusive writer lock for each resumable optimization directory."""
    root = args.run_dir / "optimizer-pilot" if args.mode == "optimizer-pilot" else args.run_dir
    root.mkdir(parents=True, exist_ok=True)
    label = run_label(args, condition)
    with (root / f".{label}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is running {label} in {args.run_dir}.") from exc
        return _run_condition_locked(definition, models, args, identity, condition)


def _run_condition_locked(
    definition: BenchmarkDefinition,
    models: BenchmarkModels,
    args: argparse.Namespace,
    identity: dict[str, Any],
    condition: str,
) -> dict[str, Any]:
    """Freeze the selected winner, withholding all held-out work from optimizer pilots."""
    pilot = args.mode == "optimizer-pilot"
    label = run_label(args, condition)
    directory = args.run_dir / "optimizer-pilot" / label if pilot else args.run_dir / label
    component_kinds = definition.component_kinds or dict.fromkeys(definition.seed_candidate, "system_prompt")
    template_family = cast(TemplateFamily, resolve_template_family(args.template_family, models.solver_model))
    settings = variant_settings(args, condition)
    trainset = definition.trainset[: args.pilot_size] if pilot else definition.trainset
    selection_set = trainset if pilot else definition.valset
    batch_size = min(args.reflection_minibatch_size, len(trainset))
    if condition == "clustered_minibatches":
        if batch_size != CLUSTERED_MINIBATCH_SIZE:
            raise ValueError(
                f"clustered_minibatches needs --reflection-minibatch-size {CLUSTERED_MINIBATCH_SIZE} "
                f"and at least {CLUSTERED_MINIBATCH_SIZE} training tasks (--pilot-size in a pilot); got {batch_size}"
            )
        if definition.describe_failure is None:
            raise ValueError(f"{definition.name} does not define describe_failure, which clustered_minibatches needs")
        if not os.environ.get("DEEPINFRA_API_KEY"):
            raise ValueError("set DEEPINFRA_API_KEY: clustered_minibatches embeds the failure causes with DeepInfra")
    budget = optimizer_budget(args, definition.max_candidate_proposals)
    patience = None if pilot else args.early_stopping_patience
    proposer_identity_kwargs = deepcopy(models.proposer_kwargs)
    if definition.runtime.get("task_continuation") and "api_base" in proposer_identity_kwargs:
        proposer_identity_kwargs["api_base"] = stable_api_base_identity(proposer_identity_kwargs["api_base"])
    # FOREST strategies write their own prompts. The other conditions render these per-component templates.
    own_prompts = condition in FOREST_CONDITIONS and condition not in VANILLA_PROMPT_CONDITIONS
    reflection_templates = {} if own_prompts else definition.reflection_prompt_templates
    contract = {
        "schema_version": 2,
        "identity": identity,
        "condition": condition,
        # Only a non-default react_v2 level gets a label, so other contracts keep their digest.
        **({"run_label": label} if label != condition else {}),
        "mode": args.mode,
        "selection_split": "train" if pilot else "val",
        "optimization_data": {
            "train_ids": [str(row["id"]) for row in trainset],
            "selection_ids": [str(row["id"]) for row in selection_set],
        },
        "proposer": {
            "model": models.proposer_model,
            "revision": experiment_model_version(models.proposer_model),
            "kwargs": proposer_identity_kwargs,
            "runtime": definition.optimizer_runtime,
        },
        "optimizer": {
            **settings,
            **budget,
            # Only a run with early stopping records it, so other contracts keep their digest.
            **({"early_stopping_patience": patience} if patience is not None else {}),
            "reflection_minibatch_size": batch_size,
            "skip_perfect_score": not pilot,
            "seed": args.seed,
            "template_family": template_family,
            "component_kinds": component_kinds,
            **(
                {"templates": {kind: template.run_contract() for kind, template in definition.templates.items()}}
                if definition.templates
                else {}
            ),
            "stateless_selector_policy": (
                stateless_selector_policy_contract(settings["stateless_action_selection"])
                if settings["stateless_action_selection"]
                else None
            ),
            **(
                {"counterfactual_policy": counterfactual_policy_contract(custom_templates=bool(reflection_templates))}
                if condition == "counterfactual"
                else {}
            ),
            **(
                {"clustered_minibatch_policy": clustered_minibatch_policy()}
                if condition == "clustered_minibatches"
                else {}
            ),
            **({"reflection_prompt_templates": reflection_templates} if reflection_templates else {}),
        },
    }
    ensure_contract(directory, RUN_CONTRACT_FILENAME, contract)
    pilot_evidence_path = directory / "optimizer-pilot-evidence.json"
    pilot_observer = OptimizerPilotEvidence(digest(contract)) if pilot else None
    winner_path = directory / ("pilot-winner.json" if pilot else "frozen-winner.json")
    if winner_path.exists():
        winner = json.loads(winner_path.read_text())
        if winner.get("contract_sha256") != digest(contract) or winner.get("candidate_sha256") != digest(
            winner.get("candidate")
        ):
            raise ValueError("Frozen validation winner no longer matches its run contract.")
        if pilot:
            evidence = json.loads(pilot_evidence_path.read_text())
            if (
                evidence.get("contract_sha256") != digest(contract)
                or not evidence.get("completed_cycles")
                or winner.get("pilot_evidence_sha256") != digest(evidence)
            ):
                raise ValueError("Optimizer pilot completion evidence no longer matches its winner and run contract")
        candidate = winner["candidate"]
    else:
        adapter = RecordedAdapter(definition, directory, args.seed)
        proposer_kwargs = {
            **deepcopy(models.proposer_kwargs),
            **provider_retry_kwargs(directory / PROVIDER_ATTEMPT_LOG, OPTIMIZER_ROLE),
            "response_journal_path": str(directory / "responses.sqlite"),
            "response_journal_namespace": OPTIMIZER_ROLE,
        }
        strategy, action_selector = None, None
        if condition in FOREST_CONDITIONS:
            strategy, _ = build_react_v2_strategy(
                reflection_model=models.proposer_model,
                task_model=models.solver_model,
                lm_kwargs=proposer_kwargs,
                level=settings["reflection_level"],
                edit_tool_set=settings["edit_tool_set"] or BROAD_EDIT_TOOL_SET,
                controller_selection=settings["controller_selection"] or "verbalized",
                jev_provider="openrouter" if definition.runtime.get("hosted_api") else "typesafe",
                jev_evidence_representation=definition.runtime.get("jev_evidence_representation"),
                editor_mode=settings["editor_mode"] or "react",
                proposal_policy=settings["proposal_policy"] or "independent",
                react_max_iterations=settings["react_max_iterations"],
                react_max_tool_calls=settings["react_max_tool_calls"],
                template_family=template_family,
                component_kinds=component_kinds,
                templates=definition.templates,
                rng=random.Random(args.seed),
                manifestor_temperature=proposer_kwargs.get("temperature"),
                strategy_cls=(
                    DIRECTED_STRATEGIES[condition] if condition in DIRECTED_CONDITIONS else ThreeRoleReflectionLM
                ),
            )
        if condition == "counterfactual":
            # The front door binds the run RNG, as for the stateless action arm.
            strategy = CounterfactualReflectionLM(LM(models.proposer_model, **proposer_kwargs))
        if settings["stateless_action_selection"]:
            kinds = set(component_kinds.values())
            if len(kinds) != 1:
                raise ValueError("Stateless action conditions require one shared component template kind")
            template = {**TEMPLATE_FAMILIES[template_family], **definition.templates}[next(iter(kinds))]
            actions = [
                StatelessActionConstraint(spec, section, template)
                for section in template.sections
                for spec in SEMANTIC_ACTIONS
            ]
            if condition == "random":
                action_selector = RandomActionSelector(actions, rng=random.Random(args.seed))
            else:
                action_selector = VerbalizedActionSelector(
                    actions,
                    lm=LM(
                        models.proposer_model,
                        **{**proposer_kwargs, "response_journal_namespace": "stateless-controller"},
                    ),
                    rng=random.Random(args.seed),
                )
        sampling, selection = proposal_strategies(args)
        callbacks = [cast(GEPACallback, pilot_observer)] if pilot_observer is not None else []
        if adapter.windows:
            callbacks.append(cast(GEPACallback, adapter.windows))
        batch_sampler = IndependentEpochShuffledBatchSampler(minibatch_size=batch_size, seed=args.seed)
        if condition == "clustered_minibatches":
            batch_sampler = ClusteredFailureBatchSampler(
                seed=args.seed,
                lm=LM(models.proposer_model, **{**proposer_kwargs, "response_journal_namespace": "failure-causes"}),
                describe_failure=cast(Callable[[dict[str, Any]], str], definition.describe_failure),
            )
            callbacks.append(cast(GEPACallback, batch_sampler))
        stoppers = (
            [MaxCandidateProposalsStopper(budget["max_optimizer_iterations"])]
            if budget["max_optimizer_iterations"] is not None
            else []
        )
        if patience is not None:
            stoppers.append(NoImprovementStopper(patience))
        if adapter.windows:
            stoppers.append(lambda _state: pause_due())
        result = optimize(
            seed_candidate=deepcopy(definition.seed_candidate),
            trainset=trainset,
            valset=selection_set,
            adapter=adapter,
            callbacks=callbacks or None,
            reflection_lm=LM(models.proposer_model, **proposer_kwargs),
            reflection_strategy=strategy,
            reflection_prompt_template=reflection_templates or None,
            action_selector=cast(ActionSelector[StatelessActionConstraint] | None, action_selector),
            candidate_selection_strategy=settings["candidate_selection"],
            frontier_type=settings["frontier_type"],
            module_selector=settings["module_selector"],
            batch_sampler=batch_sampler,
            sampling_strategy=sampling,
            selection_strategy=selection,
            acceptance_criterion=settings["acceptance"],
            use_merge=settings["merge"],
            max_merge_invocations=settings["max_merge_invocations"],
            skip_perfect_score=not pilot,
            max_metric_calls=budget["max_metric_calls"],
            stop_callbacks=stoppers or None,
            run_dir=str(directory),
            seed=args.seed,
            raise_on_exception=True,
            val_evaluation_policy="full_eval",
            write_agent_state=True,
            track_best_outputs=True,
            cache_evaluation=False,
            component_kinds=component_kinds,
            template_family=template_family,
            use_wandb=bool(args.wandb_project),
            wandb_init_kwargs={
                "project": args.wandb_project,
                "entity": args.wandb_entity,
                "name": f"{definition.name}-{label}",
                "mode": "offline",
                "config": contract,
            },
        )
        if adapter.windows:
            check_pause()
        candidate = result.best_candidate
        if not isinstance(candidate, dict) or set(candidate) != set(definition.seed_candidate):
            raise ValueError("GEPA returned an invalid benchmark harness candidate.")
        evidence = pilot_observer.completion_evidence() if pilot_observer is not None else None
        winner = {
            "contract_sha256": digest(contract),
            "candidate": candidate,
            "candidate_sha256": digest(candidate),
            "training_score" if pilot else "validation_score": result.best_score,
            "selection_split": "train" if pilot else "val",
            "best_idx": result.best_idx,
            "total_metric_calls": result.total_metric_calls,
        }
        if evidence is not None:
            atomic_json(pilot_evidence_path, evidence)
            winner["pilot_evidence_sha256"] = digest(evidence)
        atomic_json(directory / "candidates.json", result.to_dict())
        atomic_json(winner_path, winner)
    if pilot:
        summary = {"condition": condition, "mode": "optimizer-pilot", "winner": winner}
        atomic_json(directory / "summary.json", summary)
        return summary
    test = evaluate_candidate(
        definition,
        candidate,
        definition.testset,
        directory / "heldout",
        identity,
        split="test",
        repetitions=definition.test_repetitions,
        seed=args.seed,
    )
    baseline = _starting_baseline(definition, args.run_dir, identity, args.seed)
    summary = {
        "condition": condition,
        "winner": winner,
        "test": test,
        "baseline": baseline,
        "improvement": test["mean_score"] - baseline["mean_score"],
    }
    atomic_json(directory / "summary.json", summary)
    return summary


def run_cli(
    *,
    benchmark_name: str,
    build_benchmark: BenchmarkBuilder,
    add_arguments: Callable[[argparse.ArgumentParser], None],
    argv: list[str] | None = None,
    configure_models: Callable[[argparse.Namespace, BenchmarkModels], BenchmarkModels] | None = None,
    model_calls: Callable[[argparse.Namespace], bool] | None = None,
) -> int:
    """Execute a benchmark using shared model, split and held-out conventions.

    Args:
        benchmark_name: Stable CLI and output-directory name.
        build_benchmark: Builder for the official adapter and pinned data.
        add_arguments: Callback adding benchmark-specific CLI flags.
        argv: Explicit arguments for tests; None reads the process arguments.
        configure_models: Optional benchmark-specific role budget configuration.
        model_calls: Optional check of whether the parsed run sends model requests; None means it does.

    Returns:
        Zero after all requested stages finish and verified results are saved.
    """
    parser = build_parser(benchmark_name, add_arguments)
    args = parser.parse_args(argv)
    for key in (
        "max_metric_calls",
        "early_stopping_patience",
        "reflection_minibatch_size",
        "max_workers",
        "pilot_size",
        "pilot_proposals",
        "proposal_count",
        "parent_count",
        "proposal_top_k",
        "react_max_iterations",
        "react_max_tool_calls",
        "train_limit",
        "val_limit",
        "test_limit",
    ):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    conditions = selected_conditions(args)
    if args.mode in {"optimize", "optimizer-pilot"}:
        try:
            for condition in conditions:
                variant_settings(args, condition)
        except ValueError as exc:
            parser.error(str(exc))
    models = resolve_models(args, model_calls=model_calls is None or model_calls(args))
    if configure_models is not None:
        models = configure_models(args, models)
        if getattr(args, "_api_profile", None) is None:
            validate_benchmark_model_pair(models.solver_model, models.proposer_model)
    api_profile = getattr(args, "_api_profile", None)
    definition = build_benchmark(args, models)
    if api_profile is not None:
        width = args.max_workers if benchmark_name in {"hotpotqa", "decisionbench", "taubench", "terminalbench"} else 1
        definition = replace(
            definition,
            runtime={
                **definition.runtime,
                "hosted_api": api_profile,
                "task_continuation": {"policy": POLICY, "width": width},
            },
            optimizer_runtime={**definition.optimizer_runtime, "hosted_api": api_profile},
        )
    validate_definition(definition)
    if args.mode in {"optimize", "optimizer-pilot"} and {"random", "action", "counterfactual"}.intersection(conditions):
        if args.module_selector == "all" and len(definition.seed_candidate) > 1:
            parser.error(
                "Stateless random/action/counterfactual conditions require one module per proposal; "
                "use --module-selector round_robin"
            )
        if {"random", "action"}.intersection(conditions) and len(set(definition.component_kinds.values())) > 1:
            parser.error("Stateless random/action conditions require one shared component template kind")
    if args.mode in {"optimize", "optimizer-pilot"}:
        try:
            optimizer_budget(args, definition.max_candidate_proposals)
        except ValueError as exc:
            parser.error(str(exc))
    if args.mode == "optimize" and args.max_metric_calls is None and definition.max_candidate_proposals is None:
        parser.error("Optimization requires a metric-call or candidate-proposal budget")
    full_identity = benchmark_data_identity(
        source=definition.source, trainset=definition.trainset, valset=definition.valset, testset=definition.testset
    )
    definition = replace(
        definition,
        trainset=definition.trainset[: args.train_limit],
        valset=definition.valset[: args.val_limit],
        testset=definition.testset[: args.test_limit],
    )
    solver_identity_kwargs = deepcopy(models.solver_kwargs)
    if api_profile is not None and "api_base" in solver_identity_kwargs:
        solver_identity_kwargs["api_base"] = stable_api_base_identity(solver_identity_kwargs["api_base"])
    if PROVIDER_RETRY_KEY in solver_identity_kwargs:
        solver_identity_kwargs[PROVIDER_RETRY_KEY]["log_path"] = None
    identity = {
        "benchmark": definition.name,
        "implementation": implementation_identity(benchmark_name),
        "seed_candidate": definition.seed_candidate,
        "full_data": full_identity,
        "data": benchmark_data_identity(
            source=definition.source, trainset=definition.trainset, valset=definition.valset, testset=definition.testset
        ),
        "runtime": definition.runtime,
        "max_workers": args.max_workers,
        "test_repetitions": definition.test_repetitions,
        "solver": {
            "model": models.solver_model,
            "revision": experiment_model_version(models.solver_model),
            "kwargs": solver_identity_kwargs,
        },
        "provider_retry_policy": PROVIDER_RETRY_POLICY,
    }
    try:
        return _execute_stages(args, definition, models, identity, conditions)
    except AllocationPause:
        path = os.environ.get("GEPA_PAUSE_RECEIPT")
        if path is None:
            raise
        atomic_json(Path(path), {"state": "paused", "policy": POLICY, "reason": "allocation_deadline"})
        return PAUSED_EXIT_CODE


def _execute_stages(args, definition, models, identity, conditions) -> int:
    """Keep a drained allocation distinct from a completed scientific experiment."""
    if definition.runtime.get("task_continuation"):
        check_pause()
    if args.mode == "pilot":
        summary = evaluate_candidate(
            definition,
            definition.seed_candidate,
            definition.trainset[: args.pilot_size],
            args.run_dir / "pilot",
            identity,
            split="train",
            repetitions=1,
            seed=args.seed,
        )
    elif args.mode == "baseline":
        summary = _starting_baseline(definition, args.run_dir, identity, args.seed)
    else:
        summary = {condition: _run_condition(definition, models, args, identity, condition) for condition in conditions}
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0
