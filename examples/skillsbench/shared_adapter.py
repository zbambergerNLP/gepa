"""Adapt the SkillsBench BenchFlow harness to the shared benchmark record protocol."""

from __future__ import annotations

import math
import statistics
from typing import Any

from gepa.adapters.skillsbench_adapter import SkillsBenchAdapter, SkillsBenchExecutionError
from gepa.adapters.skillsbench_adapter.skillsbench_adapter import COMPONENT_NAME
from gepa.core.adapter import EvaluationBatch, ProposalFn


def describe_failure(trajectory: dict[str, Any]) -> str:
    """Return the task, the failed tests and the agent trace of one failed attempt."""
    error = f"Error: {trajectory['error']}\n\n" if trajectory["error"] else ""
    tests = "\n".join(f"- {test}" for test in trajectory["failed_tests"]) or "none reported"
    return (
        f"Task:\n{trajectory['task_prompt']}\n\n{error}"
        f"Failed tests:\n{tests}\n\nAgent trace:\n{trajectory['agent_trace'] or 'none'}"
    )


class SharedSkillsBenchAdapter:
    """Check records and splits, and add record fields to each BenchFlow result."""

    propose_new_texts: ProposalFn | None = None

    def __init__(self, adapter: SkillsBenchAdapter, records: list[dict[str, Any]]):
        self.adapter = adapter
        self.records = {record["id"]: dict(record) for record in records}
        self.split: str | None = None

    def set_evaluation_context(self, *, split: str, repetition: int, seed: int) -> None:
        """Record the split. BenchFlow has no request seed, so each repetition is a fresh job."""
        del seed
        if split not in {"train", "val", "test"} or repetition < 0:
            raise ValueError("Invalid SkillsBench evaluation context.")
        self.split = split

    def evaluate(
        self, batch: list[dict[str, Any]], candidate: dict[str, str], capture_traces: bool = False
    ) -> EvaluationBatch:
        """Run the adapter once per group of distinct tasks, in batch order."""
        if set(candidate) != {COMPONENT_NAME}:
            raise ValueError(f"SkillsBench candidates must contain only {COMPONENT_NAME!r}: {sorted(candidate)}")
        if any(self.records.get(record.get("id")) != record for record in batch):
            raise ValueError("SkillsBench task record drift.")
        if self.split is not None and any(record["split"] != self.split for record in batch):
            raise ValueError("SkillsBench task does not belong to the requested evaluation split.")
        if len({record["task_id"] for record in batch}) != len(batch):
            if any(record["split"] != "train" for record in batch):
                raise ValueError("Duplicate SkillsBench tasks are permitted only for padded training batches.")
            # The adapter runs each task once per call. Split at each repeated ID
            # so sampler padding gets fresh attempts without changing order.
            chunks: list[list[dict[str, Any]]] = [[]]
            seen: set[str] = set()
            for record in batch:
                if record["task_id"] in seen:
                    chunks.append([])
                    seen.clear()
                chunks[-1].append(record)
                seen.add(record["task_id"])
            attempts = [self.evaluate(chunk, candidate, capture_traces) for chunk in chunks]
            return EvaluationBatch(
                outputs=[output for attempt in attempts for output in attempt.outputs],
                scores=[score for attempt in attempts for score in attempt.scores],
                trajectories=[trace for attempt in attempts for trace in (attempt.trajectories or [])]
                if capture_traces
                else None,
                num_metric_calls=len(batch),
            )
        result = self.adapter.evaluate(
            [{"task_id": record["task_id"]} for record in batch], candidate, capture_traces=capture_traces
        )
        if len(result.outputs) != len(batch) or len(result.scores) != len(batch):
            raise SkillsBenchExecutionError("Incomplete SkillsBench trial evidence.")
        outputs = []
        for record, output in zip(batch, result.outputs, strict=True):
            if output["task_id"] != record["task_id"]:
                raise SkillsBenchExecutionError("SkillsBench result ordering changed.")
            outputs.append({**output, **record})
        return EvaluationBatch(
            outputs=outputs,
            scores=result.scores,
            trajectories=result.trajectories,
            num_metric_calls=result.num_metric_calls,
        )

    def make_reflective_dataset(self, candidate: dict, eval_batch: EvaluationBatch, components_to_update: list[str]):
        """Use the adapter's reflection records."""
        return self.adapter.make_reflective_dataset(candidate, eval_batch, components_to_update)

    def summarize_evaluation(self, records: list[dict[str, Any]], evaluations: list[EvaluationBatch]) -> dict[str, Any]:
        """Report pass-at-one across fresh repetitions using BenchFlow verifier rewards."""
        if not records or not evaluations:
            raise ValueError("Cannot summarize an empty SkillsBench evaluation.")
        if any(self.records.get(record.get("id")) != record for record in records):
            raise ValueError("SkillsBench summary records differ from the pinned task list.")
        ids = [record["id"] for record in records]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate SkillsBench summary task IDs.")
        means = []
        for evaluation in evaluations:
            if [output.get("id") for output in evaluation.outputs] != ids or len(evaluation.scores) != len(ids):
                raise ValueError("Incomplete or reordered SkillsBench evaluation.")
            for score in evaluation.scores:
                if type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError("SkillsBench score is not a finite number.")
            means.append(statistics.fmean(evaluation.scores))
        return {
            "pass_at_1": statistics.fmean(means),
            "repetition_pass_at_1": means,
            "sample_standard_deviation": statistics.stdev(means) if len(means) > 1 else None,
            "repetitions": len(means),
            "tasks_per_repetition": len(records),
            "score_source": "benchflow_verifier_reward",
        }
