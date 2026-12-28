"""Clustered minibatches: fill a minibatch with failures from different failure modes.

Every failed training attempt enters one pool. The reflection model writes the
cause of each failure in one line, an embedding model embeds that line, and
similar causes form a cluster. A clustered minibatch takes four failures at
random from each of the four most common clusters. When a cluster has fewer than
four, the next most common clusters fill the remaining slots.

Minibatches are random until the pool can fill one. After that, one in every
four stays random, so tasks that did not fail yet can still enter the pool.
Only the choice of the minibatch changes; the rest of the loop is vanilla GEPA.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Mapping
from typing import Any

from examples.common.prompt_diversity import EMBEDDING_MODEL, embedder
from gepa.core.callbacks import EvaluationEndEvent, EvaluationStartEvent
from gepa.core.data_loader import DataLoader
from gepa.core.state import GEPAState
from gepa.lm import LM
from gepa.response_journal import canonical_request_digest, response_journal_scope
from gepa.strategies.batch_sampler import IndependentEpochShuffledBatchSampler

logger = logging.getLogger(__name__)

CLUSTERS_PER_MINIBATCH = 4
FAILURES_PER_CLUSTER = 4
CLUSTERED_MINIBATCH_SIZE = CLUSTERS_PER_MINIBATCH * FAILURES_PER_CLUSTER
# A failure joins the closest cluster at or above this cosine similarity. The value is not calibrated.
CLUSTER_SIMILARITY = 0.7
# After this many clustered minibatches in a row, the next one is random.
CLUSTERED_IN_A_ROW = 3
PASS_SCORE = 1.0

CAUSE_PROMPT = """An AI agent failed the task below. Find the main cause of the failure.

{failure}

Write the cause in one line. Say what the agent did wrong, in general terms that would also fit the same mistake \
in another task. Do not name the task. Reply with that line only."""


def clustered_minibatch_policy() -> dict[str, Any]:
    """Describe the settings that decide which failures fill a clustered minibatch."""
    return {
        "version": 1,
        "algorithm": "clustered_failures",
        "clusters_per_minibatch": CLUSTERS_PER_MINIBATCH,
        "failures_per_cluster": FAILURES_PER_CLUSTER,
        "pool": "every_failed_training_attempt",
        "pass_score": PASS_SCORE,
        "pick": "uniform_without_replacement",
        "clustering": "online_closest_centroid",
        "cluster_similarity": CLUSTER_SIMILARITY,
        "clustered_in_a_row": CLUSTERED_IN_A_ROW,
        "embedding_model": EMBEDDING_MODEL,
        "cause_prompt": CAUSE_PROMPT,
    }


class ClusteredFailureBatchSampler(IndependentEpochShuffledBatchSampler[Any, dict[str, Any]]):
    """Sample minibatches from failure clusters. Register it as a callback too, to see the evaluations."""

    def __init__(
        self,
        seed: int,
        lm: LM,
        describe_failure: Callable[[dict[str, Any]], str],
        embed: Callable[[str], list[float] | None] | None = None,
    ) -> None:
        """Start with an empty failure pool.

        Args:
            seed: Experiment seed. The random minibatches match those of the other conditions.
            lm: Reflection model that writes the cause of each failure.
            describe_failure: Turns one failed trajectory into the text that the model reads.
            embed: Embeds one cause. Defaults to the Qwen3 embedding model.
        """
        super().__init__(CLUSTERED_MINIBATCH_SIZE, seed)
        self.lm = lm
        self.describe_failure = describe_failure
        self.embed = embed or embedder(EMBEDDING_MODEL)
        # A separate stream, so that picks do not change the random minibatches.
        self.pick_rng = random.Random(f"clustered-minibatches:{seed}")
        self.started: list[list[dict[str, Any]]] = []
        self.finished: list[tuple[list[dict[str, Any]], list[float], list[dict[str, Any]]]] = []
        self.unnamed: list[tuple[str, str]] = []  # (task id, failure text)
        self.clusters: list[dict[str, Any]] = []  # {"sum": vector, "failures": [(task id, cause)]}
        self.clustered_in_a_row = 0

    def contract(self) -> dict[str, Any]:
        """Describe the random and the clustered part of the sampling policy."""
        return {**super().contract(), "clustered": clustered_minibatch_policy()}

    def on_evaluation_start(self, event: EvaluationStartEvent) -> None:
        """Remember the tasks of a training evaluation, because the end event does not carry them."""
        if event["capture_traces"]:
            self.started.append(event["inputs"])

    def on_evaluation_end(self, event: EvaluationEndEvent) -> None:
        """Keep a finished training evaluation. Evaluations end in the order in which they start."""
        if not event["has_trajectories"]:
            return
        inputs, trajectories = self.started.pop(0), event["trajectories"] or []
        # Identical proposals share one evaluation, which is reported once for each of them.
        if not any(trajectories is seen for _, _, seen in self.finished):
            self.finished.append((inputs, event["scores"], trajectories))

    def _collect_failures(self) -> None:
        """Move the failed attempts of finished evaluations to the list of failures without a cause.

        This does not run in the callbacks, because GEPA logs and ignores errors raised there.
        """
        for inputs, scores, trajectories in self.finished:
            for record, score, trajectory in zip(inputs, scores, trajectories, strict=True):
                if score < PASS_SCORE:
                    self.unnamed.append((str(record["id"]), self.describe_failure(trajectory)))
        self.finished = []

    def _embed_cause(self, scope: str, index: int, cause: str) -> list[float] | None:
        """Embed a cause, or read its vector from the response journal when an interrupted iteration resumes."""
        journal = getattr(self.lm, "_response_journal", None)
        if journal is None:
            return self.embed(cause)
        digest = canonical_request_digest({"model": EMBEDDING_MODEL, "input": cause})
        recorded = journal.load(scope, index, digest)
        if recorded is not None:
            return recorded["vector"]
        vector = self.embed(cause)
        if vector is not None:
            usage = {"cost": 0.0, "tokens_in": 0, "tokens_out": 0}
            journal.store(scope, index, digest, {"vector": vector, "usage": usage})
        return vector

    def _name_and_cluster(self, scope: str) -> None:
        """Write and embed the cause of each new failure, then add the failure to a cluster.

        Args:
            scope: Response-journal scope. An interrupted iteration reads the same causes and vectors on resume.
        """
        if not self.unnamed:
            return
        prompts = [[{"role": "user", "content": CAUSE_PROMPT.format(failure=text)}] for _, text in self.unnamed]
        with response_journal_scope(scope):
            answers = self.lm.batch_complete(prompts)
        for index, ((task_id, _), answer) in enumerate(zip(self.unnamed, answers, strict=True)):
            cause = next((line.strip() for line in answer.splitlines() if line.strip()), None)
            if cause is None:
                # The journal returns the same answer on resume, so an error here would block the run for good.
                logger.warning("No cause was written for a failure of task %s; it is left out of the pool.", task_id)
                continue
            vector = self._embed_cause(f"{scope}-vectors", index, cause)
            if vector is None:
                raise RuntimeError(f"Could not embed the cause of a failure of task {task_id}")
            self._add_to_cluster(task_id, cause, vector)
        self.unnamed = []

    def _add_to_cluster(self, task_id: str, cause: str, vector: list[float]) -> None:
        """Add a failure to the closest cluster, or open a new one when none is similar enough."""

        def similarity(cluster: dict[str, Any]) -> float:
            # The failure vector has length 1, so only the centroid needs scaling.
            total = cluster["sum"]
            return sum(x * y for x, y in zip(total, vector, strict=True)) / (math.hypot(*total) or 1.0)

        closest = max(self.clusters, key=similarity, default=None)
        if closest is None or similarity(closest) < CLUSTER_SIMILARITY:
            self.clusters.append({"sum": list(vector), "failures": [(task_id, cause)]})
        else:
            closest["sum"] = [x + y for x, y in zip(closest["sum"], vector, strict=True)]
            closest["failures"].append((task_id, cause))

    def _pick_failures(self) -> list[str]:
        """Pick the task ids of a clustered minibatch, most common cluster first."""
        picked: list[str] = []
        for cluster in sorted(self.clusters, key=lambda cluster: -len(cluster["failures"])):
            slots = min(FAILURES_PER_CLUSTER, len(cluster["failures"]), CLUSTERED_MINIBATCH_SIZE - len(picked))
            picked += [task_id for task_id, _ in self.pick_rng.sample(cluster["failures"], slots)]
        return picked

    def next_minibatch_ids(self, loader: DataLoader[Any, dict[str, Any]], state: GEPAState) -> list[Any]:
        """Return a clustered minibatch, or a random one while the pool is small and once in every four."""
        # Always advance the shuffle, so that a random minibatch equals the one that vanilla GEPA draws here.
        shuffled = super().next_minibatch_ids(loader, state)
        self._collect_failures()
        self._name_and_cluster(f"clustered-minibatches-{state.i}-{self._calls_in_iteration}")
        available = sum(min(FAILURES_PER_CLUSTER, len(cluster["failures"])) for cluster in self.clusters)
        if available < CLUSTERED_MINIBATCH_SIZE:
            return shuffled
        if self.clustered_in_a_row == CLUSTERED_IN_A_ROW:
            self.clustered_in_a_row = 0
            return shuffled
        self.clustered_in_a_row += 1
        ids = list(loader.all_ids())
        by_task = {str(record["id"]): data_id for data_id, record in zip(ids, loader.fetch(ids), strict=True)}
        return [by_task[task_id] for task_id in self._pick_failures()]

    def get_state(self) -> dict[str, Any]:
        """Save the failure pool, the clusters and the pick stream with the shuffle state."""
        self._collect_failures()
        return {
            **super().get_state(),
            "unnamed": list(self.unnamed),
            "clusters": [{"sum": list(c["sum"]), "failures": list(c["failures"])} for c in self.clusters],
            "clustered_in_a_row": self.clustered_in_a_row,
            "pick_rng_state": self.pick_rng.getstate(),
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Restore the failure pool. The parent class rejects a checkpoint of another sampling policy."""
        super().set_state(state)
        self.started, self.finished = [], []
        self.unnamed = list(state["unnamed"])
        self.clusters = [{"sum": list(c["sum"]), "failures": list(c["failures"])} for c in state["clusters"]]
        self.clustered_in_a_row = state["clustered_in_a_row"]
        self.pick_rng.setstate(state["pick_rng_state"])
