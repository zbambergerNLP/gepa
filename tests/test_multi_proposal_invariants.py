# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""End-to-end invariants for the multi-proposal machinery (#369) on a fully
deterministic synthetic task — no network, no recorded cache, so it can drive
the NEW paths (PxN/SameParent/Independent sampling, Best/TopK selection, the
adapter batch_evaluate seam, evaluation caching) that the replay-based tests
cannot reach.

Invariants:
  I1 budget ledger == independently instrumented evaluator truth == result field
  I2 candidate count == 1 + accepted events; lineage indices sane
  I3 selection is margin-correct: accepted == min(K, improving); no dropped
     margin above the selection cutoff; rejection reasons truthful per class
  I4 evaluation event pairs balanced; one child-eval pair per proposal
  I5 trace records every task with scores; save/load round-trips; state consistent
  I6 batched adapters receive grouped calls
  I7 determinism: identical config -> identical outcome
"""

import json
import re
from collections import defaultdict
from itertools import pairwise

import pytest

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.core.state import GEPAState
from gepa.strategies.proposal_sampling import (
    IndependentSampling,
    PxNSampling,
    SameParentSampling,
    SingleMutationSampling,
)
from gepa.strategies.proposal_selection import AllImprovements, BestImprovement, TopKImprovements

TRAIN = [{"k": i} for i in range(10)]


def _level_of(candidate):
    return int(re.search(r"LEVEL=(\d+)", candidate["system_prompt"]).group(1))


class SyntheticAdapter:
    """score(candidate, example k) = 1.0 iff LEVEL >= k. Deterministic."""

    propose_new_texts = None

    def __init__(self):
        self.metric_calls = 0
        self.grouped_calls: list[int] = []

    def evaluate(self, batch, candidate, capture_traces=False):
        level = _level_of(candidate)
        self.metric_calls += len(batch)
        return EvaluationBatch(
            outputs=[f"out-l{level}-k{ex['k']}" for ex in batch],
            scores=[1.0 if level >= ex["k"] else 0.0 for ex in batch],
            trajectories=(
                [{"k": ex["k"], "feedback": f"level={level} needed k={ex['k']}"} for ex in batch]
                if capture_traces
                else None
            ),
            objective_scores=None,
            num_metric_calls=len(batch),
        )

    def make_reflective_dataset(self, candidate, eval_batch, components):
        return {c: [{"Feedback": t["feedback"]} for t in (eval_batch.trajectories or [])] for c in components}


class BatchedSyntheticAdapter(SyntheticAdapter):
    def batch_evaluate(self, items, *, capture_traces=True):
        self.grouped_calls.append(len(items))
        return [self.evaluate(batch, candidate, capture_traces=capture_traces) for candidate, batch in items]


class SyntheticReflectionLM:
    """child level = parent + (calls % 4): delta 0 children never improve, so
    acceptance and selection both do real work."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt):
        m = re.findall(r"LEVEL=(\d+)", prompt)
        parent_level = int(m[-1]) if m else 0
        delta = self.calls % 4
        self.calls += 1
        return f"```\nLEVEL={parent_level + delta}\n```"


class _EventLog:
    def __init__(self):
        self.by = defaultdict(list)

    def __getattr__(self, name):
        if name.startswith("on_"):

            def rec(e, n=name):
                self.by[n].append(dict(e))

            return rec
        raise AttributeError(name)


def _run(sampling, selection, adapter_cls, cache, run_dir):
    adapter = adapter_cls()
    log = _EventLog()
    result = gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=adapter,
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=400,
        sampling_strategy=sampling,
        selection_strategy=selection,
        cache_evaluation=cache,
        callbacks=[log],
        run_dir=str(run_dir),
        seed=0,
        display_progress_bar=False,
    )
    return result, adapter, log.by


def state_trace_entries(run_dir):
    state = GEPAState.load(str(run_dir))
    assert state.is_consistent()
    return [t for t in state.full_program_trace if "n_tasks" in t]


def _assert_invariants(result, adapter, by, run_dir, expect_tasks, topk):
    """Assert cross-cutting budget, lineage, event, and persistence invariants.

    Args:
        result: Completed optimization result.
        adapter: Test adapter exposing observed metric-call counts.
        by: Callback events grouped by event name.
        run_dir: Persisted run directory.
        expect_tasks: Expected proposal-task count for each iteration.
        topk: Expected upper bound on accepted proposals per iteration.
    """
    # I1 — budget truth
    budget = by["on_budget_updated"]
    assert budget, "no budget events"
    assert budget[-1]["metric_calls_used"] == adapter.metric_calls
    assert result.total_metric_calls == adapter.metric_calls
    for prev, cur in pairwise(budget):
        assert cur["metric_calls_used"] == prev["metric_calls_used"] + cur["metric_calls_delta"]
    assert budget[0]["metric_calls_used"] - budget[0]["metric_calls_delta"] == len(TRAIN)

    # I2 — candidates and lineage
    accepted = by["on_candidate_accepted"]
    assert len(result.candidates) == 1 + len(accepted)
    for e in accepted:
        assert all(0 <= pid < e["new_candidate_idx"] for pid in e["parent_ids"])

    # I2b — every accepted program index appears in the trace (no overwrite)
    traced = [idx for t in state_trace_entries(run_dir) for idx in t.get("new_program_indices", [])]
    assert sorted(traced) == list(range(1, len(result.candidates)))

    # I4 — event pairing
    n_prop = len(by["on_proposal_end"])
    assert len(by["on_evaluation_start"]) == len(by["on_evaluation_end"])
    assert len([e for e in by["on_evaluation_end"] if e.get("candidate_idx") is None]) == n_prop

    # I5 — trace + save/load
    entries = state_trace_entries(run_dir)
    assert entries, "no trace entries with task records"
    assert all(t["n_tasks"] == expect_tasks and len(t["tasks"]) == expect_tasks for t in entries)
    assert sum(1 for t in entries for task in t["tasks"] if "new_subsample_scores" in task) == n_prop
    assert all(t["selected_program_candidate"] == t["tasks"][0]["parent_idx"] for t in entries if t["tasks"])

    # I3 — margin-correct selection + truthful rejection classes
    rejected = by["on_candidate_rejected"]
    sel_dropped = [e for e in rejected if "not selected by the selection strategy" in e["reason"]]
    duplicates = [e for e in rejected if "Duplicate of another candidate" in e["reason"]]
    crit_rejected = [e for e in rejected if e not in sel_dropped and e not in duplicates]
    for e in sel_dropped:
        assert e["new_score"] > e["old_score"], "selection-dropped reason on a non-improving proposal"
    for e in crit_rejected:
        assert not e["new_score"] > e["old_score"], "criterion-rejection reason on an improving proposal"
    if topk is not None:
        acc_by_iter = defaultdict(int)
        for e in accepted:
            acc_by_iter[e["iteration"]] += 1
        margins_by_iter = {}
        it = 0
        for t in entries:
            it += 1
            margins_by_iter[it] = sorted(
                (
                    sum(task["new_subsample_scores"]) - sum(task["subsample_scores"])
                    for task in t["tasks"]
                    if "new_subsample_scores" in task
                ),
                reverse=True,
            )
        dup_by_iter = defaultdict(int)
        for e in duplicates:
            dup_by_iter[e["iteration"]] += 1
        for it, margins in margins_by_iter.items():
            improving = [m for m in margins if m > 0]
            expected = min(topk, len(improving))
            got = acc_by_iter.get(it, 0)
            # Identical selected children are deduplicated, so accepted may
            # fall below the naive expectation by exactly the duplicates removed.
            assert expected - dup_by_iter.get(it, 0) <= got <= expected
            drop_margins = [e["new_score"] - e["old_score"] for e in sel_dropped if e["iteration"] == it]
            if drop_margins and len(improving) >= topk:
                assert max(drop_margins) <= improving[topk - 1]

    # I6 — batched adapters get grouped calls in multi-task iterations
    if isinstance(adapter, BatchedSyntheticAdapter) and expect_tasks > 1:
        assert any(n > 1 for n in adapter.grouped_calls)

    # I7: proposal metadata is the order-independent correlation key used by
    # ActionDiversityCallback.
    for e in by["on_proposal_end"]:
        assert "metadata" in e and "proposal_id" in e["metadata"]
    for e in accepted + rejected:
        assert "metadata" in e


CONFIGS = [
    ("single-all-plain", SingleMutationSampling, AllImprovements, SyntheticAdapter, False, 1, None),
    ("pxn4x4-top2-plain", lambda: PxNSampling(p=4, n=4), lambda: TopKImprovements(k=2), SyntheticAdapter, False, 16, 2),
    ("pxn4x4-best-batched-cache", lambda: PxNSampling(p=4, n=4), BestImprovement, BatchedSyntheticAdapter, True, 16, 1),
    ("same4-all-batched", lambda: SameParentSampling(n=4), AllImprovements, BatchedSyntheticAdapter, False, 4, None),
    ("indep4-top2-cache", lambda: IndependentSampling(n=4), lambda: TopKImprovements(k=2), SyntheticAdapter, True, 4, 2),
]


@pytest.mark.parametrize("name,sampling,selection,adapter_cls,cache,expect_tasks,topk", CONFIGS, ids=[c[0] for c in CONFIGS])
def test_multi_proposal_invariants(tmp_path, name, sampling, selection, adapter_cls, cache, expect_tasks, topk):
    result, adapter, by = _run(sampling(), selection(), adapter_cls, cache, tmp_path / name)
    _assert_invariants(result, adapter, by, tmp_path / name, expect_tasks, topk)


def test_multi_proposal_determinism(tmp_path):
    r1, _a1, _ = _run(PxNSampling(p=4, n=4), TopKImprovements(k=2), SyntheticAdapter, False, tmp_path / "d1")
    r2, _a2, _ = _run(PxNSampling(p=4, n=4), TopKImprovements(k=2), SyntheticAdapter, False, tmp_path / "d2")
    assert r1.best_candidate == r2.best_candidate
    assert r1.total_metric_calls == r2.total_metric_calls
    assert len(r1.candidates) == len(r2.candidates)


def test_write_agent_state_multi_accept_one_dir_per_candidate(tmp_path):
    """A multi-accept iteration must archive EVERY accepted candidate, not just
    the last. Before the fix, all accepted candidates in one iteration shared a
    single ``iterations/<id>/`` anchor, so their meta/components/val_scores and
    outputs/trajectories overwrote one another and only the last survived.
    """
    run_dir = tmp_path / "multi_accept_agent_state"
    adapter = SyntheticAdapter()
    result = gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=adapter,
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=400,
        # SameParent(n=4) + AllImprovements → several accepts share one iteration.
        sampling_strategy=SameParentSampling(n=4),
        selection_strategy=AllImprovements(),
        run_dir=str(run_dir),
        write_agent_state=True,
        seed=0,
        display_progress_bar=False,
    )

    n_accepted = len(result.candidates) - 1  # excludes the seed
    assert n_accepted >= 2, "test needs an iteration that accepts >1 candidate"

    # Collect every accepted candidate dir (candidate_idx set, accepted True).
    iters_dir = run_dir / "iterations"
    accepted_idxs: list[int] = []
    dirs_by_candidate: dict[int, list[str]] = defaultdict(list)
    for meta_path in iters_dir.glob("*/meta.json"):
        meta = json.loads(meta_path.read_text())
        if meta.get("is_seed"):
            continue
        if meta.get("accepted") and meta.get("candidate_idx") is not None:
            ci = meta["candidate_idx"]
            accepted_idxs.append(ci)
            dirs_by_candidate[ci].append(meta_path.parent.name)
            # Accepted candidates archive their program + val scores.
            assert (meta_path.parent / "components").is_dir()
            assert (meta_path.parent / "val_scores.json").exists()

    # One dir per accepted candidate: every accepted index present exactly once,
    # each under a distinct anchor (no overwrite/collision).
    assert sorted(accepted_idxs) == list(range(1, len(result.candidates)))
    assert all(len(dirs) == 1 for dirs in dirs_by_candidate.values())
    all_dir_names = [name for names in dirs_by_candidate.values() for name in names]
    assert len(all_dir_names) == len(set(all_dir_names))

    # Sanity: the state's per-candidate iteration ids match the on-disk dirs.
    state = GEPAState.load(str(run_dir))
    for ci in accepted_idxs:
        assert (iters_dir / state.iteration_ids_by_candidate_idx[ci]).is_dir()


class ConstantReflectionLM:
    """Always proposes the same improved text — every task in an iteration
    yields an identical child."""

    def __call__(self, prompt):
        return "```\nLEVEL=9\n```"


def test_identical_children_are_deduplicated(tmp_path):
    """Two tasks proposing byte-identical children must yield ONE pool entry,
    one valset eval, and a truthful duplicate-rejection for the other."""
    adapter = SyntheticAdapter()
    log = _EventLog()
    result = gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=adapter,
        reflection_lm=ConstantReflectionLM(),
        max_metric_calls=80,
        sampling_strategy=SameParentSampling(n=2),
        callbacks=[log],
        run_dir=str(tmp_path / "dedup"),
        seed=0,
        display_progress_bar=False,
    )
    candidates = [c["system_prompt"] for c in result.candidates]
    assert len(candidates) == len(set(candidates)), f"duplicate pool entries: {candidates}"
    dup_rejections = [
        e for e in log.by["on_candidate_rejected"] if "Duplicate of another candidate" in e["reason"]
    ]
    assert dup_rejections, "expected duplicate-rejection events for identical children"


class EveryOtherCallCriterion:
    """Stateful acceptance: alternates verdicts BY CALL. If the engine judges
    any proposal more than once, verdicts flip and selection/classification
    disagree — the pre-#329 contract is one judgement per proposal."""

    def __init__(self):
        self.calls = 0

    def should_accept(self, proposal, state):
        self.calls += 1
        return self.calls % 2 == 1

    def reject_reason(self, proposal, state):
        return "rejected by every-other-call criterion"


def test_stateful_acceptance_criterion_judged_once_per_proposal(tmp_path):
    criterion = EveryOtherCallCriterion()
    log = _EventLog()
    _result = gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=200,
        sampling_strategy=SameParentSampling(n=2),
        acceptance_criterion=criterion,
        callbacks=[log],
        run_dir=str(tmp_path / "stateful"),
        seed=0,
        display_progress_bar=False,
    )
    n_proposals = len(log.by["on_proposal_end"])
    assert criterion.calls == n_proposals, (
        f"criterion judged {criterion.calls} times for {n_proposals} proposals — must be exactly once each"
    )
    # Every-other acceptance with proposals present must accept roughly half.
    assert len(log.by["on_candidate_accepted"]) > 0
    # The custom reject_reason hook must be honored for criterion rejections.
    crit_rejects = [
        e
        for e in log.by["on_candidate_rejected"]
        if "not selected" not in e["reason"] and "Duplicate" not in e["reason"]
    ]
    assert all("every-other-call criterion" in e["reason"] for e in crit_rejects)


@pytest.mark.parametrize(
    "selection", [BestImprovement, AllImprovements], ids=["best-mixed-batches", "all-improvements"]
)
def test_write_agent_state_archives_every_rejected_sibling(tmp_path, selection):
    """Every proposal of a multi-proposal batch gets an ``iterations/`` dir.

    Before the fix only ``proposals[0]`` of a batch reached the trace, so the
    rejected siblings of every batch were lost from ``iterations/``.
    """
    run_dir = tmp_path / "siblings"
    log = _EventLog()
    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=400,
        sampling_strategy=SameParentSampling(n=4),
        selection_strategy=selection(),
        callbacks=[log],
        run_dir=str(run_dir),
        write_agent_state=True,
        seed=0,
        display_progress_bar=False,
    )
    n_accepted = len(log.by["on_candidate_accepted"])
    n_rejected = len(log.by["on_candidate_rejected"])
    assert n_rejected > 0

    metas = [json.loads(p.read_text()) for p in (run_dir / "iterations").glob("*/meta.json")]
    # Iterations that proposed nothing keep their ``accepted: null`` dir; skip them.
    proposals = [m for m in metas if not m.get("is_seed") and m["accepted"] is not None]
    assert sum(1 for m in proposals if m["accepted"]) == n_accepted
    assert sum(1 for m in proposals if m["accepted"] is False) == n_rejected

    known_ids = {m["iteration_id"] for m in metas}
    for meta in proposals:
        assert len(meta["parent_iteration_ids"]) == 1
        assert meta["parent_iteration_ids"][0] in known_ids
        components = run_dir / "iterations" / meta["iteration_id"] / "components" / "system_prompt.txt"
        assert components.read_text().startswith("LEVEL=")
        if meta["accepted"] is False:
            assert meta["subsample_scores_after"] is not None
            assert meta["subsample_ids"]


@pytest.mark.parametrize("first_selected", [True, False], ids=["proposals0-selected", "other-selected"])
def test_write_agent_state_archives_batch_when_full_eval_fails(tmp_path, monkeypatch, first_selected):
    """A full-valset eval that raises after selection must not lose a proposal.

    The batch is not accepted, so ``proposals[0]`` stays at the entry's own dir
    and every other proposal gets a ``-r<batch index>`` dir, selected or not.
    """
    from gepa.core.engine import GEPAEngine

    real_eval = GEPAEngine._evaluate_programs_on_valset
    real_batch = GEPAEngine._run_reflective_batch
    batch: dict = {}
    failed: dict = {}

    def failing_eval(self, candidates, state):
        prompts = batch.get("prompts") or []
        if not failed and len(prompts) > 1:
            selected = [c["system_prompt"] for c in candidates]
            if (prompts[0] in selected) == first_selected:
                failed.update(batch)
                raise RuntimeError("full valset eval failed")
        return real_eval(self, candidates, state)

    def recording_batch(self, proposals, state):
        batch["iteration_id"] = state.full_program_trace[-1]["iteration_id"]
        batch["prompts"] = [p.candidate["system_prompt"] for p in proposals]
        try:
            return real_batch(self, proposals, state)
        finally:
            batch.clear()

    monkeypatch.setattr(GEPAEngine, "_evaluate_programs_on_valset", failing_eval)
    monkeypatch.setattr(GEPAEngine, "_run_reflective_batch", recording_batch)
    run_dir = tmp_path / "failed-eval"
    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=400,
        sampling_strategy=SameParentSampling(n=4),
        selection_strategy=BestImprovement(),
        run_dir=str(run_dir),
        write_agent_state=True,
        seed=0,
        display_progress_bar=False,
        raise_on_exception=False,
    )
    assert failed, "no full valset eval failed after the wanted selection"

    iteration_id, prompts = failed["iteration_id"], failed["prompts"]
    archived = {}
    for meta_path in (run_dir / "iterations").glob(f"{iteration_id}*/meta.json"):
        meta = json.loads(meta_path.read_text())
        prompt = (meta_path.parent / "components" / "system_prompt.txt").read_text()
        archived[meta["iteration_id"]] = (prompt, meta["accepted"])
    expected = {iteration_id: prompts[0]}
    expected.update({f"{iteration_id}-r{k}": prompt for k, prompt in enumerate(prompts) if k > 0})
    assert {key: prompt for key, (prompt, _) in archived.items()} == expected
    # ``False``, not ``None``: the entry's own dir matches its rejected siblings.
    assert {key: accepted for key, (_, accepted) in archived.items()} == dict.fromkeys(expected, False)


class _RoundRobinSelector:
    """Gives the tasks of one batch different parents (newest first, rotating)."""

    def __init__(self):
        self.calls = 0

    def select_candidate_idx(self, state):
        self.calls += 1
        return (len(state.program_candidates) - 1 - self.calls) % len(state.program_candidates)


@pytest.mark.parametrize(
    "sampling",
    [lambda: IndependentSampling(n=3), lambda: PxNSampling(p=2, n=2)],
    ids=["independent", "pxn"],
)
def test_write_agent_state_records_each_proposals_own_parent(tmp_path, sampling):
    """Proposals of one batch can come from different parents.

    Each dir must name its own proposal's parent, not the parent of the
    batch's first task.
    """
    run_dir = tmp_path / "multi-parent"
    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=600,
        sampling_strategy=sampling(),
        candidate_selection_strategy=_RoundRobinSelector(),
        selection_strategy=AllImprovements(),
        run_dir=str(run_dir),
        write_agent_state=True,
        seed=0,
        display_progress_bar=False,
    )
    state = GEPAState.load(str(run_dir))
    cand_to_iter = state._candidate_idx_to_iteration_id()

    def iteration_ids(parents):
        return [cand_to_iter[p] for p in parents if p is not None]

    expected: dict[str, list[str]] = {}
    multi_parent_batches = 0
    for entry in state.full_program_trace:
        records = entry.get("batch_proposals") or []
        if len({tuple(r["parent_program_ids"]) for r in records}) > 1:
            multi_parent_batches += 1
        for record in records:
            if record["batch_index"] and record["candidate_idx"] is None:
                expected[f"{entry['iteration_id']}-r{record['batch_index']}"] = iteration_ids(
                    record["parent_program_ids"]
                )
        if not entry.get("proposal_accepted") and "proposed_parent_program_ids" in entry:
            expected[entry["iteration_id"]] = iteration_ids(entry["proposed_parent_program_ids"])
    for candidate_idx, parents in enumerate(state.parent_program_for_candidate):
        if candidate_idx:
            expected[cand_to_iter[candidate_idx]] = iteration_ids(parents)
    assert multi_parent_batches > 0, "no batch had proposals from different parents"

    for iteration_id, parents in expected.items():
        meta = json.loads((run_dir / "iterations" / iteration_id / "meta.json").read_text())
        assert meta["parent_iteration_ids"] == parents, iteration_id

    # Each accepted dir also holds its own proposal's subsample scores.
    for entry in state.full_program_trace:
        for record in entry.get("batch_proposals") or []:
            if record["candidate_idx"] is not None:
                meta_path = run_dir / "iterations" / cand_to_iter[record["candidate_idx"]] / "meta.json"
                meta = json.loads(meta_path.read_text())
                for key in ("subsample_ids", "subsample_scores_before", "subsample_scores_after"):
                    assert meta[key] == record[key], (meta_path.parent.name, key)


def test_batch_proposals_not_recorded_without_write_agent_state(tmp_path):
    result = gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=200,
        sampling_strategy=SameParentSampling(n=4),
        selection_strategy=AllImprovements(),
        run_dir=str(tmp_path / "no-agent-state"),
        seed=0,
        display_progress_bar=False,
    )
    state = GEPAState.load(str(tmp_path / "no-agent-state"))
    assert result.num_candidates > 1
    assert not any("batch_proposals" in entry for entry in state.full_program_trace)


class _ReversedAllImprovements(AllImprovements):
    """Puts ``proposals[0]`` last, so the first candidate added is another one."""

    def select(self, proposals, state, criterion):
        return list(reversed(super().select(proposals, state, criterion)))


@pytest.mark.parametrize("write_agent_state", [True, False], ids=["agent-state", "no-agent-state"])
@pytest.mark.parametrize("site", ["second-add", "inside-first-add", "log-after-first-add"])
def test_write_agent_state_keeps_pool_text_when_an_add_fails(tmp_path, monkeypatch, site, write_agent_state):
    """An add of a selected candidate raises partway through a batch.

    ``second-add``: the first candidate enters the pool, then the next add
    raises. ``inside-first-add``: the first add raises after the candidate
    entered the pool (here, while writing its agent files).
    ``log-after-first-add``: the first add completes, then logging its LM calls
    raises. In all cases each
    pool candidate's iteration dir must hold its own text and no ``-r`` dir
    may repeat a pool candidate as rejected. The iteration counts as accepted,
    and the next iteration tries a merge, as after any new pool candidate.
    Without ``write_agent_state`` the accept and merge bookkeeping must be the
    same; only the iteration dir checks are skipped.
    """
    from gepa.core.engine import GEPAEngine
    from gepa.proposer.merge import MergeProposer

    merge_iterations = []

    def no_merge(self, state):
        merge_iterations.append(state.i + 1)
        return None

    monkeypatch.setattr(MergeProposer, "propose", no_merge)

    calls = {"n": 0, "failed": False}
    if site == "second-add":
        real_add = GEPAEngine._add_evaluated_program

        def failing_add(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2 and not calls["failed"]:
                calls["failed"] = kwargs["state"].i + 1
                raise RuntimeError("second add failed")
            return real_add(self, *args, **kwargs)

        monkeypatch.setattr(GEPAEngine, "_add_evaluated_program", failing_add)
    elif site == "log-after-first-add":
        real_log = GEPAEngine._log_proposal_lm_calls

        def failing_log(self, *args, **kwargs):
            # candidate_idx is -1 for a rejected proposal; fail only after an add.
            if calls["n"] and not calls["failed"] and kwargs["candidate_idx"] >= 0:
                calls["failed"] = calls["iteration"]
                raise TypeError("unloggable metadata")
            return real_log(self, *args, **kwargs)

        monkeypatch.setattr(GEPAEngine, "_log_proposal_lm_calls", failing_log)
    else:
        real_write = GEPAEngine._write_agent_iteration_files

        def failing_write(self, *args, **kwargs):
            if calls["n"] and not calls["failed"]:
                calls["failed"] = calls["iteration"]
                raise OSError("disk full")
            return real_write(self, *args, **kwargs)

        monkeypatch.setattr(GEPAEngine, "_write_agent_iteration_files", failing_write)

    real_batch = GEPAEngine._run_reflective_batch

    def counting_batch(self, proposals, state):
        calls["iteration"] = state.i + 1
        calls["n"] = 0 if site == "second-add" else len(proposals) > 1
        try:
            return real_batch(self, proposals, state)
        finally:
            calls["n"] = 0

    monkeypatch.setattr(GEPAEngine, "_run_reflective_batch", counting_batch)
    run_dir = tmp_path / site
    log = _EventLog()
    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=400,
        sampling_strategy=SameParentSampling(n=4),
        selection_strategy=_ReversedAllImprovements(),
        use_merge=True,
        callbacks=[log],
        run_dir=str(run_dir),
        write_agent_state=write_agent_state,
        seed=0,
        display_progress_bar=False,
        raise_on_exception=False,
    )
    failed_iteration = calls["failed"]
    assert failed_iteration
    ends = {e["iteration"]: e["proposal_accepted"] for e in log.by["on_iteration_end"]}
    assert ends[failed_iteration] is True
    assert failed_iteration + 1 in merge_iterations
    if not write_agent_state:
        return

    state = GEPAState.load(str(run_dir))
    for candidate_idx, iteration_id in state._candidate_idx_to_iteration_id().items():
        meta_dir = run_dir / "iterations" / iteration_id
        text = (meta_dir / "components" / "system_prompt.txt").read_text()
        assert text == state.program_candidates[candidate_idx]["system_prompt"], iteration_id
        if candidate_idx:
            meta = json.loads((meta_dir / "meta.json").read_text())
            assert meta["accepted"] is True and meta["candidate_idx"] == candidate_idx
    # A pool candidate must not also appear as a rejected ``-r`` dir of its own batch.
    cand_to_iter = state._candidate_idx_to_iteration_id()
    for meta_path in (run_dir / "iterations").glob("*-r*/meta.json"):
        entry_id = meta_path.parent.name.rsplit("-r", 1)[0]
        batch_texts = {
            state.program_candidates[idx]["system_prompt"]
            for idx, iteration_id in cand_to_iter.items()
            if iteration_id == entry_id or re.fullmatch(rf"{re.escape(entry_id)}-\d+", iteration_id)
        }
        text = (meta_path.parent / "components" / "system_prompt.txt").read_text()
        assert text not in batch_texts, meta_path.parent.name


def test_legacy_trace_keys_match_first_proposal_when_task_zero_fails(tmp_path, monkeypatch):
    """The legacy ``subsample_ids`` and parent describe the same task as the scores.

    Reflection for task 0 fails in every iteration, so the first proposal comes
    from a later task. Its minibatch differs from task 0's, so taking the ids
    from task 0 and the scores from the first proposal would not match.
    """
    from gepa.proposer.reflective_mutation.reflective_mutation import ReflectiveMutationProposer

    real = ReflectiveMutationProposer._propose_texts_batch_safe

    def drop_first_job(self, jobs, metadatas):
        results = list(real(self, jobs, metadatas))
        return [None, *results[1:]] if len(results) > 1 else results

    monkeypatch.setattr(ReflectiveMutationProposer, "_propose_texts_batch_safe", drop_first_job)

    class RoundRobinSelector:
        """Cycles through the pool, so the tasks of one batch have different parents."""

        def __init__(self):
            self.calls = 0

        def select_candidate_idx(self, state):
            self.calls += 1
            return self.calls % len(state.program_candidates)

    run_dir = tmp_path / "task-zero-fails"
    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=200,
        sampling_strategy=IndependentSampling(n=3),
        candidate_selection_strategy=RoundRobinSelector(),
        selection_strategy=BestImprovement(),
        run_dir=str(run_dir),
        seed=0,
        display_progress_bar=False,
    )

    checked = parent_checked = 0
    for entry in GEPAState.load(str(run_dir)).full_program_trace:
        tasks = entry.get("tasks") or []
        scored = [task for task in tasks if "new_subsample_scores" in task]
        if len(tasks) < 2 or not scored:
            continue
        first = scored[0]
        assert entry["subsample_ids"] == first["subsample_ids"]
        assert entry["selected_program_candidate"] == first["parent_idx"]
        assert entry["subsample_scores"] == first["subsample_scores"]
        checked += tasks[0]["subsample_ids"] != first["subsample_ids"]
        parent_checked += tasks[0]["parent_idx"] != first["parent_idx"]
    assert checked, "no iteration where task 0's minibatch differs from the first proposal's"
    assert parent_checked, "no iteration where task 0's parent differs from the first proposal's"


class _SelectionRaisesOnce(BestImprovement):
    """Raises the first time it selects from a batch of more than one proposal."""

    def __init__(self):
        super().__init__()
        self.raised = False

    def select(self, proposals, state, criterion):
        if not self.raised and len(proposals) > 1:
            self.raised = True
            raise RuntimeError("selection failed")
        return super().select(proposals, state, criterion)


@pytest.mark.parametrize("site", ["selection-raises", "first-add-rolled-back"])
def test_write_agent_state_marks_entry_not_accepted_when_batch_fails(tmp_path, monkeypatch, site):
    """A batch that fails before any candidate stays in the pool is not accepted.

    ``selection-raises``: the selection strategy raises. ``first-add-rolled-back``:
    the first add of the batch raises inside the state update, which rolls
    the candidate back out of the pool. Every dir of the batch must say
    ``accepted: false`` with no ``candidate_idx``, and the iteration end event
    must report no accepted proposal.
    """
    from gepa.core.engine import GEPAEngine

    batch: dict = {}
    failed: dict = {}
    real_batch = GEPAEngine._run_reflective_batch

    def recording_batch(self, proposals, state):
        batch.update(iteration_id=state.full_program_trace[-1]["iteration_id"], iteration=state.i + 1)
        batch["armed"] = len(proposals) > 1
        try:
            return real_batch(self, proposals, state)
        finally:
            batch.clear()

    monkeypatch.setattr(GEPAEngine, "_run_reflective_batch", recording_batch)
    selection = _SelectionRaisesOnce() if site == "selection-raises" else BestImprovement()
    if site == "first-add-rolled-back":
        real_step = GEPAState._update_pareto_front_for_val_id

        def failing_step(self, *args, **kwargs):
            real_step(self, *args, **kwargs)
            if batch.get("armed") and not failed:
                failed.update(batch)
                raise OSError("disk full")

        monkeypatch.setattr(GEPAState, "_update_pareto_front_for_val_id", failing_step)
    else:
        real_select = selection.select

        def recording_select(proposals, state, criterion):
            if not failed and len(proposals) > 1:
                failed.update(batch)
            return real_select(proposals, state, criterion)

        monkeypatch.setattr(selection, "select", recording_select)

    run_dir = tmp_path / site
    log = _EventLog()
    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=400,
        sampling_strategy=SameParentSampling(n=4),
        selection_strategy=selection,
        callbacks=[log],
        run_dir=str(run_dir),
        write_agent_state=True,
        seed=0,
        display_progress_bar=False,
        raise_on_exception=False,
    )
    assert failed, "no batch failed"

    metas = [json.loads(p.read_text()) for p in (run_dir / "iterations").glob(f"{failed['iteration_id']}*/meta.json")]
    assert len(metas) > 1
    assert all(meta["accepted"] is False and meta["candidate_idx"] is None for meta in metas), metas
    ends = {e["iteration"]: e["proposal_accepted"] for e in log.by["on_iteration_end"]}
    assert ends[failed["iteration"]] is False
    assert GEPAState.load(str(run_dir)).is_consistent()


@pytest.mark.parametrize("write_agent_state", [True, False], ids=["agent-state", "no-agent-state"])
@pytest.mark.parametrize("outcome", ["full-eval-fails", "subsample-rejected", "add-fails-after-pool"])
def test_write_agent_state_marks_failed_merge_not_accepted(tmp_path, monkeypatch, outcome, write_agent_state):
    """A merge archives ``accepted`` as whether it entered the pool, never ``null``.

    A merge rejected on its subsample, or whose full eval fails, is not
    accepted. A merge whose add fails after it entered the pool is accepted,
    uses up one merge attempt and one due merge, and its iteration end event
    says so. Without ``write_agent_state`` only the meta.json checks are skipped.
    """
    from gepa.core.engine import GEPAEngine
    from gepa.proposer.base import CandidateProposal
    from gepa.proposer.merge import MergeProposer

    merged = {"system_prompt": "LEVEL=0 merged"}
    merge: dict = {}

    def fake_propose(self, state):
        if merge:
            return None
        merge.update(iteration_id=state.full_program_trace[-1]["iteration_id"], iteration=state.i + 1, proposer=self)
        merge["merges_due_before"] = self.merges_due
        # A real merge spends calls on its subsample eval. Without them the
        # engine sees no progress and stops on the failed full eval.
        state.increment_evals(2)
        after = [-1.0] if outcome == "subsample-rejected" else [1.0]
        return CandidateProposal(
            candidate=merged,
            parent_program_ids=[0, 1],
            subsample_scores_before=[0.0, 0.0],
            subsample_scores_after=after,
            tag="merge",
        )

    real_eval = GEPAEngine._evaluate_programs_on_valset

    def failing_eval(self, candidates, state):
        if merged in candidates:
            raise RuntimeError("full valset eval failed")
        return real_eval(self, candidates, state)

    real_write = GEPAEngine._write_agent_iteration_files

    def failing_write(self, iteration_id, valset_evaluation):
        if iteration_id == merge.get("iteration_id"):
            raise OSError("disk full")
        return real_write(self, iteration_id, valset_evaluation)

    monkeypatch.setattr(MergeProposer, "propose", fake_propose)
    if outcome == "add-fails-after-pool":
        monkeypatch.setattr(GEPAEngine, "_write_agent_iteration_files", failing_write)
    else:
        monkeypatch.setattr(GEPAEngine, "_evaluate_programs_on_valset", failing_eval)
    run_dir = tmp_path / outcome
    log = _EventLog()

    class _MergesDueAtEnd:
        def on_iteration_end(self, event):
            if merge and event["iteration"] == merge["iteration"]:
                merge["merges_due_after"] = merge["proposer"].merges_due

    gepa.optimize(
        seed_candidate={"system_prompt": "LEVEL=0"},
        trainset=TRAIN,
        valset=TRAIN,
        adapter=SyntheticAdapter(),
        reflection_lm=SyntheticReflectionLM(),
        max_metric_calls=200,
        use_merge=True,
        callbacks=[log, _MergesDueAtEnd()],
        run_dir=str(run_dir),
        write_agent_state=write_agent_state,
        seed=0,
        display_progress_bar=False,
        raise_on_exception=False,
    )
    assert merge, "no merge was attempted"
    pooled = outcome == "add-fails-after-pool"
    ends = {e["iteration"]: e["proposal_accepted"] for e in log.by["on_iteration_end"]}
    assert ends[merge["iteration"]] is pooled
    assert merge["proposer"].total_merges_tested == int(pooled)
    assert merge["merges_due_after"] == merge["merges_due_before"] - int(pooled)
    if not write_agent_state:
        return
    meta = json.loads((run_dir / "iterations" / merge["iteration_id"] / "meta.json").read_text())
    if pooled:
        assert meta["accepted"] is True
        assert meta["candidate_idx"] is not None
        assert (run_dir / "iterations" / merge["iteration_id"] / "components").exists()
    else:
        assert meta["accepted"] is False
