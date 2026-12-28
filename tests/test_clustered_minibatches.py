"""Clustered minibatches: failure pool, clustering, picks, checkpoints and the runner condition."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from examples.common import benchmark_runner as runner
from examples.common import clustered_minibatches as cm
from examples.skillsbench.shared_adapter import describe_failure
from gepa.core.adapter import EvaluationBatch
from gepa.core.data_loader import ListDataLoader
from gepa.lm import LM
from gepa.strategies.batch_sampler import IndependentEpochShuffledBatchSampler
from tests.test_benchmark_runner import definition

MODES = ["timeout", "format", "math", "missing file", "wrong unit", "syntax"]
TRAIN = [{"id": f"t{i}"} for i in range(24)]


def one_hot(cause):
    return [float(mode in cause) for mode in MODES]


class CauseLM:
    """Answer each prompt with the failure text that it holds."""

    def __init__(self, answer=lambda text: f"\n {text} \nignored second line"):
        self.answer = answer
        self.prompts = []

    def batch_complete(self, messages_list):
        texts = [messages[0]["content"].split("\n\n")[1] for messages in messages_list]
        self.prompts += texts
        return [self.answer(text) for text in texts]


def sampler(lm=None, seed=0, embed=one_hot):
    return cm.ClusteredFailureBatchSampler(seed, lm or CauseLM(), lambda trajectory: trajectory["why"], embed)


def report(target, failures, score=0.0):
    """Send the events of one training evaluation of (task id, failure mode) pairs."""
    trajectories = [{"why": why} for _, why in failures]
    target.on_evaluation_start({"capture_traces": True, "inputs": [{"id": task} for task, _ in failures]})
    end = {"has_trajectories": True, "scores": [score] * len(failures), "trajectories": trajectories}
    target.on_evaluation_end(end)
    return trajectories


def draw(target, i):
    return target.next_minibatch_ids(ListDataLoader(TRAIN), SimpleNamespace(i=i))


def vanilla_draws(n, seed=0):
    vanilla = IndependentEpochShuffledBatchSampler(16, seed)
    return [draw(vanilla, i) for i in range(n)]


def pool(sizes):
    """Give each failure mode its own tasks: mode k owns the task ids 4k to 4k + 3."""
    return [(f"t{4 * k + n % 4}", MODES[k]) for k, size in enumerate(sizes) for n in range(size)]


def modes_of(ids):
    return Counter(MODES[data_id // 4] for data_id in ids)


def test_takes_four_failures_from_each_of_the_four_most_common_clusters():
    target = sampler()
    report(target, pool([4, 9, 5, 6, 7, 1]))
    ids = draw(target, 0)
    assert modes_of(ids) == {"format": 4, "wrong unit": 4, "missing file": 4, "math": 4}
    assert [MODES[i // 4] for i in ids[::4]] == ["format", "wrong unit", "missing file", "math"]


def test_smaller_clusters_fill_the_slots_that_the_top_four_leave_open():
    target = sampler()
    report(target, pool([5, 4, 3, 2, 2, 1]))
    assert modes_of(draw(target, 0)) == {
        "timeout": 4,
        "format": 4,
        "math": 3,
        "missing file": 2,
        "wrong unit": 2,
        "syntax": 1,
    }


def test_every_failed_attempt_at_a_task_stays_in_the_pool():
    target = sampler()
    for mode in MODES[:4]:
        report(target, [("t0", mode)] * 4)
    assert draw(target, 0) == [0] * 16


def test_picks_inside_a_cluster_are_random_and_do_not_repeat_an_attempt():
    failures = [(f"t{n}", MODES[0]) for n in range(20)] + pool([0, 4, 4, 4])
    picks = set()
    for seed in range(5):
        target = sampler(seed=seed)
        report(target, failures)
        first = draw(target, 0)[:4]
        assert len(set(first)) == 4
        picks.add(tuple(first))
    assert len(picks) > 1


def test_random_until_the_pool_fills_a_minibatch_and_then_once_in_every_four():
    target, expected = sampler(), vanilla_draws(10)
    report(target, pool([9, 4, 2, 1]))  # 4 + 4 + 2 + 1 usable failures
    assert draw(target, 0) == expected[0]
    report(target, pool([0, 0, 2, 3]))
    drawn = [draw(target, i) for i in range(1, 10)]
    assert [ids == vanilla for ids, vanilla in zip(drawn, expected[1:], strict=True)] == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
    ]


def test_only_failed_training_attempts_enter_the_pool():
    lm = CauseLM()
    target = sampler(lm)
    report(target, pool([4, 4, 4, 4]), score=1.0)
    target.on_evaluation_start({"capture_traces": False, "inputs": TRAIN})
    target.on_evaluation_end({"has_trajectories": False, "scores": [0.0] * 24, "trajectories": None})
    report(target, [("t0", "math")], score=0.5)
    draw(target, 0)
    assert lm.prompts == ["math"]


def test_evaluations_are_paired_in_order_and_a_shared_evaluation_counts_once():
    lm = CauseLM()
    target = sampler(lm)
    for task in ("t1", "t2", "t2"):
        target.on_evaluation_start({"capture_traces": True, "inputs": [{"id": task}]})
    shared = [{"why": "math"}]
    for trajectories in ([{"why": "format"}], shared, shared):
        target.on_evaluation_end({"has_trajectories": True, "scores": [0.0], "trajectories": trajectories})
    draw(target, 0)
    assert [cluster["failures"] for cluster in target.clusters] == [[("t1", "format")], [("t2", "math")]]


def test_similar_causes_share_a_cluster_and_different_ones_do_not():
    # "d" is close to the center of "a" and "b", but not to "a" alone.
    vectors = {"a": [1.0, 0.0], "b": [0.8, 0.6], "c": [0.0, 1.0], "d": [0.6, 0.8]}
    target = sampler(embed=vectors.__getitem__)
    report(target, [("t0", "a"), ("t1", "b"), ("t3", "d"), ("t2", "c")])
    draw(target, 0)
    assert [[cause for _, cause in cluster["failures"]] for cluster in target.clusters] == [["a", "b", "d"], ["c"]]


def test_a_failure_without_a_cause_is_left_out_and_a_failed_embedding_stops_the_run():
    target = sampler(CauseLM(lambda text: " \n"))
    report(target, [("t0", "math")])
    draw(target, 0)
    assert target.clusters == [] and target.unnamed == []

    target = sampler(embed=lambda cause: None)
    report(target, [("t0", "math")])
    with pytest.raises(RuntimeError, match="t0"):
        draw(target, 0)


def test_checkpoint_continues_with_the_same_minibatches():
    original = sampler()
    report(original, pool([9, 9, 9, 9]))
    draw(original, 0)
    report(original, [("t23", "syntax")] * 12)  # not named yet when the state is saved
    restored = sampler()
    restored.set_state(json.loads(json.dumps(original.get_state()), object_hook=_restore_rng))
    assert [draw(restored, i) for i in range(1, 9)] == [draw(original, i) for i in range(1, 9)]
    assert max(len(cluster["failures"]) for cluster in restored.clusters) == 12


def _restore_rng(value):
    """JSON turns the RNG tuples into lists; the engine pickles the state, which keeps them."""
    for key in ("rng_state", "pick_rng_state"):
        if key in value:
            version, internal, gauss = value[key]
            value[key] = (version, tuple(internal), gauss)
    return value


def test_checkpoint_of_another_policy_is_rejected(monkeypatch):
    vanilla_state = IndependentEpochShuffledBatchSampler(16, 0).get_state()
    with pytest.raises(ValueError, match="sampling policy"):
        sampler().set_state(vanilla_state)
    state = sampler().get_state()
    monkeypatch.setattr(cm, "CLUSTER_SIMILARITY", 0.5)
    with pytest.raises(ValueError, match="sampling policy"):
        sampler().set_state(state)


def test_an_interrupted_iteration_reads_its_causes_and_vectors_from_the_journal(tmp_path, monkeypatch):
    requests = []

    def complete(**request):
        requests.append(request["messages"])
        return [
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"{MODES[n % 4]} {len(requests)}"))],
                usage=None,
            )
            for n, _ in enumerate(request["messages"])
        ]

    monkeypatch.setattr("litellm.batch_completion", complete)

    def fresh():
        return sampler(LM("m", response_journal_path=str(tmp_path / "r.sqlite"), response_journal_namespace="causes"))

    first = fresh()
    report(first, pool([4, 4, 4, 4]))
    saved = first.get_state()
    expected = draw(first, 0)
    resumed = fresh()
    resumed.set_state(saved)
    resumed.embed = lambda cause: pytest.fail("the resumed iteration embedded a cause again")
    assert draw(resumed, 0) == expected
    assert resumed.clusters == first.clusters
    assert len(requests) == 1


def test_skillsbench_failure_text_holds_the_task_the_failed_tests_and_the_trace():
    trajectory = {"task_prompt": "Sum it", "failed_tests": ["test_sum"], "agent_trace": "ran x", "error": None}
    text = describe_failure(trajectory)
    assert text == "Task:\nSum it\n\nFailed tests:\n- test_sum\n\nAgent trace:\nran x"
    failed = describe_failure({**trajectory, "failed_tests": [], "agent_trace": "", "error": "sandbox died"})
    assert "Error: sandbox died" in failed and "none reported" in failed


class FailingAdapter:
    """Fail every task; the failure mode depends on the task."""

    def __init__(self):
        self.train_batches = []

    def set_evaluation_context(self, **context):
        pass

    @staticmethod
    def mode(task_id):
        return 5 if task_id == "val" else int(task_id[1:]) % 4

    def evaluate(self, batch, candidate, capture_traces=False):
        n = len(batch)
        trajectories = None
        if capture_traces:  # GEPA also asks for traces of the validation task "val"
            trajectories = [{"why": MODES[self.mode(row["id"])]} for row in batch]
            if batch[0]["id"] != "val":
                self.train_batches.append([self.mode(row["id"]) for row in batch])
        return EvaluationBatch([{"elapsed_seconds": 1.0}] * n, [0.0] * n, trajectories, [{"accuracy": 0.0}] * n)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return dict.fromkeys(components_to_update, eval_batch.trajectories)


def run_condition(tmp_path, benchmark, *extra):
    runner.run_cli(
        benchmark_name="local",
        build_benchmark=lambda args, models: benchmark,
        add_arguments=lambda parser: None,
        argv=[
            *("--run-dir", str(tmp_path / "run"), "--condition", "clustered_minibatches"),
            *("--max-metric-calls", "150", *extra),
        ],
    )


def benchmark_with(adapter, tmp_path, **changes):
    changes = {"trainset": TRAIN, "describe_failure": lambda trajectory: trajectory["why"], **changes}
    return replace(definition(tmp_path), adapter=adapter, **changes)


def test_runner_condition_feeds_clustered_minibatches_to_the_optimizer(tmp_path, monkeypatch):
    built = []

    class RunnerLM(CauseLM):
        def __init__(self, model, **kwargs):
            super().__init__()
            built.append(kwargs["response_journal_namespace"])

        def __call__(self, prompt):
            return "```\nAnswer the task well.\n```"

    monkeypatch.setattr(runner, "LM", RunnerLM)
    monkeypatch.setattr(cm, "embedder", lambda model: one_hot)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test")
    adapter = FailingAdapter()
    run_condition(tmp_path, benchmark_with(adapter, tmp_path), "--reflection-minibatch-size", "16")

    assert "failure-causes" in built
    # A clustered minibatch lists its slots cluster by cluster, which a shuffled one does not.
    grouped = [[len(set(batch[n : n + 4])) for n in range(0, 16, 4)] == [1] * 4 for batch in adapter.train_batches]
    assert not grouped[0] and any(grouped)
    contract = json.loads((tmp_path / "run" / "clustered_minibatches" / runner.RUN_CONTRACT_FILENAME).read_text())
    assert contract["optimizer"]["clustered_minibatch_policy"] == cm.clustered_minibatch_policy()
    assert "clustered_minibatches" not in runner.selected_conditions(argparse.Namespace(condition="all"))


@pytest.mark.parametrize(
    ("changes", "extra", "message"),
    [
        ({}, (), "--reflection-minibatch-size 16"),
        ({"trainset": TRAIN[:10]}, ("--reflection-minibatch-size", "16"), "at least 16 training tasks"),
        ({"describe_failure": None}, ("--reflection-minibatch-size", "16"), "describe_failure"),
        ({}, ("--reflection-minibatch-size", "16"), "DEEPINFRA_API_KEY"),
    ],
)
def test_runner_condition_rejects_an_incompatible_setup(tmp_path, monkeypatch, changes, extra, message):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    with pytest.raises(ValueError, match=message):
        run_condition(tmp_path, benchmark_with(FailingAdapter(), tmp_path, **changes), *extra)
