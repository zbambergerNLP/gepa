import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import litellm
import pytest

from examples.common import prompt_diversity as pd


def _write_iteration(run: Path, iteration_id: str, meta: dict, components: dict[str, str] | None) -> None:
    d = run / "iterations" / iteration_id
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"iteration_id": iteration_id, **meta}))
    if components is not None:
        (d / "components").mkdir()
        for name, text in components.items():
            (d / "components" / f"{name}.txt").write_text(text)


@pytest.fixture
def run_dir(tmp_path):
    run = tmp_path / "run"
    seed = {"system_prompt": "Be helpful.\nAnswer briefly.\n", "tool_prompt": "Use tools.\n"}
    _write_iteration(run, "seed", {"is_seed": True, "trace_i": -1, "parent_iteration_ids": []}, seed)
    _write_iteration(
        run,
        "b",
        {"trace_i": 1, "accepted": False, "parent_iteration_ids": ["seed"]},
        {**seed, "system_prompt": "Be helpful.\nAnswer briefly.\nCheck the date.\n"},
    )
    _write_iteration(
        run,
        "a",
        {"trace_i": 1, "accepted": True, "parent_iteration_ids": ["seed"], "subsample_scores_after": [0.0, 1.0, 0.5]},
        {**seed, "tool_prompt": "Use tools.\nRetry failed calls.\n"},
    )
    _write_iteration(
        run, "c", {"trace_i": 2, "accepted": False, "parent_iteration_ids": ["a"]}, {**seed, "tool_prompt": "x\n"}
    )
    # Holds the seed texts again, so it reverts "a": a real change, not a no-op.
    _write_iteration(run, "revert", {"trace_i": 3, "accepted": False, "parent_iteration_ids": ["a"]}, dict(seed))
    _write_iteration(run, "empty", {"trace_i": 3, "accepted": False, "parent_iteration_ids": ["a"]}, {"x": " \n"})
    _write_iteration(run, "merge", {"trace_i": 4, "accepted": True, "parent_iteration_ids": ["a", "b"]}, seed)
    _write_iteration(run, "none", {"trace_i": 5, "accepted": None, "parent_iteration_ids": ["a"]}, None)
    return run


def test_build_prompts_keeps_full_text_in_order_and_counts_skips(run_dir):
    prompts, skipped = pd.build_prompts(*pd.read_run(run_dir))

    assert [e.iteration_id for e in prompts] == ["a", "b", "c", "revert"]
    assert skipped == {"merge": 1, "empty": 1, "noop": 0, "no_parent": 0}
    a = prompts[0]
    assert a.accepted is True and a.parent_iteration_id == "seed"
    assert a.quality == 0.5 and prompts[1].quality is None
    # The whole prompt: every component, also the one this proposal did not change.
    assert a.text == (
        '<component name="system_prompt">\nBe helpful.\nAnswer briefly.\n\n</component>\n\n'
        '<component name="tool_prompt">\nUse tools.\nRetry failed calls.\n\n</component>'
    )


def test_build_prompts_skips_child_equal_to_parent(tmp_path):
    run = tmp_path / "run"
    _write_iteration(run, "seed", {"is_seed": True, "trace_i": -1, "parent_iteration_ids": []}, {"p": "same\n"})
    _write_iteration(run, "same", {"trace_i": 1, "accepted": False, "parent_iteration_ids": ["seed"]}, {"p": "same\n"})

    prompts, skipped = pd.build_prompts(*pd.read_run(run))

    assert prompts == []
    assert skipped == {"merge": 0, "empty": 0, "noop": 1, "no_parent": 0}


def test_build_prompts_skips_prompt_whose_parent_text_is_missing(tmp_path):
    run = tmp_path / "run"
    _write_iteration(run, "seed", {"is_seed": True, "trace_i": -1, "parent_iteration_ids": []}, None)
    _write_iteration(run, "a", {"trace_i": 1, "accepted": False, "parent_iteration_ids": ["seed"]}, {"p": "new\n"})
    _write_iteration(run, "b", {"trace_i": 2, "accepted": False, "parent_iteration_ids": ["gone"]}, {"p": "new\n"})

    prompts, skipped = pd.build_prompts(*pd.read_run(run))

    assert prompts == []
    assert skipped == {"merge": 0, "empty": 0, "noop": 0, "no_parent": 2}


def _prompts(n: int) -> list[pd.Prompt]:
    return [pd.Prompt(f"e{i}", i, False, "seed", f"line {i}") for i in range(n)]


def test_window_pairs_only_pairs_within_window():
    pairs = [(a.iteration_id, b.iteration_id) for a, b in pd.window_pairs(_prompts(5), window=2)]

    assert pairs == [("e0", "e1"), ("e0", "e2"), ("e1", "e2"), ("e1", "e3"), ("e2", "e3"), ("e2", "e4"), ("e3", "e4")]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Reasoning.\nSCORE: 7", 7),
        ("SCORE: 2 at first... final:\nSCORE: 10", 10),
        ("SCORE: 11", None),
        ("SCORE: 0", None),
        ("no score", None),
    ],
)
def test_parse_score(reply, expected):
    assert pd.parse_score(reply) == expected


def test_judge_prompt_holds_both_prompts_and_the_score_line():
    a, b = _prompts(2)

    prompt = pd.judge_prompt(a, b)

    assert prompt.startswith(pd.JUDGE_TASK)
    assert "<prompt_a>\nline 0\n</prompt_a>" in prompt
    assert "<prompt_b>\nline 1\n</prompt_b>" in prompt
    assert prompt.endswith("end your reply with one line exactly: SCORE: <1-10>")


def _pid(prompts: list[pd.Prompt], i: int, j: int) -> str:
    return pd.pair_id("r", prompts[i], prompts[j])


def test_novelty_uses_max_similarity_in_window_and_counts_missing_pairs():
    prompts = _prompts(4)
    # e1 repeats e0 exactly; e2 shares a little with e0 and more with e1; e3 has no scores.
    scores = {_pid(prompts, 0, 1): 1.0, _pid(prompts, 0, 2): 0.2, _pid(prompts, 1, 2): 0.6}

    nearest, discounted, missing = pd.novelty("r", prompts, scores, window=2, discount=0.5)

    assert nearest == pytest.approx([1.0, 0.0, 0.4, 1.0])
    # e2: the prompt directly before (e1) has weight 1, e0 has weight 0.5.
    assert discounted == pytest.approx([1.0, 0.0, (1 * 0.4 + 0.5 * 0.8) / 1.5, 1.0])
    assert missing == 2  # (e1, e3) and (e2, e3); (e0, e3) is outside the window.
    summary = pd.summarize("r", prompts, scores, window=2, discount=0.5)
    assert summary["diversity"] == round(sum(nearest), 2)
    assert summary["mean_novelty"] == round(sum(nearest) / 4, 3)
    assert summary["discounted_diversity"] == round(sum(discounted), 2)
    assert summary["mean_discounted_novelty"] == round(sum(discounted) / 4, 3)
    assert summary["missing_pairs"] == 2
    assert (summary["window"], summary["discount"]) == (2, 0.5)


def test_default_window_reaches_ten_prompts_back():
    prompts = _prompts(12)

    assert [a.iteration_id for a, b in pd.window_pairs(prompts) if b is prompts[11]] == [f"e{i}" for i in range(1, 11)]
    nearest, _, _ = pd.novelty("r", prompts, {_pid(prompts, 1, 11): 1.0})
    assert nearest[11] == 0.0


def test_a_repeat_of_a_recent_prompt_costs_more_than_a_repeat_of_an_old_one():
    prompts = _prompts(4)
    pairs = [_pid(prompts, i, j) for j in range(4) for i in range(j)]
    none = dict.fromkeys(pairs, 0.0)

    recent = pd.novelty("r", prompts, {**none, _pid(prompts, 2, 3): 1.0})[1][3]
    old = pd.novelty("r", prompts, {**none, _pid(prompts, 0, 3): 1.0})[1][3]

    assert recent < old < 1.0


def _scored_prompts(*qualities: float | None) -> list[pd.Prompt]:
    return [pd.Prompt(f"e{i}", i, False, "seed", f"line {i}", q) for i, q in enumerate(qualities)]


def test_mmr_balances_quality_and_similarity_to_picked_prompts():
    # e1 is almost as good as e0 but nearly the same; e2 is weaker but different; e3 was not evaluated.
    prompts = _scored_prompts(1.0, 0.9, 0.5, None)
    scores = {_pid(prompts, 0, 1): 0.9, _pid(prompts, 0, 2): 0.0, _pid(prompts, 1, 2): 0.1}

    balanced = pd.mmr_ranking("r", prompts, scores, trade_off=0.5)
    quality_only = pd.mmr_ranking("r", prompts, scores, trade_off=1.0)

    assert [row["iteration_id"] for row in balanced["ranking"]] == ["e0", "e2", "e1"]
    assert balanced["ranking"][2] == {"iteration_id": "e1", "quality": 0.9, "max_similarity": 0.9, "mmr": 0.0}
    assert (balanced["unscored_prompts"], balanced["missing_pairs"]) == (1, 0)
    assert [row["iteration_id"] for row in quality_only["ranking"]] == ["e0", "e1", "e2"]


def test_mmr_reports_missing_pairs():
    assert pd.mmr_ranking("r", _scored_prompts(1.0, 0.5), {}, trade_off=0.5)["missing_pairs"] == 1
    assert pd.mmr_ranking("r", _scored_prompts(None), {}, trade_off=0.5)["ranking"] == []


def test_summarize_empty_run():
    assert pd.summarize("r", [], {})["mean_novelty"] is None


class FakeJudge:
    """Scores 10 when both prompts have the same text, else 1; fails on chosen prompts."""

    def __init__(self, fail_on: str | None = None):
        self.calls = 0
        self.fail_on = fail_on

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("judge down")
        same = prompt.split("<prompt_a>\n")[1].split("\n")[0] == prompt.split("<prompt_b>\n")[1].split("\n")[0]
        return f"Thinking.\nSCORE: {10 if same else 1}"


def test_score_pairs_appends_and_resumes(tmp_path):
    prompts = [
        pd.Prompt("e0", 0, True, "s", "same"),
        pd.Prompt("e1", 1, False, "s", "same"),
        pd.Prompt("e2", 2, False, "s", "other"),
    ]
    scores_path = tmp_path / "scores.jsonl"
    ids = [_pid(prompts, 0, 1), _pid(prompts, 0, 2), _pid(prompts, 1, 2)]
    flaky = FakeJudge(fail_on="<prompt_b>\nother")

    judged = pd.score_pairs({"r": prompts}, scores_path, pd.judge_scorer(judge=flaky), jobs=2)

    assert judged == 3
    assert flaky.calls == 1 + 2 * pd.JUDGE_ATTEMPTS  # each failing pair is tried JUDGE_ATTEMPTS times
    rows = [json.loads(line) for line in scores_path.read_text().splitlines()]
    assert {r["id"]: r["similarity"] for r in rows} == dict(zip(ids, [1.0, None, None], strict=True))

    healthy = FakeJudge()
    scorer = pd.judge_scorer(judge=healthy)
    assert pd.score_pairs({"r": prompts}, scores_path, scorer) == 2  # only the failed pairs again
    assert healthy.calls == 2
    assert pd.load_scores(scores_path, scorer.name) == dict(zip(ids, [1.0, 0.0, 0.0], strict=True))
    assert pd.score_pairs({"r": prompts}, scores_path, scorer) == 0

    changed = [*prompts[:2], pd.Prompt("e2", 2, False, "s", "new text")]
    assert pd.score_pairs({"r": changed}, scores_path, scorer) == 2  # both pairs with the changed prompt


def test_score_pairs_without_window_scores_every_pair(tmp_path):
    scorer = pd.judge_scorer(judge=FakeJudge())

    assert pd.score_pairs({"r": _prompts(13)}, tmp_path / "scores.jsonl", scorer, window=None) == 13 * 12 // 2


@pytest.mark.parametrize("other", [{"model": "other-model"}, {"effort": "low"}])
def test_scores_of_another_judge_are_rejected(tmp_path, other):
    scores_path = tmp_path / "scores.jsonl"
    pd.score_pairs({"r": _prompts(2)}, scores_path, pd.judge_scorer(judge=FakeJudge(), **other))
    judge = FakeJudge()

    with pytest.raises(ValueError, match="use a new scores file"):
        pd.score_pairs({"r": _prompts(2)}, scores_path, pd.judge_scorer(judge=judge))

    assert judge.calls == 0


@pytest.mark.parametrize("similarity", [-0.1, 1.1])
def test_similarity_outside_range_is_rejected(tmp_path, similarity):
    scores_path = tmp_path / "scores.jsonl"
    scores_path.write_text(json.dumps({"id": "x", "scorer": "s", "similarity": similarity}) + "\n")

    with pytest.raises(ValueError, match="outside 0-1"):
        pd.load_scores(scores_path, "s")


def test_embedding_scorer_is_symmetric_cosine_and_embeds_each_text_once(monkeypatch):
    vectors = {"line 0": [2.0, 0.0], "line 1": [3.0, 4.0], "line 2": [-1.0, 0.0]}
    calls = []

    def fake_embedding(*, model, input, **kwargs):
        calls.append((model, *input))
        return type("R", (), {"data": [{"embedding": vectors[input[0]]}]})()

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    a, b, c = _prompts(3)
    scorer = pd.embedding_scorer("some/model")

    assert scorer.name == "embedding:some/model"
    assert scorer.similarity(a, b) == scorer.similarity(b, a) == pytest.approx(0.6)
    assert scorer.similarity(a, c) == 0.0  # negative cosine
    assert calls == [("some/model", f"line {i}") for i in range(3)]


def test_main_report_only_writes_summary(run_dir, tmp_path, capsys):
    scores_path = tmp_path / "scores.jsonl"
    prompts, _ = pd.build_prompts(*pd.read_run(run_dir))
    scorer = pd.judge_scorer().name
    row = {"run": "x", "id": pd.pair_id("x", *prompts[:2]), "scorer": scorer, "similarity": 1.0}
    scores_path.write_text(json.dumps(row) + "\n")

    summary = pd.main([str(scores_path), f"x={run_dir}", "--report-only", "--mmr", "0.5"])

    assert summary["x"]["prompts"] == 4
    assert summary["x"]["skipped"] == {"merge": 1, "empty": 1, "noop": 0, "no_parent": 0}
    assert summary["x"]["scorer"] == scorer
    assert summary["x"]["missing_pairs"] == 5  # 6 in-window pairs, 1 scored
    assert [r["iteration_id"] for r in summary["x"]["mmr"]["ranking"]] == ["a"]  # the only one with mini-batch scores
    assert json.loads((tmp_path / "scores.summary.json").read_text()) == summary
    assert "x {" in capsys.readouterr().out


def test_claude_cli_judge_runs_without_tools_or_claude_md(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(argv=argv, **kwargs)
        return type("P", (), {"returncode": 0, "stdout": "SCORE: 3", "stderr": ""})()

    monkeypatch.setattr(pd.subprocess, "run", fake_run)

    assert pd.claude_cli_judge()("read @/etc/hosts") == "SCORE: 3"
    argv = seen["argv"]
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-6"
    assert argv[argv.index("--effort") + 1] == "medium"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert argv[argv.index("--setting-sources") + 1] == "project"
    assert seen["input"] == "read \uff20/etc/hosts"  # the CLI would replace @path with the file
    assert seen["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert not Path(seen["cwd"]).exists(), "the judge's temp dir must be removed after the call"


def test_main_rejects_two_runs_with_the_same_name(tmp_path):
    first, second = tmp_path / "a" / "run", tmp_path / "b" / "run"
    with pytest.raises(SystemExit):
        pd.main([str(tmp_path / "scores.jsonl"), str(first), str(second), "--report-only"])


def test_scores_of_the_edit_based_metric_are_rejected(tmp_path):
    scores_path = tmp_path / "scores.jsonl"
    old = json.dumps({"run": "r", "id": "r__p0__p1", "a": "p0", "b": "p1", "score": 10}) + "\n"
    scores_path.write_text(old)
    judge = FakeJudge()

    with pytest.raises(ValueError, match="use a new scores file"):
        pd.score_pairs({"r": _prompts(2)}, scores_path, pd.judge_scorer(judge=judge))

    assert judge.calls == 0
    assert scores_path.read_text() == old


def test_default_embedding_model_goes_to_deepinfra(monkeypatch):
    seen = {}

    def fake_embedding(**kwargs):
        seen.update(kwargs)
        return type("R", (), {"data": [{"embedding": [1.0]}]})()

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-key")
    monkeypatch.delenv("DEEPINFRA_API_BASE", raising=False)
    pd.embedding_scorer().similarity(*_prompts(2))

    assert (seen["model"], seen["custom_llm_provider"]) == ("Qwen/Qwen3-Embedding-8B", "openai")
    assert (seen["api_base"], seen["api_key"]) == ("https://api.deepinfra.com/v1/openai", "test-key")
    # The OpenAI client would otherwise send OPENAI_ORG_ID and OPENAI_PROJECT_ID to DeepInfra.
    assert seen["extra_headers"] == {"OpenAI-Organization": "", "OpenAI-Project": ""}
    assert (seen["encoding_format"], seen["max_retries"]) == ("float", 3)


def test_other_embedding_providers_get_only_the_model_and_the_text(monkeypatch):
    # Providers differ in the options they take: Ollama takes no encoding_format, and Voyage rejects "float".
    seen = {}

    def fake_embedding(**kwargs):
        seen.update(kwargs)
        return type("R", (), {"data": [{"embedding": [1.0]}]})()

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    pd.embedding_scorer("voyage/voyage-3.5").similarity(*_prompts(2))

    assert seen == {"model": "voyage/voyage-3.5", "input": ["line 1"]}


@pytest.mark.parametrize("bad", [["--window", "0"], ["--discount", "0"], ["--discount", "1.1"], ["--mmr", "2"]])
def test_main_rejects_values_out_of_range(tmp_path, bad):
    with pytest.raises(SystemExit):
        pd.main([str(tmp_path / "scores.jsonl"), str(tmp_path / "run"), "--report-only", *bad])


def test_deepinfra_scorer_without_its_key_stops_before_a_request(monkeypatch):
    # LiteLLM would otherwise send OPENAI_API_KEY to DeepInfra.
    calls = []
    monkeypatch.setattr("litellm.embedding", lambda **kwargs: calls.append(kwargs))
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    scorer = pd.embedding_scorer()  # --report-only builds the scorer and needs no key

    with pytest.raises(ValueError, match="DEEPINFRA_API_KEY"):
        scorer.similarity(*_prompts(2))
    assert calls == []


def test_failed_embedding_leaves_only_its_own_pairs_without_a_score(tmp_path, monkeypatch):
    def fake_embedding(*, model, input, **kwargs):
        if input[0] == "line 1":
            raise litellm.ContextWindowExceededError("too long", model, "openai")
        return type("R", (), {"data": [{"embedding": [0.0] if input[0] == "line 2" else [1.0]}]})()

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    prompts = _prompts(5)
    scorer = pd.embedding_scorer("some/model")
    path = tmp_path / "scores.jsonl"

    assert pd.score_pairs({"r": prompts}, path, scorer) == 10
    # Prompt 1 failed and prompt 2 has a zero vector; the pairs of 0, 3 and 4 have scores.
    assert pd.load_scores(path, scorer.name) == {_pid(prompts, i, j): 1.0 for i, j in [(0, 3), (0, 4), (3, 4)]}


def test_rejected_embedding_key_stops_the_run(tmp_path, monkeypatch):
    def fake_embedding(*, model, **kwargs):
        raise litellm.AuthenticationError("bad key", "openai", model)

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    with pytest.raises(litellm.AuthenticationError):
        pd.score_pairs({"r": _prompts(3)}, tmp_path / "scores.jsonl", pd.embedding_scorer("some/model"))


def test_parallel_jobs_embed_each_text_once(tmp_path, monkeypatch):
    calls = []

    def fake_embedding(*, input, **kwargs):
        calls.append(input[0])
        time.sleep(0.01)
        return type("R", (), {"data": [{"embedding": [1.0]}]})()

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    pd.score_pairs({"r": _prompts(8)}, tmp_path / "scores.jsonl", pd.embedding_scorer("some/model"), jobs=8)

    assert sorted(calls) == [f"line {i}" for i in range(8)]


@pytest.mark.parametrize(
    "data",
    [None, [], [{}], [{"embedding": []}], [{"embedding": [None, 1.0]}], [{"embedding": [float("nan"), 1.0]}]]
    + [[{"embedding": [float("inf"), 1.0]}], [{"embedding": [1.0]}]],
)
def test_response_without_a_usable_vector_is_a_failed_embedding(tmp_path, monkeypatch, data):
    def fake_embedding(*, input, **kwargs):
        return type("R", (), {"data": data if input[0] == "line 1" else [{"embedding": [1.0, 0.0]}]})()

    monkeypatch.setattr("litellm.embedding", fake_embedding)
    prompts = _prompts(3)
    scorer = pd.embedding_scorer("some/model")
    path = tmp_path / "scores.jsonl"

    assert pd.score_pairs({"r": prompts}, path, scorer) == 3
    assert pd.load_scores(path, scorer.name) == {_pid(prompts, 0, 2): 1.0}


def test_provider_that_does_not_take_encoding_format_gets_the_request(monkeypatch):
    # A real LiteLLM call: LiteLLM refuses a parameter that Ollama does not support, before it sends a request.
    requests = []

    class Ollama(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"embeddings": [[3.0, 4.0]], "prompt_eval_count": 1}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Ollama) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        monkeypatch.setenv("OLLAMA_API_BASE", f"http://127.0.0.1:{server.server_port}")
        try:
            similarity = pd.embedding_scorer("ollama/nomic-embed-text").similarity(*_prompts(2))
        finally:
            server.shutdown()
            thread.join()
    assert similarity == pytest.approx(1.0)
    # LiteLLM also asks Ollama for model details; only embedding requests have an input.
    assert [request["input"] for request in requests if "input" in request] == [["line 0"], ["line 1"]]
