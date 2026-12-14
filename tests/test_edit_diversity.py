import json
from pathlib import Path

import pytest

from examples.common import edit_diversity as ed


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
        {"trace_i": 1, "accepted": True, "parent_iteration_ids": ["seed"]},
        {**seed, "tool_prompt": "Use tools.\nRetry failed calls.\n"},
    )
    _write_iteration(
        run, "c", {"trace_i": 2, "accepted": False, "parent_iteration_ids": ["a"]}, {**seed, "tool_prompt": "x\n"}
    )
    # Holds the seed texts again, so it reverts "a": a real edit, not a no-op.
    _write_iteration(run, "revert", {"trace_i": 3, "accepted": False, "parent_iteration_ids": ["a"]}, dict(seed))
    _write_iteration(run, "empty", {"trace_i": 3, "accepted": False, "parent_iteration_ids": ["a"]}, {"x": " \n"})
    _write_iteration(run, "merge", {"trace_i": 4, "accepted": True, "parent_iteration_ids": ["a", "b"]}, seed)
    _write_iteration(run, "none", {"trace_i": 5, "accepted": None, "parent_iteration_ids": ["a"]}, None)
    return run


def test_build_edits_orders_diffs_and_counts_skips(run_dir):
    edits, skipped = ed.build_edits(*ed.read_run(run_dir))

    assert [e.iteration_id for e in edits] == ["a", "b", "c", "revert"]
    assert skipped == {"merge": 1, "empty": 1, "noop": 0, "no_parent": 0}
    a = edits[0]
    assert a.accepted is True and a.parent_iteration_id == "seed"
    assert a.diff.startswith("--- tool_prompt (parent)\n+++ tool_prompt (child)\n")
    assert "+Retry failed calls.\n" in a.diff
    assert "system_prompt" not in a.diff
    # n=1 context: only the line next to the change is kept.
    assert " Answer briefly.\n" in edits[1].diff and " Be helpful.\n" not in edits[1].diff


def test_build_edits_skips_child_equal_to_parent(tmp_path):
    run = tmp_path / "run"
    _write_iteration(run, "seed", {"is_seed": True, "trace_i": -1, "parent_iteration_ids": []}, {"p": "same\n"})
    _write_iteration(run, "same", {"trace_i": 1, "accepted": False, "parent_iteration_ids": ["seed"]}, {"p": "same\n"})

    edits, skipped = ed.build_edits(*ed.read_run(run))

    assert edits == []
    assert skipped == {"merge": 0, "empty": 0, "noop": 1, "no_parent": 0}


def test_build_edits_skips_edit_whose_parent_text_is_missing(tmp_path):
    run = tmp_path / "run"
    _write_iteration(run, "seed", {"is_seed": True, "trace_i": -1, "parent_iteration_ids": []}, None)
    _write_iteration(run, "a", {"trace_i": 1, "accepted": False, "parent_iteration_ids": ["seed"]}, {"p": "new\n"})
    _write_iteration(run, "b", {"trace_i": 2, "accepted": False, "parent_iteration_ids": ["gone"]}, {"p": "new\n"})

    edits, skipped = ed.build_edits(*ed.read_run(run))

    assert edits == []
    assert skipped == {"merge": 0, "empty": 0, "noop": 0, "no_parent": 2}


def _edits(n: int) -> list[ed.Edit]:
    return [ed.Edit(f"e{i}", i, False, "seed", f"+line {i}\n") for i in range(n)]


def test_window_pairs_only_pairs_within_window():
    pairs = [(a.iteration_id, b.iteration_id) for a, b in ed.window_pairs(_edits(5), window=3)]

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
    assert ed.parse_score(reply) == expected


def test_judge_prompt_holds_both_diffs_and_the_score_line():
    a, b = _edits(2)

    prompt = ed.judge_prompt(a, b)

    assert prompt.startswith(ed.JUDGE_TASK)
    assert "### Edit A (unified diff vs its parent)\n+line 0\n" in prompt
    assert "### Edit B (unified diff vs its parent)\n+line 1\n" in prompt
    assert prompt.endswith("end your reply with one line exactly: SCORE: <1-10>")


def test_novelty_uses_max_similarity_in_window_and_counts_missing_pairs():
    edits = _edits(4)

    def pid(i: int, j: int) -> str:
        return ed.pair_id("r", edits[i], edits[j])

    # e1 repeats e0 exactly; e2 shares a little with e0 and more with e1; e3 has no scores.
    scores = {pid(0, 1): 10, pid(0, 2): 4, pid(1, 2): 7}

    values, missing = ed.novelty("r", edits, scores, window=3)

    assert values == pytest.approx([1.0, 0.0, 1 - 6 / 9, 1.0])
    assert missing == 2  # (e1, e3) and (e2, e3); (e0, e3) is outside the window.
    summary = ed.summarize("r", edits, scores, window=3)
    assert summary["diversity"] == round(sum(values), 2)
    assert summary["mean_novelty"] == round(sum(values) / 4, 3)
    assert summary["missing_pairs"] == 2


def test_summarize_empty_run():
    assert ed.summarize("r", [], {})["mean_novelty"] is None


class FakeJudge:
    """Scores 10 when both diffs add the same line, else 1; fails on chosen prompts."""

    def __init__(self, fail_on: str | None = None):
        self.calls = 0
        self.fail_on = fail_on

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("judge down")
        diffs = prompt.split("unified diff vs its parent)\n")[1:]
        same = diffs[0].split("\n")[0] == diffs[1].split("\n")[0]
        return f"Thinking.\nSCORE: {10 if same else 1}"


def test_score_pairs_appends_and_resumes(tmp_path):
    edits = [
        ed.Edit("e0", 0, True, "s", "+same\n"),
        ed.Edit("e1", 1, False, "s", "+same\n"),
        ed.Edit("e2", 2, False, "s", "+other\n"),
    ]
    scores_path = tmp_path / "scores.jsonl"
    flaky = FakeJudge(fail_on="+other")

    judged = ed.score_pairs({"r": edits}, scores_path, flaky, jobs=2)

    assert judged == 3
    assert flaky.calls == 1 + 2 * ed.JUDGE_ATTEMPTS  # each failing pair is tried JUDGE_ATTEMPTS times
    rows = [json.loads(line) for line in scores_path.read_text().splitlines()]
    assert {r["id"]: r["score"] for r in rows} == {"r__e0__e1": 10, "r__e0__e2": None, "r__e1__e2": None}

    healthy = FakeJudge()
    assert ed.score_pairs({"r": edits}, scores_path, healthy) == 2  # only the failed pairs again
    assert healthy.calls == 2
    assert ed.load_scores(scores_path) == {"r__e0__e1": 10, "r__e0__e2": 1, "r__e1__e2": 1}
    assert ed.score_pairs({"r": edits}, scores_path, healthy) == 0


def test_main_report_only_writes_summary(run_dir, tmp_path, capsys):
    scores_path = tmp_path / "scores.jsonl"
    scores_path.write_text(json.dumps({"run": "x", "id": "x__a__b", "score": 10}) + "\n")

    summary = ed.main([str(scores_path), f"x={run_dir}", "--report-only"])

    assert summary["x"]["edits"] == 4
    assert summary["x"]["skipped"] == {"merge": 1, "empty": 1, "noop": 0, "no_parent": 0}
    assert summary["x"]["missing_pairs"] == 5  # 6 in-window pairs, 1 scored
    assert json.loads((tmp_path / "scores.summary.json").read_text()) == summary
    assert "x {" in capsys.readouterr().out


def test_claude_cli_judge_runs_without_tools_or_claude_md(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(argv=argv, **kwargs)
        return type("P", (), {"returncode": 0, "stdout": "SCORE: 3", "stderr": ""})()

    monkeypatch.setattr(ed.subprocess, "run", fake_run)

    assert ed.claude_cli_judge()("the prompt") == "SCORE: 3"
    argv = seen["argv"]
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--effort") + 1] == "medium"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert argv[argv.index("--setting-sources") + 1] == "project"
    assert seen["input"] == "the prompt"
    assert seen["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert not Path(seen["cwd"]).exists(), "the judge's temp dir must be removed after the call"


def test_main_rejects_two_runs_with_the_same_name(tmp_path):
    first, second = tmp_path / "a" / "run", tmp_path / "b" / "run"
    with pytest.raises(SystemExit):
        ed.main([str(tmp_path / "scores.jsonl"), str(first), str(second), "--report-only"])
