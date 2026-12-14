"""Edit diversity of a GEPA/FOREST run, scored by a pairwise LLM judge.

The metric looks at every proposal of a run (accepted and rejected) as an
*edit*: the unified diff between the proposal and its parent. An LLM judge
scores each pair of edits that are at most ``window - 1`` positions apart on a
1-10 rubric of shared behavior (10 = the same behavior change). With
``sim = (score - 1) / 9``, the novelty of edit ``j`` is ``1 - max sim`` to the
earlier edits in its window (the first edit has novelty 1). Run diversity is
the sum of novelty over all edits; ``mean_novelty`` is the same per edit.

The judge sees only the two diffs. The default judge is Claude Opus 5.5 at
medium effort through the ``claude`` CLI.

Usage::

    uv run python -m examples.common.edit_diversity scores.jsonl \\
        appworld_gepa=/path/to/run appworld_forest=/path/to/other_run --jobs 8

Scores are appended to ``scores.jsonl`` as they arrive, so a rerun resumes and
only scores the missing pairs. ``--report-only`` skips the judge. The summary
goes to ``scores.summary.json``.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

WINDOW = 10
JUDGE_MODEL = "claude-opus-5-5"
JUDGE_EFFORT = "medium"
JUDGE_ATTEMPTS = 3

# Kept word for word as calibrated against the gold labels (the "gold set" phrase included).
JUDGE_TASK = """You score pairs of edits to an LLM agent's system prompt, for a gold set.
Judge BEHAVIOR, not wording: what the agent will do differently after each edit.

Method:
1. List the distinct behavior changes edit A makes (a new instruction, restriction, strategy,
   procedure or clarification that changes what the agent does). Ignore pure rewording.
2. Do the same for edit B.
3. Match them: two behavior changes match when they make the agent act differently in the
   same way, even if the wording or position differs.
4. Shared fraction = matched behavior changes / all distinct behavior changes of A and B together.
5. Pick the ONE score below whose definition fits.

Score rubric (shared behavior between A and B):
1  Unrelated. No shared behavior change, and they act on different parts of the task.
2  Same area, different behaviors. Same topic or tool (for example both about Venmo), but no shared behavior change.
3  Interacting. No shared behavior change, but both act on the same decision, so one can change the effect of the other.
4  Small overlap. Shared fraction above 0 and up to 25%.
5  Partial overlap. Shared fraction above 25% and up to 50%.
6  Half or more. Shared fraction above 50% and up to 75%.
7  Mostly shared. Shared fraction above 75%, but at least one edit still has a unique MAIN behavior change.
8  Nearly the same. All main behavior changes are shared; only minor unique details remain on either side.
9  Same behavior, different strength or scope (stricter or looser, more or fewer cases).
10 Same behavior. Only wording, position or examples differ."""

_SCORE_RE = re.compile(r"SCORE:\s*(\d+)")

Judge = Callable[[str], str]


@dataclass(frozen=True)
class Edit:
    """One proposal as a diff against its single parent."""

    iteration_id: str
    trace_i: int
    accepted: bool | None
    parent_iteration_id: str
    diff: str


def read_run(run_dir: str | Path) -> tuple[dict[str, dict], dict[str, dict[str, str]]]:
    """Read ``<run_dir>/iterations/*/meta.json`` and ``components/*.txt``.

    Returns:
        The meta dict and the component texts (file stem -> text), each keyed
        by iteration directory name.
    """
    metas: dict[str, dict] = {}
    texts: dict[str, dict[str, str]] = {}
    for meta_path in sorted(Path(run_dir, "iterations").glob("*/meta.json")):
        iteration_id = meta_path.parent.name
        metas[iteration_id] = json.loads(meta_path.read_text())
        components = meta_path.parent / "components"
        if components.is_dir():
            texts[iteration_id] = {p.stem: p.read_text() for p in sorted(components.glob("*.txt"))}
    return metas, texts


def build_edits(metas: dict[str, dict], texts: dict[str, dict[str, str]]) -> tuple[list[Edit], dict[str, int]]:
    """Turn every single-parent proposal into an :class:`Edit`, in run order.

    Merges (several parents), empty proposals, proposals equal to their
    parent and proposals whose parent text is missing are not edits; each
    kind is counted. The seed and iterations with
    no proposal are left out without a count. Order is ``(trace_i, iteration_id)``.

    Returns:
        The edits and the skip counts (``merge``, ``empty``, ``noop``, and
        ``no_parent`` for a parent whose text is missing).
    """
    edits = []
    skipped = {"merge": 0, "empty": 0, "noop": 0, "no_parent": 0}
    for iteration_id, meta in metas.items():
        parents = meta.get("parent_iteration_ids") or []
        if iteration_id not in texts or meta.get("is_seed"):
            continue
        if len(parents) != 1:
            skipped["merge"] += 1
            continue
        if parents[0] not in texts:
            skipped["no_parent"] += 1
            continue
        child, parent = texts[iteration_id], texts[parents[0]]
        if not any(text.strip() for text in child.values()):
            skipped["empty"] += 1
            continue
        diff = "".join(
            "".join(
                difflib.unified_diff(
                    parent.get(name, "").splitlines(True),
                    text.splitlines(True),
                    f"{name} (parent)",
                    f"{name} (child)",
                    n=1,
                )
            )
            for name, text in child.items()
            if parent.get(name, "") != text
        )
        if not diff:
            skipped["noop"] += 1
            continue
        edits.append(Edit(iteration_id, meta["trace_i"], meta.get("accepted"), parents[0], diff))
    edits.sort(key=lambda e: (e.trace_i, e.iteration_id))
    return edits, skipped


def window_pairs(edits: list[Edit], window: int = WINDOW) -> Iterable[tuple[Edit, Edit]]:
    """Yield each ``(earlier, later)`` pair at most ``window - 1`` positions apart."""
    for j in range(len(edits)):
        for i in range(max(0, j - window + 1), j):
            yield edits[i], edits[j]


def pair_id(run: str, a: Edit, b: Edit) -> str:
    return f"{run}__{a.iteration_id}__{b.iteration_id}"


def judge_prompt(a: Edit, b: Edit) -> str:
    return (
        f"{JUDGE_TASK}\n\n"
        f"### Edit A (unified diff vs its parent)\n{a.diff}\n\n"
        f"### Edit B (unified diff vs its parent)\n{b.diff}\n\n"
        "Score how much behavior change edits A and B share, with the rubric (1-10)."
        "\n\nThink it through, then end your reply with one line exactly: SCORE: <1-10>"
    )


def parse_score(reply: str) -> int | None:
    """The last ``SCORE: n`` in the reply, or None when it is missing or not in 1-10."""
    found = _SCORE_RE.findall(reply)
    if not found:
        return None
    score = int(found[-1])
    return score if 1 <= score <= 10 else None


def claude_cli_judge(model: str = JUDGE_MODEL, effort: str = JUDGE_EFFORT, timeout: float = 900) -> Judge:
    """A judge that runs one ``claude -p`` call per pair, with no tools, MCP, CLAUDE.md or user settings.

    Each call runs in its own empty temp dir, so ``--setting-sources project``
    loads no settings or hooks at all.
    """
    argv = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--no-session-persistence"]
    argv += ["--strict-mcp-config", "--setting-sources", "project"]
    env = {**os.environ, "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}

    def judge(prompt: str) -> str:
        with tempfile.TemporaryDirectory(prefix="edit-diversity-judge-") as workdir:
            proc = subprocess.run(
                argv, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=workdir, env=env, check=False
            )
        if proc.returncode != 0:
            raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[-300:]}")
        return proc.stdout

    return judge


def _judge_score(judge: Judge, prompt: str) -> int | None:
    for _ in range(JUDGE_ATTEMPTS):
        try:
            score = parse_score(judge(prompt))
        except (RuntimeError, subprocess.TimeoutExpired):
            continue
        if score is not None:
            return score
    return None


def load_scores(scores_path: str | Path) -> dict[str, int]:
    """Pair id -> judge score, from a scores file (failed pairs are left out)."""
    path = Path(scores_path)
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["id"]: row["score"] for row in rows if row.get("score") is not None}


def score_pairs(
    runs: dict[str, list[Edit]],
    scores_path: str | Path,
    judge: Judge,
    jobs: int = 8,
    window: int = WINDOW,
) -> int:
    """Judge every in-window pair that has no score yet; append one row per pair.

    A pair whose judge calls all fail gets ``"score": null`` and is retried on
    the next call.

    Returns:
        The number of pairs judged in this call.
    """
    done = load_scores(scores_path)
    todo = [
        (run, pair_id(run, a, b), a, b)
        for run, edits in runs.items()
        for a, b in window_pairs(edits, window)
        if pair_id(run, a, b) not in done
    ]
    lock = threading.Lock()

    def one(item: tuple[str, str, Edit, Edit]) -> None:
        run, pid, a, b = item
        score = _judge_score(judge, judge_prompt(a, b))
        row = {"run": run, "id": pid, "a": a.iteration_id, "b": b.iteration_id, "score": score}
        with lock, open(scores_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, todo))
    return len(todo)


def novelty(run: str, edits: list[Edit], scores: dict[str, int], window: int = WINDOW) -> tuple[list[float], int]:
    """Per-edit novelty and the number of in-window pairs with no score.

    A missing pair counts as no similarity, so missing pairs raise novelty;
    report them next to the result.
    """
    values, missing = [], 0
    for j in range(len(edits)):
        sims = []
        for i in range(max(0, j - window + 1), j):
            score = scores.get(pair_id(run, edits[i], edits[j]))
            if score is None:
                missing += 1
            else:
                sims.append((score - 1) / 9)
        values.append(1 - max(sims, default=0.0))
    return values, missing


def summarize(
    run: str, edits: list[Edit], scores: dict[str, int], window: int = WINDOW, skipped: dict[str, int] | None = None
) -> dict:
    values, missing = novelty(run, edits, scores, window)
    return {
        "edits": len(edits),
        "skipped": skipped or {},
        "accepted_edits": sum(1 for e in edits if e.accepted),
        "diversity": round(sum(values), 2),
        "mean_novelty": round(sum(values) / len(values), 3) if values else None,
        "missing_pairs": missing,
        "window": window,
    }


def _parse_run(arg: str) -> tuple[str, str]:
    name, sep, path = arg.partition("=")
    return (name, path) if sep else (Path(arg).name, arg)


def main(argv: list[str] | None = None) -> dict[str, dict]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", help="JSONL file of pair scores (appended to, and resumed from)")
    parser.add_argument("runs", nargs="+", help="run directories, each as NAME=PATH or PATH")
    parser.add_argument("--jobs", type=int, default=8, help="parallel judge calls")
    parser.add_argument("--window", type=int, default=WINDOW, help="edits per sliding window")
    parser.add_argument("--model", default=JUDGE_MODEL, help="judge model for the claude CLI")
    parser.add_argument("--effort", default=JUDGE_EFFORT, help="judge reasoning effort")
    parser.add_argument("--report-only", action="store_true", help="do not call the judge")
    args = parser.parse_args(argv)
    if args.window < 2:
        parser.error("--window must be at least 2")

    runs: dict[str, str] = {}
    for name, path in map(_parse_run, args.runs):
        if name in runs:
            parser.error(f"two runs are named {name!r}; name them as NAME=PATH")
        runs[name] = path
    built = {name: build_edits(*read_run(path)) for name, path in runs.items()}
    edits = {name: run_edits for name, (run_edits, _) in built.items()}
    if not args.report_only:
        score_pairs(edits, args.scores, claude_cli_judge(args.model, args.effort), args.jobs, args.window)
    scores = load_scores(args.scores)
    summary = {
        name: summarize(name, run_edits, scores, args.window, skipped) for name, (run_edits, skipped) in built.items()
    }
    summary_path = Path(args.scores).with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    for name, row in summary.items():
        print(name, json.dumps(row))
    return summary


if __name__ == "__main__":
    main()
