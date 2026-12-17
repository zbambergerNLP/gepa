# SkillsBench adapter

This adapter optimizes an agent instruction and an ordered skill list on
[SkillsBench](https://github.com/benchflow-ai/skillsbench). It runs the tasks
with the [BenchFlow](https://github.com/benchflow-ai/benchflow) CLI.

## What GEPA edits

The candidate has two components:

- `instruction` (required). BenchFlow appends it to every task prompt with
  `--extra-instruction`.
- `skills` (optional). The ordered list of skills the agent can load, one name
  per line. `@task` stands for the task's own skills. When `skills` is missing,
  each task keeps its own skills.

The agent gets a listing of `- name: description (/skills/<name>/SKILL.md)`
lines, in list order, and reads a `SKILL.md` file only when it needs it. Each
description is cut to `skill_description_chars`. The listing stays within
`skills_budget_chars`: a skill that does not fit with its description is listed
by name and path only. When no line fits, a note gives the number of skills
that are not listed. A skill that comes from another task is labeled `name (from task)`
in the outputs and the reflection feedback. When the task has its own skill of
that name, the task's copy is used. Otherwise the first task (in sorted order)
that has the skill supplies it. Unknown names are ignored and reported.

The skill files stay fixed. GEPA changes only which skills load and in which order.
Like BenchFlow's own with-skill run, `/skills` also gets the files next to the
skill folders in each source task (for example a `reference.md`). When two
source tasks have a file of the same name, the first in skill order wins.

Limit: BenchFlow also links the mounted skills into the agent's own skill
folders (for OpenHands, `~/.agents/skills` and the workspace `.agents/skills`).
An agent that reads those folders can show its own second skill listing, which
this adapter does not control.

## Setup

1. Install BenchFlow in its own environment: `uv tool install benchflow`.
   The adapter was tested with BenchFlow 0.10.5.
2. Start Docker. Each task builds its own image on first use.
3. Set the API key for the agent you run (for example `ANTHROPIC_API_KEY`).

## Use

```python
from pathlib import Path
from gepa.adapters.skillsbench_adapter import SkillsBenchAdapter, SkillsBenchConfig

adapter = SkillsBenchAdapter(
    SkillsBenchConfig(
        agent="claude",
        model="claude-sonnet-5-5",
        jobs_dir=Path("runs/skillsbench"),
        # A clone of benchflow-ai/skillsbench, checked out at SKILLSBENCH_COMMIT.
        skillsbench_root=Path("~/.cache/gepa/skillsbench").expanduser(),
    )
)
batch = [{"task_id": "citation-check"}, {"task_id": "xlsx-recover-data"}]
result = adapter.evaluate(batch, {"instruction": "Read each relevant skill before you start."})
```

## Scoring

Each task score is the official verifier reward (1.0 pass, 0.0 fail). A task
with no reward (for example an agent timeout) scores 0.0, as in BenchFlow's own
summary. If BenchFlow writes no `result.json` for a requested task (for example
when Docker does not answer), the adapter runs that task again
`missing_result_retries` times (default 1). The same retry covers a sandbox that
failed before the agent started: an unscored result with no tool calls, model
tokens, model reply, verifier result or agent timing, for example a failed image
build. The task also runs again when BenchFlow marked every attempt "retried"
and so kept none, because BenchFlow stopped early. An attempt that BenchFlow
retried scores 0.0, even when its `result.json` has a reward, as in BenchFlow's
own summary. When an earlier attempt that BenchFlow retried reached the agent,
the task does not run again: it scores 0.0, and reflection gets that attempt's
trace. A task that still has no result
scores 0.0, and its `error` holds BenchFlow's error, so one infrastructure
failure does not stop an optimization run. When the kernel killed a process for
memory, the `error` says so, so reflection sees that the sandbox ran out of memory.

Tasks come from a pinned commit of `benchflow-ai/skillsbench`
(`SKILLSBENCH_COMMIT`), so scores stay comparable across runs.

## Reflection

`make_reflective_dataset` gives the reflection model the task prompt, the agent
trace (clipped to `max_trace_chars`), the failed verifier tests with their
messages, the tool and skill call counts, and the skills that were listed.
The `skills` component also gets the task's own skills and the full library.
