# SkillsBench adapter

This adapter optimizes one shared agent instruction on
[SkillsBench](https://github.com/benchflow-ai/skillsbench). It runs the tasks
with the [BenchFlow](https://github.com/benchflow-ai/benchflow) CLI.

## What GEPA edits

The candidate has one component, `instruction`. BenchFlow appends it to every
task prompt with `--extra-instruction`. The task skills stay fixed: almost every
SkillsBench skill belongs to a single task, so one shared instruction is the text
that can transfer across train, validation and test tasks.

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
    SkillsBenchConfig(agent="claude", model="claude-sonnet-5-5", jobs_dir=Path("runs/skillsbench"))
)
batch = [{"task_id": "citation-check"}, {"task_id": "xlsx-recover-data"}]
result = adapter.evaluate(batch, {"instruction": "Read each relevant skill before you start."})
```

## Scoring

Each task score is the official verifier reward (1.0 pass, 0.0 fail). A task
with no reward (for example an agent timeout) scores 0.0, as in BenchFlow's own
summary. If BenchFlow writes no `result.json` for a requested task, the adapter
raises `SkillsBenchExecutionError` with BenchFlow's output.

Tasks come from a pinned commit of `benchflow-ai/skillsbench`
(`SKILLSBENCH_COMMIT`), so scores stay comparable across runs.

## Reflection

`make_reflective_dataset` gives the reflection model the task prompt, the agent
trace (clipped to `max_trace_chars`), the failed verifier tests with their
messages, and the tool and skill call counts.
