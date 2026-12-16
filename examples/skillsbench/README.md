# SkillsBench

This entrypoint runs [SkillsBench](https://github.com/benchflow-ai/skillsbench)
through the shared GEPA/FOREST runner. BenchFlow runs each task with an agent
in a local Docker sandbox and scores it with the task's own verifier.

## Editable components

GEPA edits two components:

| Component | Kind | What it holds |
| --- | --- | --- |
| `instruction` | `system_prompt` | The agent instruction. BenchFlow adds it to the task prompt with `--extra-instruction`. |
| `skills` | `skill_list` | The ordered list of skills the agent loads. One name per line. `@task` stands for the task's own skills. |

Skill loading follows the pattern of Codex and Claude Code. The agent sees a
listing of `- name: description (/skills/<name>/SKILL.md)` lines, in list
order, within a character budget (8,000 by default). Each description is cut
to 1,024 characters. When the budget is too small, a skill is listed by name
and path only, and then a note says how many skills are not listed. The skill
folders are mounted at `/skills`, and the
agent reads a `SKILL.md` file only when it needs it. The skill files stay
fixed; GEPA changes only which skills load and in which order. A skill from
another task is labeled `name (from task)` in the results.

BenchFlow also links the skills into the agent's own skill folders. An agent
that reads those folders can show a second skill listing that GEPA does not
control.

The seed is the instruction in `benchmark_settings.py` and the skill list
`@task`, which is the SkillsBench "with skills" condition.

## Data and split

The tasks come from SkillsBench commit `c4fd665a`. Clone it once:

```bash
git clone https://github.com/benchflow-ai/skillsbench ~/.cache/gepa/skillsbench
```

```bash
git -C ~/.cache/gepa/skillsbench checkout c4fd665ad7221c9071263668fd77adf6ad3703d7
```

SkillsBench has no official split. The entrypoint sorts the 87 task IDs by
SHA-256 of `0:<task_id>` and cuts them 60/20/20: 52 train, 17 validation and
18 test tasks. The policy name is `sha256-v1-task-id-60-20-20`.

## Run

Install BenchFlow 0.10.5 so that `bench` is on the `PATH`, and start Docker.
The OpenHands agent reads `LLM_MODEL`, `LLM_API_KEY` and `LLM_BASE_URL`.

A free check with the reference solutions (no model calls):

```bash
uv run python -m examples.skillsbench.main --mode baseline --agent oracle --test-limit 2
```

An optimization run (this calls paid models):

```bash
uv run python -m examples.skillsbench.main --mode optimize --allow-api-calls --module-selector round_robin
```

`--max-workers` sets the trials in one BenchFlow job. `--parallel-jobs` sets
how many jobs run at the same time. Each distinct skill set runs as its own job.
With `@task`, every task has its own skill set and runs as its own job, so
`--parallel-jobs` sets the parallelism and `--max-workers` has almost no effect.

## Metric

The score of a task is BenchFlow's verifier reward; a missing reward scores
0.0. Held-out results report `pass_at_1`, the mean reward over three fresh
repetitions. BenchFlow has no request seed, so each repetition is a new job.
