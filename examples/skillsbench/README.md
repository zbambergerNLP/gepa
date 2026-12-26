# SkillsBench

This entrypoint runs [SkillsBench](https://github.com/benchflow-ai/skillsbench)
through the shared GEPA/FOREST runner. BenchFlow runs each task with an agent
in a local Docker sandbox and scores it with the task's own verifier.

## Editable component

GEPA edits one component:

| Component | Kind | What it holds |
| --- | --- | --- |
| `instruction` | `system_prompt` | The agent instruction. BenchFlow adds it to the task prompt with `--extra-instruction`. |

The skill list is fixed to `@task`: each task keeps its own skills. The run
contract records it in `runtime.fixed_skill_list`. A candidate with any other
component stops with an error before a task runs. An earlier run that edited
the skill list cannot resume with this version.

Skill loading follows the pattern of Codex and Claude Code. The agent sees a
listing of `- name: description (/skills/<name>/SKILL.md)` lines within a
character budget (8,000 by default). Each description is cut to 1,024
characters. When the budget is too small, a skill is listed by name and path
only, and then a note says how many skills are not listed. The skill folders
are mounted at `/skills`, and the agent reads a `SKILL.md` file only when it
needs it.

BenchFlow also links the skills into the agent's own skill folders. An agent
that reads those folders can show a second skill listing that GEPA does not
control.

The seed is the instruction in `benchmark_settings.py`. With the fixed skill
list it is the SkillsBench "with skills" condition.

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

## Model

SkillsBench uses one model for the agent and the proposer. The default is
`deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1214`, the
[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
model served by DeepInfra. DeepInfra serves its own copy (listed as fp8) and
does not publish the checkpoint revision, so the run records the revision as
provider-managed. The Hugging Face head at integration time was
`1589ebaad349c28fa53ee02584ff0b48c1728522`. We cannot verify that DeepInfra
serves that revision.

The two roles get different settings:

- The OpenHands agent gets the model and reasoning effort `high` by default.
  `--agent-reasoning-effort` sets another level (`none`, `low`, `medium`,
  `high` or `xhigh`). The entrypoint refuses it for any other agent or
  model, because those runs would not send it. BenchFlow has no DeepInfra
  provider, so the entrypoint gives BenchFlow
  `--model openai/deepseek-ai/DeepSeek-V4.1-Flash-1214` and
  `--agent-env LLM_BASE_URL=https://api.deepinfra.com/v1/openai`. The agent
  then calls DeepInfra's OpenAI-compatible API. The effort goes through
  `--agent-env LLM_REASONING_EFFORT=<level>`, because OpenHands takes no
  BenchFlow effort option. OpenHands sends it as a top-level
  `reasoning_effort` field. On December 16, 2026, one live call per level
  with one hard prompt gave about 5,000 reasoning tokens at `low` and at
  `high`, and 0 at `none`. The `none` call took about half the wall-clock
  time of the `high` call. `medium` and `xhigh` were not measured. The
  agent does not get a temperature, top-p, seed or output limit, so the
  provider defaults apply. The run identity records an empty
  solver `kwargs`, the BenchFlow model ID in `runtime.bench_model` and the
  agent environment in `runtime.agent_env`.
- The proposer gets the full DeepSeek-V4.1-Flash settings: temperature 1.0,
  top-p 0.95, `max_tokens` 131072 and seed 0. Thinking on and reasoning
  effort 75 are requested through `chat_template_kwargs`. No live call
  verified how DeepInfra handles them. The proposer gets no
  `thinking_token_budget`, because DeepInfra's chat API has no such field.

This default applies to SkillsBench only. The other benchmarks keep
Qwen3.8-27B and the older DeepSeek-V4.1-Flash on local vLLM. To use that pair
here, give `--model hosted_vllm/Qwen/Qwen3.8-27B` and
`--reflection-model hosted_vllm/deepseek-ai/DeepSeek-V4.1-Flash` with `--api-base`.

## Run

Install BenchFlow 0.10.5 so that `bench` is on the `PATH`, and start Docker.

The two roles read the DeepInfra key from different variables:

- The proposer uses LiteLLM's DeepInfra provider, which reads
  `DEEPINFRA_API_KEY`.
- BenchFlow sends the agent traffic on its `openai/` route, which reads
  `OPENAI_API_KEY`. Give BenchFlow the DeepInfra key in that variable.

```bash
export DEEPINFRA_API_KEY=...
OPENAI_API_KEY="$DEEPINFRA_API_KEY" uv run python -m examples.skillsbench.main ...
```

Warning: BenchFlow sends the agent requests with the value of
`OPENAI_API_KEY`. Set it to the DeepInfra key, not an OpenAI key. BenchFlow
does not pass an exported `LLM_API_KEY` or `LLM_BASE_URL` to the agent, so do
not use them. The entrypoint sets the base URL itself.

Warning: BenchFlow reads `./.env` (or the file that `BENCHFLOW_DOTENV_PATH`
names) before the exported variables. If that file sets `OPENAI_API_KEY`, its
value replaces the exported key. Remove `OPENAI_API_KEY` from that file.

Before a DeepInfra agent run, the entrypoint stops with an error if:

- the agent is not `openhands`, because BenchFlow sends other agents on the
  `openai/` route to api.openai.com;
- `DEEPINFRA_API_KEY` is not set;
- `OPENAI_API_KEY` is not equal to `DEEPINFRA_API_KEY`;
- the `.env` file above sets `OPENAI_API_KEY`;
- `./.env` sets `BENCHFLOW_DOTENV_PATH` and the variable is not exported.
  BenchFlow copies `./.env` into its environment, so this would send it to a
  second file. Export `BENCHFLOW_DOTENV_PATH` instead, or remove it from `.env`;
- `--max-cost-usd` is set (see below).

The error messages do not show the key values. The scripted agents `oracle`
and `nop` send no model requests and need none of these settings.

You do not need `--api-base`. LiteLLM's DeepInfra provider drops `seed` by
default, so the proposer settings allow it explicitly and the request carries
seed 0.

LiteLLM has no price for this model. The shared runner registers the DeepInfra
price ($0.20 per 1M input tokens, $0.03 per 1M cached input tokens, $0.60 per
1M output tokens), so the proposer cost is not 0.0.

The entrypoint refuses `--max-cost-usd` with this model. BenchFlow does not know the agent
cost on this route, and an unknown cost stops new rollouts after the first
rollout. Run without a cost cap, or give BenchFlow `--token-budget` through
`SkillsBenchConfig.extra_args` (the entrypoint has no flag for it).

Every run that calls the hosted model needs `--allow-api-calls`. Without the
flag, the run stops before it sends a request. The only exception is the free
check with the reference solutions, which sends no model request:

```bash
uv run python -m examples.skillsbench.main --mode baseline --agent oracle --test-limit 2
```

An optimization run (this calls paid models):

```bash
OPENAI_API_KEY="$DEEPINFRA_API_KEY" uv run python -m examples.skillsbench.main --mode optimize --allow-api-calls
```

The optimizer stops at the first of two limits: the compute budget
(`--max-metric-calls`), or 10 iterations in a row without a better validation
score (`--early-stopping-patience`). So two conditions can use a different
number of metric calls. A resumed run starts the iteration count again, so it
can stop later than an uninterrupted run, but not after the budget.

`--max-workers` sets the trials in one BenchFlow job. `--parallel-jobs` sets
how many jobs run at the same time. Every task has its own skill set and runs
as its own job, so `--parallel-jobs` sets the parallelism and `--max-workers`
has almost no effect.

## Metric

The score of a task is BenchFlow's verifier reward; a missing reward scores
0.0. Held-out results report `pass_at_1`, the mean reward over three fresh
repetitions. BenchFlow has no request seed, so each repetition is a new job.
