"""Counterfactual reflection: verbalized sampling one step above the edit.

For each reflection job, the proposer makes three language-model passes:

1. Counterfactual pass. For each failed example, the model finds the decisive
   agent step, lists alternative actions the agent could have taken at that
   step, and writes one reflection (an instruction-level lesson) per
   alternative.
2. Selection pass. The pooled reflections form the menu of a
   :class:`~gepa.strategies.action_space.VerbalizedActionSelector`. The model
   verbalizes a distribution over them and one is drawn from the tail
   (``p < tau``), as in the stateless verbalized-sampling arm.
3. Edit pass. The vanilla reflection prompt is rendered with the chosen
   reflection appended as the direction of the edit.

When the counterfactual pass yields no parsable alternatives, the edit pass runs
without a direction and the proposal records ``counterfactual_fallback``. When a
counterfactual, selector or edit call fails with an error that is not fatal, only
that job is dropped, and its metadata records ``proposal_drop_reason``. Fatal
provider, journal and text-limit errors still stop the run. With a response
journal, each such failure is recorded at its slot, so a resumed iteration replays
the same drop instead of calling the model again. A pool with one idea uses it
without a selector call.
"""

from __future__ import annotations

import hashlib
import random
import re
import threading
from dataclasses import dataclass
from typing import Any

from gepa.lm import LMProviderError, ProviderIdentityMismatchError
from gepa.proposer.reflective_mutation.base import LanguageModel
from gepa.proposer.reflective_mutation.reflection_lm import (
    ReflectionJob,
    ReflectionProposal,
    StatelessReflectionLM,
)
from gepa.response_journal import ACTIVE_RESPONSE_JOURNAL_SCOPE, ResponseJournalError, canonical_request_digest
from gepa.strategies.action_space import DEFAULT_VERBALIZED_ACTION_K, VerbalizedActionSelector
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.strategies.text_limits import TextLimitError, TextLimits

COUNTERFACTUAL_POLICY_VERSION = 2
DEFAULT_COUNTERFACTUAL_ALTERNATIVES = 3

# Errors that must stop the run; any other counterfactual, selector or edit error only drops its own job.
_FATAL_ERRORS = (LMProviderError, ProviderIdentityMismatchError, ResponseJournalError, TextLimitError)
_FAILURE_SCOPE_SUFFIX = "/counterfactual-failures"
# Attributes through which simple LM wrappers (e.g. ``TrackingLM._fn``) hold the LM they wrap.
_WRAPPED_LM_ATTRIBUTES = ("_inner", "lm", "_lm", "_fn")
_MAX_WRAPPER_DEPTH = 8


class ReplayedLMFailureError(RuntimeError):
    """A failure that a previous run recorded for this journal slot, raised again on resume."""


def describe_failure(exc: BaseException) -> str:
    """Name a dropped call's failure the same way in a live run and in a replay.

    Args:
        exc: The failure.

    Returns:
        ``"<Type>: <message>"``, or the recorded text for a replayed failure.
    """
    return str(exc) if isinstance(exc, ReplayedLMFailureError) else f"{type(exc).__name__}: {exc}"


class _FailureJournaledLM:
    """Record non-fatal call failures in the response journal so a resume replays them.

    A journaled LM advances its slot only after a call succeeds. A failed call that
    drops one job would let the next call take its slot, so a resumed run that
    reaches the failed call again would find another request there. This wrapper
    stores each such failure in a separate scope at the same slot, skips the slot,
    and on resume raises the recorded failure again instead of calling the model.
    Without an active journal it only forwards calls.
    """

    def __init__(self, lm: LanguageModel):
        self._inner: Any = lm
        # Journaled calls already run one at a time inside the LM; this lock also
        # covers the failure record and the cursor update around each call.
        self._lock = threading.RLock()
        if callable(getattr(lm, "batch_complete", None)):
            self.batch_complete = self._batch_complete

    def __getattr__(self, name: str) -> Any:
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def _journaled_lm(self) -> Any | None:
        """Find the LM that owns the response journal, also behind simple wrappers."""
        current = self._inner
        for _ in range(_MAX_WRAPPER_DEPTH):
            if getattr(current, "_response_journal", None) is not None:
                return current
            current = next(
                (getattr(current, attr) for attr in _WRAPPED_LM_ATTRIBUTES if getattr(current, attr, None) is not None),
                None,
            )
            if current is None:
                return None
        return None

    def _journal_slot(self) -> tuple[Any, Any, str, int] | None:
        scope = ACTIVE_RESPONSE_JOURNAL_SCOPE.get()
        if scope is None:
            return None
        owner = self._journaled_lm()
        if owner is None or not callable(getattr(owner, "response_journal_cursor_state", None)):
            return None
        return owner, owner._response_journal, scope, owner.response_journal_cursor_state().get(scope, 0)

    @staticmethod
    def _digest(owner: Any, prompt: Any) -> str:
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        # Same canonical form as the LM's own journal digest: it raises TypeError on
        # a value without a stable JSON form instead of hashing its repr.
        return canonical_request_digest({"model": getattr(owner, "model", None), "messages": messages})

    def __call__(self, prompt: Any) -> str:
        with self._lock:
            slot = self._journal_slot()
            if slot is None:
                return self._inner(prompt)
            owner, journal, scope, ordinal = slot
            failure_scope = scope + _FAILURE_SCOPE_SUFFIX
            digest = self._digest(owner, prompt)
            recorded = journal.load(failure_scope, ordinal, digest)
            if recorded is not None:
                self._skip_slot(owner, scope, ordinal)
                raise ReplayedLMFailureError(str(recorded.get("error", "")))
            try:
                return self._inner(prompt)
            except _FATAL_ERRORS:
                raise
            except Exception as exc:
                if owner.response_journal_cursor_state().get(scope, 0) == ordinal:
                    usage = {"cost": 0.0, "tokens_in": 0, "tokens_out": 0}
                    journal.store(failure_scope, ordinal, digest, {"error": describe_failure(exc), "usage": usage})
                    self._skip_slot(owner, scope, ordinal)
                raise

    def _batch_complete(self, messages_list: list[Any]) -> list[str]:
        # A journaled batch uses one slot per prompt, the same slots its per-prompt
        # fallback uses. If an earlier run recorded a failure at one of them, skip the
        # batch so the fallback replays that failure instead of calling the model again.
        with self._lock:
            slot = self._journal_slot()
            if slot is not None:
                owner, journal, scope, ordinal = slot
                for index, messages in enumerate(messages_list):
                    digest = self._digest(owner, messages)
                    if journal.load(scope + _FAILURE_SCOPE_SUFFIX, ordinal + index, digest) is not None:
                        raise ReplayedLMFailureError("A recorded failure needs per-prompt replay.")
            return self._inner.batch_complete(messages_list)

    @staticmethod
    def _skip_slot(owner: Any, scope: str, ordinal: int) -> None:
        state = owner.response_journal_cursor_state()
        state[scope] = ordinal + 1
        owner.restore_response_journal_cursor_state(state)


COUNTERFACTUAL_PROMPT_TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
<curr_param>
```

The following are examples of task inputs, the assistant's trajectory or response for each, and feedback:
```
<side_info>
```

Your task is counterfactual analysis of the failures. Do not rewrite the instructions yet.

For each example where the assistant failed or fell short of full marks:
1. Find the decisive step: the single step in the trajectory (a tool call, a decision, or a part of the final \
answer) where a different choice would most likely have changed the outcome.
2. List {n_alternatives} different actions the assistant could plausibly have taken at that step instead. Make \
them meaningfully different from each other, not rewordings of one idea.
3. For each alternative, write one reflection: the general lesson, stated as guidance for the instructions, that \
would lead the assistant to take that alternative in similar situations. Keep it general; do not name this \
example's specific entities unless the lesson depends on them.

Skip examples that fully succeeded. Return only:
<response>
<trace example="1">
<decisive_step>the step and what the assistant did there</decisive_step>
<alternative>
<action>what the assistant could have done instead</action>
<reflection>the instruction-level lesson that leads to this action</reflection>
</alternative>
...repeat for {n_alternatives} alternatives...
</trace>
...repeat for each failed example...
</response>
"""

COUNTERFACTUAL_SELECTOR_PROMPT = """\
Choose which counterfactual reflection should drive the next edit of the document.

## Current document component
```
{current_prompt}
```
Current component length: {prompt_chars} characters.

## Recent feedback summary
{feedback_summary}

## Counterfactual reflections
Each option names a decisive step in a failed trajectory, an alternative action at that step, and the lesson \
that would lead to it.
{action_menu}

Score {k} candidate reflections by how likely an edit that follows each one is to improve the document given \
the feedback. In each <probability> field, give a finite nonnegative relative weight. The harness normalizes \
these weights; they do not need to sum to 1. Do not calculate or repeatedly adjust their sum. {weight_rule}
{support_rule}

Consider less obvious reflections when the feedback supports them.

Return:
<response>
<candidate>
<action>menu_id_here</action>
<reasoning>why an edit following this reflection would help</reasoning>
<probability>0.XX</probability>
</candidate>
...repeat for {k} candidates...
</response>
"""

EDIT_DIRECTION_SUFFIX = """

## Direction for this edit
A counterfactual analysis of one failed example found this decisive step:
{decisive_step}

At that step the assistant could instead have done this:
{action}

The lesson that leads to that action:
{reflection}

Write the new instruction so that it applies this lesson. Keep the parts of the current instruction that still \
work. Provide the new instructions within ``` blocks."""

# A caller's own template sets the output format, so its direction must not ask for an instruction.
CUSTOM_TEMPLATE_DIRECTION_SUFFIX = EDIT_DIRECTION_SUFFIX.replace(
    "Write the new instruction so that it applies this lesson. Keep the parts of the current instruction that still \
work. Provide the new instructions within ``` blocks.",
    "Write the new text so that it applies this lesson. Keep the parts of the current text that still work. Use the \
output format that the task above asks for, within ``` blocks.",
)

_TRACE_RE = re.compile(r"<trace\b[^>]*>(.*?)</trace>", re.DOTALL | re.IGNORECASE)
_ALTERNATIVE_RE = re.compile(r"<alternative\b[^>]*>(.*?)</alternative>", re.DOTALL | re.IGNORECASE)


def _tag(text: str, name: str) -> str:
    match = re.search(rf"<{name}\b[^>]*>(.*?)</{name}>", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


@dataclass(frozen=True)
class CounterfactualIdea:
    """One alternative action at a decisive step, with its reflection.

    Attributes:
        menu_id: Stable selector identifier ``t{trace}.a{alternative}``.
        trace: One-based index of the trace block in the counterfactual output.
        decisive_step: The step where a different choice would change the outcome.
        action: The alternative action at that step.
        reflection: The instruction-level lesson that leads to the action.
    """

    menu_id: str
    trace: int
    decisive_step: str
    action: str
    reflection: str

    @property
    def menu_description(self) -> str:
        """Render the idea as one selector menu line."""
        return f"[step] {self.decisive_step} | [alternative] {self.action} | [lesson] {self.reflection}"

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable form recorded in proposal metadata."""
        return {
            "id": self.menu_id,
            "trace": self.trace,
            "decisive_step": self.decisive_step,
            "action": self.action,
            "reflection": self.reflection,
        }


def parse_counterfactual_ideas(raw_output: str) -> list[CounterfactualIdea]:
    """Parse counterfactual alternatives from one model response.

    Trace blocks without a decisive step and alternatives without both an
    action and a reflection are skipped.

    Args:
        raw_output: Model response in the counterfactual XML format.

    Returns:
        Ideas in response order with unique ``t{i}.a{j}`` identifiers.
    """
    ideas: list[CounterfactualIdea] = []
    for trace_index, trace_body in enumerate(_TRACE_RE.findall(raw_output), start=1):
        decisive_step = _tag(trace_body, "decisive_step")
        if not decisive_step:
            continue
        for alt_index, alt_body in enumerate(_ALTERNATIVE_RE.findall(trace_body), start=1):
            action = _tag(alt_body, "action")
            reflection = _tag(alt_body, "reflection")
            if action and reflection:
                ideas.append(
                    CounterfactualIdea(f"t{trace_index}.a{alt_index}", trace_index, decisive_step, action, reflection)
                )
    return ideas


class CounterfactualIdeaSelector(VerbalizedActionSelector[CounterfactualIdea]):
    """Verbalized tail sampling over counterfactual reflections instead of a fixed catalog."""

    prompt_template = COUNTERFACTUAL_SELECTOR_PROMPT


def counterfactual_policy_contract(
    n_alternatives: int = DEFAULT_COUNTERFACTUAL_ALTERNATIVES,
    k: int = DEFAULT_VERBALIZED_ACTION_K,
    tau: float | None = None,
    custom_templates: bool = False,
) -> dict[str, Any]:
    """Describe the counterfactual policy for run contracts.

    Args:
        n_alternatives: Alternatives requested per decisive step.
        k: Maximum candidates the selector scores per job.
        tau: Fixed tail threshold, or ``None`` for ``1 / k_effective`` per job.
        custom_templates: Whether the run sets per-component reflection templates. Those
            components use ``CUSTOM_TEMPLATE_DIRECTION_SUFFIX``, so its hash is recorded too.

    Returns:
        JSON-serializable policy fields used for reproducible runs.
    """
    prompt_text = "\0".join((COUNTERFACTUAL_PROMPT_TEMPLATE, COUNTERFACTUAL_SELECTOR_PROMPT, EDIT_DIRECTION_SUFFIX))
    return {
        "version": COUNTERFACTUAL_POLICY_VERSION,
        "prompts_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "branch_point": "decisive_agent_step",
        "n_alternatives": n_alternatives,
        "k": k,
        "k_effective": "min(k, pool_size)",
        "single_idea_pool": "chosen_without_selector_call",
        "tau": tau if tau is not None else "1/k_effective",
        "sampling": "tail",
        "selection_granularity": "per_job",
        **(
            {"custom_direction_sha256": hashlib.sha256(CUSTOM_TEMPLATE_DIRECTION_SUFFIX.encode()).hexdigest()}
            if custom_templates
            else {}
        ),
    }


class CounterfactualReflectionLM(StatelessReflectionLM):
    """Propose edits from tail-sampled counterfactual reflections.

    Args:
        lm: Model used for the counterfactual, selection, and edit passes.
        n_alternatives: Alternative actions requested per decisive step.
        k: Maximum candidates the selector scores; each job uses
            ``min(k, pool_size)``.
        tau: Fixed tail threshold, or ``None`` for ``1 / k_effective``.
        reflection_prompt_template: Edit-pass template override, as for
            :class:`StatelessReflectionLM`.
        logger: Optional run logger.
        rng: Seeded sampling RNG; rebound to the run RNG through ``bind_rng``.
        text_limits: Optional prompt and document limits. When ``optimize`` also
            gets ``text_limits``, pass the same value here; a mismatch raises.

    Raises:
        ValueError: ``n_alternatives`` or ``k`` is below one, or ``tau`` is outside (0, 1].
    """

    def __init__(
        self,
        lm: LanguageModel,
        *,
        n_alternatives: int = DEFAULT_COUNTERFACTUAL_ALTERNATIVES,
        k: int = DEFAULT_VERBALIZED_ACTION_K,
        tau: float | None = None,
        reflection_prompt_template: str | dict[str, str] | None = None,
        logger: Any | None = None,
        rng: random.Random | None = None,
        text_limits: TextLimits | None = None,
    ):
        if n_alternatives < 1:
            raise ValueError("n_alternatives must be at least 1")
        if k < 1:
            raise ValueError("k must be at least 1")
        if tau is not None and not 0 < tau <= 1:
            raise ValueError("tau must be in (0, 1]")
        super().__init__(
            _FailureJournaledLM(lm),
            reflection_prompt_template=reflection_prompt_template,
            logger=logger,
            rng=rng,
            text_limits=text_limits,
        )
        self.n_alternatives = n_alternatives
        self.k = k
        self.tau = tau

    def bind_logger(self, logger: Any) -> None:
        """Use GEPA's run logger unless the caller supplied one.

        Args:
            logger: Object exposing ``log(message)``.
        """
        if self.logger is None:
            self.logger = logger

    def bind_reflection_prompt_template(self, template: str | dict[str, str] | None) -> None:
        """Use the run's edit-pass template unless the caller supplied one.

        Args:
            template: Template passed to ``optimize``, or ``None``.
        """
        if self.reflection_prompt_template is None:
            self.reflection_prompt_template = template

    def _complete_or_drop(self, prompts: list[Any], messages_list: list[Any]) -> list[str | None]:
        """Complete a pass so that a non-fatal failure drops only its own job.

        The base helper raises for a single prompt. Here that would make the caller
        retry per task after other calls in the batch were journaled, so the replay
        order would no longer match. A single failed prompt returns ``None`` instead.

        Args:
            prompts: Rendered prompts, one per job.
            messages_list: Chat messages, one per job.

        Returns:
            One output per prompt, or ``None`` for a prompt that failed.

        Raises:
            LMProviderError: The provider failed in a way that must stop the run.
            ProviderIdentityMismatchError: The provider identity changed.
            ResponseJournalError: A replay slot does not match its request.
            TextLimitError: A prompt is longer than the text limits allow.
        """
        if len(prompts) != 1:
            return self._batch_complete(prompts, messages_list)
        try:
            return self._batch_complete(prompts, messages_list)
        except _FATAL_ERRORS:
            raise
        except Exception as exc:
            self._log(f"Counterfactual reflection call failed ({describe_failure(exc)}); dropping this job.")
            return [None]

    def _select_idea(
        self, ideas: list[CounterfactualIdea], current_text: str, feedback: str
    ) -> tuple[CounterfactualIdea, dict[str, Any]]:
        if len(ideas) == 1:
            # The pick is fixed, so skip the selector call and its random draw.
            return ideas[0], {"k": 1, "sampled": [ideas[0].menu_id], "single_idea_pool": True}
        k_effective = min(self.k, len(ideas))
        selector = CounterfactualIdeaSelector(
            ideas, self.lm, k=k_effective, tau=self.tau, rng=self.rng, text_limits=self.text_limits
        )
        chosen = selector.select(1, self.rng, candidate=current_text, feedback_summary=feedback)[0]
        return chosen, {**selector.history[-1], "k": k_effective, "raw_outputs": list(selector.raw_outputs)}

    def reflect_many(self, jobs: list[ReflectionJob]) -> list[tuple[ReflectionProposal, StatelessReflectionLM]]:
        """Run the counterfactual, selection, and edit passes for every job.

        Counterfactual prompts for all jobs go out as one batch, then each job
        makes one selector call, then all edit prompts go out as one batch.

        Args:
            jobs: ``(candidate, reflective_dataset, components_to_update)``
                triples, each selecting exactly one component.

        Returns:
            One ``(proposal, self)`` pair per job, in job order.

        Raises:
            ValueError: A job selects other than exactly one component.
        """
        for _candidate, _dataset, components in jobs:
            if len(components) != 1:
                raise ValueError("Counterfactual reflection requires exactly one component per job.")

        proposals = [ReflectionProposal(new_texts={}, prompts={}, raw_lm_outputs={}) for _ in jobs]
        active: list[int] = []
        for job_idx, (_candidate, dataset, components) in enumerate(jobs):
            if dataset.get(components[0]):
                active.append(job_idx)
            else:
                self._log(f"Component '{components[0]}' is not in reflective dataset. Skipping.")

        cf_rendered = []
        for job_idx in active:
            candidate, dataset, (name,) = jobs[job_idx]
            template = COUNTERFACTUAL_PROMPT_TEMPLATE.replace("{n_alternatives}", str(self.n_alternatives))
            cf_rendered.append(self._render(candidate[name], dataset[name], template))
        cf_outputs = self._complete_or_drop([r[0] for r in cf_rendered], [r[1] for r in cf_rendered])

        edit_jobs: list[int] = []
        edit_rendered = []
        for job_idx, (cf_prompt, _cf_messages), cf_output in zip(active, cf_rendered, cf_outputs, strict=True):
            candidate, dataset, (name,) = jobs[job_idx]
            metadata = proposals[job_idx].metadata
            metadata["action"] = "counterfactual"
            metadata["counterfactual_prompt"] = _prompt_text(cf_prompt)
            if cf_output is None:
                # A failed call drops the proposal, as the vanilla path does, instead of a silent vanilla edit.
                metadata["counterfactual_error"] = True
                metadata["proposal_drop_reason"] = "counterfactual_error"
                self._log(f"Counterfactual pass failed for component '{name}'; skipping this proposal.")
                continue
            metadata["counterfactual_raw_output"] = cf_output
            ideas = parse_counterfactual_ideas(cf_output)
            metadata["counterfactual_pool"] = [idea.to_dict() for idea in ideas]
            edit_template = self._resolve_template(name)
            prompt, messages = self._render(candidate[name], dataset[name], edit_template)
            if ideas:
                feedback = self._summarize_feedback({name: dataset[name]}, self.text_limits.stateless_feedback_chars)
                try:
                    idea, selector_record = self._select_idea(ideas, candidate[name], feedback)
                except _FATAL_ERRORS:
                    raise
                except Exception as exc:
                    # Raising here would make the caller retry per task after earlier batch calls
                    # were journaled, so the replay order would no longer match. Drop this job only.
                    metadata["counterfactual_selector_error"] = describe_failure(exc)
                    metadata["proposal_drop_reason"] = "counterfactual_selector_error"
                    self._log(
                        f"Counterfactual selection failed for component '{name}' ({describe_failure(exc)}); skipping."
                    )
                    continue
                metadata["counterfactual_choice"] = idea.menu_id
                metadata["counterfactual_selector"] = selector_record
                direction = EDIT_DIRECTION_SUFFIX if edit_template is None else CUSTOM_TEMPLATE_DIRECTION_SUFFIX
                suffix = direction.format(
                    decisive_step=idea.decisive_step, action=idea.action, reflection=idea.reflection
                )
                prompt, messages = self._append_direction(prompt, suffix)
            else:
                metadata["counterfactual_fallback"] = "no_ideas"
                self._log("Counterfactual pass returned no alternatives; editing without a direction.")
            edit_jobs.append(job_idx)
            edit_rendered.append((prompt, messages))

        edit_outputs = self._complete_or_drop([r[0] for r in edit_rendered], [r[1] for r in edit_rendered])
        for job_idx, (prompt, _messages), raw_output in zip(edit_jobs, edit_rendered, edit_outputs, strict=True):
            if raw_output is None:
                proposals[job_idx].metadata["proposal_drop_reason"] = "edit_error"
                continue
            candidate, _dataset, (name,) = jobs[job_idx]
            new_text = InstructionProposalSignature.output_extractor(raw_output.strip())["new_instruction"]
            try:
                self.text_limits.check_candidate({**candidate, name: new_text})
            except TextLimitError as exc:
                self._log(str(exc))
                proposals[job_idx].metadata.setdefault("length_capped_dropped", []).append(name)
                continue
            proposals[job_idx].new_texts[name] = new_text
            proposals[job_idx].prompts[name] = prompt
            proposals[job_idx].raw_lm_outputs[name] = raw_output
        return [(proposal, self) for proposal in proposals]

    @staticmethod
    def _append_direction(prompt: Any, suffix: str) -> tuple[Any, list[dict[str, Any]]]:
        if isinstance(prompt, str):
            prompt = prompt + suffix
        else:
            for msg in reversed(prompt):
                if msg.get("role") == "user":
                    content = msg["content"]
                    if isinstance(content, str):
                        msg["content"] = content + suffix
                    else:
                        content.append({"type": "text", "text": suffix})
                    break
            else:
                prompt = [*prompt, {"role": "user", "content": suffix}]
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        return prompt, messages


def _prompt_text(prompt: Any) -> str:
    """Return the text of a rendered prompt, leaving out image parts."""
    if isinstance(prompt, str):
        return prompt
    parts: list[str] = []
    for message in prompt:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(part["text"] for part in content if part.get("type") == "text")
    return "\n".join(parts)
