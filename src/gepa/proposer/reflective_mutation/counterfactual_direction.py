# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Level-1 ReAct V2 reflection whose Controller menu is a counterfactual idea pool.

Pass 1 is the counterfactual analysis of :mod:`counterfactual`: decisive steps,
alternative actions and their lessons. Pass 2 is its verbalized tail draw over
those ideas; it also names the one or more sections that the edit should
change. One ReAct editor session gets the drawn idea as its instruction, in
place of the one-shot edit pass, and edits only those sections. When pass 1 yields no ideas, the editor edits a uniformly drawn section
without a direction. A non-fatal failure in pass 1 or pass 2 drops only that
edit job. With a response journal, that failure is recorded at its slot, so a
resumed iteration replays the same drop instead of calling the model again. The
matched control is ``react_v2 --reflection-level 1``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from gepa.proposer.reflective_mutation.counterfactual import (
    _FATAL_ERRORS,
    COUNTERFACTUAL_PROMPT_TEMPLATE,
    COUNTERFACTUAL_SELECTOR_PROMPT,
    DEFAULT_COUNTERFACTUAL_ALTERNATIVES,
    EDIT_DIRECTION_SUFFIX,
    CounterfactualIdea,
    _FailureJournaledLM,
    describe_failure,
    parse_counterfactual_ideas,
)
from gepa.proposer.reflective_mutation.free_direction import (
    DirectedChoice,
    FreeDirectionReflectionLM,
    MissingDirectionError,
    SectionedSelector,
    prompt_sha256,
    resolve_sections,
)
from gepa.proposer.reflective_mutation.reflection_lm import StatelessReflectionLM
from gepa.proposer.reflective_mutation.three_role import _bounded_history_text, _controller_sampling_record
from gepa.strategies.document_template import MULTI_SECTION_JOINER, EditTarget
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.strategies.intervention import ControllerChoice

COUNTERFACTUAL_MENU_SOURCE = "counterfactual_ideas"
COUNTERFACTUAL_DIRECTION_POLICY_VERSION = 2
NO_IDEAS_OPTION = "no_ideas"
_T = TypeVar("_T")


def _with_section(template: str) -> str:
    """Add a ``<section>`` field to the counterfactual selector prompt.

    Args:
        template: The counterfactual selector prompt.

    Returns:
        The prompt with one sentence and one response field for the sections.
    """
    rule = "Consider less obvious reflections when the feedback supports them."
    field = "<action>menu_id_here</action>\n"
    if rule not in template or field not in template:
        raise ValueError("The counterfactual selector prompt changed; update the section field.")
    return template.replace(
        rule,
        rule + " In <section>, name the one or more document sections that an edit following the reflection should "
        "change, separated by semicolons.",
    ).replace(field, field + "<section>section name; another section name</section>\n")


COUNTERFACTUAL_SECTION_SELECTOR_PROMPT = _with_section(COUNTERFACTUAL_SELECTOR_PROMPT)

# The pass-3 suffix without its one-shot output instruction; the ReAct editor sets its own format.
IDEA_DIRECTION = EDIT_DIRECTION_SUFFIX[: EDIT_DIRECTION_SUFFIX.index("\n\nWrite the new instruction")].strip()


class CounterfactualSectionSelector(SectionedSelector[CounterfactualIdea]):
    """Pass-2 tail selector over counterfactual ideas that also names sections."""

    prompt_template = COUNTERFACTUAL_SECTION_SELECTOR_PROMPT


class CounterfactualDirectionReflectionLM(FreeDirectionReflectionLM):
    """Level-1 ReAct V2 reflection with a counterfactual idea pool as the Controller menu.

    The matched control is level-1 ``react_v2``, as for the free-direction arm.
    """

    menu_source = COUNTERFACTUAL_MENU_SOURCE
    controller_factorization = "counterfactual_idea_region"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Configure the inherited strategy and journal the failures of the Controller passes.

        Raises:
            ValueError: The level is not 1 or the Controller is not verbalized.
        """
        super().__init__(*args, **kwargs)
        # Only pass 1 and pass 2 use this wrapper. ``controller_lm`` itself keeps its
        # run identity, cost and journal cursor role.
        self._journaled_controller_lm = _FailureJournaledLM(self.controller_lm)

    def _counterfactual_call(self, stage: str, call: Callable[[], _T]) -> _T:
        """Run one Controller pass so that a non-fatal failure drops only this job.

        Args:
            stage: Pass name for the failure message.
            call: The pass to run.

        Returns:
            The pass result.

        Raises:
            LMProviderError: The provider failed in a way that must stop the run.
            ProviderIdentityMismatchError: The provider identity changed.
            ResponseJournalError: A replay slot does not match its request.
            TextLimitError: A prompt is longer than the text limits allow.
            MissingDirectionError: Any other failure; only this edit job is dropped.
        """
        try:
            return call()
        except _FATAL_ERRORS:
            raise
        except Exception as exc:
            raise MissingDirectionError(
                f"Counterfactual {stage} failed ({describe_failure(exc)}); the edit job is dropped."
            ) from exc

    def _select_action(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components: list[str],
    ) -> tuple[ControllerChoice, dict[str, Any], str | None]:
        """Build the counterfactual idea pool and draw one idea from its tail.

        Args:
            candidate: Parent candidate.
            reflective_dataset: Per-component run evidence.
            components: The one component to edit.

        Returns:
            Region choice, sampling record with the idea pool, and the drawn
            idea as the editor direction, or ``None`` when pass 1 has no ideas.
            Each menu entry's ``direction`` is the Controller's reasoning for
            it, as in the free-direction arm.

        Raises:
            ValueError: Controller component selection is enabled.
            TextLimitError: The pass-1 prompt is longer than the text limits allow.
            MissingDirectionError: Pass 1 or pass 2 failed with a non-fatal
                error. Only this edit job is dropped, and the failure goes into
                ``controller_failures``.
        """
        if self.controller_selects_component or len(components) != 1:
            raise ValueError("Counterfactual directions require one fixed component per edit.")
        name = components[0]
        template = self.templates[self._component_kind(name)]
        limit = self.text_limits.history_text_chars
        prompt = InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": candidate[name],
                "dataset_with_feedback": reflective_dataset[name],
                "prompt_template": COUNTERFACTUAL_PROMPT_TEMPLATE.replace(
                    "{n_alternatives}", str(DEFAULT_COUNTERFACTUAL_ALTERNATIVES)
                ),
            }
        )
        self.text_limits.check_prompt(prompt)
        raw_output = self._counterfactual_call("pass 1", lambda: self._journaled_controller_lm(prompt))
        ideas = parse_counterfactual_ideas(raw_output)
        pass_one = {
            "counterfactual_prompt": _bounded_history_text(prompt, limit),
            "counterfactual_raw_output": _bounded_history_text(raw_output, limit),
        }
        if not ideas:
            sections, _, _ = resolve_sections(template, None, self.rng)
            section = MULTI_SECTION_JOINER.join(sections)
            sampling = _controller_sampling_record({})
            sampling.update(
                {
                    "menu_source": self.menu_source,
                    "menu": [],
                    "chosen_option": None,
                    "chosen_section": section,
                    "chosen_sections": sections,
                    "unknown_sections": [],
                    "section_fallback": True,
                    "direction_missing": True,
                    "counterfactual_fallback": NO_IDEAS_OPTION,
                    **pass_one,
                    "raw_outputs": [],
                }
            )
            return DirectedChoice(EditTarget(name, section), None, option_id=NO_IDEAS_OPTION), sampling, None

        feedback = StatelessReflectionLM._summarize_feedback(
            {name: reflective_dataset[name]}, self.text_limits.stateless_feedback_chars
        )
        k_effective = min(self.k, len(ideas))
        selector = CounterfactualSectionSelector(
            ideas,
            self._journaled_controller_lm,
            k=k_effective,
            tau=self.tau,
            rng=self.rng,
            text_limits=self.text_limits,
        )
        # The raw document, so that {prompt_chars} is the component's real length.
        idea = self._counterfactual_call(
            "pass 2",
            lambda: selector.select(1, self.rng, candidate=candidate[name], feedback_summary=feedback)[0],
        )
        history = selector.history[-1]
        scored = {entry.id: entry for entry in selector.menu}
        chosen = scored.get(idea.menu_id)
        sections, unknown_sections, section_fallback = resolve_sections(
            template, chosen.section if chosen else None, self.rng
        )
        section = MULTI_SECTION_JOINER.join(sections)
        menu = [
            {
                **item.to_dict(),
                "section": scored[item.menu_id].section if item.menu_id in scored else None,
                "probability": scored[item.menu_id].probability if item.menu_id in scored else None,
                "direction": scored[item.menu_id].direction if item.menu_id in scored else None,
            }
            for item in ideas
        ]
        sampling = _controller_sampling_record(history)
        sampling.update(
            {
                "menu_source": self.menu_source,
                "menu": menu,
                "chosen_option": next(item for item in menu if item["id"] == idea.menu_id),
                "chosen_section": section,
                "chosen_sections": sections,
                "unknown_sections": unknown_sections,
                "section_fallback": section_fallback,
                "direction_missing": False,
                "selector_fallback": bool(history["fallback"]),
                "k_effective": k_effective,
                **selector.parse_counts,
                **pass_one,
                "raw_outputs": [_bounded_history_text(output, limit) for output in selector.raw_outputs],
            }
        )
        direction = IDEA_DIRECTION.format(
            decisive_step=idea.decisive_step, action=idea.action, reflection=idea.reflection
        )
        return DirectedChoice(EditTarget(name, section), None, option_id=idea.menu_id), sampling, direction

    def controller_policy(self) -> dict[str, Any]:
        """Return the Controller policy fields that identify this arm.

        Returns:
            Factorization, policy version, menu source, the hash of all prompts,
            and the counterfactual pool policy.
        """
        return {
            "version": COUNTERFACTUAL_DIRECTION_POLICY_VERSION,
            "factorization": self.controller_factorization,
            "menu_source": self.menu_source,
            "prompt_sha256": prompt_sha256(
                COUNTERFACTUAL_PROMPT_TEMPLATE, COUNTERFACTUAL_SECTION_SELECTOR_PROMPT, IDEA_DIRECTION
            ),
            "counterfactual": {
                "pass1_prompt_sha256": prompt_sha256(COUNTERFACTUAL_PROMPT_TEMPLATE),
                "selector_prompt_sha256": prompt_sha256(COUNTERFACTUAL_SECTION_SELECTOR_PROMPT),
                "direction_sha256": prompt_sha256(IDEA_DIRECTION),
                "n_alternatives": DEFAULT_COUNTERFACTUAL_ALTERNATIVES,
                "k": self.k,
                "k_effective": "min(k, pool_size)",
                "tau": self.tau,
                "single_idea_pool": "selector_call_names_sections",
                "empty_pool": "edit_without_direction_in_one_uniform_section",
                "selector_parse_failure": "uniform_idea_and_one_uniform_section",
            },
        }
