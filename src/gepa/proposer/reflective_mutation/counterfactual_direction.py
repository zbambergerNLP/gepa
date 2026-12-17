# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Level-1 ReAct V2 reflection whose Controller menu is a counterfactual idea pool.

Pass 1 is the counterfactual analysis of :mod:`counterfactual`: decisive steps,
alternative actions and their lessons. Pass 2 is its verbalized tail draw over
those ideas; it also names the section that the edit should change. The ReAct
editor gets the drawn idea as its instruction, in place of the one-shot edit
pass. When pass 1 yields no ideas, the editor edits without a direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gepa.proposer.reflective_mutation.counterfactual import (
    COUNTERFACTUAL_PROMPT_TEMPLATE,
    COUNTERFACTUAL_SELECTOR_PROMPT,
    DEFAULT_COUNTERFACTUAL_ALTERNATIVES,
    EDIT_DIRECTION_SUFFIX,
    CounterfactualIdea,
    parse_counterfactual_ideas,
)
from gepa.proposer.reflective_mutation.free_direction import (
    DirectedChoice,
    FreeDirectionReflectionLM,
    SectionedSelector,
    resolve_section,
)
from gepa.proposer.reflective_mutation.reflection_lm import StatelessReflectionLM
from gepa.proposer.reflective_mutation.three_role import _controller_sampling_record
from gepa.strategies.document_template import EditTarget
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.strategies.intervention import ControllerChoice

COUNTERFACTUAL_MENU_SOURCE = "counterfactual_ideas"
NO_IDEAS_OPTION = "no_ideas"


def _with_section(template: str) -> str:
    """Add a ``<section>`` field to the counterfactual selector prompt.

    Args:
        template: The counterfactual selector prompt.

    Returns:
        The prompt with one sentence and one response field for the section.
    """
    rule = "Consider less obvious reflections when the feedback supports them."
    field = "<action>menu_id_here</action>\n"
    if rule not in template or field not in template:
        raise ValueError("The counterfactual selector prompt changed; update the section field.")
    return template.replace(
        rule,
        rule + " In <section>, name the one document section that an edit following the reflection should change.",
    ).replace(field, field + "<section>section name</section>\n")


COUNTERFACTUAL_SECTION_SELECTOR_PROMPT = _with_section(COUNTERFACTUAL_SELECTOR_PROMPT)

# The pass-3 suffix without its one-shot output instruction; the ReAct editor sets its own format.
IDEA_DIRECTION = EDIT_DIRECTION_SUFFIX[: EDIT_DIRECTION_SUFFIX.index("\n\nWrite the new instruction")].strip()


class CounterfactualSectionSelector(SectionedSelector[CounterfactualIdea]):
    """Pass-2 tail selector over counterfactual ideas that also names a section."""

    prompt_template = COUNTERFACTUAL_SECTION_SELECTOR_PROMPT


class CounterfactualDirectionReflectionLM(FreeDirectionReflectionLM):
    """Level-1 ReAct V2 reflection with a counterfactual idea pool as the Controller menu."""

    menu_source = COUNTERFACTUAL_MENU_SOURCE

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

        Raises:
            ValueError: Controller component selection is enabled.
        """
        if self.controller_selects_component or len(components) != 1:
            raise ValueError("Counterfactual directions require one fixed component per edit.")
        name = components[0]
        template, inventory, _traces = self._controller_context(candidate, reflective_dataset, name)
        prompt = InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": candidate[name],
                "dataset_with_feedback": reflective_dataset[name],
                "prompt_template": COUNTERFACTUAL_PROMPT_TEMPLATE.replace(
                    "{n_alternatives}", str(DEFAULT_COUNTERFACTUAL_ALTERNATIVES)
                ),
            }
        )
        raw_output = self.controller_lm(prompt)
        ideas = parse_counterfactual_ideas(raw_output)
        if not ideas:
            section, _ = resolve_section(template, None)
            sampling = _controller_sampling_record({})
            sampling.update(
                {
                    "menu_source": self.menu_source,
                    "menu": [],
                    "chosen_option": None,
                    "chosen_section": section,
                    "section_fallback": True,
                    "counterfactual_fallback": NO_IDEAS_OPTION,
                    "counterfactual_raw_output": raw_output,
                    "raw_outputs": [],
                }
            )
            return DirectedChoice(EditTarget(name, section), None, option_id=NO_IDEAS_OPTION), sampling, None

        feedback = StatelessReflectionLM._summarize_feedback(
            {name: reflective_dataset[name]}, self.text_limits.stateless_feedback_chars
        )
        selector = CounterfactualSectionSelector(
            ideas,
            self.controller_lm,
            k=min(self.k, len(ideas)),
            tau=self.tau,
            rng=self.rng,
            text_limits=self.text_limits,
        )
        idea = selector.select(1, self.rng, candidate=inventory, feedback_summary=feedback)[0]
        scored = {entry.id: entry for entry in selector.menu}
        section, section_fallback = resolve_section(template, scored[idea.menu_id].section)
        menu = [
            {
                **item.to_dict(),
                "section": scored[item.menu_id].section if item.menu_id in scored else None,
                "probability": scored[item.menu_id].probability if item.menu_id in scored else None,
                "rationale": scored[item.menu_id].direction if item.menu_id in scored else None,
            }
            for item in ideas
        ]
        sampling = _controller_sampling_record(selector.history[-1])
        sampling.update(
            {
                "menu_source": self.menu_source,
                "menu": menu,
                "chosen_option": next(item for item in menu if item["id"] == idea.menu_id),
                "chosen_section": section,
                "section_fallback": section_fallback,
                "counterfactual_raw_output": raw_output,
                "raw_outputs": list(selector.raw_outputs),
            }
        )
        direction = IDEA_DIRECTION.format(
            decisive_step=idea.decisive_step, action=idea.action, reflection=idea.reflection
        )
        return DirectedChoice(EditTarget(name, section), None, option_id=idea.menu_id), sampling, direction
