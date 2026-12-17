# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Level-1 ReAct V2 reflection whose Controller writes free-form edit directions.

The fixed section/action catalog is replaced by ``k`` direction slots. The
Controller fills each slot with one free-form edit direction, a target section,
and a verbalized probability. The same tail sampler draws one slot, and the
ReAct editor receives that slot's direction as its instruction.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gepa.proposer.reflective_mutation.three_role import (
    ThreeRoleReflectionLM,
    _controller_sampling_record,
    _summarize_traces,
)
from gepa.strategies.action_space import ActionDistribution, VerbalizedActionSelector
from gepa.strategies.document_template import DocumentTemplate, EditTarget
from gepa.strategies.forest_constants import VERBALIZED_SELECTION
from gepa.strategies.intervention import ControllerChoice
from gepa.strategies.reflection_context import CONTROLLER_AUTHORITY_GUIDANCE, GENERALIZATION_GUIDANCE
from gepa.strategies.text_limits import clip_text

FREE_DIRECTION_MENU_SOURCE = "free_form_directions"

FREE_DIRECTION_PROMPT = """\
Write free-form edit directions that address the document's observed failures.

## Current document component
```
{current_prompt}
```
Current component length: {prompt_chars} characters.

## Recent feedback summary
{feedback_summary}

## Direction slots
{action_menu}

There is no fixed action catalog. Fill {k} slots, each with one distinct edit direction. \
A direction is a free-form instruction for an editor: name the observed mismatch, the \
intended reusable change and its scope. In <section>, name the one document section the \
edit should change. In each <probability> field, give a finite nonnegative relative weight \
for how likely the direction is to improve the document. The harness normalizes these \
weights; they do not need to sum to 1. Do not calculate or repeatedly adjust their sum. \
{weight_rule}
{support_rule}

Consider less obvious directions when the feedback supports them. Preserve useful \
detail and avoid unnecessary repetition.

Return:
<response>
<candidate>
<action>slot_id_here</action>
<section>section name</section>
<reasoning>the edit direction</reasoning>
<probability>0.XX</probability>
</candidate>
...repeat for {k} candidates...
</response>
"""


@dataclass(frozen=True)
class DirectionSlot:
    """One selector slot that the Controller fills with a free-form direction.

    Args:
        menu_id: Stable slot identifier.
        menu_description: Selector-facing slot description.
    """

    menu_id: str
    menu_description: str


@dataclass(frozen=True)
class DirectedChoice(ControllerChoice):
    """Level-1 region choice whose menu identifier names the chosen option.

    Args:
        option_id: Identifier of the chosen direction or idea.
    """

    option_id: str = ""

    def __post_init__(self) -> None:
        """Keep the region fields and record the chosen option in ``menu_id``."""
        super().__post_init__()
        object.__setattr__(self, "menu_id", f"{self.option_id}@{self.edit_target.section}")


@dataclass
class DirectionMenuEntry:
    """One parsed direction with its target section and normalized probability."""

    id: str
    direction: str
    section: str | None
    probability: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the entry as JSON primitives."""
        return {
            "id": self.id,
            "direction": self.direction,
            "section": self.section,
            "probability": self.probability,
            **self.extra,
        }


class FreeDirectionSelector(VerbalizedActionSelector[DirectionSlot]):
    """Verbalized tail selector over free-form direction slots.

    Parsing, normalization, the uniform fallback and the tail draw are the
    inherited selector's. This class only changes the prompt and records the
    parsed directions and target sections in :attr:`menu`.
    """

    prompt_template = FREE_DIRECTION_PROMPT

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Configure the inherited selector and an empty parsed menu."""
        super().__init__(*args, **kwargs)
        self.menu: list[DirectionMenuEntry] = []

    def _parse_distribution(self, raw_output: str, rng: random.Random) -> ActionDistribution[DirectionSlot]:
        """Parse the inherited distribution and record each slot's section.

        Args:
            raw_output: Language-model response containing ``<candidate>`` entries.
            rng: Selector RNG passed to the inherited parser.

        Returns:
            The inherited parsed distribution.
        """
        distribution = super()._parse_distribution(raw_output, rng)
        sections: dict[str, str] = {}
        for match in re.finditer(r"<candidate>(.*?)</candidate>", raw_output, re.DOTALL):
            action = re.search(r"<action>(.*?)</action>", match.group(1), re.DOTALL)
            section = re.search(r"<section>(.*?)</section>", match.group(1), re.DOTALL)
            if action and section:
                sections.setdefault(action.group(1).strip().lower(), section.group(1).strip())
        self.menu = [
            DirectionMenuEntry(
                id=slot.menu_id,
                direction=reasoning,
                section=None if distribution.is_fallback else sections.get(slot.menu_id.lower()),
                probability=probability,
            )
            for slot, probability, reasoning in distribution.entries
        ]
        return distribution


def direction_slots(k: int) -> list[DirectionSlot]:
    """Build ``k`` empty direction slots.

    Args:
        k: Number of directions requested from the Controller.

    Returns:
        Slots ``d1`` through ``dk``.
    """
    return [DirectionSlot(f"d{index}", f"Free-form edit direction {index}; you write it.") for index in range(1, k + 1)]


def resolve_section(template: DocumentTemplate, requested: str | None) -> tuple[str, bool]:
    """Map a requested section to a template section.

    Args:
        template: Template of the edited component.
        requested: Section named by the Controller, or ``None``.

    Returns:
        The matched section and ``False``, or the template's first section and
        ``True`` when the name is missing or unknown.
    """
    sections = list(template.sections)
    for section in sections:
        if requested is not None and section.lower() == requested.strip().lower():
            return section, False
    return sections[0], True


class FreeDirectionReflectionLM(ThreeRoleReflectionLM):
    """Level-1 ReAct V2 reflection with free-form Controller directions.

    Everything except the Controller menu is inherited: the ReAct editor, the
    ``k`` and ``tau`` tail settings, the per-component loop and the records.
    """

    menu_source = FREE_DIRECTION_MENU_SOURCE

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Configure the inherited strategy and require a level-1 verbalized Controller.

        Raises:
            ValueError: The level is not 1 or the Controller is not verbalized.
        """
        super().__init__(*args, **kwargs)
        if self.level != 1 or self.controller_selection != VERBALIZED_SELECTION:
            raise ValueError(f"{type(self).__name__} requires reflection level 1 and a verbalized Controller.")

    def _controller_context(
        self,
        candidate: Mapping[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        name: str,
    ) -> tuple[DocumentTemplate, str, str]:
        """Build the Controller view and evidence that the default Controller uses.

        Args:
            candidate: Parent candidate.
            reflective_dataset: Per-component run evidence.
            name: Component to edit.

        Returns:
            The component template, the section inventory and the clipped
            structured training evidence.
        """
        template = self.templates[self._component_kind(name)]
        sections = template.parse(candidate[name])
        inventory = "Section inventory. [EMPTY SECTION] is metadata, not document text.\n\n" + "\n\n".join(
            f"## {section}\n{body if body else '[EMPTY SECTION]'}" for section, body in sections.items()
        )
        traces = clip_text(
            _summarize_traces(reflective_dataset[name]),
            self.text_limits.controller_feedback_chars,
        )
        return template, inventory, traces

    def _select_action(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components: list[str],
    ) -> tuple[ControllerChoice, dict[str, Any], str | None]:
        """Draw one free-form direction from the Controller's verbalized distribution.

        Args:
            candidate: Parent candidate.
            reflective_dataset: Per-component run evidence.
            components: The one component to edit.

        Returns:
            Region choice, sampling record with the full direction menu, and the
            sampled direction, or ``None`` after the uniform parse fallback.

        Raises:
            ValueError: Controller component selection is enabled.
        """
        if self.controller_selects_component or len(components) != 1:
            raise ValueError("Free-form directions require one fixed component per edit.")
        name = components[0]
        template, inventory, traces = self._controller_context(candidate, reflective_dataset, name)
        selector = FreeDirectionSelector(
            direction_slots(self.k),
            self.controller_lm,
            k=self.k,
            tau=self.tau,
            rng=self.rng,
            text_limits=self.text_limits,
        )
        slot = selector.select(
            1,
            self.rng,
            candidate=inventory,
            feedback_summary=(
                GENERALIZATION_GUIDANCE
                + "\n"
                + CONTROLLER_AUTHORITY_GUIDANCE
                + "\nYou set the direction of the edit. Each direction is passed verbatim to the Editor as its "
                "instruction; make it specific enough for the Editor to realize it without choosing a new goal.\n\n"
                "## Structured training evidence\n" + traces
            ),
        )[0]
        history = selector.history[-1]
        entry = next(item for item in selector.menu if item.id == slot.menu_id)
        section, section_fallback = resolve_section(template, entry.section)
        sampling = _controller_sampling_record(history)
        sampling.update(
            {
                "menu_source": self.menu_source,
                "menu": [item.to_dict() for item in selector.menu],
                "chosen_option": entry.to_dict(),
                "chosen_section": section,
                "section_fallback": section_fallback,
                "raw_outputs": list(selector.raw_outputs),
            }
        )
        direction = history["sampled_reasonings"][0] or None
        return DirectedChoice(EditTarget(name, section), None, option_id=slot.menu_id), sampling, direction

    def run_contract(self, candidate: Mapping[str, str]) -> dict[str, Any]:
        """Return the inherited contract with the direction menu source.

        Args:
            candidate: Seed component mapping.

        Returns:
            Inherited contract whose Controller names this menu source.
        """
        contract = super().run_contract(candidate)
        contract["controller"] = {**contract["controller"], "menu_source": self.menu_source}
        return contract
