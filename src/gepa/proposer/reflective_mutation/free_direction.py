# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Level-1 ReAct V2 reflection whose Controller writes free-form edit directions.

The fixed section/action catalog is replaced by ``k`` direction slots. The
Controller fills each slot with one free-form edit direction, a target section,
and a verbalized probability. The same tail sampler draws one slot, and the
ReAct editor receives that slot's direction as its instruction.

The matched control is ``react_v2 --reflection-level 1``: a region-only menu,
tail verbalized sampling with ``k=5``, no Manifestor and the ReAct editor. It is
not the default level-2 ``react_v2`` arm. Only the Controller menu differs.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from gepa.proposer.reflective_mutation.three_role import (
    ThreeRoleReflectionLM,
    _bounded_history_text,
    _controller_sampling_record,
    _summarize_traces,
)
from gepa.strategies.action_space import (
    ActionDistribution,
    IncompleteActionDistributionError,
    SelectableItemT,
    VerbalizedActionSelector,
)
from gepa.strategies.document_template import DocumentTemplate, EditTarget
from gepa.strategies.forest_constants import VERBALIZED_SELECTION
from gepa.strategies.intervention import ControllerChoice
from gepa.strategies.reflection_context import CONTROLLER_AUTHORITY_GUIDANCE, GENERALIZATION_GUIDANCE
from gepa.strategies.text_limits import clip_text

FREE_DIRECTION_MENU_SOURCE = "free_form_directions"
# Bump when the free-direction Controller policy changes, so a resume is refused.
FREE_DIRECTION_POLICY_VERSION = 1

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

DIRECTION_FEEDBACK_GUIDANCE = (
    GENERALIZATION_GUIDANCE
    + "\n"
    + CONTROLLER_AUTHORITY_GUIDANCE
    + "\nYou set the direction of the edit. Each direction is passed verbatim to the Editor as its "
    "instruction; make it specific enough for the Editor to realize it without choosing a new goal.\n\n"
    "## Structured training evidence\n"
)


def prompt_sha256(*prompts: str) -> str:
    """Hash prompt texts so that a prompt change blocks a resume.

    Args:
        *prompts: Prompt texts in a fixed order.

    Returns:
        Hex SHA-256 of the texts joined by NUL characters.
    """
    return hashlib.sha256("\0".join(prompts).encode()).hexdigest()


class MissingDirectionError(IncompleteActionDistributionError):
    """The Controller gave no usable direction, so only this edit job is dropped."""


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
    """Level-1 region choice tagged with the drawn direction slot or idea.

    The region fields stay those of a level-1 choice. ``menu_id`` becomes
    ``"<option_id>@<section>"``, so records name the drawn option and the
    edited section together.

    Args:
        option_id: Identifier of the drawn direction slot or idea.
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


class SectionedSelector(VerbalizedActionSelector[SelectableItemT]):
    """Verbalized tail selector whose entries also name a target section.

    Parsing, normalization, the uniform fallback and the tail draw are the
    inherited selector's. Before the inherited parse, this class keeps only
    the first ``<candidate>`` block for each menu identifier, so the drawn
    entry's direction, section and probability all come from one block. It
    records the parsed entries, bounded, in :attr:`menu`, and the dropped and
    unknown block counts in :attr:`parse_counts`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Configure the inherited selector and an empty parsed menu."""
        super().__init__(*args, **kwargs)
        self.menu: list[DirectionMenuEntry] = []
        self.parse_counts: dict[str, int] = {"n_duplicate_entries": 0, "n_unknown_entries": 0}

    def _parse_distribution(self, raw_output: str, rng: random.Random) -> ActionDistribution[SelectableItemT]:
        """Drop repeated identifiers, parse the rest and record each entry's section.

        Args:
            raw_output: Language-model response containing ``<candidate>`` entries.
            rng: Selector RNG passed to the inherited parser.

        Returns:
            The inherited parsed distribution over the first block of each identifier.
        """
        known = {cast(Any, action).menu_id.lower() for action in self.actions}
        kept: list[str] = []
        sections: dict[str, str] = {}
        seen: set[str] = set()
        counts = {"n_duplicate_entries": 0, "n_unknown_entries": 0}
        for match in re.finditer(r"<candidate>(.*?)</candidate>", raw_output, re.DOTALL):
            block = match.group(1)
            action = re.search(r"<action>(.*?)</action>", block, re.DOTALL)
            menu_id = action.group(1).strip().lower() if action else None
            if menu_id is not None and menu_id not in known:
                counts["n_unknown_entries"] += 1
            if menu_id in seen:
                counts["n_duplicate_entries"] += 1
                continue
            if menu_id is not None:
                seen.add(menu_id)
                section = re.search(r"<section>(.*?)</section>", block, re.DOTALL)
                if section:
                    sections[menu_id] = section.group(1).strip()
            kept.append(match.group(0))
        self.parse_counts = counts
        distribution = super()._parse_distribution("<response>" + "".join(kept) + "</response>", rng)
        limit = self.text_limits.history_text_chars
        self.menu = [
            DirectionMenuEntry(
                id=cast(Any, item).menu_id,
                direction=_bounded_history_text(reasoning, limit) or "",
                section=None
                if distribution.is_fallback
                else _bounded_history_text(sections.get(cast(Any, item).menu_id.lower()), limit),
                probability=probability,
            )
            for item, probability, reasoning in distribution.entries
        ]
        return distribution


class FreeDirectionSelector(SectionedSelector[DirectionSlot]):
    """Sectioned tail selector over free-form direction slots."""

    prompt_template = FREE_DIRECTION_PROMPT


def direction_slots(k: int) -> list[DirectionSlot]:
    """Build ``k`` empty direction slots.

    Args:
        k: Number of directions requested from the Controller.

    Returns:
        Slots ``d1`` through ``dk``.
    """
    return [DirectionSlot(f"d{index}", f"Free-form edit direction {index}; you write it.") for index in range(1, k + 1)]


def _section_key(name: str) -> str:
    """Normalize a section name: drop leading ``#`` marks, whitespace and case."""
    return name.strip().lstrip("#").strip().casefold()


def resolve_section(template: DocumentTemplate, requested: str | None, rng: random.Random) -> tuple[str, bool]:
    """Map a requested section to a template section.

    Args:
        template: Template of the edited component.
        requested: Section named by the Controller, or ``None``.
        rng: RNG for the uniform fallback draw.

    Returns:
        The matched section and ``False``, or a uniformly drawn section and
        ``True`` when the name is missing or unknown.
    """
    sections = list(template.sections)
    if requested is not None:
        key = _section_key(requested)
        for section in sections:
            if _section_key(section) == key:
                return section, False
    return rng.choice(sections), True


class FreeDirectionReflectionLM(ThreeRoleReflectionLM):
    """Level-1 ReAct V2 reflection with free-form Controller directions.

    Everything except the Controller menu is inherited: the ReAct editor, the
    ``k`` and ``tau`` tail settings, the per-component loop and the records.
    The matched control is level-1 ``react_v2`` (see the module docstring).
    """

    menu_source = FREE_DIRECTION_MENU_SOURCE
    controller_factorization = "free_direction_region"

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
            Region choice, sampling record with the bounded direction menu, and
            the sampled direction, or ``None`` when its entry has no reasoning
            text (``direction_missing`` records this).

        Raises:
            ValueError: Controller component selection is enabled.
            MissingDirectionError: The Controller output gave no usable entry,
                for example when every identifier is invented. Only this edit
                job is dropped, and the failure goes into ``controller_failures``.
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
        slot = selector.select(1, self.rng, candidate=inventory, feedback_summary=DIRECTION_FEEDBACK_GUIDANCE + traces)[
            0
        ]
        history = selector.history[-1]
        if history["fallback"]:
            raise MissingDirectionError(
                "Controller returned no usable direction "
                f"({selector.parse_counts['n_unknown_entries']} unknown and "
                f"{selector.parse_counts['n_duplicate_entries']} duplicate entries); the edit job is dropped."
            )
        entry = next(item for item in selector.menu if item.id == slot.menu_id)
        section, section_fallback = resolve_section(template, entry.section, self.rng)
        direction = history["sampled_reasonings"][0] or None
        sampling = _controller_sampling_record(history)
        sampling.update(
            {
                "menu_source": self.menu_source,
                "menu": [item.to_dict() for item in selector.menu],
                "chosen_option": entry.to_dict(),
                "chosen_section": section,
                "section_fallback": section_fallback,
                "direction_missing": direction is None,
                **selector.parse_counts,
                "raw_outputs": [
                    _bounded_history_text(output, self.text_limits.history_text_chars)
                    for output in selector.raw_outputs
                ],
            }
        )
        return DirectedChoice(EditTarget(name, section), None, option_id=slot.menu_id), sampling, direction

    def controller_policy(self) -> dict[str, Any]:
        """Return the Controller policy fields that identify this arm.

        Returns:
            Factorization, policy version, menu source and prompt hash.
        """
        return {
            "version": FREE_DIRECTION_POLICY_VERSION,
            "factorization": self.controller_factorization,
            "menu_source": self.menu_source,
            "prompt_sha256": prompt_sha256(FREE_DIRECTION_PROMPT, DIRECTION_FEEDBACK_GUIDANCE),
        }

    def run_contract(self, candidate: Mapping[str, str]) -> dict[str, Any]:
        """Return the inherited contract with this arm's Controller policy.

        Args:
            candidate: Seed component mapping.

        Returns:
            Inherited contract whose Controller names this arm's factorization,
            version, menu source and prompt hash.
        """
        contract = super().run_contract(candidate)
        contract["controller"] = {**contract["controller"], **self.controller_policy()}
        return contract
