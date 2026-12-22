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

:class:`FreeDirectionRewriteReflectionLM` is the ablation with no edit actions.
Its Controller writes directions that each name one or more sections, the same
tail draw picks one, and one vanilla GEPA instruction-proposal call rewrites the
component. Only the named sections of that rewrite are kept.

:class:`FreeDirectionWholeReflectionLM` is the same ablation with no location:
its directions say only what to change, and the whole rewrite is kept.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from gepa.proposer.reflective_mutation.reflection_lm import ReflectionProposal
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
from gepa.strategies.document_template import (
    MULTI_SECTION_JOINER,
    DocumentTemplate,
    EditTarget,
    MalformedDocumentError,
)
from gepa.strategies.forest_constants import VERBALIZED_SELECTION
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.strategies.intervention import ControllerChoice
from gepa.strategies.reflection_context import CONTROLLER_AUTHORITY_GUIDANCE, GENERALIZATION_GUIDANCE
from gepa.strategies.text_limits import TextLimitError, clip_text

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

_SECTION_RULE = "In <section>, name the one document section the edit should change. "
_SECTION_TAG = "<section>section name</section>\n"
# Separates the section names of one rewrite direction. Template section names contain neither mark.
SECTION_NAME_SEPARATORS = r"[;,]"
# The rewrite prompt: each direction names one or more sections, and the editor rewrites only those.
FREE_DIRECTION_REWRITE_PROMPT = FREE_DIRECTION_PROMPT.replace(
    _SECTION_RULE,
    "In <section>, name one or more document sections the edit should change, separated by semicolons. "
    "The editor rewrites only those sections to realize the drawn direction. ",
).replace(_SECTION_TAG, "<section>section name; another section name</section>\n")

# The rewrite prompt with no location: the editor rewrites the whole text. The whole-component arm uses it for
# every component. The named-section arm uses it for a verbatim component, which has only one section.
VERBATIM_REWRITE_PROMPT = FREE_DIRECTION_PROMPT.replace(
    _SECTION_RULE, "The editor rewrites the whole document to realize the drawn direction. "
).replace(_SECTION_TAG, "")

# Appended to vanilla GEPA's instruction-proposal prompt for the named-section rewrite.
REWRITE_DIRECTION_SUFFIX = """

## Direction for this edit
{direction}

## Sections to change
{sections}

Write the new text so that it applies this direction. Change only the sections listed above. \
Keep their '## <Section>' headers. Text outside these sections is taken from the current text. \
Use the output format that the task above asks for."""

# The suffix with no location, for the same rewrites as VERBATIM_REWRITE_PROMPT.
VERBATIM_REWRITE_DIRECTION_SUFFIX = """

## Direction for this edit
{direction}

Write the new text so that it applies this direction. Keep the parts of the current text that still work. \
Use the output format that the task above asks for."""

SECTION_SCOPE = "section"
# Each direction names one or more sections, and one call rewrites only those sections.
NAMED_SECTIONS_SCOPE = "named_sections"
# Directions name no section, and one call rewrites the whole component.
WHOLE_COMPONENT_SCOPE = "whole_component"

REWRITE_EXECUTION_CONTRACT = {
    "version": 2,
    "completion": "single_call_named_section_splice",
    "scope": NAMED_SECTIONS_SCOPE,
    "prompt": "instruction_proposal_plus_direction_and_sections",
    "unchanged_finish": "discard_proposal",
    "max_iterations": 1,
    "max_tool_calls": 0,
}

WHOLE_REWRITE_EXECUTION_CONTRACT = {
    "version": 1,
    "completion": "single_call_whole_component",
    "scope": WHOLE_COMPONENT_SCOPE,
    "prompt": "instruction_proposal_plus_direction",
    "unchanged_finish": "discard_proposal",
    "max_iterations": 1,
    "max_tool_calls": 0,
}

_DIRECTION_EVIDENCE_LEAD = (
    "\nYou set the direction of the edit. Each direction is passed verbatim to the Editor as its "
    "instruction; make it specific enough for the Editor to realize it without choosing a new goal.\n\n"
    "## Structured training evidence\n"
)
DIRECTION_FEEDBACK_GUIDANCE = GENERALIZATION_GUIDANCE + "\n" + CONTROLLER_AUTHORITY_GUIDANCE + _DIRECTION_EVIDENCE_LEAD
# The guidance for directions with no location and no action menu. It leaves out the shared rules
# about a selected region, a semantic action and the action catalog, because this arm has none.
WHOLE_DIRECTION_FEEDBACK_GUIDANCE = (
    GENERALIZATION_GUIDANCE.partition(" Respect the selected semantic action")[0] + "\n" + _DIRECTION_EVIDENCE_LEAD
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


class FreeDirectionRewriteSelector(SectionedSelector[DirectionSlot]):
    """Tail selector over free-form direction slots that each name one or more sections."""

    prompt_template = FREE_DIRECTION_REWRITE_PROMPT


class VerbatimRewriteSelector(SectionedSelector[DirectionSlot]):
    """Tail selector over free-form direction slots for a verbatim component; it names no section."""

    prompt_template = VERBATIM_REWRITE_PROMPT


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


def resolve_sections(
    template: DocumentTemplate, requested: str | None, rng: random.Random
) -> tuple[list[str], list[str], bool]:
    """Map a list of requested section names to template sections.

    Args:
        template: Template of the edited component.
        requested: Section names from the Controller, separated by semicolons
            or commas, or ``None``.
        rng: RNG for the uniform fallback draw.

    Returns:
        The matched sections in template order, the requested names that match
        no section, and ``False``. When no name matches, one uniformly drawn
        section and ``True``.
    """
    names = [name for name in re.split(SECTION_NAME_SEPARATORS, requested or "") if name.strip()]
    keys = {_section_key(section): section for section in template.sections}
    matched = {keys[_section_key(name)] for name in names if _section_key(name) in keys}
    unknown = [name.strip() for name in names if _section_key(name) not in keys]
    if not matched:
        return [rng.choice(list(template.sections))], unknown, True
    return [section for section in template.sections if section in matched], unknown, False


class FreeDirectionReflectionLM(ThreeRoleReflectionLM):
    """Level-1 ReAct V2 reflection with free-form Controller directions.

    Everything except the Controller menu is inherited: the ReAct editor, the
    ``k`` and ``tau`` tail settings, the per-component loop and the records.
    The matched control is level-1 ``react_v2`` (see the module docstring).
    """

    menu_source = FREE_DIRECTION_MENU_SOURCE
    controller_factorization = "free_direction_region"
    # SECTION_SCOPE: each direction names a section, and the ReAct editor edits that section.
    # NAMED_SECTIONS_SCOPE: each direction names one or more sections, and one call rewrites only those.
    # WHOLE_COMPONENT_SCOPE: directions name no section, and one call rewrites the whole component.
    scope = SECTION_SCOPE
    selector_cls: type[SectionedSelector[DirectionSlot]] = FreeDirectionSelector
    # Selector for a verbatim component in a named-section rewrite; None uses selector_cls.
    verbatim_selector_cls: type[SectionedSelector[DirectionSlot]] | None = None
    controller_prompt = FREE_DIRECTION_PROMPT
    # Text between the Controller prompt and the training evidence.
    feedback_guidance = DIRECTION_FEEDBACK_GUIDANCE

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
            The component template, the Controller view (the section inventory,
            or the raw text for a whole-component rewrite and for a verbatim
            component in a named-section rewrite)
            and the clipped structured training evidence.
        """
        template = self.templates[self._component_kind(name)]
        traces = clip_text(
            _summarize_traces(reflective_dataset[name]),
            self.text_limits.controller_feedback_chars,
        )
        if self.scope == WHOLE_COMPONENT_SCOPE or (self.scope == NAMED_SECTIONS_SCOPE and template.is_verbatim):
            return template, candidate[name], traces
        sections = template.parse(candidate[name])
        inventory = "Section inventory. [EMPTY SECTION] is metadata, not document text.\n\n" + "\n\n".join(
            f"## {section}\n{body if body else '[EMPTY SECTION]'}" for section, body in sections.items()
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
            Region choice (the named sections joined by ``+`` at named-sections
            scope, or ``whole_component`` at that scope), sampling record with
            the bounded direction menu, and the sampled direction, or ``None``
            when its entry has no reasoning text (``direction_missing`` records
            this).

        Raises:
            ValueError: Controller component selection is enabled.
            MissingDirectionError: The Controller output gave no usable entry,
                for example when every identifier is invented. Only this edit
                job is dropped, and the failure goes into ``controller_failures``.
        """
        if self.controller_selects_component or len(components) != 1:
            raise ValueError("Free-form directions require one fixed component per edit.")
        name = components[0]
        template, view, traces = self._controller_context(candidate, reflective_dataset, name)
        selector_cls = self.selector_cls
        if template.is_verbatim and self.verbatim_selector_cls is not None:
            selector_cls = self.verbatim_selector_cls
        selector = selector_cls(
            direction_slots(self.k),
            self.controller_lm,
            k=self.k,
            tau=self.tau,
            rng=self.rng,
            text_limits=self.text_limits,
        )
        slot = selector.select(1, self.rng, candidate=view, feedback_summary=self.feedback_guidance + traces)[0]
        history = selector.history[-1]
        if history["fallback"]:
            raise MissingDirectionError(
                "Controller returned no usable direction "
                f"({selector.parse_counts['n_unknown_entries']} unknown and "
                f"{selector.parse_counts['n_duplicate_entries']} duplicate entries); the edit job is dropped."
            )
        entry = next(item for item in selector.menu if item.id == slot.menu_id)
        direction = history["sampled_reasonings"][0] or None
        sampling = _controller_sampling_record(history)
        if self.scope == WHOLE_COMPONENT_SCOPE:
            section = WHOLE_COMPONENT_SCOPE
        elif self.scope == NAMED_SECTIONS_SCOPE:
            if template.is_verbatim:
                # A verbatim component has one section, so no name or RNG draw selects it.
                chosen, unknown, section_fallback = list(template.sections), [], False
            else:
                chosen, unknown, section_fallback = resolve_sections(template, entry.section, self.rng)
            section = MULTI_SECTION_JOINER.join(chosen)
            sampling.update(
                {"chosen_sections": chosen, "unknown_sections": unknown, "section_fallback": section_fallback}
            )
        else:
            section, section_fallback = resolve_section(template, entry.section, self.rng)
            sampling.update({"chosen_section": section, "section_fallback": section_fallback})
        sampling.update(
            {
                "menu_source": self.menu_source,
                "menu": [item.to_dict() for item in selector.menu],
                "chosen_option": entry.to_dict(),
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
            "prompt_sha256": prompt_sha256(self.controller_prompt, self.feedback_guidance),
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


def _append_to_prompt(prompt: Any, suffix: str) -> Any:
    """Append text to a rendered prompt or to its last user message.

    Args:
        prompt: Rendered prompt string or chat-message list.
        suffix: Text to append.

    Returns:
        The prompt with the suffix appended.
    """
    if isinstance(prompt, str):
        return prompt + suffix
    for message in reversed(prompt):
        if message.get("role") == "user":
            if isinstance(message["content"], str):
                message["content"] += suffix
            else:
                message["content"].append({"type": "text", "text": suffix})
            return prompt
    return [*prompt, {"role": "user", "content": suffix}]


def _splice_sections(
    template: DocumentTemplate, parent: str, rewritten: str, sections: Sequence[str]
) -> tuple[str, str | None]:
    """Copy the named sections of a rewrite into the parent text.

    A named section that the rewrite leaves empty, omits, or changes only in
    surrounding whitespace keeps the parent's body. A verbatim component takes
    an empty rewrite. Every section that is not named keeps the parent's body.

    Args:
        template: Template of the edited component.
        parent: Parent component text.
        rewritten: Full text that the rewrite call returned.
        sections: Template sections that the rewrite may change.

    Returns:
        The spliced text and ``None``, or the parent text and the reason the
        edit is dropped.
    """
    try:
        parent_bodies = template.parse(parent)
        new_bodies = template.parse(rewritten)
    except MalformedDocumentError as exc:
        return parent, f"The rewrite does not match the document sections: {exc}"
    bodies = dict(parent_bodies)
    for section in sections:
        new_body = new_bodies[section]
        # A verbatim component accepts an empty rewrite, as main does.
        if (new_body.strip() or template.is_verbatim) and new_body.strip() != parent_bodies[section].strip():
            bodies[section] = new_body
    if all(bodies[section] == parent_bodies[section] for section in sections):
        if template.is_verbatim:
            return parent, "The rewrite returned the parent text unchanged."
        return parent, "The rewrite left the named sections unchanged."
    return template.render(bodies), None


def _whole_rewrite(parent: str, rewritten: str) -> tuple[str, str | None]:
    """Keep a rewrite whole, as vanilla GEPA does, unless it changes nothing.

    Args:
        parent: Parent component text.
        rewritten: Full text that the rewrite call returned.

    Returns:
        The rewritten text and ``None``, or the parent text and the reason the
        edit is dropped.
    """
    if rewritten.strip() == parent.strip():
        return parent, "The rewrite returned the parent text unchanged."
    return rewritten, None


class FreeDirectionRewriteReflectionLM(FreeDirectionReflectionLM):
    """Free-form directions with no edit actions and a named-section rewrite.

    The Controller writes ``k`` directions that each name one or more sections,
    and the inherited tail draw picks one. The edit is one vanilla GEPA
    instruction-proposal call with the drawn direction and its sections
    appended. Only the named sections of the returned text replace the parent's
    sections; every other section keeps the parent's text. It uses the bound
    vanilla reflection template, so the benchmark renders the same prompt as
    the ``vanilla`` arm. There is no ReAct editor and no branch history.
    """

    controller_factorization = "free_direction_rewrite"
    scope = NAMED_SECTIONS_SCOPE
    selector_cls = FreeDirectionRewriteSelector
    verbatim_selector_cls = VerbatimRewriteSelector
    controller_prompt = FREE_DIRECTION_REWRITE_PROMPT
    execution_contract: Mapping[str, Any] = REWRITE_EXECUTION_CONTRACT
    direction_suffixes: tuple[str, ...] = (REWRITE_DIRECTION_SUFFIX, VERBATIM_REWRITE_DIRECTION_SUFFIX)

    def controller_policy(self) -> dict[str, Any]:
        """Return the inherited policy, with a hash over both rewrite Controller prompts.

        Returns:
            Factorization, policy version, menu source and prompt hash.
        """
        policy = super().controller_policy()
        policy["prompt_sha256"] = prompt_sha256(self.controller_prompt, VERBATIM_REWRITE_PROMPT, self.feedback_guidance)
        return policy

    def _reflect_operated(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
        metadata: Mapping[str, Any] | None,
        *,
        selected: tuple[ControllerChoice, dict[str, Any], str | None] | None = None,
        require_edit: bool = False,
    ) -> tuple[ReflectionProposal, ThreeRoleReflectionLM]:
        """Draw one direction and make its one rewrite call, per component.

        Args:
            candidate: Parent candidate.
            reflective_dataset: Per-component run evidence.
            components_to_update: Components selected for mutation.
            metadata: Branch context. The rewrite is stateless and ignores it.
            selected: Planner-selected action. Level 1 has no planner.
            require_edit: Planner flag. Level 1 has no planner.

        Returns:
            Reflection proposal with the inherited record keys, and this strategy.

        Raises:
            NotImplementedError: A recovery planner passed ``selected`` or ``require_edit``.
        """
        if selected is not None or require_edit:
            raise NotImplementedError("The one-call rewrite has no recovery planner.")
        proposal = ReflectionProposal(new_texts={}, prompts={}, raw_lm_outputs={}, metadata={})
        records: list[dict[str, Any]] = []
        controller_failures: list[dict[str, str]] = []
        dropped: list[str] = []
        limit = self.text_limits.history_text_chars
        for name in components_to_update:
            if not reflective_dataset.get(name):
                if self.logger is not None:
                    self.logger.log(f"Component {name!r} has no reflective evidence. Skipping.")
                continue
            try:
                action, sampling, direction = self._select_action(candidate, reflective_dataset, [name])
            except IncompleteActionDistributionError as exc:
                error = _bounded_history_text(exc, limit) or "Controller action distribution failed."
                controller_failures.append({"component": name, "error": error})
                dropped.append(name)
                if self.logger is not None:
                    self.logger.log(f"Component {name!r} dropped after Controller failure: {error}")
                continue
            prompt = InstructionProposalSignature.prompt_renderer(
                {
                    "current_instruction_doc": candidate[name],
                    "dataset_with_feedback": reflective_dataset[name],
                    "prompt_template": self._component_template(name),
                }
            )
            whole = self.scope == WHOLE_COMPONENT_SCOPE
            chosen = [] if whole else sampling["chosen_sections"]
            template = self.templates[self._component_kind(name)]
            if whole or template.is_verbatim:
                if direction is not None:
                    prompt = _append_to_prompt(prompt, VERBATIM_REWRITE_DIRECTION_SUFFIX.format(direction=direction))
            else:
                prompt = _append_to_prompt(
                    prompt,
                    REWRITE_DIRECTION_SUFFIX.format(
                        direction=direction or "(no direction text)",
                        sections="\n".join(f"- {section}" for section in chosen),
                    ),
                )
            self.text_limits.check_prompt(prompt)
            raw_output = self.base_lm(prompt)
            rewritten = InstructionProposalSignature.output_extractor(raw_output)["new_instruction"]
            if whole:
                new_text, dropped_reason = _whole_rewrite(candidate[name], rewritten)
            else:
                new_text, dropped_reason = _splice_sections(template, candidate[name], rewritten, chosen)
            if dropped_reason is None:
                dropped_reason = self._limit_reason(candidate, proposal.new_texts, name, new_text)
            records.append(
                {
                    "backend": self.proposer_backend,
                    "editor": "document_rewrite",
                    "component": name,
                    "edit_target": action.edit_target.label,
                    "action_choice": action.menu_id,
                    "action_operator": None,
                    "action_target_section": action.edit_target.section,
                    "preferred_edit_tool": None,
                    "semantic_action": None,
                    "steering_message": "",
                    "manifestor_delivery": "user_message",
                    "feedback": None,
                    "controller_sampling": sampling,
                    "controller_direction": direction,
                    "manifestor_error": None,
                    "executed_edit": [],
                    "dropped_reason": dropped_reason,
                    "attempt_status": "dropped" if dropped_reason else "completed",
                    "tracking_id": f"edit:{action.edit_target.section}",
                    "branch_history_length": 0,
                    "react_iterations": 1,
                    "react_tool_calls": 0,
                    "react_steps": [],
                    "react_steps_truncated": 0,
                    "chat_messages": [{"role": "assistant", "content": _bounded_history_text(raw_output, limit) or ""}],
                }
            )
            if dropped_reason:
                if self.logger is not None:
                    self.logger.log(f"Component {name!r} dropped: {dropped_reason}")
                dropped.append(name)
                continue
            proposal.new_texts[name] = new_text
            proposal.prompts[name] = prompt
            proposal.raw_lm_outputs[name] = raw_output
        if records:
            primary = records[0]
            proposal.metadata.update(
                {
                    "action": primary["tracking_id"],
                    "reflection_level": self.level,
                    "proposer_backend": self.proposer_backend,
                    "edit_target": primary["edit_target"],
                    "action_choice": primary["action_choice"],
                    "controller_sampling": primary["controller_sampling"],
                    "controller_direction": primary["controller_direction"],
                    "three_role_actions": records,
                    "attempt_records": records,
                    "revision_records": [record for record in records if record["attempt_status"] == "completed"],
                }
            )
        if controller_failures:
            proposal.metadata["controller_failures"] = controller_failures
        if dropped:
            proposal.metadata["react_v2_dropped"] = dropped
            proposal.metadata["length_capped_dropped"] = dropped
        return proposal, self

    def _limit_reason(
        self, candidate: Mapping[str, str], new_texts: Mapping[str, str], name: str, new_text: str
    ) -> str | None:
        """Return why a rewritten component breaks a length limit, or ``None``.

        Args:
            candidate: Parent candidate.
            new_texts: Components already rewritten in this proposal.
            name: Component being rewritten.
            new_text: New component text.

        Returns:
            The drop reason, or ``None`` when every limit holds.
        """
        if self.max_chars is not None and len(new_text) > self.max_chars:
            return f"Rewritten component is {len(new_text)} characters, exceeding max_chars={self.max_chars}."
        try:
            self.text_limits.check_candidate({**candidate, **new_texts, name: new_text})
        except TextLimitError as exc:
            return str(exc)
        return None

    def _component_template(self, name: str) -> str | None:
        """Return the bound vanilla reflection template for one component.

        Args:
            name: Component name.

        Returns:
            The shared or per-component template, or ``None`` for GEPA's default.
        """
        if isinstance(self.reflection_prompt_template, dict):
            return self.reflection_prompt_template.get(name)
        return self.reflection_prompt_template

    def run_contract(self, candidate: Mapping[str, str]) -> dict[str, Any]:
        """Return the free-direction contract with this arm's one-call rewrite.

        Args:
            candidate: Seed component mapping.

        Returns:
            Inherited contract whose execution block names the rewrite editor
            and its prompt hash.
        """
        contract = super().run_contract(candidate)
        contract["max_proposer_model_calls"] = 1
        contract["react_execution"] = {
            **self.execution_contract,
            "prompt_sha256": prompt_sha256(
                InstructionProposalSignature.default_prompt_template, *self.direction_suffixes
            ),
        }
        return contract


class FreeDirectionWholeReflectionLM(FreeDirectionRewriteReflectionLM):
    """Free-form directions with no edit actions and no location.

    The Controller reads the raw component text and writes ``k`` directions that
    say only what to change. The inherited tail draw picks one, and one vanilla
    GEPA instruction-proposal call with that direction rewrites the component.
    As in the ``vanilla`` arm, the returned text is kept whole and may have any
    structure. An unchanged text and a text over the configured text limits are
    dropped.
    """

    controller_factorization = "free_direction_whole"
    scope = WHOLE_COMPONENT_SCOPE
    selector_cls = VerbatimRewriteSelector
    controller_prompt = VERBATIM_REWRITE_PROMPT
    feedback_guidance = WHOLE_DIRECTION_FEEDBACK_GUIDANCE
    execution_contract = WHOLE_REWRITE_EXECUTION_CONTRACT
    direction_suffixes = (VERBATIM_REWRITE_DIRECTION_SUFFIX,)

    def controller_policy(self) -> dict[str, Any]:
        """Return the free-direction policy, with a hash over the one Controller prompt.

        Returns:
            Factorization, policy version, menu source and prompt hash.
        """
        return FreeDirectionReflectionLM.controller_policy(self)
