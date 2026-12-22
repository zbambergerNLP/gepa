"""Exercise the free-form direction Controller with scripted language models."""

import argparse
import json
import random
import re
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest

from examples.common import benchmark_runner
from examples.common.benchmark_variants import (
    CONDITIONS,
    DIRECTED_CONDITIONS,
    FOREST_CONDITIONS,
    OPT_IN_CONDITIONS,
    add_variant_arguments,
    selected_conditions,
    variant_settings,
)
from gepa.proposer.reflective_mutation.free_direction import (
    DIRECTION_FEEDBACK_GUIDANCE,
    FREE_DIRECTION_MENU_SOURCE,
    FREE_DIRECTION_PROMPT,
    FREE_DIRECTION_REWRITE_PROMPT,
    REWRITE_DIRECTION_SUFFIX,
    VERBATIM_REWRITE_DIRECTION_SUFFIX,
    VERBATIM_REWRITE_PROMPT,
    WHOLE_DIRECTION_FEEDBACK_GUIDANCE,
    FreeDirectionReflectionLM,
    FreeDirectionRewriteReflectionLM,
    FreeDirectionWholeReflectionLM,
    prompt_sha256,
    resolve_section,
)
from gepa.strategies.document_template import VerbatimPromptTemplate
from gepa.strategies.edit_tools import EditTool
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.strategies.text_limits import clip_text
from tests.test_three_role import PROMPT, SYS_REFLECTIVE_DATASET, tool_call

EDIT_REPLIES = [tool_call(EditTool.REPLACE_TEXT, target="be nice", text="be kind"), "<finish>Done.</finish>"]


def directions(*entries: tuple[str, str, str, float]) -> str:
    """Render a Controller response from ``(slot, section, direction, probability)`` entries."""
    return (
        "<response>"
        + "".join(
            f"<candidate><action>{slot}</action><section>{section}</section>"
            f"<reasoning>{direction}</reasoning><probability>{probability}</probability></candidate>"
            for slot, section, direction, probability in entries
        )
        + "</response>"
    )


class ScriptedLM:
    """Answer the direction Controller with one fixed reply and ReAct turns in order."""

    def __init__(self, controller_reply: str, react_replies: list[str]):
        self.controller_reply = controller_reply
        self.react_replies = list(react_replies)
        self.string_calls: list[str] = []
        self.react_calls: list[list[dict[str, Any]]] = []

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if isinstance(prompt, list):
            self.react_calls.append(deepcopy(prompt))
            return self.react_replies.pop(0)
        self.string_calls.append(prompt)
        assert "Write free-form edit directions" in prompt
        return self.controller_reply


def build(lm: ScriptedLM, **kwargs: Any) -> FreeDirectionReflectionLM:
    """Build a level-1 direction strategy with three slots and a one-fifth tail."""
    return FreeDirectionReflectionLM(
        lm,
        level=1,
        k=3,
        tau=0.2,
        rng=random.Random(0),
        proposal_policy="independent",
        base_lm_run_identity={"test_lm": "ScriptedLM"},
        **kwargs,
    )


TAIL_REPLY = directions(
    ("d1", "Role", "Rename the role.", 0.5),
    ("d2", "Role", "Shorten the role.", 0.4),
    ("d3", "rules", "Make the politeness rule warmer.", 0.1),
)


def test_controller_writes_k_directions_without_a_fixed_catalog() -> None:
    """Ask for k free-form slots and no section-by-action catalog."""
    lm = ScriptedLM(TAIL_REPLY, EDIT_REPLIES)
    build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    prompt = lm.string_calls[0]
    assert re.findall(r"^- (\S+): ", prompt, re.M) == ["d1", "d2", "d3"]
    assert "EDIT@" not in prompt
    assert "Fill 3 slots" in prompt
    assert "the answer was too vague" in prompt
    assert "## Rules" in prompt


def test_tail_direction_reaches_the_editor_and_the_records() -> None:
    """Draw the low-probability direction and pass it verbatim to the ReAct editor."""
    lm = ScriptedLM(TAIL_REPLY, EDIT_REPLIES)
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    assert record["action_choice"] == "d3@Rules"
    assert record["controller_direction"] == "Make the politeness rule warmer."
    sampling = record["controller_sampling"]
    assert sampling["menu_source"] == FREE_DIRECTION_MENU_SOURCE
    assert [item["id"] for item in sampling["menu"]] == ["d1", "d2", "d3"]
    assert sampling["menu"][0]["direction"] == "Rename the role."
    assert sampling["chosen_option"]["id"] == "d3"
    assert sampling["chosen_section"] == "Rules"
    assert sampling["section_fallback"] is False
    assert json.dumps("Make the politeness rule warmer.") in lm.react_calls[0][-1]["content"]
    assert "be kind" in proposal.new_texts["sys"]


@pytest.mark.parametrize("seed", range(6))
def test_unknown_section_draws_a_uniform_section(seed: int) -> None:
    """Draw the edited section with the strategy RNG when the Controller names no known section."""
    reply = directions(("d1", "Nowhere", "Name the role precisely.", 1.0))
    lm = ScriptedLM(reply, ["<finish>No edit.</finish>"])
    strategy = build(lm)
    strategy.rng = random.Random(seed)
    proposal, _ = strategy.reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    sampling = record["controller_sampling"]
    assert sampling["section_fallback"] is True
    assert record["action_choice"] == f"d1@{sampling['chosen_section']}"
    assert record["controller_direction"] == "Name the role precisely."


def test_unknown_sections_reach_every_template_section() -> None:
    """Spread fallback draws over all sections instead of always the first one."""
    template = build(ScriptedLM("", [])).templates["system_prompt"]
    rng = random.Random(0)
    drawn = {resolve_section(template, "Nowhere", rng) for _ in range(60)}
    assert {section for section, _ in drawn} == set(template.sections)
    assert {fallback for _, fallback in drawn} == {True}


@pytest.mark.parametrize("requested", ["rules", " ## Rules ", "#RULES", "Rules"])
def test_section_names_match_after_normalization(requested: str) -> None:
    """Match a section despite a leading '#', whitespace and case."""
    template = build(ScriptedLM("", [])).templates["system_prompt"]
    assert resolve_section(template, requested, random.Random(0)) == ("Rules", False)


def test_duplicate_slot_ids_keep_only_the_first_entry() -> None:
    """Take the drawn direction, section and probability from one entry and count the dropped copies."""
    reply = directions(
        ("d1", "Role", "Rename the role.", 0.5),
        ("d2", "Role", "Shorten the role.", 0.45),
        ("d3", "Rules", "Make the politeness rule warmer.", 0.05),
        ("D3", "Role", "A later copy that must be ignored.", 0.9),
        ("d3", "Role", "Another ignored copy.", 0.0),
    )
    lm = ScriptedLM(reply, EDIT_REPLIES)
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    sampling = record["controller_sampling"]
    assert sampling["n_duplicate_entries"] == 2
    assert [item["id"] for item in sampling["menu"]] == ["d1", "d2", "d3"]
    assert sampling["chosen_option"]["id"] == "d3"
    assert sampling["chosen_option"]["section"] == "Rules"
    assert sampling["chosen_option"]["probability"] == pytest.approx(0.05)
    assert sampling["chosen_section"] == "Rules"
    assert record["controller_direction"] == "Make the politeness rule warmer."
    assert sampling["direction_missing"] is False


@pytest.mark.parametrize(
    "reply",
    [
        "no distribution here",
        directions(("x1", "Role", "Invented id.", 0.5), ("x2", "Rules", "Another invented id.", 0.5)),
    ],
)
def test_unusable_controller_output_drops_only_the_job(reply: str) -> None:
    """Drop the edit job and record why, instead of editing without a direction."""
    lm = ScriptedLM(reply, EDIT_REPLIES)
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    assert proposal.new_texts == {}
    assert not lm.react_calls
    [failure] = proposal.metadata["controller_failures"]
    assert failure["component"] == "sys"
    assert "no usable direction" in failure["error"]


def test_empty_reasoning_is_flagged_as_a_missing_direction() -> None:
    """Record ``direction_missing`` when the drawn entry has no reasoning text."""
    reply = directions(("d1", "Role", "", 1.0))
    lm = ScriptedLM(reply, ["<finish>No edit.</finish>"])
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    assert record["controller_direction"] is None
    assert record["controller_sampling"]["direction_missing"] is True


def test_records_bound_raw_outputs_and_directions() -> None:
    """Clip stored raw outputs and menu directions with the history text bound."""
    long_direction = "Rewrite the role. " * 40
    reply = directions(("d1", "Role", long_direction, 1.0))
    lm = ScriptedLM(reply, ["<finish>No edit.</finish>"])
    strategy = build(lm)
    strategy.text_limits = replace(strategy.text_limits, history_text_chars=50)
    proposal, _ = strategy.reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    sampling = record["controller_sampling"]
    assert sampling["raw_outputs"] == [clip_text(reply, 50)]
    assert sampling["menu"][0]["direction"] == clip_text(long_direction.strip(), 50)
    # The editor still gets the full direction.
    assert record["controller_direction"] == long_direction.strip()


def test_run_contract_names_the_policy_and_prompt_hash() -> None:
    """Block a resume when the direction prompt or policy changes."""
    contract = build(ScriptedLM("", [])).run_contract({"sys": PROMPT})
    controller = contract["controller"]
    assert controller["factorization"] == "free_direction_region"
    assert controller["version"] == 1
    assert controller["menu_source"] == FREE_DIRECTION_MENU_SOURCE
    assert controller["prompt_sha256"] == prompt_sha256(FREE_DIRECTION_PROMPT, DIRECTION_FEEDBACK_GUIDANCE)
    assert controller["k"] == 3 and controller["tau"] == 0.2


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"level": 2}, "level 1"),
        ({"level": 1, "controller_selection": "uniform_random"}, "level 1"),
    ],
)
def test_strategy_rejects_other_levels_and_controllers(kwargs: dict[str, Any], message: str) -> None:
    """Keep the arm at level 1 with the verbalized Controller."""
    with pytest.raises(ValueError, match=message):
        FreeDirectionReflectionLM(ScriptedLM("", []), rng=random.Random(0), **kwargs)


def test_condition_is_an_opt_in_level_one_forest_arm() -> None:
    """Resolve the condition to level 1 with the ReAct editor and keep "all" unchanged."""
    parser = argparse.ArgumentParser()
    add_variant_arguments(parser)
    args = parser.parse_args(["--condition", "react_v2_free_vs"])
    assert "react_v2_free_vs" in OPT_IN_CONDITIONS and "react_v2_free_vs" in FOREST_CONDITIONS
    assert "react_v2_free_vs" not in CONDITIONS
    assert selected_conditions(argparse.Namespace(condition="all")) == CONDITIONS
    settings = variant_settings(args, "react_v2_free_vs")
    assert settings["reflection_level"] == 1
    assert settings["controller_selection"] == "verbalized"
    assert settings["editor_mode"] == "react"
    assert settings["proposal_policy"] == "independent"
    assert benchmark_runner.DIRECTED_STRATEGIES["react_v2_free_vs"] is FreeDirectionReflectionLM
    assert set(benchmark_runner.DIRECTED_STRATEGIES) == set(DIRECTED_CONDITIONS)
    explicit_one = parser.parse_args(["--condition", "react_v2_free_vs", "--reflection-level", "1"])
    assert variant_settings(explicit_one, "react_v2_free_vs")["reflection_level"] == 1
    for flags in (
        ["--controller-selection", "jev"],
        ["--editor-mode", "single_call"],
        ["--reflection-level", "2"],
        ["--reflection-level", "0"],
    ):
        with pytest.raises(ValueError, match="react_v2_free_vs"):
            variant_settings(parser.parse_args(["--condition", "react_v2_free_vs", *flags]), "react_v2_free_vs")


REWRITTEN = PROMPT.replace("be nice", "be kind and brief")


def rewrite_directions(*entries: tuple[str, str, str, float]) -> str:
    """Render a Controller response from ``(slot, direction, sections, probability)`` entries."""
    return (
        "<response>"
        + "".join(
            f"<candidate><action>{slot}</action><reasoning>{direction}</reasoning>"
            f"<section>{sections}</section><probability>{probability}</probability></candidate>"
            for slot, direction, sections, probability in entries
        )
        + "</response>"
    )


class RewriteLM:
    """Answer the Controller, then the one rewrite call."""

    def __init__(self, controller_reply: str, rewrite_reply: str):
        self.replies = [controller_reply, rewrite_reply]
        self.calls: list[str | list[dict[str, Any]]] = []

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        self.calls.append(deepcopy(prompt))
        return self.replies.pop(0)


def build_rewrite(lm: RewriteLM, **kwargs: Any) -> FreeDirectionRewriteReflectionLM:
    """Build the named-section rewrite arm with three slots and a one-fifth tail."""
    return FreeDirectionRewriteReflectionLM(
        lm,
        level=1,
        k=3,
        tau=0.2,
        rng=random.Random(0),
        proposal_policy="independent",
        base_lm_run_identity={"test_lm": "RewriteLM"},
        **kwargs,
    )


def rewrite_tail(sections: str) -> str:
    """Return a Controller reply whose tail direction ``d3`` names ``sections``."""
    return rewrite_directions(
        ("d1", "Rename the role.", "Role", 0.5),
        ("d2", "Shorten the role.", "Role", 0.4),
        ("d3", "Make the politeness rule warmer.", sections, 0.1),
    )


REWRITE_TAIL = rewrite_tail("Rules")


def run_rewrite(controller_reply: str, rewritten: str) -> tuple[Any, RewriteLM]:
    """Run one rewrite reflection and return the proposal and the scripted model."""
    lm = RewriteLM(controller_reply, f"```\n{rewritten}\n```")
    proposal, _ = build_rewrite(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    return proposal, lm


def test_rewrite_controller_prompt_asks_for_sections() -> None:
    """Ask for directions that each name one or more sections, over the section inventory."""
    assert "one or more document sections" in FREE_DIRECTION_REWRITE_PROMPT
    assert "<section>section name; another section name</section>" in FREE_DIRECTION_REWRITE_PROMPT
    _, lm = run_rewrite(REWRITE_TAIL, REWRITTEN)
    controller_prompt = lm.calls[0]
    assert isinstance(controller_prompt, str)
    assert "Write free-form edit directions" in controller_prompt
    assert "Section inventory" in controller_prompt
    assert re.findall(r"^- (\S+): ", controller_prompt, re.M) == ["d1", "d2", "d3"]


def test_rewrite_draws_one_tail_direction() -> None:
    """Draw the low-probability direction with the inherited tail draw and record its sections."""
    proposal, _ = run_rewrite(REWRITE_TAIL, REWRITTEN)
    record = proposal.metadata["three_role_actions"][0]
    assert record["action_choice"] == "d3@Rules"
    assert record["controller_direction"] == "Make the politeness rule warmer."
    sampling = record["controller_sampling"]
    assert sampling["chosen_option"]["id"] == "d3"
    assert sampling["chosen_sections"] == ["Rules"]
    assert sampling["section_fallback"] is False
    assert record["editor"] == "document_rewrite"
    assert record["action_target_section"] == "Rules"
    assert record["attempt_status"] == "completed"


def test_rewrite_editor_gets_the_direction_and_sections() -> None:
    """Make one vanilla instruction-proposal call with the direction and the named sections."""
    proposal, lm = run_rewrite(REWRITE_TAIL, REWRITTEN)
    assert len(lm.calls) == 2
    rewrite_prompt = lm.calls[1]
    expected = InstructionProposalSignature.prompt_renderer(
        {"current_instruction_doc": PROMPT, "dataset_with_feedback": SYS_REFLECTIVE_DATASET["sys"]}
    )
    assert rewrite_prompt == expected + REWRITE_DIRECTION_SUFFIX.format(
        direction="Make the politeness rule warmer.", sections="- Rules"
    )
    assert proposal.new_texts == {"sys": REWRITTEN}
    assert proposal.prompts["sys"] == rewrite_prompt
    assert proposal.metadata["revision_records"][0]["component"] == "sys"


def test_rewrite_keeps_sections_that_are_not_named() -> None:
    """Take only the named section from the rewrite and keep the parent text elsewhere."""
    rewritten = REWRITTEN.replace("helper", "expert")
    proposal, _ = run_rewrite(REWRITE_TAIL, rewritten)
    assert proposal.new_texts == {"sys": REWRITTEN}


def test_rewrite_changes_several_named_sections() -> None:
    """Splice every named section from one rewrite call."""
    rewritten = REWRITTEN.replace("helper", "expert")
    proposal, lm = run_rewrite(rewrite_tail("rules; ## role"), rewritten)
    assert proposal.new_texts == {"sys": rewritten}
    assert lm.calls[1].endswith(  # type: ignore[union-attr]
        REWRITE_DIRECTION_SUFFIX.format(direction="Make the politeness rule warmer.", sections="- Role\n- Rules")
    )
    record = proposal.metadata["three_role_actions"][0]
    assert record["action_choice"] == "d3@Role+Rules"
    assert record["controller_sampling"]["chosen_sections"] == ["Role", "Rules"]


def test_rewrite_unknown_sections_fall_back_to_one_random_section() -> None:
    """Draw one section uniformly when no named section exists, and flag it."""
    proposal, _ = run_rewrite(rewrite_tail("Tone"), REWRITTEN)
    sampling = proposal.metadata["three_role_actions"][0]["controller_sampling"]
    assert sampling["section_fallback"] is True
    assert sampling["unknown_sections"] == ["Tone"]
    assert len(sampling["chosen_sections"]) == 1


def test_rewrite_with_unknown_headers_is_dropped() -> None:
    """Drop a rewrite whose text does not parse into the template sections."""
    proposal, _ = run_rewrite(REWRITE_TAIL, "## Bogus\nbe kind")
    record = proposal.metadata["three_role_actions"][0]
    assert proposal.new_texts == {}
    assert record["attempt_status"] == "dropped"
    assert "does not match the document sections" in record["dropped_reason"]


def test_unchanged_rewrite_is_dropped() -> None:
    """Drop a rewrite that leaves the named sections as they were."""
    proposal, _ = run_rewrite(REWRITE_TAIL, PROMPT.replace("helper", "expert"))
    assert proposal.new_texts == {}
    assert proposal.metadata["three_role_actions"][0]["attempt_status"] == "dropped"
    assert proposal.metadata["react_v2_dropped"] == ["sys"]


def run_verbatim_rewrite(parent: str, rewritten: str) -> tuple[Any, RewriteLM]:
    """Run one rewrite reflection on a verbatim prompt component."""
    lm = RewriteLM(rewrite_tail("Instructions"), f"```\n{rewritten}\n```")
    reflection = build_rewrite(lm, templates={"system_prompt": VerbatimPromptTemplate()})
    proposal, _ = reflection.reflect({"sys": parent}, SYS_REFLECTIVE_DATASET, ["sys"])
    return proposal, lm


def test_verbatim_rewrite_names_no_sections() -> None:
    """Ask a verbatim prompt rewrite for the direction only, with no section headers."""
    proposal, lm = run_verbatim_rewrite("Do the task.\n", "Do the task well.")
    assert lm.calls[1].endswith(  # type: ignore[union-attr]
        VERBATIM_REWRITE_DIRECTION_SUFFIX.format(direction="Make the politeness rule warmer.", sections="")
    )
    assert "Sections to change" not in lm.calls[1]
    assert proposal.new_texts == {"sys": "Do the task well."}


def test_verbatim_rewrite_without_direction_adds_no_suffix() -> None:
    """Send the plain rewrite prompt when a verbatim rewrite has no direction text."""
    lm = RewriteLM(rewrite_tail("Instructions").replace("Make the politeness rule warmer.", ""), "```\nNew.\n```")
    reflection = build_rewrite(lm, templates={"system_prompt": VerbatimPromptTemplate()})
    reflection.reflect({"sys": "Do the task.\n"}, SYS_REFLECTIVE_DATASET, ["sys"])
    assert "Direction for this edit" not in lm.calls[1]  # type: ignore[operator]


def test_verbatim_rewrite_that_only_strips_whitespace_is_dropped() -> None:
    """Drop a verbatim rewrite that differs from the parent only in outer whitespace."""
    proposal, _ = run_verbatim_rewrite("Do the task.\n", "Do the task.")
    assert proposal.new_texts == {}
    assert proposal.metadata["three_role_actions"][0]["attempt_status"] == "dropped"


def test_verbatim_rewrite_accepts_an_empty_rewrite() -> None:
    """Keep main's behavior: an empty verbatim rewrite is a change, not a drop."""
    proposal, _ = run_verbatim_rewrite("Do the task.\n", "")
    assert proposal.new_texts == {"sys": ""}


def test_verbatim_rewrite_controller_sees_the_raw_text() -> None:
    """Show the raw verbatim text to the Controller and pick its one section without a draw."""
    reflections = []
    for requested in ("Tone", "Instructions"):
        lm = RewriteLM(rewrite_tail(requested), "```\nDo the task well.\n```")
        reflection = build_rewrite(lm, templates={"system_prompt": VerbatimPromptTemplate()})
        proposal, _ = reflection.reflect({"sys": "Do the task.\n"}, SYS_REFLECTIVE_DATASET, ["sys"])
        assert "## Instructions" not in lm.calls[0]  # type: ignore[operator]
        assert "The editor rewrites the whole document" in lm.calls[0]  # type: ignore[operator]
        assert "<section>" not in lm.calls[0]  # type: ignore[operator]
        assert "Do the task." in lm.calls[0]  # type: ignore[operator]
        sampling = proposal.metadata["three_role_actions"][0]["controller_sampling"]
        assert sampling["chosen_sections"] == ["Instructions"]
        assert sampling["unknown_sections"] == [] and sampling["section_fallback"] is False
        reflections.append(reflection)
    # An unknown name uses no extra RNG draw.
    assert reflections[0].rng.getstate() == reflections[1].rng.getstate()


def test_rewrite_controller_failure_drops_only_the_job() -> None:
    """Skip the rewrite call when the Controller gives no usable direction."""
    lm = RewriteLM("no distribution here", "unused")
    proposal, _ = build_rewrite(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    assert proposal.new_texts == {}
    assert len(lm.calls) == 1
    assert proposal.metadata["controller_failures"][0]["component"] == "sys"


def test_rewrite_run_contract_names_the_rewrite_editor() -> None:
    """Hash the rewrite prompts and describe the one-call named-section rewrite."""
    contract = build_rewrite(RewriteLM("", "")).run_contract({"sys": PROMPT})
    assert contract["controller"]["factorization"] == "free_direction_rewrite"
    assert contract["controller"]["prompt_sha256"] == prompt_sha256(
        FREE_DIRECTION_REWRITE_PROMPT, VERBATIM_REWRITE_PROMPT, DIRECTION_FEEDBACK_GUIDANCE
    )
    assert contract["max_proposer_model_calls"] == 1
    assert contract["react_execution"]["scope"] == "named_sections"
    assert contract["react_execution"]["version"] == 2
    assert contract["react_execution"]["prompt_sha256"] == prompt_sha256(
        InstructionProposalSignature.default_prompt_template,
        REWRITE_DIRECTION_SUFFIX,
        VERBATIM_REWRITE_DIRECTION_SUFFIX,
    )


@pytest.mark.parametrize(
    ("condition", "strategy"),
    [
        ("react_v2_free_vs_rewrite", FreeDirectionRewriteReflectionLM),
        ("react_v2_free_vs_whole", FreeDirectionWholeReflectionLM),
    ],
)
def test_rewrite_conditions_are_wired_like_free_vs(condition: str, strategy: type) -> None:
    """Register both rewrite arms as opt-in level-1 directed conditions."""
    parser = argparse.ArgumentParser()
    add_variant_arguments(parser)
    assert condition in DIRECTED_CONDITIONS and condition in OPT_IN_CONDITIONS and condition not in CONDITIONS
    assert benchmark_runner.DIRECTED_STRATEGIES[condition] is strategy
    assert variant_settings(parser.parse_args(["--condition", condition]), condition)["reflection_level"] == 1
    for flags in (["--reflection-level", "2"], ["--editor-mode", "single_call"]):
        with pytest.raises(ValueError, match=condition):
            variant_settings(parser.parse_args(["--condition", condition, *flags]), condition)


WHOLE_DIRECTIONS = rewrite_tail("Rules")


def run_whole(rewritten: str, controller_reply: str = WHOLE_DIRECTIONS) -> tuple[Any, RewriteLM]:
    """Run one no-location reflection on the structured prompt."""
    lm = RewriteLM(controller_reply, f"```\n{rewritten}\n```")
    reflection = FreeDirectionWholeReflectionLM(
        lm,
        level=1,
        k=3,
        tau=0.2,
        rng=random.Random(0),
        proposal_policy="independent",
        base_lm_run_identity={"test_lm": "RewriteLM"},
    )
    proposal, _ = reflection.reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    return proposal, lm


def test_whole_controller_is_asked_for_no_location() -> None:
    """Show the raw structured text and ask only for what to change."""
    _, lm = run_whole(REWRITTEN)
    controller_prompt = lm.calls[0]
    assert isinstance(controller_prompt, str)
    assert PROMPT in controller_prompt
    assert "The editor rewrites the whole document" in controller_prompt
    assert "<section>" not in controller_prompt
    assert "Section inventory" not in controller_prompt
    assert re.findall(r"^- (\S+): ", controller_prompt, re.M) == ["d1", "d2", "d3"]
    assert WHOLE_DIRECTION_FEEDBACK_GUIDANCE in controller_prompt
    assert "hypothesis until evaluation supports it.\n" in WHOLE_DIRECTION_FEEDBACK_GUIDANCE
    for other_arm_rule in ("selected region", "semantic action", "Manifestor", "catalog's"):
        assert other_arm_rule not in controller_prompt


def test_whole_editor_is_vanilla_plus_the_direction() -> None:
    """Make one vanilla instruction-proposal call that names no section."""
    _, lm = run_whole(REWRITTEN)
    assert len(lm.calls) == 2
    expected = InstructionProposalSignature.prompt_renderer(
        {"current_instruction_doc": PROMPT, "dataset_with_feedback": SYS_REFLECTIVE_DATASET["sys"]}
    )
    assert lm.calls[1] == expected + VERBATIM_REWRITE_DIRECTION_SUFFIX.format(
        direction="Make the politeness rule warmer."
    )


@pytest.mark.parametrize(
    "rewritten", [REWRITTEN.replace("helper", "expert"), "Be kind.", "## Bogus\nbe kind"], ids=["all", "plain", "new"]
)
def test_whole_rewrite_is_kept_whole(rewritten: str) -> None:
    """Keep every change, also in sections nobody named and in texts with other headers."""
    proposal, _ = run_whole(rewritten)
    assert proposal.new_texts == {"sys": rewritten.strip()}
    record = proposal.metadata["three_role_actions"][0]
    assert record["attempt_status"] == "completed"
    assert record["action_choice"] == "d3@whole_component"
    assert record["edit_target"] == "sys:whole_component"
    assert "chosen_sections" not in record["controller_sampling"]


def test_whole_unchanged_rewrite_is_dropped() -> None:
    """Drop a rewrite that returns the parent text."""
    proposal, _ = run_whole(PROMPT)
    assert proposal.new_texts == {}
    assert proposal.metadata["three_role_actions"][0]["attempt_status"] == "dropped"


def test_whole_accepts_a_parent_without_sections() -> None:
    """Edit a parent whose earlier rewrite removed the section headers."""
    lm = RewriteLM(WHOLE_DIRECTIONS, "```\nBe very kind.\n```")
    reflection = FreeDirectionWholeReflectionLM(
        lm, level=1, k=3, tau=0.2, rng=random.Random(0), proposal_policy="independent"
    )
    proposal, _ = reflection.reflect({"sys": "Be kind."}, SYS_REFLECTIVE_DATASET, ["sys"])
    assert proposal.new_texts == {"sys": "Be very kind."}


def test_whole_run_contract_names_the_whole_rewrite() -> None:
    """Hash the no-location prompts and describe the one-call whole rewrite."""
    reflection = FreeDirectionWholeReflectionLM(
        RewriteLM("", ""),
        level=1,
        k=3,
        tau=0.2,
        proposal_policy="independent",
        base_lm_run_identity={"test_lm": "RewriteLM"},
    )
    contract = reflection.run_contract({"sys": PROMPT})
    assert contract["controller"]["factorization"] == "free_direction_whole"
    assert contract["controller"]["prompt_sha256"] == prompt_sha256(
        VERBATIM_REWRITE_PROMPT, WHOLE_DIRECTION_FEEDBACK_GUIDANCE
    )
    assert contract["max_proposer_model_calls"] == 1
    assert contract["react_execution"]["scope"] == "whole_component"
    assert contract["react_execution"]["prompt_sha256"] == prompt_sha256(
        InstructionProposalSignature.default_prompt_template, VERBATIM_REWRITE_DIRECTION_SUFFIX
    )
