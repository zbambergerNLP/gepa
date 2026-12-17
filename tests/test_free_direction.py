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
    FreeDirectionReflectionLM,
    prompt_sha256,
    resolve_section,
)
from gepa.strategies.edit_tools import EditTool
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
