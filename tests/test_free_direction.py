"""Exercise the free-form direction Controller with scripted language models."""

import argparse
import json
import random
import re
from copy import deepcopy
from typing import Any

import pytest

from examples.common import benchmark_runner
from examples.common.benchmark_variants import (
    CONDITIONS,
    FOREST_CONDITIONS,
    OPT_IN_CONDITIONS,
    add_variant_arguments,
    selected_conditions,
    variant_settings,
)
from gepa.proposer.reflective_mutation.free_direction import (
    FREE_DIRECTION_MENU_SOURCE,
    FreeDirectionReflectionLM,
)
from gepa.strategies.edit_tools import EditTool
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


def test_unknown_section_falls_back_to_the_first_section() -> None:
    """Edit the template's first section when the Controller names no known section."""
    reply = directions(("d1", "Nowhere", "Name the role precisely.", 1.0))
    lm = ScriptedLM(reply, ["<finish>No edit.</finish>"])
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    assert record["action_choice"] == "d1@Role"
    assert record["controller_sampling"]["section_fallback"] is True
    assert record["controller_direction"] == "Name the role precisely."


def test_malformed_controller_output_edits_without_a_direction() -> None:
    """Use the uniform slot fallback and leave the editor without a direction."""
    lm = ScriptedLM("no distribution here", EDIT_REPLIES)
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    sampling = record["controller_sampling"]
    assert sampling["fallback"] is True
    assert record["controller_direction"] is None
    assert sampling["section_fallback"] is True
    assert {item["section"] for item in sampling["menu"]} == {None}
    assert lm.react_calls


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
    for flags in (["--controller-selection", "jev"], ["--editor-mode", "single_call"]):
        with pytest.raises(ValueError, match="react_v2_free_vs"):
            variant_settings(parser.parse_args(["--condition", "react_v2_free_vs", *flags]), "react_v2_free_vs")
