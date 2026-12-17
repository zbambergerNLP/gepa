"""Exercise the counterfactual idea-pool Controller with scripted language models."""

import argparse
import random
from copy import deepcopy
from typing import Any

import pytest

from examples.common import benchmark_runner
from examples.common.benchmark_variants import (
    CONDITIONS,
    FOREST_CONDITIONS,
    OPT_IN_CONDITIONS,
    add_variant_arguments,
    variant_settings,
)
from gepa.proposer.reflective_mutation.counterfactual_direction import (
    COUNTERFACTUAL_MENU_SOURCE,
    CounterfactualDirectionReflectionLM,
)
from gepa.strategies.edit_tools import EditTool
from tests.test_three_role import PROMPT, SYS_REFLECTIVE_DATASET, tool_call

EDIT_REPLIES = [tool_call(EditTool.REPLACE_TEXT, target="be nice", text="be kind"), "<finish>Done.</finish>"]

IDEAS = """<response><trace example="1">
<decisive_step>The assistant answered curtly.</decisive_step>
<alternative><action>Greet the user first.</action><reflection>Open with a greeting.</reflection></alternative>
<alternative><action>Ask a follow-up.</action><reflection>Check what the user needs.</reflection></alternative>
<alternative><action>Use a warm tone.</action><reflection>Prefer warm wording over curt wording.</reflection></alternative>
</trace></response>"""

PICK_TAIL = (
    "<response>"
    "<candidate><action>t1.a1</action><section>Role</section><reasoning>common</reasoning>"
    "<probability>0.5</probability></candidate>"
    "<candidate><action>t1.a2</action><section>Role</section><reasoning>likely</reasoning>"
    "<probability>0.4</probability></candidate>"
    "<candidate><action>t1.a3</action><section>rules</section><reasoning>rare</reasoning>"
    "<probability>0.1</probability></candidate>"
    "</response>"
)


class ScriptedLM:
    """Answer pass 1, pass 2 and the ReAct editor with scripted replies."""

    def __init__(self, ideas: str, selection: str, react_replies: list[str]):
        self.ideas = ideas
        self.selection = selection
        self.react_replies = list(react_replies)
        self.string_calls: list[str] = []
        self.react_calls: list[list[dict[str, Any]]] = []

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if isinstance(prompt, list):
            self.react_calls.append(deepcopy(prompt))
            return self.react_replies.pop(0)
        self.string_calls.append(prompt)
        if "counterfactual analysis of the failures" in prompt:
            return self.ideas
        assert "## Counterfactual reflections" in prompt
        return self.selection


def build(lm: ScriptedLM) -> CounterfactualDirectionReflectionLM:
    """Build a level-1 counterfactual strategy with three options and a one-fifth tail."""
    return CounterfactualDirectionReflectionLM(
        lm,
        level=1,
        k=3,
        tau=0.2,
        rng=random.Random(0),
        proposal_policy="independent",
        base_lm_run_identity={"test_lm": "ScriptedLM"},
    )


def test_idea_pool_is_the_controller_menu() -> None:
    """Run the counterfactual pass, then offer its ideas to the section-aware selector."""
    lm = ScriptedLM(IDEAS, PICK_TAIL, EDIT_REPLIES)
    build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    analysis, selection = lm.string_calls
    assert "counterfactual analysis of the failures" in analysis
    assert "List 3 different actions" in analysis
    assert "- t1.a1: [step] The assistant answered curtly." in selection
    assert "<section>section name</section>" in selection
    assert "EDIT@" not in selection


def test_tail_idea_reaches_the_editor_and_the_records() -> None:
    """Draw the low-probability idea and pass its lesson to the ReAct editor."""
    lm = ScriptedLM(IDEAS, PICK_TAIL, EDIT_REPLIES)
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    assert record["action_choice"] == "t1.a3@Rules"
    direction = record["controller_direction"]
    assert "Use a warm tone." in direction and "Prefer warm wording over curt wording." in direction
    assert "within ``` blocks" not in direction
    sampling = record["controller_sampling"]
    assert sampling["menu_source"] == COUNTERFACTUAL_MENU_SOURCE
    assert [item["id"] for item in sampling["menu"]] == ["t1.a1", "t1.a2", "t1.a3"]
    assert sampling["chosen_option"]["reflection"] == "Prefer warm wording over curt wording."
    assert sampling["chosen_section"] == "Rules"
    assert sampling["section_fallback"] is False
    assert "Use a warm tone." in lm.react_calls[0][-1]["content"]
    assert "be kind" in proposal.new_texts["sys"]


def test_no_ideas_edits_without_a_direction() -> None:
    """Skip the selector and let the editor edit without a direction when pass 1 has no ideas."""
    lm = ScriptedLM("<response></response>", "", EDIT_REPLIES)
    proposal, _ = build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    record = proposal.metadata["three_role_actions"][0]
    sampling = record["controller_sampling"]
    assert len(lm.string_calls) == 1
    assert record["controller_direction"] is None
    assert record["action_choice"] == "no_ideas@Role"
    assert sampling["counterfactual_fallback"] == "no_ideas"
    assert sampling["menu"] == []
    assert lm.react_calls


def test_condition_is_an_opt_in_level_one_forest_arm() -> None:
    """Resolve the condition to level 1 with the ReAct editor and keep "all" unchanged."""
    parser = argparse.ArgumentParser()
    add_variant_arguments(parser)
    args = parser.parse_args(["--condition", "react_v2_counterfactual"])
    assert "react_v2_counterfactual" in OPT_IN_CONDITIONS and "react_v2_counterfactual" in FOREST_CONDITIONS
    assert "react_v2_counterfactual" not in CONDITIONS
    settings = variant_settings(args, "react_v2_counterfactual")
    assert settings["reflection_level"] == 1
    assert settings["editor_mode"] == "react"
    strategy = benchmark_runner.DIRECTED_STRATEGIES["react_v2_counterfactual"]
    assert strategy is CounterfactualDirectionReflectionLM
    with pytest.raises(ValueError, match="react_v2_counterfactual"):
        variant_settings(
            parser.parse_args(["--condition", "react_v2_counterfactual", "--editor-mode", "single_call"]),
            "react_v2_counterfactual",
        )
