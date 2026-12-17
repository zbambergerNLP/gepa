"""Exercise the counterfactual idea-pool Controller with scripted language models."""

import argparse
import json
import random
from copy import deepcopy
from dataclasses import replace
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
from gepa.proposer.reflective_mutation.counterfactual import (
    COUNTERFACTUAL_PROMPT_TEMPLATE,
    DEFAULT_COUNTERFACTUAL_ALTERNATIVES,
)
from gepa.proposer.reflective_mutation.counterfactual_direction import (
    COUNTERFACTUAL_MENU_SOURCE,
    COUNTERFACTUAL_SECTION_SELECTOR_PROMPT,
    CounterfactualDirectionReflectionLM,
)
from gepa.proposer.reflective_mutation.free_direction import FreeDirectionReflectionLM, prompt_sha256
from gepa.strategies.edit_tools import EditTool
from gepa.strategies.text_limits import TextLimitError, TextLimits, clip_text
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

    def __init__(self, ideas: str, selection: str, react_replies: list[str], fail: str | None = None):
        self.ideas = ideas
        self.selection = selection
        self.fail = fail
        self.react_replies = list(react_replies)
        self.string_calls: list[str] = []
        self.react_calls: list[list[dict[str, Any]]] = []

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if isinstance(prompt, list):
            self.react_calls.append(deepcopy(prompt))
            return self.react_replies.pop(0)
        self.string_calls.append(prompt)
        if "counterfactual analysis of the failures" in prompt:
            if self.fail == "pass 1":
                raise RuntimeError("pass-1 transport hiccup")
            return self.ideas
        assert "## Counterfactual reflections" in prompt
        if self.fail == "pass 2":
            raise RuntimeError("pass-2 transport hiccup")
        return self.selection


def build(lm: ScriptedLM, **kwargs: Any) -> CounterfactualDirectionReflectionLM:
    """Build a level-1 counterfactual strategy with three options and, by default, a one-fifth tail."""
    settings: dict[str, Any] = {"k": 3, "tau": 0.2, **kwargs}
    return CounterfactualDirectionReflectionLM(
        lm,
        level=1,
        rng=random.Random(0),
        proposal_policy="independent",
        base_lm_run_identity={"test_lm": "ScriptedLM"},
        **settings,
    )


def selection(*entries: tuple[str, str | None, float]) -> str:
    """Render a pass-2 reply from ``(id, section or None, probability)`` entries."""
    return (
        "<response>"
        + "".join(
            f"<candidate><action>{menu_id}</action>"
            + (f"<section>{section}</section>" if section is not None else "")
            + f"<reasoning>why {menu_id}</reasoning><probability>{probability}</probability></candidate>"
            for menu_id, section, probability in entries
        )
        + "</response>"
    )


def record(lm: ScriptedLM, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
    """Reflect once and return the proposal and its one action record."""
    proposal, _ = build(lm, **kwargs).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    actions = proposal.metadata.get("three_role_actions") or [{}]
    return proposal, actions[0]


def test_idea_pool_is_the_controller_menu() -> None:
    """Run the counterfactual pass, then offer its ideas to the section-aware selector."""
    lm = ScriptedLM(IDEAS, PICK_TAIL, EDIT_REPLIES)
    build(lm).reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    analysis, selection = lm.string_calls
    assert "counterfactual analysis of the failures" in analysis
    assert "List 3 different actions" in analysis
    assert "- t1.a1: [step] The assistant answered curtly." in selection
    assert "<section>section name; another section name</section>" in selection
    assert "one or more document sections" in selection
    assert "EDIT@" not in selection
    # The selector sees the raw document and its real length, not the section inventory.
    assert PROMPT in selection
    assert f"Current component length: {len(PROMPT)} characters." in selection
    assert "Section inventory." not in selection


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
    assert [item["direction"] for item in sampling["menu"]] == ["common", "likely", "rare"]
    assert all("rationale" not in item for item in sampling["menu"])
    assert sampling["selector_fallback"] is False and sampling["k_effective"] == 3
    assert "counterfactual analysis of the failures" in sampling["counterfactual_prompt"]
    assert sampling["chosen_option"]["reflection"] == "Prefer warm wording over curt wording."
    assert sampling["chosen_section"] == "Rules"
    assert sampling["chosen_sections"] == ["Rules"]
    assert sampling["section_fallback"] is False
    assert "Use a warm tone." in lm.react_calls[0][-1]["content"]
    assert "be kind" in proposal.new_texts["sys"]


@pytest.mark.parametrize("seed", range(4))
def test_no_ideas_edits_a_uniformly_drawn_section_without_a_direction(seed: int) -> None:
    """Skip the selector, draw the section with the strategy RNG and edit without a direction."""
    lm = ScriptedLM("<response></response>", "", EDIT_REPLIES)
    strategy = build(lm)
    strategy.rng = random.Random(seed)
    proposal, _ = strategy.reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    action = proposal.metadata["three_role_actions"][0]
    sampling = action["controller_sampling"]
    assert len(lm.string_calls) == 1
    assert action["controller_direction"] is None
    assert sampling["chosen_section"] in strategy.templates["system_prompt"].sections
    assert action["action_choice"] == f"no_ideas@{sampling['chosen_section']}"
    assert sampling["section_fallback"] is True and sampling["direction_missing"] is True
    assert sampling["counterfactual_fallback"] == "no_ideas"
    assert sampling["counterfactual_raw_output"] == "<response></response>"
    assert sampling["menu"] == []
    assert lm.react_calls


def test_no_idea_sections_reach_every_template_section() -> None:
    """Spread the no-idea section draws over all sections."""
    drawn = set()
    for seed in range(40):
        lm = ScriptedLM("<response></response>", "", ["<finish>No edit.</finish>"])
        strategy = build(lm)
        strategy.rng = random.Random(seed)
        proposal, _ = strategy.reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
        drawn.add(proposal.metadata["three_role_actions"][0]["controller_sampling"]["chosen_section"])
    assert drawn == set(build(ScriptedLM("", "", [])).templates["system_prompt"].sections)


def test_selector_parse_failure_draws_a_uniform_idea_and_section() -> None:
    """Keep the job when pass 2 is unparsable: the ideas are real, so draw one uniformly."""
    lm = ScriptedLM(IDEAS, "not a distribution", ["<finish>No edit.</finish>"])
    _, action = record(lm)
    sampling = action["controller_sampling"]
    assert sampling["selector_fallback"] is True
    assert sampling["section_fallback"] is True
    assert sampling["chosen_option"]["id"] in {"t1.a1", "t1.a2", "t1.a3"}
    assert action["controller_direction"] is not None
    assert lm.react_calls


@pytest.mark.parametrize("section", ["Nowhere", None])
def test_unknown_or_missing_section_draws_a_uniform_section(section: str | None) -> None:
    """Draw the section with the strategy RNG when pass 2 names none or an unknown one."""
    reply = selection(("t1.a1", "Role", 0.5), ("t1.a2", "Role", 0.4), ("t1.a3", section, 0.1))
    lm = ScriptedLM(IDEAS, reply, ["<finish>No edit.</finish>"])
    _, action = record(lm)
    sampling = action["controller_sampling"]
    assert sampling["chosen_option"]["id"] == "t1.a3"
    assert sampling["section_fallback"] is True
    assert action["action_choice"] == f"t1.a3@{sampling['chosen_section']}"


def multi_section_reply(sections: str) -> str:
    """Render a pass-2 reply whose tail idea names ``sections``."""
    return selection(("t1.a1", "Role", 0.5), ("t1.a2", "Role", 0.4), ("t1.a3", sections, 0.1))


def test_idea_can_name_several_sections() -> None:
    """Edit several named sections in one ReAct session and keep the rest of the document."""
    edits = [
        tool_call(EditTool.REPLACE_TEXT, target="helper", text="kind helper"),
        tool_call(EditTool.REPLACE_TEXT, target="be nice", text="be kind"),
        "<finish>Done.</finish>",
    ]
    lm = ScriptedLM(IDEAS, multi_section_reply("rules; ## role; Nowhere"), edits)
    proposal, action = record(lm)
    sampling = action["controller_sampling"]
    assert action["action_choice"] == "t1.a3@Role+Rules"
    assert action["action_target_section"] == "Role+Rules"
    assert sampling["chosen_sections"] == ["Role", "Rules"]
    assert sampling["unknown_sections"] == ["Nowhere"]
    assert sampling["section_fallback"] is False
    system, task = lm.react_calls[0][0]["content"], lm.react_calls[0][-1]["content"]
    assert "Revise only the selected sections" in system
    assert "You receive only one section body" not in system
    assert json.dumps("## Role\nhelper\n\n## Rules\n- be nice\n- be brief\n") in task
    assert "## Current selected sections region (" in task
    assert "## Current selected section body (" not in task
    template = build(ScriptedLM("", "", [])).templates["system_prompt"]
    assert template.parse(proposal.new_texts["sys"]) == {
        **template.parse(PROMPT),
        "Role": "kind helper",
        "Rules": "- be kind\n- be brief",
    }


@pytest.mark.parametrize(
    "edit",
    [
        tool_call(EditTool.INSERT_TEXT, anchor="", where="after", text="## Extra\nmore\n"),
        tool_call(EditTool.DELETE_TEXT, target="## Rules\n"),
    ],
)
def test_several_section_edit_must_keep_the_region_headers(edit: str) -> None:
    """Reject an edit that adds or removes a header, and drop the unchanged result."""
    lm = ScriptedLM(IDEAS, multi_section_reply("Role; Rules"), [edit, "<finish>Stop.</finish>"])
    proposal, _ = record(lm)
    assert "sys" not in proposal.new_texts
    assert "must keep exactly the headers" in lm.react_calls[1][-1]["content"]


def test_one_idea_pool_scores_one_option() -> None:
    """Score a one-idea pool with k_effective 1 so the selector still names the section."""
    one_idea = (
        '<response><trace example="1"><decisive_step>Curt answer.</decisive_step>'
        "<alternative><action>Greet first.</action><reflection>Open with a greeting.</reflection></alternative>"
        "</trace></response>"
    )
    lm = ScriptedLM(one_idea, selection(("t1.a1", "Rules", 1.0)), ["<finish>No edit.</finish>"])
    _, action = record(lm)
    sampling = action["controller_sampling"]
    assert len(lm.string_calls) == 2
    assert "Score 1 candidate" in lm.string_calls[1]
    assert sampling["k_effective"] == 1
    assert action["action_choice"] == "t1.a1@Rules"
    assert "Open with a greeting." in action["controller_direction"]


ONE_IDEA = (
    '<response><trace example="1"><decisive_step>Curt answer.</decisive_step>'
    "<alternative><action>Greet first.</action><reflection>Open with a greeting.</reflection></alternative>"
    "</trace></response>"
)


@pytest.mark.parametrize(
    ("ideas", "reply", "k_effective"),
    [
        (IDEAS, PICK_TAIL, 3),
        (ONE_IDEA, selection(("t1.a1", "Rules", 1.0)), 1),
    ],
)
def test_default_tau_is_one_over_the_effective_k(ideas: str, reply: str, k_effective: int) -> None:
    """Resolve the omitted tau to 1 / min(k, pool size), also for a one-idea pool."""
    lm = ScriptedLM(ideas, reply, ["<finish>No edit.</finish>"])
    _, action = record(lm, tau=None)
    sampling = action["controller_sampling"]
    assert sampling["k_effective"] == k_effective
    assert sampling["tau"] == pytest.approx(1 / k_effective)
    assert action["controller_direction"] is not None


def test_default_tau_uses_k_when_the_pool_is_larger() -> None:
    """Use 1 / k when k is smaller than the idea pool."""
    lm = ScriptedLM(IDEAS, selection(("t1.a1", "Role", 0.6), ("t1.a2", "Rules", 0.4)), ["<finish>No edit.</finish>"])
    _, action = record(lm, k=2, tau=None)
    sampling = action["controller_sampling"]
    assert sampling["k_effective"] == 2
    assert sampling["tau"] == pytest.approx(0.5)
    assert "Score 2 candidate" in lm.string_calls[1]


def test_default_tau_is_recorded_as_none_in_the_run_contract() -> None:
    """Keep the omitted tau as None in the run contract; each draw resolves it."""
    controller = build(ScriptedLM("", "", []), tau=None).run_contract({"sys": PROMPT})["controller"]
    assert controller["counterfactual"]["tau"] is None


@pytest.mark.parametrize("stage", ["pass 1", "pass 2"])
def test_non_fatal_pass_failure_drops_only_the_job(stage: str) -> None:
    """Record a failed pass in controller_failures and make no edit for that job."""
    lm = ScriptedLM(IDEAS, PICK_TAIL, EDIT_REPLIES, fail=stage)
    proposal, _ = record(lm)
    assert proposal.new_texts == {}
    assert not lm.react_calls
    [failure] = proposal.metadata["controller_failures"]
    assert failure["component"] == "sys"
    assert f"Counterfactual {stage} failed" in failure["error"]
    assert "transport hiccup" in failure["error"]


def test_pass_one_prompt_is_checked_against_the_text_limits() -> None:
    """Stop the run when the pass-1 prompt is longer than the prompt limit."""
    lm = ScriptedLM(IDEAS, PICK_TAIL, EDIT_REPLIES)
    with pytest.raises(TextLimitError):
        record(lm, text_limits=TextLimits(max_prompt_chars=50))
    assert not lm.string_calls


def test_records_bound_the_pass_one_prompt_and_output() -> None:
    """Clip the stored pass-1 prompt and output with the history text bound."""
    lm = ScriptedLM(IDEAS, PICK_TAIL, ["<finish>No edit.</finish>"])
    strategy = build(lm)
    strategy.text_limits = replace(strategy.text_limits, history_text_chars=40)
    proposal, _ = strategy.reflect({"sys": PROMPT}, SYS_REFLECTIVE_DATASET, ["sys"])
    sampling = proposal.metadata["three_role_actions"][0]["controller_sampling"]
    assert len(sampling["counterfactual_prompt"]) <= 40 + 64
    assert sampling["counterfactual_raw_output"] == clip_text(IDEAS, 40)
    assert sampling["raw_outputs"] == [clip_text(PICK_TAIL, 40)]


def test_run_contract_records_the_counterfactual_policy() -> None:
    """Block a resume when a prompt or the pool policy changes."""
    controller = build(ScriptedLM("", "", [])).run_contract({"sys": PROMPT})["controller"]
    assert controller["menu_source"] == COUNTERFACTUAL_MENU_SOURCE
    assert controller["factorization"] == "counterfactual_idea_region"
    assert controller["version"] == 2
    policy = controller["counterfactual"]
    assert policy["pass1_prompt_sha256"] == prompt_sha256(COUNTERFACTUAL_PROMPT_TEMPLATE)
    assert policy["selector_prompt_sha256"] == prompt_sha256(COUNTERFACTUAL_SECTION_SELECTOR_PROMPT)
    assert policy["n_alternatives"] == DEFAULT_COUNTERFACTUAL_ALTERNATIVES
    assert policy["k"] == 3 and policy["k_effective"] == "min(k, pool_size)" and policy["tau"] == 0.2
    strategy = build(ScriptedLM("", "", []))
    assert controller["prompt_sha256"] != FreeDirectionReflectionLM.controller_policy(strategy)["prompt_sha256"]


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


@pytest.mark.parametrize("stage", ["pass 1", "pass 2"])
def test_journaled_pass_failure_replays_the_same_drop_on_resume(tmp_path: Any, stage: str) -> None:
    """Record a failed pass at its journal slot so a resume replays the drop and the next job."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from gepa.lm import LM
    from gepa.response_journal import response_journal_scope
    from tests.test_three_role import TEMPLATES

    failing = PROMPT
    passing = TEMPLATES["system_prompt"].render({"Role": "guide", "Rules": "- be nice\n- be brief"})
    marker = "counterfactual analysis of the failures" if stage == "pass 1" else "## Counterfactual reflections"
    journal = tmp_path / "journal.sqlite3"
    live_calls = {"n": 0}

    def resp(content: str | None) -> Any:
        message = SimpleNamespace(content=content, reasoning_content="", tool_calls=[])
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], model="m", system_fingerprint="fp", usage=None)

    def run(replay: bool) -> list[Any]:
        def completion(**kwargs: Any) -> Any:
            live_calls["n"] += 1
            if replay:
                raise AssertionError("a resumed run must not call the model")
            messages = kwargs["messages"]
            text = str(messages)
            if len(messages) > 1:
                return resp("<finish>No edit.</finish>")
            if marker in text and "helper" in text:
                return resp(None)
            if "counterfactual analysis of the failures" in text:
                return resp(IDEAS)
            if "## Counterfactual reflections" in text:
                return resp(PICK_TAIL)
            return resp("<finish>No edit.</finish>")

        lm = LM("test/reflection", response_journal_path=str(journal), response_journal_namespace="opt")
        strategy = CounterfactualDirectionReflectionLM(
            lm,
            level=1,
            k=3,
            tau=0.2,
            rng=random.Random(0),
            proposal_policy="independent",
            base_lm_run_identity={"test_lm": "LM"},
        )
        with (
            patch("litellm.completion", side_effect=completion),
            patch("litellm.completion_cost", return_value=0.0),
            response_journal_scope("optimizer-iteration-1"),
        ):
            return [
                strategy.reflect({"sys": document}, SYS_REFLECTIVE_DATASET, ["sys"])[0]
                for document in (failing, passing)
            ]

    recorded = run(replay=False)
    assert live_calls["n"] > 0
    dropped, kept = recorded
    assert dropped.new_texts == {}
    [failure] = dropped.metadata["controller_failures"]
    assert f"Counterfactual {stage} failed" in failure["error"]
    assert kept.metadata["three_role_actions"][0]["action_choice"] == "t1.a3@Rules"

    live_calls["n"] = 0
    replayed = run(replay=True)
    assert live_calls["n"] == 0
    assert replayed[0].new_texts == {}
    assert replayed[0].metadata["controller_failures"] == dropped.metadata["controller_failures"]
    assert replayed[1].metadata["three_role_actions"] == kept.metadata["three_role_actions"]
