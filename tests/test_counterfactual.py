import json
import random

import pytest

from gepa.proposer.reflective_mutation.counterfactual import (
    CounterfactualIdeaSelector,
    CounterfactualReflectionLM,
    counterfactual_policy_contract,
    parse_counterfactual_ideas,
)

CF_OUTPUT = """<response>
<trace example="1">
<decisive_step>Step 3: searched for the wrong entity</decisive_step>
<alternative><action>search the bridge entity first</action><reflection>Resolve bridge entities first.</reflection></alternative>
<alternative><action>re-read the question</action><reflection>Restate the question before searching.</reflection></alternative>
</trace>
<trace example="2">
<decisive_step>Final answer: gave a full sentence</decisive_step>
<alternative><action>answer with a short span</action><reflection>Answer with the shortest exact span.</reflection></alternative>
<alternative><action>missing reflection</action></alternative>
</trace>
</response>"""

SELECTOR_OUTPUT = """<response>
<candidate><action>t1.a1</action><reasoning>obvious</reasoning><probability>0.7</probability></candidate>
<candidate><action>t1.a2</action><reasoning>rare</reasoning><probability>0.1</probability></candidate>
<candidate><action>t2.a1</action><reasoning>mid</reasoning><probability>0.2</probability></candidate>
</response>"""


class DispatchLM:
    """Answers each pass by prompt shape and records every prompt."""

    def __init__(self, cf_output=CF_OUTPUT, selector_output=SELECTOR_OUTPUT):
        self.cf_output = cf_output
        self.selector_output = selector_output
        self.prompts = []

    def __call__(self, prompt):
        text = prompt if isinstance(prompt, str) else json.dumps(prompt)
        self.prompts.append(text)
        if "counterfactual analysis of the failures" in text:
            return self.cf_output
        if "## Counterfactual reflections" in text:
            return self.selector_output
        return "```\nNEW INSTRUCTION\n```"


def _job():
    dataset = {"sys": [{"Inputs": "q1", "Generated Outputs": "a1", "Feedback": "wrong entity"}]}
    return ({"sys": "OLD", "other": "KEEP"}, dataset, ["sys"])


def test_parse_skips_incomplete_alternatives():
    ideas = parse_counterfactual_ideas(CF_OUTPUT)
    assert [idea.menu_id for idea in ideas] == ["t1.a1", "t1.a2", "t2.a1"]
    assert ideas[2].decisive_step == "Final answer: gave a full sentence"
    assert ideas[0].reflection == "Resolve bridge entities first."


def test_parse_returns_empty_for_unstructured_output():
    assert parse_counterfactual_ideas("no xml here") == []


def test_reflect_samples_tail_idea_and_appends_direction():
    lm = DispatchLM()
    reflector = CounterfactualReflectionLM(lm, n_alternatives=2, rng=random.Random(0))
    proposal, _ = reflector.reflect(*_job())

    assert proposal.new_texts == {"sys": "NEW INSTRUCTION"}
    assert len(lm.prompts) == 3
    assert "List 2 different actions" in lm.prompts[0]
    meta = proposal.metadata
    # k_effective = 3 so tau = 1/3; t1.a1 (0.7) is excluded from the tail.
    assert meta["counterfactual_choice"] in {"t1.a2", "t2.a1"}
    assert meta["counterfactual_selector"]["k"] == 3
    assert meta["action"] == "counterfactual"
    assert len(meta["counterfactual_pool"]) == 3
    chosen = next(i for i in meta["counterfactual_pool"] if i["id"] == meta["counterfactual_choice"])
    assert "## Direction for this edit" in lm.prompts[2]
    assert chosen["reflection"] in lm.prompts[2]
    assert proposal.prompts["sys"] == lm.prompts[2]
    json.dumps(meta)


def test_reflect_falls_back_without_direction_when_no_ideas():
    lm = DispatchLM(cf_output="nothing parsable")
    reflector = CounterfactualReflectionLM(lm, rng=random.Random(0))
    proposal, _ = reflector.reflect(*_job())

    assert proposal.new_texts == {"sys": "NEW INSTRUCTION"}
    assert len(lm.prompts) == 2
    assert "## Direction for this edit" not in lm.prompts[1]
    assert proposal.metadata["counterfactual_fallback"] is True
    assert "counterfactual_choice" not in proposal.metadata


def test_reflect_many_requires_one_component():
    candidate, dataset, _ = _job()
    reflector = CounterfactualReflectionLM(DispatchLM())
    with pytest.raises(ValueError, match="exactly one component"):
        reflector.reflect_many([(candidate, dataset, ["sys", "other"])])


def test_reflect_many_skips_component_without_rows():
    lm = DispatchLM()
    reflector = CounterfactualReflectionLM(lm)
    ((proposal, _),) = reflector.reflect_many([({"sys": "OLD"}, {"sys": []}, ["sys"])])
    assert proposal.new_texts == {}
    assert lm.prompts == []


def test_selection_is_seeded():
    choices = []
    for _ in range(2):
        reflector = CounterfactualReflectionLM(DispatchLM(), rng=random.Random(7))
        proposal, _ = reflector.reflect(*_job())
        choices.append(proposal.metadata["counterfactual_choice"])
    assert choices[0] == choices[1]


def test_selector_uses_counterfactual_prompt():
    assert "## Counterfactual reflections" in CounterfactualIdeaSelector.prompt_template


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        CounterfactualReflectionLM(DispatchLM(), n_alternatives=0)
    with pytest.raises(ValueError):
        CounterfactualReflectionLM(DispatchLM(), k=0)


def test_policy_contract_is_json():
    contract = counterfactual_policy_contract()
    assert contract["branch_point"] == "decisive_agent_step"
    json.dumps(contract)
