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
    assert proposal.metadata["counterfactual_fallback"] == "no_ideas"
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


class BatchDispatchLM(DispatchLM):
    """Adds a batch transport; listed prompts fail on the per-prompt path."""

    def __init__(self, fail_markers=(), **kwargs):
        super().__init__(**kwargs)
        self.fail_markers = fail_markers
        self.batches = []

    def __call__(self, prompt):
        text = prompt if isinstance(prompt, str) else json.dumps(prompt)
        if any(marker in text for marker in self.fail_markers):
            raise RuntimeError("transport failed")
        return super().__call__(prompt)

    def batch_complete(self, prompts):
        self.batches.append(len(prompts))
        if self.fail_markers:
            raise RuntimeError("batch failed")
        return [self(prompt) for prompt in prompts]


def _two_jobs():
    first = _job()
    second = ({"sys": "OLD2"}, {"sys": [{"Inputs": "q2", "Generated Outputs": "a2", "Feedback": "FAILJOB2"}]}, ["sys"])
    return [first, second]


def test_reflect_many_batches_each_pass_across_jobs():
    lm = BatchDispatchLM()
    reflector = CounterfactualReflectionLM(lm, rng=random.Random(0))
    results = reflector.reflect_many(_two_jobs())

    assert lm.batches == [2, 2]
    assert [proposal.new_texts for proposal, _ in results] == [{"sys": "NEW INSTRUCTION"}] * 2
    assert all(proposal.metadata["counterfactual_choice"] for proposal, _ in results)


def test_failed_counterfactual_call_drops_only_that_proposal():
    lm = BatchDispatchLM(fail_markers=("FAILJOB2",))
    reflector = CounterfactualReflectionLM(lm, rng=random.Random(0))
    (first, _), (second, _) = reflector.reflect_many(_two_jobs())

    assert first.new_texts == {"sys": "NEW INSTRUCTION"}
    assert second.new_texts == {}
    assert second.metadata["counterfactual_error"] is True
    assert "counterfactual_fallback" not in second.metadata
    assert "FAILJOB2" in second.metadata["counterfactual_prompt"]
    json.dumps(second.metadata)


def test_single_idea_pool_skips_selector_call():
    one_idea = (
        "<trace><decisive_step>Step 1</decisive_step><alternative><action>ask</action>"
        "<reflection>Ask first.</reflection></alternative></trace>"
    )
    lm = DispatchLM(cf_output=one_idea)
    proposal, _ = CounterfactualReflectionLM(lm, rng=random.Random(0)).reflect(*_job())

    assert len(lm.prompts) == 2
    assert proposal.metadata["counterfactual_choice"] == "t1.a1"
    assert proposal.metadata["counterfactual_selector"]["single_idea_pool"] is True


def test_pool_larger_than_k_scores_only_k_candidates():
    lm = DispatchLM()
    proposal, _ = CounterfactualReflectionLM(lm, k=2, rng=random.Random(0)).reflect(*_job())

    record = proposal.metadata["counterfactual_selector"]
    assert record["k"] == 2
    assert "Score 2 candidate reflections" in lm.prompts[1]
    assert proposal.metadata["counterfactual_choice"] in {"t1.a1", "t1.a2", "t2.a1"}


def test_multimodal_prompt_gets_direction_without_changing_counterfactual_prompt():
    from gepa.image import Image

    candidate, dataset, components = _job()
    dataset = {"sys": [{**dataset["sys"][0], "Screenshot": Image(url="https://example.com/a.png")}]}
    lm = DispatchLM()
    proposal, _ = CounterfactualReflectionLM(lm, rng=random.Random(0)).reflect(candidate, dataset, components)

    assert proposal.new_texts == {"sys": "NEW INSTRUCTION"}
    assert lm.prompts[0].startswith("[")  # recorded as JSON, so the request was a message list
    assert "## Direction for this edit" not in lm.prompts[0]
    assert "## Direction for this edit" in lm.prompts[2]
    assert "## Direction for this edit" not in proposal.metadata["counterfactual_prompt"]
    json.dumps(proposal.metadata)


def test_retry_state_restore_replays_the_same_choice():
    reflector = CounterfactualReflectionLM(DispatchLM(), rng=random.Random(3))
    state = reflector.get_batch_retry_state()
    first = reflector.reflect(*_job())[0]
    reflector.set_batch_retry_state(state)
    again = reflector.reflect(*_job())[0]

    assert again.metadata["counterfactual_selector"] == first.metadata["counterfactual_selector"]


def test_selector_error_drops_the_job_instead_of_raising():
    class BrokenSelectorLM(DispatchLM):
        def __call__(self, prompt):
            if "## Counterfactual reflections" in prompt:
                raise RuntimeError("selector transport failed")
            return super().__call__(prompt)

    proposal, _ = CounterfactualReflectionLM(BrokenSelectorLM(), rng=random.Random(0)).reflect(*_job())

    assert proposal.new_texts == {}
    assert proposal.metadata["counterfactual_selector_error"] == "RuntimeError: selector transport failed"
    assert proposal.metadata["proposal_drop_reason"] == "counterfactual_selector_error"


def test_bind_hooks_fill_only_missing_settings():
    logged = []

    class Logger:
        def log(self, message):
            logged.append(message)

    reflector = CounterfactualReflectionLM(DispatchLM(cf_output="none"))
    reflector.bind_logger(Logger())
    reflector.bind_reflection_prompt_template("Edit <curr_param> using <side_info>. CUSTOM")
    reflector.reflect(*_job())
    assert any("no alternatives" in message for message in logged)
    assert "CUSTOM" in reflector.lm.prompts[-1]

    preset = CounterfactualReflectionLM(DispatchLM(), reflection_prompt_template="KEEP <curr_param> <side_info>")
    preset.bind_reflection_prompt_template("OTHER <curr_param> <side_info>")
    assert preset.reflection_prompt_template == "KEEP <curr_param> <side_info>"


def test_policy_contract_hashes_prompt_text():
    from gepa.proposer.reflective_mutation import counterfactual

    before = counterfactual_policy_contract()["prompts_sha256"]
    original = counterfactual.EDIT_DIRECTION_SUFFIX
    counterfactual.EDIT_DIRECTION_SUFFIX = original + " changed"
    try:
        assert counterfactual_policy_contract()["prompts_sha256"] != before
    finally:
        counterfactual.EDIT_DIRECTION_SUFFIX = original


def test_selector_failure_in_journaled_batch_drops_only_that_job(tmp_path):
    """A selector error must not make the caller retry per task against the journal."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from gepa.lm import LM
    from gepa.response_journal import response_journal_scope
    from tests.test_reflection_lm import _make_proposer, _reflective_dataset

    cf = (
        "<trace><decisive_step>s</decisive_step>"
        "<alternative><action>a</action><reflection>r1</reflection></alternative>"
        "<alternative><action>b</action><reflection>r2</reflection></alternative></trace>"
    )
    sel = (
        "<candidate><action>t1.a1</action><probability>0.7</probability></candidate>"
        "<candidate><action>t1.a2</action><probability>0.3</probability></candidate>"
    )

    def resp(content):
        message = SimpleNamespace(content=content, reasoning_content="", tool_calls=[])
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], model="m", system_fingerprint="fp", usage=None)

    live_calls = {"n": 0}

    def run(fail_second_selector, fail_first_edit=False, replay=False):
        selector_calls = {"n": 0}
        edit_calls = {"n": 0}

        def completion(**kwargs):
            live_calls["n"] += 1
            if replay:
                raise AssertionError("a resumed run must not call the model")
            text = str(kwargs.get("messages"))
            if "## Direction for this edit" in text:
                edit_calls["n"] += 1
                return resp(None if fail_first_edit and edit_calls["n"] == 1 else "```\nNEW\n```")
            if "## Counterfactual reflections" in text:
                selector_calls["n"] += 1
                return resp(None if fail_second_selector and selector_calls["n"] == 2 else sel)
            if "counterfactual analysis of the failures" in text:
                return resp(cf)
            return resp("```\nNEW\n```")

        def batch_completion(**kwargs):
            if replay:
                raise AssertionError("a resumed run must not call the model")
            return [completion(messages=messages) for messages in kwargs["messages"]]

        journal = tmp_path / f"journal-{fail_second_selector}-{fail_first_edit}.sqlite3"
        lm = LM("test/reflection", response_journal_path=str(journal), response_journal_namespace="opt")
        proposer = _make_proposer(reflection_strategy=CounterfactualReflectionLM(lm, rng=random.Random(0)))
        jobs = [
            ({"c": "left"}, _reflective_dataset(["c"]), ["c"]),
            ({"c": "right"}, _reflective_dataset(["c"]), ["c"]),
        ]
        with (
            patch("litellm.completion", side_effect=completion),
            patch("litellm.batch_completion", side_effect=batch_completion),
            patch("litellm.completion_cost", return_value=0.0),
            response_journal_scope("optimizer-iteration-1"),
        ):
            return proposer._propose_texts_batch_safe(jobs)

    first, second = run(fail_second_selector=True)
    assert first[0] == {"c": "NEW"}
    assert second[0] == {}
    assert second[3]["proposal_drop_reason"] == "counterfactual_selector_error"
    assert "counterfactual_selector_error" in second[3]
    assert all(out[0] == {"c": "NEW"} for out in run(fail_second_selector=False))

    # The only edit left in the batch fails too: both jobs drop, and the run does not crash.
    first, second = run(fail_second_selector=True, fail_first_edit=True)
    assert first[0] == {} and first[3]["proposal_drop_reason"] == "edit_error"
    assert second[3]["proposal_drop_reason"] == "counterfactual_selector_error"

    # Resuming an iteration on the same journal replays the drops without a model call.
    for fail_first_edit in (False, True):
        recorded = run(fail_second_selector=True, fail_first_edit=fail_first_edit)
        live_calls["n"] = 0
        replayed = run(fail_second_selector=True, fail_first_edit=fail_first_edit, replay=True)
        assert live_calls["n"] == 0
        assert [out[:3] for out in replayed] == [out[:3] for out in recorded]
        assert [out[3].get("proposal_drop_reason") for out in replayed] == [
            out[3].get("proposal_drop_reason") for out in recorded
        ]
        assert [out[3].get("counterfactual_selector_error") for out in replayed] == [
            out[3].get("counterfactual_selector_error") for out in recorded
        ]


def test_single_job_counterfactual_failure_drops_with_reason():
    class BrokenCounterfactualLM(DispatchLM):
        def __call__(self, prompt):
            if "counterfactual analysis of the failures" in prompt:
                raise RuntimeError("cf transport failed")
            return super().__call__(prompt)

    lm = BrokenCounterfactualLM()
    proposal, _ = CounterfactualReflectionLM(lm, rng=random.Random(0)).reflect(*_job())

    assert proposal.new_texts == {}
    assert proposal.metadata["proposal_drop_reason"] == "counterfactual_error"
    assert len(lm.prompts) == 0


def test_selector_record_keeps_raw_output_and_edit_failure_sets_drop_reason():
    lm = DispatchLM()
    proposal, _ = CounterfactualReflectionLM(lm, rng=random.Random(0)).reflect(*_job())
    assert proposal.metadata["counterfactual_selector"]["raw_outputs"] == [SELECTOR_OUTPUT]

    class EditFailsForJob2(BatchDispatchLM):
        def __call__(self, prompt):
            text = prompt if isinstance(prompt, str) else json.dumps(prompt)
            if "FAILJOB2" in text and "## Direction for this edit" in text:
                raise RuntimeError("edit transport failed")
            return DispatchLM.__call__(self, prompt)

        def batch_complete(self, prompts):
            if any("## Direction for this edit" in p for p in prompts):
                raise RuntimeError("batch failed")
            return [self(p) for p in prompts]

    reflector = CounterfactualReflectionLM(EditFailsForJob2(), rng=random.Random(0))
    (kept, _), (dropped, _) = reflector.reflect_many(_two_jobs())
    assert kept.new_texts == {"sys": "NEW INSTRUCTION"}
    assert dropped.new_texts == {}
    assert dropped.metadata["proposal_drop_reason"] == "edit_error"


def test_dropped_counterfactual_proposal_still_reaches_callbacks():
    from unittest.mock import MagicMock

    from tests.test_reflection_lm import _make_propose_harness, _make_state

    class BrokenSelectorLM(DispatchLM):
        def __call__(self, prompt):
            if "## Counterfactual reflections" in prompt:
                raise RuntimeError("selector transport failed")
            return super().__call__(prompt)

    events = []
    recorder = MagicMock()
    recorder.on_proposal_end.side_effect = events.append
    reflector = CounterfactualReflectionLM(BrokenSelectorLM(), rng=random.Random(0))
    proposer, _adapter = _make_propose_harness(reflector)
    proposer.callbacks = [recorder]
    state = _make_state()

    assert proposer.propose(state) == []
    assert len(events) == 1
    assert events[0]["metadata"]["proposal_drop_reason"] == "counterfactual_selector_error"
    assert events[0]["metadata"]["counterfactual_pool"]
    assert list(state.revision_history_by_candidate[0]) == []


@pytest.mark.parametrize("tau", [0.0, -0.1, 1.5])
def test_tau_outside_unit_interval_is_rejected(tau):
    with pytest.raises(ValueError, match="tau"):
        CounterfactualReflectionLM(DispatchLM(), tau=tau)


def test_direction_is_added_as_a_user_message_when_the_prompt_has_none():
    prompt, messages = CounterfactualReflectionLM._append_direction([{"role": "system", "content": "S"}], "DIR")
    assert prompt[-1] == {"role": "user", "content": "DIR"}
    assert messages == prompt


def _run_journaled_batch(path, policy, live_log, wrap=None):
    """Run 2 counterfactual jobs on a real journaled LM; ``policy(kind, job, attempt)`` gives each reply."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from gepa.lm import LM
    from gepa.response_journal import response_journal_scope
    from tests.test_reflection_lm import _make_proposer, _reflective_dataset

    counts: dict = {}

    def completion(**kwargs):
        text = str(kwargs.get("messages"))
        if "## Direction for this edit" in text:
            kind = "edit"
        elif "## Counterfactual reflections" in text:
            kind = "sel"
        elif "counterfactual analysis of the failures" in text:
            kind = "cf"
        else:
            kind = "plain"
        job = "left" if "left" in text else "right"
        counts[(kind, job)] = counts.get((kind, job), 0) + 1
        live_log.append((kind, job))
        message = SimpleNamespace(content=policy(kind, job, counts[(kind, job)]), reasoning_content="", tool_calls=[])
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], model="m", system_fingerprint="fp", usage=None)

    def batch_completion(**kwargs):
        return [completion(messages=messages) for messages in kwargs["messages"]]

    lm = LM("test/reflection", response_journal_path=str(path), response_journal_namespace="opt")
    strategy = CounterfactualReflectionLM(wrap(lm) if wrap else lm, rng=random.Random(0))
    proposer = _make_proposer(reflection_strategy=strategy)
    jobs = [({"c": side}, _reflective_dataset(["c"]), ["c"]) for side in ("left", "right")]
    with (
        patch("litellm.completion", side_effect=completion),
        patch("litellm.batch_completion", side_effect=batch_completion),
        patch("litellm.completion_cost", return_value=0.0),
        response_journal_scope("optimizer-iteration-1"),
    ):
        return proposer._propose_texts_batch_safe(jobs)


def _journal_reply(kind, job, attempt):
    cf = (
        "<trace><decisive_step>s</decisive_step>"
        "<alternative><action>a</action><reflection>r1</reflection></alternative>"
        "<alternative><action>b</action><reflection>r2</reflection></alternative></trace>"
    )
    sel = (
        "<candidate><action>t1.a1</action><probability>0.7</probability></candidate>"
        "<candidate><action>t1.a2</action><probability>0.3</probability></candidate>"
    )
    return {"cf": cf, "sel": sel}.get(kind, "```\nNEW\n```")


def _no_live_call(kind, job, attempt):
    raise AssertionError("a resumed run must not call the model")


@pytest.mark.parametrize("wrapped", [False, True])
def test_resume_replays_a_failed_slot_of_a_batch_without_a_model_call(tmp_path, wrapped):
    """A resumed batch with a recorded failure falls back per prompt and replays the drop."""
    from gepa.lm import TrackingLM

    def fail_right_counterfactual(kind, job, attempt):
        return None if kind == "cf" and job == "right" else _journal_reply(kind, job, attempt)

    wrap = TrackingLM if wrapped else None
    journal = tmp_path / "journal.sqlite3"
    first = _run_journaled_batch(journal, fail_right_counterfactual, [], wrap)
    assert first[0][0] == {"c": "NEW"}
    assert first[1][3]["proposal_drop_reason"] == "counterfactual_error"

    live: list = []
    resumed = _run_journaled_batch(journal, _no_live_call, live, wrap)
    assert live == []
    assert [out[:3] for out in resumed] == [out[:3] for out in first]
    assert [out[3].get("proposal_drop_reason") for out in resumed] == [None, "counterfactual_error"]


def test_strategy_lm_wrapper_can_be_copied():
    import copy

    from gepa.proposer.reflective_mutation.counterfactual import _FailureJournaledLM

    wrapper = _FailureJournaledLM(lambda prompt: "x")
    assert copy.copy(wrapper)("p") == "x"


def test_custom_template_direction_does_not_ask_for_an_instruction():
    lm = DispatchLM()
    template = {"sys": "LIST FORMAT\n<curr_param>\n<side_info>\nWrite one name per line within ``` blocks."}
    reflector = CounterfactualReflectionLM(
        lm, n_alternatives=2, rng=random.Random(0), reflection_prompt_template=template
    )
    reflector.reflect(*_job())

    edit_prompt = lm.prompts[2]
    assert edit_prompt.startswith("LIST FORMAT")
    assert "## Direction for this edit" in edit_prompt
    assert "Write the new instruction" not in edit_prompt
    assert "Use the output format that the task above asks for" in edit_prompt


def test_default_template_direction_still_asks_for_an_instruction():
    lm = DispatchLM()
    reflector = CounterfactualReflectionLM(lm, n_alternatives=2, rng=random.Random(0))
    reflector.reflect(*_job())

    assert "Write the new instruction so that it applies this lesson" in lm.prompts[2]


def test_policy_contract_records_custom_direction_only_with_templates():
    default = counterfactual_policy_contract()
    custom = counterfactual_policy_contract(custom_templates=True)

    assert "custom_direction_sha256" not in default
    assert custom["prompts_sha256"] == default["prompts_sha256"]
    assert len(custom["custom_direction_sha256"]) == 64
