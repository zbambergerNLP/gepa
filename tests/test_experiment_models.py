"""Tests for shared benchmark model identities and request settings."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from examples.common.experiment_models import (
    DEEPSEEK_V4_1_FLASH_1214_MODEL,
    DEEPSEEK_V4_1_FLASH_1214_PRICE,
    DEEPSEEK_V4_1_FLASH_MODEL,
    DEEPSEEK_V4_1_FLASH_MODEL_INFO,
    DEEPSEEK_V4_1_FLASH_REVISION,
    DEFAULT_PROPOSER_MODEL,
    DEFAULT_SOLVER_MODEL,
    EXPERIMENT_MODELS,
    QWEN3_8_27B_MODEL,
    experiment_decoding,
    experiment_model_info,
    experiment_model_version,
    experiment_request_overrides,
    register_hosted_model_prices,
    validate_experiment_model_pair,
    validate_experiment_vllm_version,
)
from examples.common.model_settings import OPTIMIZER_ROLE, SOLVER_ROLE, resolve_benchmark_lm_kwargs
from examples.common.provider_retries import ProviderRequestError


def test_deepseek_profile_uses_the_pinned_local_identity() -> None:
    """Map the DeepSeek arm to its exact local checkpoint."""
    assert EXPERIMENT_MODELS == (QWEN3_8_27B_MODEL, DEEPSEEK_V4_1_FLASH_MODEL)
    assert DEEPSEEK_V4_1_FLASH_MODEL == "hosted_vllm/deepseek-ai/DeepSeek-V4.1-Flash"
    assert DEEPSEEK_V4_1_FLASH_MODEL_INFO == {
        "max_input_tokens": 262_144,
        "max_output_tokens": 16_384,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    assert experiment_model_version(DEEPSEEK_V4_1_FLASH_MODEL) == DEEPSEEK_V4_1_FLASH_REVISION


def test_deepseek_profile_uses_fixed_sampling_and_maximum_reasoning() -> None:
    """Keep the local run fixed on decoding and reasoning effort."""
    expected_decoding = {
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 16_384,
    }
    assert experiment_decoding(DEEPSEEK_V4_1_FLASH_MODEL) == expected_decoding
    assert experiment_request_overrides(DEEPSEEK_V4_1_FLASH_MODEL) == {
        "extra_body": {
            "chat_template_kwargs": {
                "reasoning_effort": 75,
                "thinking": True,
            },
        }
    }


@pytest.mark.parametrize("model", [QWEN3_8_27B_MODEL, DEEPSEEK_V4_1_FLASH_MODEL])
@pytest.mark.parametrize("agentic", [False, True])
def test_provider_sampling_depends_on_the_work_without_mutating_other_profiles(model: str, agentic: bool) -> None:
    """Keep Qwen fixed while applying DeepSeek's general and agentic recommendations."""
    decoding = experiment_decoding(model, agentic=agentic)
    assert decoding["top_p"] == 0.95
    assert decoding["temperature"] == 1.0
    decoding["top_p"] = 0.5
    assert experiment_decoding(model)["top_p"] == 0.95
    assert experiment_decoding(model, agentic=agentic)["top_p"] != 0.5


@pytest.mark.parametrize(
    ("model", "template_kwargs"),
    [
        (QWEN3_8_27B_MODEL, {"enable_thinking": True, "reasoning_effort": "medium"}),
        (DEEPSEEK_V4_1_FLASH_MODEL, {"thinking": True, "reasoning_effort": 75}),
    ],
)
def test_explicit_reasoning_uses_provider_template_fields_without_shared_mutation(
    model: str, template_kwargs: dict[str, object]
) -> None:
    """Pin thinking and effort while isolating every client and preserving legacy defaults."""
    expected = {"extra_body": {"chat_template_kwargs": template_kwargs}}
    request = experiment_request_overrides(model, explicit_reasoning=True)
    assert request == expected
    request["extra_body"]["chat_template_kwargs"]["reasoning_effort"] = "low"
    assert experiment_request_overrides(model, explicit_reasoning=True) == expected
    assert experiment_request_overrides(model) == ({} if model == QWEN3_8_27B_MODEL else expected)


@pytest.mark.parametrize("version", ["0.1.1.dev5+ge77daef89"])
def test_deepseek_accepts_supported_vllm_versions(version: str) -> None:
    """Accept only the reviewed commit wheel for the V4.1 checkpoint."""
    validate_experiment_vllm_version(DEEPSEEK_V4_1_FLASH_MODEL, version)


@pytest.mark.parametrize("version", ["0.17.0", "0.25.1", "0.29.1.dev1", "0.1.1.dev5+gwrong", "", "unknown"])
def test_deepseek_rejects_missing_or_old_vllm_versions(version: str) -> None:
    """Reject old Qwen-only environments before a DeepSeek GPU launch."""
    with pytest.raises(ValueError):
        validate_experiment_vllm_version(DEEPSEEK_V4_1_FLASH_MODEL, version)


@pytest.mark.parametrize(
    "model",
    [
        "hosted_vllm/zai-org/GLM-5.3-Flash",
        "deepseek/deepseek-v4.1-flash",
        "hosted_vllm/deepseek-ai/DeepSeek-V4-Flash-0731",
    ],
)
def test_removed_model_routes_cannot_start_or_resume_a_campaign(model: str) -> None:
    """Reject the removed GLM arm and the unpinned direct-provider alias."""
    with pytest.raises(ValueError, match="Unsupported experiment model"):
        validate_experiment_model_pair(model, model)


def test_deepseek_1214_is_a_separate_deepinfra_arm() -> None:
    """Add the 1214 checkpoint without changing the old DeepSeek arm or the shared defaults."""
    assert DEEPSEEK_V4_1_FLASH_1214_MODEL == "deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1214"
    # DeepInfra does not publish the revision it serves, so the run does not record one as fact.
    assert (
        experiment_model_version(DEEPSEEK_V4_1_FLASH_1214_MODEL) == "provider-managed; checkpoint revision unavailable"
    )
    assert experiment_model_version(DEEPSEEK_V4_1_FLASH_MODEL) == "dba1be0a40aa45a94ad051997016db3960a90277"
    assert experiment_decoding(DEEPSEEK_V4_1_FLASH_1214_MODEL) == experiment_decoding(DEEPSEEK_V4_1_FLASH_MODEL)
    for explicit in (False, True):
        # The same chat-template settings, plus the seed that LiteLLM's DeepInfra provider would drop.
        assert experiment_request_overrides(DEEPSEEK_V4_1_FLASH_1214_MODEL, explicit_reasoning=explicit) == {
            **experiment_request_overrides(DEEPSEEK_V4_1_FLASH_MODEL, explicit_reasoning=explicit),
            "allowed_openai_params": ["seed"],
        }
    validate_experiment_model_pair(DEEPSEEK_V4_1_FLASH_1214_MODEL, DEEPSEEK_V4_1_FLASH_1214_MODEL)
    with pytest.raises(ValueError, match="same model"):
        validate_experiment_model_pair(DEEPSEEK_V4_1_FLASH_1214_MODEL, DEEPSEEK_V4_1_FLASH_MODEL)
    # A hosted route has no local zero-cost metadata, and the local matrix stays two models.
    assert experiment_model_info(DEEPSEEK_V4_1_FLASH_1214_MODEL) is None
    assert DEEPSEEK_V4_1_FLASH_1214_MODEL not in EXPERIMENT_MODELS
    assert (DEFAULT_SOLVER_MODEL, DEFAULT_PROPOSER_MODEL) == (QWEN3_8_27B_MODEL, DEEPSEEK_V4_1_FLASH_MODEL)


def test_deepseek_1214_has_a_registered_deepinfra_price() -> None:
    """Give the hosted route a nonzero LiteLLM cost: $0.20/1M input, $0.03/1M cached, $0.60/1M output."""
    import litellm

    register_hosted_model_prices()
    prompt, completion = litellm.cost_per_token(
        model=DEEPSEEK_V4_1_FLASH_1214_MODEL, prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    assert prompt == pytest.approx(0.20)
    assert completion == pytest.approx(0.60)
    response = litellm.ModelResponse(
        model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}],
        usage={"prompt_tokens": 1_000, "completion_tokens": 1_000, "total_tokens": 2_000},
    )
    response._hidden_params = {"custom_llm_provider": "deepinfra", "model": DEEPSEEK_V4_1_FLASH_1214_MODEL}
    assert litellm.completion_cost(completion_response=response) == pytest.approx(0.0008)
    assert DEEPSEEK_V4_1_FLASH_1214_PRICE["cache_read_input_token_cost"] == pytest.approx(0.03e-6)


def test_deepseek_1214_request_carries_the_recorded_seed(monkeypatch) -> None:
    """Send the recorded seed: LiteLLM drops it for DeepInfra unless the request allows it."""
    import httpx

    from gepa.lm import LM

    kwargs = resolve_benchmark_lm_kwargs(DEEPSEEK_V4_1_FLASH_1214_MODEL, None, role=OPTIMIZER_ROLE)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "offline")
    sent = []

    def capture(self, request, *args, **kw):
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "offline"}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", capture)
    with pytest.raises(ProviderRequestError):
        LM(DEEPSEEK_V4_1_FLASH_1214_MODEL, **{**kwargs, "num_retries": 0})("hi")
    assert sent
    assert sent[0]["seed"] == kwargs["seed"] == 0


@pytest.mark.parametrize("role", [SOLVER_ROLE, OPTIMIZER_ROLE])
def test_deepseek_1214_records_only_fields_deepinfra_accepts(role: str) -> None:
    """Skip thinking_token_budget, which DeepInfra's chat API does not have; keep it for local vLLM."""
    kwargs = resolve_benchmark_lm_kwargs(DEEPSEEK_V4_1_FLASH_1214_MODEL, None, role=role)
    assert kwargs["extra_body"] == {"chat_template_kwargs": {"reasoning_effort": 75, "thinking": True}}
    assert kwargs["max_tokens"] == (65_536 if role == SOLVER_ROLE else 131_072)
    local = resolve_benchmark_lm_kwargs(DEEPSEEK_V4_1_FLASH_MODEL, None, role=role)
    assert local["extra_body"]["thinking_token_budget"] == (32_768 if role == SOLVER_ROLE else 98_304)


@pytest.mark.parametrize("version", ["0.1.1.dev5+ge77daef89", "0.17.0", "0.29.1"])
def test_vllm_version_check_rejects_a_hosted_model(version: str) -> None:
    """Apply no local vLLM rule to the DeepInfra route."""
    with pytest.raises(ValueError, match="not served by local vLLM"):
        validate_experiment_vllm_version(DEEPSEEK_V4_1_FLASH_1214_MODEL, version)
    validate_experiment_vllm_version(QWEN3_8_27B_MODEL, "0.17.0")
