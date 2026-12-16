"""Model identities and request settings for the paired benchmark runs."""

from copy import deepcopy

from packaging.version import Version

from gepa.lm_constants import PROVIDER_SDK_RETRIES

EXPERIMENT_CONTEXT_TOKENS = 262_144
EXPERIMENT_MAX_OUTPUT_TOKENS = 16_384
EXPERIMENT_TEMPERATURE = 1.0
EXPERIMENT_TOP_P = 0.95

QWEN3_8_27B_PROFILE = "qwen3.8-27b"
DEEPSEEK_V4_1_FLASH_PROFILE = "deepseek-v4.1-flash"
QWEN_MIN_VLLM_VERSION = "0.17.0"
DEEPSEEK_VLLM_VERSION = "0.1.1.dev5+ge77daef89"
QWEN_TOP_K = 20
QWEN_REASONING_EFFORT = "medium"
DEEPSEEK_REASONING_EFFORT = 75

QWEN3_8_27B_REPO = "Qwen/Qwen3.8-27B"
QWEN3_8_27B_MODEL = f"hosted_vllm/{QWEN3_8_27B_REPO}"
QWEN3_8_27B_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
QWEN3_8_27B_MODEL_INFO = {
    "max_input_tokens": EXPERIMENT_CONTEXT_TOKENS,
    "max_output_tokens": EXPERIMENT_MAX_OUTPUT_TOKENS,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
}
DEEPSEEK_V4_1_FLASH_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
DEEPSEEK_V4_1_FLASH_MODEL = f"hosted_vllm/{DEEPSEEK_V4_1_FLASH_REPO}"
DEEPSEEK_V4_1_FLASH_REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
DEEPSEEK_V4_1_FLASH_MODEL_INFO = {
    "max_input_tokens": EXPERIMENT_CONTEXT_TOKENS,
    "max_output_tokens": EXPERIMENT_MAX_OUTPUT_TOKENS,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
}
# The 1214 checkpoint is served by DeepInfra. Any benchmark accepts it as a homogeneous hosted arm,
# but only SkillsBench uses it by default. It is not in EXPERIMENT_MODELS, so the local vLLM
# benchmarks keep their two-model matrix.
DEEPSEEK_V4_1_FLASH_1214_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEEPSEEK_V4_1_FLASH_1214_MODEL = f"deepinfra/{DEEPSEEK_V4_1_FLASH_1214_REPO}"
# DeepInfra serves its own (fp8) copy and does not publish a checkpoint revision, so runs record the
# route as provider-managed. The Hugging Face head at integration time was 1589ebaad349c28fa53ee02584ff0b48c1728522.
# LiteLLM has no price for this route, so its cost would read as 0.0. DeepInfra
# price: $0.20 per 1M input, $0.03 per 1M cached input and $0.60 per 1M output tokens.
DEEPSEEK_V4_1_FLASH_1214_PRICE = {
    "input_cost_per_token": 0.20 / 1_000_000,
    "cache_read_input_token_cost": 0.03 / 1_000_000,
    "output_cost_per_token": 0.60 / 1_000_000,
}
EXPERIMENT_MODELS = (QWEN3_8_27B_MODEL, DEEPSEEK_V4_1_FLASH_MODEL)
DEFAULT_SOLVER_MODEL = QWEN3_8_27B_MODEL
DEFAULT_PROPOSER_MODEL = DEEPSEEK_V4_1_FLASH_MODEL
EXPERIMENT_NUM_RETRIES = PROVIDER_SDK_RETRIES

_EXPERIMENT_MODEL_VERSIONS = {
    QWEN3_8_27B_MODEL: QWEN3_8_27B_REVISION,
    DEEPSEEK_V4_1_FLASH_MODEL: DEEPSEEK_V4_1_FLASH_REVISION,
}

# These settings follow each checkpoint's published generation configuration;
# the lower output limit is the fixed experiment contract for both model arms.
# Sources: https://huggingface.co/Qwen/Qwen3.8-27B
#          https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
#          https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
_EXPERIMENT_DECODING = {
    QWEN3_8_27B_MODEL: {
        "temperature": EXPERIMENT_TEMPERATURE,
        "top_p": EXPERIMENT_TOP_P,
        "top_k": QWEN_TOP_K,
        "max_tokens": EXPERIMENT_MAX_OUTPUT_TOKENS,
    },
    DEEPSEEK_V4_1_FLASH_MODEL: {
        "temperature": EXPERIMENT_TEMPERATURE,
        "top_p": EXPERIMENT_TOP_P,
        "max_tokens": EXPERIMENT_MAX_OUTPUT_TOKENS,
    },
    DEEPSEEK_V4_1_FLASH_1214_MODEL: {
        "temperature": EXPERIMENT_TEMPERATURE,
        "top_p": EXPERIMENT_TOP_P,
        "max_tokens": EXPERIMENT_MAX_OUTPUT_TOKENS,
    },
}

_EXPERIMENT_REQUEST_OVERRIDES: dict[str, dict[str, object]] = {
    QWEN3_8_27B_MODEL: {
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": QWEN_REASONING_EFFORT,
            },
        }
    },
    DEEPSEEK_V4_1_FLASH_MODEL: {
        "extra_body": {
            "chat_template_kwargs": {
                "reasoning_effort": DEEPSEEK_REASONING_EFFORT,
                "thinking": True,
            },
        }
    },
    DEEPSEEK_V4_1_FLASH_1214_MODEL: {
        "extra_body": {
            "chat_template_kwargs": {
                "reasoning_effort": DEEPSEEK_REASONING_EFFORT,
                "thinking": True,
            },
        },
        # LiteLLM's DeepInfra provider drops `seed` under drop_params. Allow it so the recorded seed is sent.
        "allowed_openai_params": ["seed"],
    },
}


def register_hosted_model_prices() -> None:
    """Give LiteLLM the DeepInfra price of the 1214 route so its cost is not 0.0."""
    import litellm

    litellm.register_model(
        {
            DEEPSEEK_V4_1_FLASH_1214_MODEL: {
                **DEEPSEEK_V4_1_FLASH_1214_PRICE,
                "litellm_provider": "deepinfra",
                "mode": "chat",
            }
        }
    )


def experiment_decoding(model: str, *, agentic: bool = True) -> dict[str, int | float | str]:
    """Return provider decoding settings for the model and kind of work.

    Qwen3.8-27B and DeepSeek-V4.1-Flash use their published thinking-mode sampling
    parameters. DeepSeek reasoning effort is carried separately in its request
    override so the local serving runtime applies it through the checkpoint's
    template.

    Args:
        model: Exact LiteLLM model identifier used by a benchmark run.
        agentic: Whether the role iteratively uses tools. Retained for caller
            compatibility; the current V4.1 instruct and agent evaluations use
            top-p 0.95, so both role classes now use the same sampling setting.

    Returns:
        Independent decoding-parameter mapping for the requested model.

    Raises:
        ValueError: The model is not a supported experiment runtime.
    """
    try:
        decoding = dict(_EXPERIMENT_DECODING[model])
    except KeyError as exc:
        supported = ", ".join(_EXPERIMENT_DECODING)
        raise ValueError(f"Unsupported experiment model {model!r}; expected one of: {supported}") from exc
    return decoding


def experiment_model_version(model: str) -> str:
    """Return the exact checkpoint revision for one model.

    Args:
        model: Canonical experiment model identifier.

    Returns:
        Exact Hugging Face revision for the local checkpoint.

    Raises:
        ValueError: The model is not part of the experiment matrix.
    """
    if model.startswith(("openrouter/", "deepinfra/")):
        return "provider-managed; checkpoint revision unavailable"
    if model not in _EXPERIMENT_MODEL_VERSIONS:
        supported = ", ".join(_EXPERIMENT_MODEL_VERSIONS)
        raise ValueError(f"Unsupported experiment model {model!r}; expected one of: {supported}")
    version = _EXPERIMENT_MODEL_VERSIONS[model]
    return version


def experiment_request_overrides(model: str, *, explicit_reasoning: bool = False) -> dict[str, object]:
    """Return provider-specific request fields for one runtime model.

    The reviewed HotPotQA and Terminal-Bench profiles explicitly enable thinking
    with Qwen medium or DeepSeek 75 through the checkpoint's chat-template
    arguments. DeepSeek maps requested medium to high (75). A deep copy isolates
    settings across clients.

    Args:
        model: Exact LiteLLM model identifier used by a benchmark run.
        explicit_reasoning: Pin Qwen's thinking mode and effort instead of
            relying on its defaults. The default preserves unreviewed callers;
            DeepSeek already requests thinking and effort 75 explicitly.

    Returns:
        Independent provider-request mapping, or an empty mapping when the
        selected runtime does not need a transport override.

    Raises:
        ValueError: The model is not a supported experiment runtime.
    """
    if model not in _EXPERIMENT_DECODING:
        supported = ", ".join(_EXPERIMENT_DECODING)
        raise ValueError(f"Unsupported experiment model {model!r}; expected one of: {supported}")
    if model == QWEN3_8_27B_MODEL and not explicit_reasoning:
        return {}
    return deepcopy(_EXPERIMENT_REQUEST_OVERRIDES.get(model, {}))


def validate_experiment_model_pair(student_model: str, proposer_model: str) -> None:
    """Require a homogeneous student/proposer experiment profile.

    Args:
        student_model: Model that executes the benchmark program.
        proposer_model: Model that reflects on traces and proposes revisions.

    Raises:
        ValueError: The roles use different models or an unrecognized model.
    """
    if student_model != proposer_model:
        raise ValueError(
            "Benchmark runs require the same model for the student and proposer within each arm; "
            f"received student={student_model!r} and proposer={proposer_model!r}."
        )
    if student_model not in _EXPERIMENT_DECODING:
        supported = ", ".join(_EXPERIMENT_DECODING)
        raise ValueError(f"Unsupported experiment model {student_model!r}; expected one of: {supported}")


def validate_experiment_vllm_version(model: str, version: str) -> None:
    """Reject serving versions that predate the selected checkpoint's support.

    Args:
        model: Canonical local experiment model identifier.
        version: Installed vLLM package version, including a possible dev suffix.

    Raises:
        ValueError: The model or installed serving version is unsupported.
    """
    validate_experiment_model_pair(model, model)
    if model not in EXPERIMENT_MODELS:
        raise ValueError(f"{model} is not served by local vLLM; expected one of: {', '.join(EXPERIMENT_MODELS)}")
    if model == DEEPSEEK_V4_1_FLASH_MODEL:
        expected = DEEPSEEK_VLLM_VERSION
        if Version(version) != Version(expected):
            raise ValueError(f"{model} requires the pinned vLLM build {expected}; found {version}.")
        return
    minimum = QWEN_MIN_VLLM_VERSION
    if Version(version) < Version(minimum):
        raise ValueError(f"{model} requires vLLM>={minimum}; found {version}.")


def experiment_model_info(model: str) -> dict[str, int | float] | None:
    """Return explicit context and cost metadata for a local served model.

    Args:
        model: Canonical or hosted experiment model identifier.

    Returns:
        Local server metadata, or None for a hosted route with its own catalog.
    """
    if model == QWEN3_8_27B_MODEL:
        return dict(QWEN3_8_27B_MODEL_INFO)
    if model == DEEPSEEK_V4_1_FLASH_MODEL:
        return dict(DEEPSEEK_V4_1_FLASH_MODEL_INFO)
    return None
