"""Model-spec helpers: provider detection, temperature, API routing."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Union

from pydantic_ai.models import Model

from oc_extract.constants import (
    ANTHROPIC_ADAPTIVE_ONLY_PREFIXES,
    ANTHROPIC_EXTRACT_TEMPERATURE,
    ANTHROPIC_XHIGH_EFFORT_PREFIXES,
    EXTRACT_DEFAULT_TEMPERATURE,
    OPENAI_RESPONSES_ONLY_PREFIXES,
)

logger = logging.getLogger(__name__)

ModelSpec = Union[str, Model]

_OPENAI_PREFIX = "openai:"
_OPENAI_RESPONSES_PREFIX = "openai-responses:"
_ANTHROPIC_PREFIX = "anthropic:"
_ANTHROPIC_SYSTEM = "anthropic"


def model_label(model: ModelSpec) -> str:
    """A printable ``provider:name`` label for a spec or a model instance."""
    if isinstance(model, str):
        return model
    return f"{model.system}:{model.model_name}"


def is_anthropic_model(model: ModelSpec | None) -> bool:
    """True for ``anthropic:...`` specs and any model name containing ``claude``.

    ``None`` / ``""`` (no model chosen yet) is not Anthropic. Also the
    server's implementation (``opencontractserver/utils/llm.py``).
    """
    if not model:
        return False
    name = model_label(model).lower()
    return name.startswith("anthropic:") or "claude" in name


def resolve_temperature(model: ModelSpec, explicit: float | None) -> float:
    """An explicit temperature wins; otherwise Anthropic runs at 0 (#1381)."""
    if explicit is not None:
        return explicit
    if is_anthropic_model(model):
        return ANTHROPIC_EXTRACT_TEMPERATURE
    return EXTRACT_DEFAULT_TEMPERATURE


def requires_responses_api(model_name: str) -> bool:
    """Whether an OpenAI model only takes function tools on ``/v1/responses``.

    Anchored on a delimiter so ``gpt-5.6`` does not match a different
    ``gpt-5.60`` (server: ``llms/model_factory.py::requires_responses_api``).
    """
    return any(
        model_name == prefix or model_name.startswith((f"{prefix}-", f"{prefix}."))
        for prefix in OPENAI_RESPONSES_ONLY_PREFIXES
    )


def resolve_model(model: ModelSpec) -> ModelSpec:
    """Route ``openai:`` specs that need it onto the Responses API.

    Every extraction run carries function tools, which those models reject on
    Chat Completions. Model instances are returned untouched.
    """
    if isinstance(model, str) and model.startswith(_OPENAI_PREFIX):
        name = model[len(_OPENAI_PREFIX) :]
        if requires_responses_api(name):
            return _OPENAI_RESPONSES_PREFIX + name
    return model


def _first_party_anthropic_name(model: ModelSpec | None) -> str | None:
    """The bare model name of an ``anthropic:`` spec or Anthropic API model."""
    if isinstance(model, str):
        if model.startswith(_ANTHROPIC_PREFIX):
            return model[len(_ANTHROPIC_PREFIX) :]
        return None
    if model is not None and model.system == _ANTHROPIC_SYSTEM:
        return model.model_name
    return None


def is_anthropic_api_model(model: ModelSpec | None) -> bool:
    """True for a model served by the Anthropic API itself.

    Narrower than :func:`is_anthropic_model`, which also covers Claude on
    other providers: settings named ``anthropic_*`` only reach this one.
    """
    return _first_party_anthropic_name(model) is not None


def prepare_model(model: ModelSpec) -> ModelSpec:
    """Give Claude 5 models on the Anthropic API a request profile they accept.

    These models reject a forced ``tool_choice`` and sampling settings, and
    steer their always-on adaptive thinking with ``effort``. pydantic-ai 1.x
    predates them and would send both, so every request fails with a 400.
    A model whose profile already rules out forced tool choice (a newer
    pydantic-ai, or a profile the caller supplied) is returned untouched, as
    is every other model.

    A string spec is built into a model here, which needs the provider's
    credentials, as building it later would.
    """
    name = _first_party_anthropic_name(model)
    if name is None or not name.startswith(ANTHROPIC_ADAPTIVE_ONLY_PREFIXES):
        return model
    try:
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.profiles.anthropic import (
            AnthropicModelProfile,
            anthropic_model_profile,
        )
    except ImportError:  # pragma: no cover - the anthropic extra is not installed
        return model

    def adapt(profile: AnthropicModelProfile) -> AnthropicModelProfile:
        return replace(
            profile,
            anthropic_supports_forced_tool_choice=False,
            anthropic_disallows_sampling_settings=True,
            anthropic_disallows_budget_thinking=True,
            anthropic_supports_adaptive_thinking=True,
            anthropic_supports_effort=True,
            anthropic_supports_xhigh_effort=name.startswith(ANTHROPIC_XHIGH_EFFORT_PREFIXES),
        )

    if isinstance(model, str):
        base = AnthropicModelProfile.from_profile(anthropic_model_profile(name))
        if not base.anthropic_supports_forced_tool_choice:
            return model
        return AnthropicModel(name, profile=adapt(base))
    if not isinstance(model, AnthropicModel):
        return model
    current = AnthropicModelProfile.from_profile(model.profile)
    if not current.anthropic_supports_forced_tool_choice:
        return model
    return AnthropicModel(
        name,
        provider=model._provider,
        profile=adapt(current),
        settings=model.settings,
    )


def rejects_sampling_settings(model: ModelSpec) -> bool:
    """Whether the model's profile says it refuses ``temperature`` and the like."""
    profile = None if isinstance(model, str) else model.profile
    return bool(getattr(profile, "anthropic_disallows_sampling_settings", False))


_ANTHROPIC_EFFORT = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def reasoning_settings(model: ModelSpec, effort: str | None) -> dict[str, Any]:
    """Model settings that ask for ``effort`` worth of reasoning.

    Anthropic API models take it as ``output_config.effort``: pydantic-ai's
    unified ``thinking`` setting cannot be combined with the output tool
    this package relies on. A Claude model without effort support, or on
    another provider, is left at its default, with a warning. Every other
    model gets the unified ``thinking`` setting, which pydantic-ai
    translates.
    """
    if effort is None:
        return {}
    name = _first_party_anthropic_name(model)
    if name is None:
        if is_anthropic_model(model):
            # pydantic-ai refuses thinking next to an output tool for Claude
            # on other providers (Bedrock), and has no separate effort
            # setting for them, so the request would fail outright.
            logger.warning(
                "Reasoning effort is not supported for %s; using the model's default",
                model_label(model),
            )
            return {}
        return {"thinking": "xhigh" if effort == "max" else effort}
    profile: Any = None
    if not isinstance(model, str):
        profile = model.profile
    else:
        try:
            from pydantic_ai.profiles.anthropic import anthropic_model_profile
        except ImportError:  # pragma: no cover - the anthropic extra is not installed
            return {}
        profile = anthropic_model_profile(name)
    if not getattr(profile, "anthropic_supports_effort", False):
        logger.warning(
            "Model %s does not take a reasoning effort; using its default", name
        )
        return {}
    level = _ANTHROPIC_EFFORT[effort]
    if level == "xhigh" and not getattr(profile, "anthropic_supports_xhigh_effort", False):
        level = "max"
    return {"anthropic_effort": level}
