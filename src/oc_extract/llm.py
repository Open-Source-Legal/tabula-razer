"""Model-spec helpers: provider detection, temperature, API routing."""

from __future__ import annotations

import logging
from copy import copy
from dataclasses import replace
from typing import Any, Union, cast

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
    """Keep provider routing consistent across Pydantic AI 1 and 2.

    Version 2 changed the OpenAI default from Chat Completions to Responses
    and dropped the old Google provider names.
    """
    if not isinstance(model, str):
        return model
    provider, separator, name = model.partition(":")
    if not separator:
        return model
    if provider == "openai":
        api = "openai-responses" if requires_responses_api(name) else "openai-chat"
        return f"{api}:{name}"
    if provider == "google-gla":
        return f"google:{name}"
    if provider == "google-vertex":
        return f"google-cloud:{name}"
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


def _profile_settings(profile: object) -> dict[str, Any]:
    """Pydantic AI 1 uses dataclasses for profiles, 2 uses dictionaries."""
    if profile is None:
        return {}
    return profile if isinstance(profile, dict) else vars(profile)


def prepare_model(model: ModelSpec) -> ModelSpec:
    """Supply Claude 5 settings when Pydantic AI does not know the model yet.

    Build string specs here so the agent and its sampling settings use the
    same profile. Keep the caller's provider, settings and unrelated profile fields.
    """
    name = _first_party_anthropic_name(model)
    if name is None or not name.startswith(ANTHROPIC_ADAPTIVE_ONLY_PREFIXES):
        return model
    try:
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.profiles.anthropic import AnthropicModelProfile
    except ImportError:  # pragma: no cover - the anthropic extra is not installed
        return model

    if isinstance(model, str):
        model = AnthropicModel(name)
    if not isinstance(model, AnthropicModel):
        return model
    profile = _profile_settings(model.profile)
    forced_tool_key = (
        "supports_forced_tool_choice"
        if "supports_forced_tool_choice" in profile
        else "anthropic_supports_forced_tool_choice"
    )
    if not profile.get(forced_tool_key, True):
        return model
    overrides = {
        forced_tool_key: False,
        "anthropic_disallows_sampling_settings": True,
        "anthropic_disallows_budget_thinking": True,
        "anthropic_supports_adaptive_thinking": True,
        "anthropic_supports_effort": True,
        "anthropic_supports_xhigh_effort": name.startswith(ANTHROPIC_XHIGH_EFFORT_PREFIXES),
    }
    # In 1.x the profile is a dataclass. In 2.x it is a TypedDict.
    from_profile = getattr(AnthropicModelProfile, "from_profile", None)
    if from_profile is not None:
        adapted = replace(from_profile(model.profile), **overrides)
    else:
        adapted = cast(AnthropicModelProfile, {**profile, **overrides})
    # Preserve provider and model options without changing the caller's model.
    prepared = copy(model)
    prepared.profile = adapted
    return prepared


def rejects_sampling_settings(model: ModelSpec) -> bool:
    """Whether the model's profile says it refuses ``temperature`` and the like."""
    if isinstance(model, str):
        return False
    return bool(_profile_settings(model.profile).get("anthropic_disallows_sampling_settings"))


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
    settings = _profile_settings(profile)
    if not settings.get("anthropic_supports_effort"):
        logger.warning(
            "Model %s does not take a reasoning effort; using its default", name
        )
        return {}
    level = _ANTHROPIC_EFFORT[effort]
    if level == "xhigh" and not settings.get("anthropic_supports_xhigh_effort"):
        level = "max"
    return {"anthropic_effort": level}
