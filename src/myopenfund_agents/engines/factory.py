"""Choose the engine from the environment only: MOF_AGENTS_ENGINE, _MODEL, _EFFORT, _OUTPUT_MODE, _BASE_URL, _API_KEY,
_ALLOW_PAID_API.

Paid-usage guard: pydantic-ai without MOF_AGENTS_BASE_URL resolves a provider model string (`openai:...`) whose key
pydantic-ai reads from the environment, so a stray OPENAI_API_KEY would bill. That path needs
MOF_AGENTS_ALLOW_PAID_API=true. With a base URL the endpoint is the user's explicit choice."""

import os
from collections.abc import Mapping

from myopenfund_agents.engines.base import Engine, EngineError
from myopenfund_agents.settings import A1Settings

DEFAULT_ENGINE = "pydantic-ai"
ALLOW_PAID_VAR = "MOF_AGENTS_ALLOW_PAID_API"
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


def _allow_paid(env: Mapping[str, str]) -> bool:
    raw = env.get(ALLOW_PAID_VAR, "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise EngineError(f"{ALLOW_PAID_VAR}: invalid value (use true or false)")


def engine_from_env(settings: A1Settings, env: Mapping[str, str] | None = None) -> Engine:
    env = os.environ if env is None else env
    name = env.get("MOF_AGENTS_ENGINE") or DEFAULT_ENGINE
    effort = env.get("MOF_AGENTS_EFFORT") or None
    output_mode = env.get("MOF_AGENTS_OUTPUT_MODE") or None
    if name == "pydantic-ai":
        if effort is not None:
            raise EngineError("pydantic-ai: MOF_AGENTS_EFFORT applies to claude-code only; unset it")
        from myopenfund_agents.engines.pydantic_ai_engine import PydanticAIEngine, build_model

        model = env.get("MOF_AGENTS_MODEL")
        if not model:
            raise EngineError("pydantic-ai: MOF_AGENTS_MODEL is required")
        base_url = env.get("MOF_AGENTS_BASE_URL") or None
        if base_url is None and not _allow_paid(env):
            raise EngineError(
                "pydantic-ai: without MOF_AGENTS_BASE_URL the model string may use a billed provider key from the "
                f"environment; set MOF_AGENTS_BASE_URL to a local endpoint, or {ALLOW_PAID_VAR}=true to accept"
            )
        built = build_model(model, base_url, env.get("MOF_AGENTS_API_KEY") or None)
        return PydanticAIEngine(built, settings, model_label=model, output_mode=output_mode or "tool")
    if name == "claude-code":
        if output_mode is not None:  # `claude -p` always answers through its own --json-schema
            raise EngineError("claude-code: MOF_AGENTS_OUTPUT_MODE applies to pydantic-ai only; unset it")
        from myopenfund_agents.engines.claude_code_engine import DEFAULT_MODEL, ClaudeCodeEngine

        return ClaudeCodeEngine(
            settings,
            model=env.get("MOF_AGENTS_MODEL") or DEFAULT_MODEL,
            timeout_s=settings.engine_timeout_s,
            env=env,
            effort=effort,
        )
    raise EngineError(f"unknown MOF_AGENTS_ENGINE {name!r} (expected 'pydantic-ai' or 'claude-code')")
