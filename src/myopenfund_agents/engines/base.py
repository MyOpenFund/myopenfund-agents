"""Engine interface: the detected findings' prompt in, explanations out."""

from dataclasses import dataclass
from typing import Protocol

from myopenfund_agents.core.explanations import Explanations


class EngineError(RuntimeError):
    """The engine could not produce valid explanations (unreachable, invalid output, misconfigured)."""


@dataclass(frozen=True)
class EngineResult:
    engine: str
    model: str
    seconds: float  # all attempts, retries included
    retries: int = 0
    input_tokens: int | None = None  # all attempts (claude-code adds them up; pydantic-ai reports the run's usage)
    output_tokens: int | None = None
    explanations: Explanations | None = None
    # Parts of input_tokens, kept apart: prompt tokens read from the cache and written to it (None when unreported).
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    effort: str | None = None  # the effort level asked for; None = the engine's own default


class Engine(Protocol):
    name: str
    model: str
    effort: str | None  # the effort level asked for; None = not set (the engine's default)

    def explain(self, prompt: str, ids: frozenset[str]) -> EngineResult: ...
