"""Settings for agent A1. Every threshold is configurable via MOF_AGENTS_A1_<NAME>."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

ENV_PREFIX = "MOF_AGENTS_A1_"

# Lowest accepted value per setting read from the environment. Floats must also be finite.
# Floats default to strictly positive; ints default to non-negative (0 is meaningful, e.g. no grace day).
_FLOAT_MIN_EXCLUSIVE = 0.0
_FLOAT_MIN_INCLUSIVE = {"temperature": 0.0}
_INT_MIN = {
    "volume_window_nights": 1,
    "summary_char_budget": 1,
    "error_sample_max_chars": 1,
    "quote_min_chars": 1,
    "quotes_max": 1,
    "observation_max_chars": 1,
    "engine_error_max_chars": 1,
    "feedback_errors_max": 1,
}
# Highest accepted value: a bound on how many model calls one night can make (attempts = retries + 1).
_INT_MAX = {"max_schema_retries": 10}
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class A1Settings:
    volume_window_nights: int = 14
    volume_drop_ratio: float = 0.2
    min_history_nights: int = 5
    cadence_grace_days: int = 0
    cadence_new_max_days: int = 14  # later than this = long overdue, one count line only; 0 = no upper bound
    summary_char_budget: int = 12000
    note_char_budget: int = 2000  # degraded-run and long-overdue lines together, at most half the summary
    failing_runs_char_budget: int = 3000  # failing-run lines, at most a quarter of the summary
    error_sample_max_chars: int = 300
    error_samples_per_source: int = 3
    general_outage_min_sources: int = 5
    max_new_issues_per_run: int = 5
    max_schema_retries: int = 2
    temperature: float = 0.0
    engine_timeout_s: float = 600.0  # one model request (pydantic-ai) or one `claude -p` call (claude-code)
    explain_green_nights: bool = False  # ask the model about a night with no finding (observations only)
    quote_min_chars: int = 8  # a quote shorter than this (after whitespace collapse) counts as false
    quotes_max: int = 3  # quotes accepted per explanation
    observations_max: int = 3  # observations accepted per answer
    observation_max_chars: int = 300  # longest accepted observation
    feedback_errors_max: int = 5  # validation errors named to the model when it is asked to answer again
    engine_error_max_chars: int = 500  # longest engine error text kept on a triage (after sanitising)
    # drop an explanation whose diagnosis has a link or an @ mention the model was not shown
    drop_unseen_markup: bool = True

    def __post_init__(self) -> None:
        for name, ceiling in _INT_MAX.items():  # also when built in code, not only from the environment
            value = getattr(self, name)
            if not 0 <= value <= ceiling:
                raise ValueError(f"{name} must be between 0 and {ceiling}, got {value!r}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "A1Settings":
        env = os.environ if env is None else env
        values: dict[str, int | float | bool] = {}
        for f in fields(cls):
            name = ENV_PREFIX + f.name.upper()
            if name not in env:
                continue
            if f.type in (bool, "bool"):
                values[f.name] = _parse_bool(name, env[name])
                continue
            caster = float if f.type in (float, "float") else int
            try:
                value = caster(env[name])
            except ValueError as exc:
                raise ValueError(f"{name}: invalid {caster.__name__} value {env[name]!r}") from exc
            _check_range(name, f.name, value)
            values[f.name] = value
        settings = cls(**values)
        _check_cross_fields(settings)
        return settings


def _parse_bool(env_name: str, raw: str) -> bool:
    text = raw.strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"{env_name}: invalid bool value {raw!r} (use true or false)")


def _check_range(env_name: str, field: str, value: int | float) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{env_name}: must be finite, got {value!r}")
        if field in _FLOAT_MIN_INCLUSIVE:
            if value < _FLOAT_MIN_INCLUSIVE[field]:
                raise ValueError(f"{env_name}: must be >= {_FLOAT_MIN_INCLUSIVE[field]}, got {value!r}")
        elif value <= _FLOAT_MIN_EXCLUSIVE:
            raise ValueError(f"{env_name}: must be > {_FLOAT_MIN_EXCLUSIVE}, got {value!r}")
    elif value < (floor := _INT_MIN.get(field, 0)):
        raise ValueError(f"{env_name}: must be >= {floor}, got {value!r}")
    elif field in _INT_MAX and value > _INT_MAX[field]:
        raise ValueError(f"{env_name}: must be <= {_INT_MAX[field]}, got {value!r}")


def _check_cross_fields(s: A1Settings) -> None:
    """Refuse combinations that silently turn a detection off."""
    window, history = ENV_PREFIX + "VOLUME_WINDOW_NIGHTS", ENV_PREFIX + "MIN_HISTORY_NIGHTS"
    if s.volume_window_nights < s.min_history_nights:
        raise ValueError(
            f"{window} ({s.volume_window_nights}) must be >= {history} ({s.min_history_nights}): "
            "a shorter window never holds enough history to judge a volume drop"
        )
    if s.volume_drop_ratio > 1:
        raise ValueError(
            f"{ENV_PREFIX}VOLUME_DROP_RATIO must be <= 1 (a share of the median volume), got {s.volume_drop_ratio!r}"
        )
    grace, limit = ENV_PREFIX + "CADENCE_GRACE_DAYS", ENV_PREFIX + "CADENCE_NEW_MAX_DAYS"
    if s.cadence_new_max_days and s.cadence_grace_days >= s.cadence_new_max_days:
        raise ValueError(
            f"{grace} ({s.cadence_grace_days}) must be < {limit} ({s.cadence_new_max_days}) unless {limit} is 0: "
            "otherwise no late series ever becomes a cadence finding"
        )
