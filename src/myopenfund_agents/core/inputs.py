"""Night inputs: typed rows read from the vault MCP. New vault columns never break A1."""

import re
from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, field_validator

# A source code is a key (fingerprints, repo routing, issue titles): plain lowercase ASCII only (Marc, 2026-12-22).
# Anything else refuses the whole night rather than reach a prompt or a public issue.
SOURCE_CODE_PATTERN = re.compile(r"[a-z0-9._-]+")


def _naive_as_utc(dt: datetime) -> datetime:
    """A timestamp without offset (e.g. in a hand-edited fixture) is read as UTC; aware values are kept."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


UtcDatetime = Annotated[datetime, AfterValidator(_naive_as_utc)]


def _plain_code(code: str) -> str:
    if not SOURCE_CODE_PATTERN.fullmatch(code):
        raise ValueError("source_code must match [a-z0-9._-]+")  # never echo the value: it may carry a detail
    return code


SourceCode = Annotated[str, AfterValidator(_plain_code)]


class _Row(BaseModel):
    # hide_input_in_errors: a refused value (a source code, an error sample) may carry an infra detail
    model_config = ConfigDict(extra="allow", hide_input_in_errors=True, validate_assignment=True)


class RunRow(_Row):
    run_id: str
    tool: str
    command: str
    corpus: str | None = None
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None
    outcome: str | None = None
    exit_code: int | None = None
    totals: dict[str, Any] | None = None


class SourceRunRow(_Row):
    run_id: str
    tool: str
    command: str
    corpus: str | None = None
    source_code: SourceCode
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None
    outcome: str | None = None
    exit_code: int | None = None
    docs_seen: int | None = None
    docs_new: int | None = None
    docs_failed: int | None = None
    fetch_errors: int | None = None
    truncated: bool | None = None
    error_samples: list[Any] = []
    bad_content: Any = None

    @field_validator("error_samples", mode="before")
    @classmethod
    def _null_samples_to_empty(cls, v: Any) -> Any:
        return [] if v is None else v


class DiscoveryError(_Row):
    fingerprint: str
    corpus: str | None = None
    source_code: SourceCode | None = None
    doc_type: str | None = None
    error_class: str | None = None
    error: str | None = None
    http_status: int | None = None
    occurrences: int | None = None


class CadenceRow(_Row):
    corpus: str | None = None
    source_code: SourceCode
    doc_type: str | None = None
    days_late: float | None = None
    cadence_status: str | None = None


class OpenIssue(BaseModel):
    fingerprint: str
    number: int
    repo: str
    """Same string form as the `repo_of` / `default_repo` values (exact match); another form opens a new issue."""
    author: str | None = None  # the issue author's login; checked against `IssueTrust` before any comment
    labels: list[str] = []


class NightInputs(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)  # the error is reported by the outer model

    night_id: str
    night_start: UtcDatetime
    night_end: UtcDatetime
    runs: list[RunRow]
    source_runs: list[SourceRunRow]
    history: list[SourceRunRow]
    discovery_errors: list[DiscoveryError]
    cadence: list[CadenceRow] | None = None  # None: not known for this night
    open_issues: list[OpenIssue]
