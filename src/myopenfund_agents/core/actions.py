"""Deterministic layer: group outages, dedup by fingerprint, decide GitHub actions."""

from dataclasses import dataclass
from enum import StrEnum

from myopenfund_agents.core.findings import Category, Finding, Findings, Severity
from myopenfund_agents.core.inputs import OpenIssue
from myopenfund_agents.settings import A1Settings

AGENT = "a1"
# `unknown` says nothing of the cause: many of them are not one problem (the detector groups the crashed sources).
_NOT_GROUPED = {Category.GENERAL_OUTAGE, Category.CADENCE_OVERDUE, Category.UNKNOWN}
OUTAGE_EVIDENCE_MAX = 500  # longest evidence line of a general outage
SEVERITY_RANK = {Severity.INFO: 0, Severity.WARN: 1, Severity.ERROR: 2}


class Kind(StrEnum):
    NEW_ISSUE = "new_issue"
    COMMENT = "comment"
    SUMMARY_ISSUE = "summary_issue"


@dataclass(frozen=True)
class IssueTrust:
    """Which open issues A1 may comment on: those opened by one of `authors` (GitHub logins, compared without case)
    and carrying `label`. Anyone can open an issue with A1's fingerprint in a public repo; without this check a
    stranger's issue would receive the alerts."""

    authors: frozenset[str]  # the exact logins the API returns, e.g. "my-app[bot]" for a GitHub App
    label: str  # compared without case, as GitHub does

    def __post_init__(self) -> None:
        if not isinstance(self.authors, frozenset) or not all(isinstance(a, str) for a in self.authors):
            raise TypeError("IssueTrust.authors must be a frozenset of logins")  # a bare string would accept "m"
        if not self.authors:  # it would trust nobody without a word: every finding a new issue, every night
            raise ValueError("IssueTrust.authors is empty; to comment on no open issue, pass trust=None")
        if not isinstance(self.label, str):
            raise TypeError("IssueTrust.label must be a string")
        for value in (*self.authors, self.label):
            if not value or value != value.strip():
                raise ValueError(f"IssueTrust: blank or padded value {value!r}")

    def accepts(self, issue: OpenIssue) -> bool:
        logins = {a.casefold() for a in self.authors}
        labels = {x.casefold() for x in issue.labels}
        return issue.author is not None and issue.author.casefold() in logins and self.label.casefold() in labels


class _TrustAny(IssueTrust):
    def __init__(self) -> None:
        object.__setattr__(self, "authors", frozenset())
        object.__setattr__(self, "label", "")

    def accepts(self, issue: OpenIssue) -> bool:
        return True


# Bench only: its inputs are captured or synthetic and carry no author. Never for a poster.
TRUST_ANY: IssueTrust = _TrustAny()


@dataclass(frozen=True)
class Action:
    kind: Kind
    fingerprint: str
    repo: str
    finding: Finding
    issue_number: int | None = None


def fingerprint(repo: str, f: Finding) -> str:
    return f"{AGENT}:{repo}:{f.source_code}:{f.category.value}"


def summary_fingerprint(repo: str) -> str:
    """The summary issue's own fingerprint: never shared with a real ('*', unknown) finding."""
    return f"{AGENT}:{repo}:*:summary"


def no_run_fingerprint(repo: str) -> str:
    """The no-run issue's own fingerprint: never shared with the chronic ('*', unknown) failing-run issue."""
    return f"{AGENT}:{repo}:*:no_run"


def group_outages(findings: Findings, settings: A1Settings) -> Findings:
    codes: dict[Category, set[str]] = {}
    for f in findings.findings:
        if f.source_code != "*" and f.category not in _NOT_GROUPED:
            codes.setdefault(f.category, set()).add(f.source_code)
    grouped = {c for c, s in codes.items() if len(s) > settings.general_outage_min_sources}
    all_codes = sorted(set().union(*(codes[c] for c in grouped))) if grouped else []

    out: list[Finding] = []
    placed = False
    for f in findings.findings:
        if f.source_code != "*" and f.category in grouped:
            if not placed:
                out.append(outage(all_codes))
                placed = True
        elif f.category == Category.GENERAL_OUTAGE:
            if not placed:
                out.append(f if f.source_code == "*" else f.model_copy(update={"source_code": "*"}))
                placed = True
        else:
            out.append(f)
    return Findings(findings=out)


def outage(codes: list[str]) -> Finding:
    shown = ", ".join(codes)
    room = OUTAGE_EVIDENCE_MAX - len("sources: ")
    if len(shown) > room:  # whole codes only: half of a denied host would pass every later scan
        shown = shown[: room + 1].rpartition(",")[0]
    return Finding(
        source_code="*",
        category=Category.GENERAL_OUTAGE,
        severity=Severity.ERROR,
        title=f"General outage: {len(codes)} sources failing"[:120],
        diagnosis="Many sources failed in the same way tonight, which points to a shared cause rather than "
        "independent source problems.",
        evidence=[f"sources: {shown}"],
    )


def plan_actions(
    findings: Findings,
    open_issues: list[OpenIssue],
    repo_of: dict[str, str],
    default_repo: str,
    settings: A1Settings,
    no_run: bool = False,
    *,
    trust: IssueTrust | None,
) -> list[Action]:
    """Plan GitHub actions. On a no-run night (`NightSummary.no_run`), the ('*', unknown) finding takes the
    no-run fingerprint: no failing run exists that night, so it is never the chronic failing-run issue.
    An open issue is commented only in the repo the finding is planned for: one in another repo with the same
    fingerprint is ignored, and the finding is new. Only issues `trust` accepts are considered, before anything
    else (an untrusted duplicate never shadows the real one); `trust=None` accepts none, so every finding is new.
    The choice is required: a poster must say whose issues it comments on."""
    trusted = [i for i in open_issues if trust is not None and trust.accepts(i)]
    open_by_key = {(i.repo, i.fingerprint): i for i in trusted}
    seen: set[str] = set()
    comments: list[Action] = []
    news: list[Action] = []
    for f in group_outages(findings, settings).findings:
        repo = repo_of.get(f.source_code, default_repo) if f.source_code != "*" else default_repo
        if no_run and f.source_code == "*" and f.category == Category.UNKNOWN:
            fp = no_run_fingerprint(default_repo)
        else:
            fp = fingerprint(repo, f)
        if fp in seen:
            continue
        seen.add(fp)
        issue = open_by_key.get((repo, fp))
        if issue is not None:
            comments.append(Action(Kind.COMMENT, fp, repo, f, issue.number))
        else:
            news.append(Action(Kind.NEW_ISSUE, fp, repo, f))
    if len(news) <= settings.max_new_issues_per_run:
        return [*comments, *news]
    summary = _summary(news, default_repo)
    issue = open_by_key.get((default_repo, summary.fingerprint))
    if issue is not None:
        summary = Action(Kind.COMMENT, summary.fingerprint, default_repo, summary.finding, issue.number)
    return [*comments, summary]


def _summary(news: list[Action], default_repo: str) -> Action:
    severity = max((a.finding.severity for a in news), key=SEVERITY_RANK.__getitem__)
    lines: list[str] = []
    size = 0
    for a in news:
        line = f"- {a.fingerprint}: {a.finding.title}"
        if size + len(line) + 1 > 1900:
            lines.append(f"- ... and {len(news) - len(lines)} more")
            break
        lines.append(line)
        size += len(line) + 1
    finding = Finding(
        source_code="*",
        category=Category.UNKNOWN,
        severity=severity,
        title=f"A1: {len(news)} new problems tonight",
        diagnosis="Too many new problems for individual issues:\n" + "\n".join(lines),
        evidence=[a.fingerprint for a in news[:5]],
    )
    return Action(Kind.SUMMARY_ISSUE, summary_fingerprint(default_repo), default_repo, finding)
