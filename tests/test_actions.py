import pytest

from myopenfund_agents.core.actions import (
    TRUST_ANY,
    Action,
    IssueTrust,
    Kind,
    fingerprint,
    group_outages,
    outage,
    plan_actions,
)
from myopenfund_agents.core.findings import Category, Finding, Findings, Severity
from myopenfund_agents.core.inputs import OpenIssue
from myopenfund_agents.settings import A1Settings

S = A1Settings()


def _f(code: str, cat: Category = Category.SOURCE_SITE_DOWN, sev: Severity = Severity.WARN) -> Finding:
    return Finding(
        source_code=code, category=cat, severity=sev, title=f"{code} {cat.value}", diagnosis="d", evidence=["e"]
    )


def test_fingerprint_stable():
    assert fingerprint("r", _f("se")) == "a1:r:se:source_site_down"


def test_new_issue_then_comment():
    fs = Findings(findings=[_f("se")])
    repo_of = {"se": "central-bank-corpus"}
    acts = plan_actions(fs, [], repo_of, "default", S, trust=TRUST_ANY)
    assert [(a.kind, a.repo, a.issue_number) for a in acts] == [(Kind.NEW_ISSUE, "central-bank-corpus", None)]
    fp = acts[0].fingerprint
    assert fp == "a1:central-bank-corpus:se:source_site_down"
    issue = OpenIssue(fingerprint=fp, number=7, repo="central-bank-corpus")
    acts = plan_actions(fs, [issue], repo_of, "default", S, trust=TRUST_ANY)
    assert [(a.kind, a.issue_number, a.repo) for a in acts] == [(Kind.COMMENT, 7, "central-bank-corpus")]
    assert isinstance(acts[0], Action)


def test_general_outage_grouping():
    fs = Findings(findings=[_f(f"s{i}") for i in range(6)])
    out = group_outages(fs, S)
    assert [(f.source_code, f.category) for f in out.findings] == [("*", Category.GENERAL_OUTAGE)]
    assert out.findings[0].severity == Severity.ERROR
    assert out.findings[0].evidence == ["sources: s0, s1, s2, s3, s4, s5"]
    assert group_outages(out, S) == out


def test_five_sources_stay_separate():
    fs = Findings(findings=[_f(f"s{i}") for i in range(5)])
    assert len(group_outages(fs, S).findings) == 5


def test_several_general_outages_collapse():
    fs = Findings(findings=[_f("*", Category.GENERAL_OUTAGE), _f("x"), _f("y", Category.GENERAL_OUTAGE)])
    out = group_outages(fs, S)
    assert [f.source_code for f in out.findings] == ["*", "x"]


def test_duplicate_fingerprints_collapse():
    acts = plan_actions(Findings(findings=[_f("se"), _f("se")]), [], {}, "d", S, trust=TRUST_ANY)
    assert len(acts) == 1 and acts[0].repo == "d"


def test_summary_issue_above_cap():
    cats = list(Category)[:4] + [Category.UNKNOWN]
    fs = Findings(
        findings=[_f(f"s{i}", cats[i % 5]) for i in range(5)]
        + [_f("t", Category.PARSE_ERROR, Severity.ERROR), _f("u", Category.UNREADABLE_PDF)]
    )
    existing = OpenIssue(fingerprint="a1:d:u:unreadable_pdf", number=3, repo="d")
    acts = plan_actions(fs, [existing], {}, "d", S, trust=TRUST_ANY)
    assert [a.kind for a in acts] == [Kind.COMMENT, Kind.SUMMARY_ISSUE]
    s = acts[1]
    assert s.repo == "d" and s.finding.severity == Severity.ERROR and s.finding.source_code == "*"
    assert "6 new problems" in s.finding.title and len(s.finding.evidence) == 5
    assert s.fingerprint == "a1:d:*:summary"


def test_summary_issue_deduplicated_against_open_issue():
    cats = list(Category)[:4] + [Category.UNKNOWN]
    fs = Findings(findings=[_f(f"s{i}", cats[i % 5]) for i in range(5)] + [_f("t", Category.PARSE_ERROR)])
    open_summary = OpenIssue(fingerprint="a1:d:*:summary", number=9, repo="d")
    acts = plan_actions(fs, [open_summary], {}, "d", S, trust=TRUST_ANY)
    assert [(a.kind, a.issue_number, a.repo) for a in acts] == [(Kind.COMMENT, 9, "d")]
    assert acts[0].fingerprint == "a1:d:*:summary"


def test_summary_issue_does_not_collide_with_chronic_unknown():
    """The chronic ('*', unknown) issue gets its comment; six new problems still open one summary issue."""
    cats = list(Category)[:4] + [Category.UNKNOWN]
    news = [_f(f"s{i}", cats[i % 5]) for i in range(5)] + [_f("t", Category.PARSE_ERROR)]
    fs = Findings(findings=[*news, _f("*", Category.UNKNOWN, Severity.ERROR)])
    chronic = OpenIssue(fingerprint="a1:d:*:unknown", number=7, repo="d")
    acts = plan_actions(fs, [chronic], {}, "d", S, trust=TRUST_ANY)
    assert [(a.kind, a.fingerprint, a.issue_number) for a in acts] == [
        (Kind.COMMENT, "a1:d:*:unknown", 7),
        (Kind.SUMMARY_ISSUE, "a1:d:*:summary", None),
    ]
    assert "6 new problems" in acts[1].finding.title


def test_general_outage_with_real_source_normalised():
    out = group_outages(Findings(findings=[_f("zz", Category.GENERAL_OUTAGE)]), S)
    assert [f.source_code for f in out.findings] == ["*"]
    outage = Findings(findings=[_f("zz", Category.GENERAL_OUTAGE)])
    acts = plan_actions(outage, [], {"zz": "other"}, "d", S, trust=TRUST_ANY)
    assert acts[0].fingerprint == "a1:d:*:general_outage"


def test_no_run_finding_does_not_collide_with_chronic_unknown():
    """Review probe: an open chronic ('*', unknown) issue must not swallow a no-run night."""
    from myopenfund_agents.core.actions import no_run_fingerprint

    chronic = OpenIssue(fingerprint="a1:data-orchestrator:*:unknown", number=7, repo="data-orchestrator")
    fs = Findings(findings=[_f("*", Category.UNKNOWN, Severity.ERROR)])
    acts = plan_actions(fs, [chronic], {}, "data-orchestrator", S, no_run=True, trust=TRUST_ANY)
    assert [(a.kind, a.fingerprint, a.issue_number) for a in acts] == [
        (Kind.NEW_ISSUE, "a1:data-orchestrator:*:no_run", None)
    ]
    assert no_run_fingerprint("data-orchestrator") == "a1:data-orchestrator:*:no_run"


def test_no_run_finding_comments_on_open_no_run_issue():
    open_no_run = OpenIssue(fingerprint="a1:d:*:no_run", number=11, repo="d")
    fs = Findings(findings=[_f("*", Category.UNKNOWN, Severity.ERROR), _f("se")])
    acts = plan_actions(fs, [open_no_run], {}, "d", S, no_run=True, trust=TRUST_ANY)
    assert [(a.kind, a.fingerprint, a.issue_number) for a in acts] == [
        (Kind.COMMENT, "a1:d:*:no_run", 11),
        (Kind.NEW_ISSUE, "a1:d:se:source_site_down", None),
    ]


def test_unknown_star_keeps_its_fingerprint_without_no_run():
    fs = Findings(findings=[_f("*", Category.UNKNOWN, Severity.ERROR)])
    assert plan_actions(fs, [], {}, "d", S, trust=TRUST_ANY)[0].fingerprint == "a1:d:*:unknown"


def test_unknown_findings_are_never_grouped():
    fs = Findings(findings=[_f(f"s{i}", Category.UNKNOWN) for i in range(8)])
    assert group_outages(fs, S) == fs
    st = A1Settings(max_new_issues_per_run=8)
    assert [a.finding for a in plan_actions(fs, [], {}, "d", st, trust=TRUST_ANY)] == fs.findings


def test_open_issue_in_another_repo_is_not_commented():
    fs = Findings(findings=[_f("se")])
    repo_of = {"se": "central-bank-corpus"}
    fp = "a1:central-bank-corpus:se:source_site_down"
    spoof = OpenIssue(fingerprint=fp, number=1, repo="someone/else")
    acts = plan_actions(fs, [spoof], repo_of, "default", S, trust=TRUST_ANY)
    assert [(a.kind, a.repo, a.issue_number) for a in acts] == [(Kind.NEW_ISSUE, "central-bank-corpus", None)]
    # the real issue is commented whatever the order of the list
    real = OpenIssue(fingerprint=fp, number=7, repo="central-bank-corpus")
    for issues in ([real, spoof], [spoof, real]):
        acts = plan_actions(fs, issues, repo_of, "default", S, trust=TRUST_ANY)
        assert [(a.kind, a.repo, a.issue_number) for a in acts] == [(Kind.COMMENT, "central-bank-corpus", 7)]


def test_outage_evidence_is_cut_between_two_source_codes():
    full = [f"bank-{i:02d}" for i in range(54)]  # 493 characters with "sources: "
    assert outage([*full, "abcde"]).evidence == [f"sources: {', '.join(full)}, abcde"]  # exactly 500
    assert outage([*full, "abcdef"]).evidence == [f"sources: {', '.join(full)}"]
    assert outage([*full, "abcde", "f"]).evidence == [f"sources: {', '.join(full)}, abcde"]
    assert outage(["a" * 600, "b"]).evidence == ["sources: "]


def test_summary_issue_in_another_repo_is_not_commented():
    fs = Findings(findings=[_f(f"s{i}", cat) for i, cat in enumerate(list(Category)[:6])])
    spoof = OpenIssue(fingerprint="a1:d:*:summary", number=1, repo="someone/else")
    acts = plan_actions(fs, [spoof], {}, "d", S, trust=TRUST_ANY)
    assert [(a.kind, a.repo, a.issue_number) for a in acts] == [(Kind.SUMMARY_ISSUE, "d", None)]


# --- spoof-proof dedup: only issues the poster itself opened are commented -------------------------------------

BOT = IssueTrust(authors=frozenset({"mof-bot"}), label="a1")


def _issue(fp: str, number: int = 7, repo: str = "d", author: str | None = "mof-bot", labels=("a1",)) -> OpenIssue:
    return OpenIssue(fingerprint=fp, number=number, repo=repo, author=author, labels=list(labels))


def test_trust_none_comments_on_no_issue():
    fs = Findings(findings=[_f("se")])
    acts = plan_actions(fs, [_issue("a1:d:se:source_site_down")], {}, "d", S, trust=None)
    assert [(a.kind, a.issue_number) for a in acts] == [(Kind.NEW_ISSUE, None)]


@pytest.mark.parametrize(
    ("author", "labels", "kind"),
    [
        ("mof-bot", ("a1",), Kind.COMMENT),
        ("MOF-Bot", ("a1", "bug"), Kind.COMMENT),  # GitHub logins are case-insensitive
        ("stranger", ("a1",), Kind.NEW_ISSUE),
        (None, ("a1",), Kind.NEW_ISSUE),
        ("mof-bot", (), Kind.NEW_ISSUE),
        ("mof-bot", ("A1-other",), Kind.NEW_ISSUE),
    ],
)
def test_only_a_trusted_issue_is_commented(author, labels, kind):
    fs = Findings(findings=[_f("se")])
    issue = _issue("a1:d:se:source_site_down", author=author, labels=labels)
    acts = plan_actions(fs, [issue], {}, "d", S, trust=BOT)
    assert [a.kind for a in acts] == [kind]


def test_an_untrusted_duplicate_listed_last_never_shadows_the_trusted_issue():
    fs = Findings(findings=[_f("se")])
    fp = "a1:d:se:source_site_down"
    real, spoof = _issue(fp, 7), _issue(fp, 99, author="stranger")
    for issues in ([real, spoof], [spoof, real]):
        acts = plan_actions(fs, issues, {}, "d", S, trust=BOT)
        assert [(a.kind, a.issue_number) for a in acts] == [(Kind.COMMENT, 7)]


def test_summary_and_no_run_issues_follow_the_trust():
    many = Findings(findings=[_f(f"s{i}", cat) for i, cat in enumerate(list(Category)[:6])])
    for author, kind in (("stranger", Kind.SUMMARY_ISSUE), ("mof-bot", Kind.COMMENT)):
        acts = plan_actions(many, [_issue("a1:d:*:summary", author=author)], {}, "d", S, trust=BOT)
        assert [a.kind for a in acts if a.fingerprint == "a1:d:*:summary"] == [kind]
    no_run = Findings(findings=[_f("*", Category.UNKNOWN)])
    for author, kind in (("stranger", Kind.NEW_ISSUE), ("mof-bot", Kind.COMMENT)):
        acts = plan_actions(no_run, [_issue("a1:d:*:no_run", author=author)], {}, "d", S, no_run=True, trust=BOT)
        assert [a.kind for a in acts] == [kind]


def test_trust_any_is_the_bench_rule():
    issue = OpenIssue(fingerprint="a1:d:se:source_site_down", number=7, repo="d")  # bench inputs carry no author
    assert TRUST_ANY.accepts(issue) and not BOT.accepts(issue)


def test_trust_is_a_required_choice():
    with pytest.raises(TypeError):
        plan_actions(Findings(findings=[]), [], {}, "d", S)  # type: ignore[call-arg]


def test_issue_trust_edges():
    with pytest.raises(TypeError):
        IssueTrust(authors="mybot", label="a1")  # type: ignore[arg-type]  # a string would accept "m"
    trust = IssueTrust(authors=frozenset({"mybot[bot]"}), label="a1")
    issue = OpenIssue(fingerprint="f", number=1, repo="d", author="MyBot[bot]", labels=["A1"])
    assert trust.accepts(issue)  # logins and labels compare without case on GitHub
    assert not trust.accepts(issue.model_copy(update={"author": "mybot"}))  # the exact login the API returns
    assert not IssueTrust(authors=frozenset({"m"}), label="a1").accepts(issue)


def test_issue_trust_refuses_an_empty_author_set():
    """It would accept no issue without a word: every finding a new issue, every night."""
    with pytest.raises(ValueError, match="authors is empty.*trust=None"):
        IssueTrust(authors=frozenset(), label="a1")


@pytest.mark.parametrize(
    ("authors", "label"), [(frozenset({" bot "}), "a1"), (frozenset({"bot"}), " "), (frozenset({"bot"}), 1)]
)
def test_issue_trust_refuses_blank_or_padded_values(authors, label):
    with pytest.raises((TypeError, ValueError)):
        IssueTrust(authors=authors, label=label)
