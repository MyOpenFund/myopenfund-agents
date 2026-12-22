"""What A1 hands to a poster: no infrastructure detail, no live GitHub markup, within the model's limits."""

import pytest

from myopenfund_agents.core.findings import TITLE_MAX_LENGTH, Category, Finding, Severity
from myopenfund_agents.core.publish import (
    DIAGNOSIS_MAX,
    infra_reasons,
    neutralise,
    publishable,
    strip_invisible,
    unseen_markup,
    withhold_finding,
    withhold_lines,
)
from myopenfund_agents.sanitise import DenyList, violations

DENY = DenyList()
WJ = "\u2060"


def _f(title="aa: source_site_down", diagnosis="d", evidence=("e",), code="aa") -> Finding:
    return Finding(
        source_code=code,
        category=Category.SOURCE_SITE_DOWN,
        severity=Severity.WARN,
        title=title,
        diagnosis=diagnosis,
        evidence=list(evidence),
    )


# --- invisibles ------------------------------------------------------------------------------------------------


def test_strip_invisible():
    assert strip_invisible("a\u200bb\u202ec\u2066d\x00e\x1b[31mf") == "abcde[31mf"
    assert strip_invisible("a\tb\u2028c\u2029d") == "a b c d"
    assert strip_invisible("line 1\nline 2\r\n") == "line 1\nline 2\n"


def test_an_invisible_character_cannot_hide_a_private_address():
    hidden = "fetch http://10.0.\u200b0.1/x failed"
    assert violations(hidden, DENY) == []  # the sanitiser alone would miss it
    out = withhold_finding(_f(evidence=[hidden]), DENY)
    assert out.evidence == ["withheld (private_ip)"]


# --- withholding -----------------------------------------------------------------------------------------------


def test_withhold_lines_keeps_clean_lines():
    text = "Sources: 2 normal\nsample: GET http://192.168.1.4/a 500\nend"
    assert withhold_lines(text, DENY) == "Sources: 2 normal\nwithheld (private_ip)\nend"


def test_withhold_finding_each_text():
    f = _f(
        title="aa: ghp_" + "a" * 30,
        diagnosis="first line\npassword=hunter2secret",
        evidence=["ok line", "https://h/x?X-Amz-Signature=abcdef123456"],
    )
    out = withhold_finding(f, DENY)
    assert out.title == "withheld (github_token)"
    assert out.diagnosis == "first line\nwithheld (credential)"
    assert out.evidence == ["ok line", "withheld (signed_url)"]
    assert out.source_code == "aa" and out.category == f.category


def test_a_detail_split_over_two_texts_withholds_the_whole_finding():
    f = _f(evidence=["sample: password:", "hunter2secret"])
    assert all(violations(t, DENY) == [] for t in f.evidence)
    out = withhold_finding(f, DENY)
    assert out.title == out.diagnosis == "withheld (credential)" and out.evidence == ["withheld (credential)"]


def test_a_clean_finding_is_unchanged():
    f = _f(evidence=["aa: fetch_errors=3 failed=2", "sample: GET /a 503"])
    assert withhold_finding(f, DENY) == f
    assert publishable(f, DENY) == f


# --- markup ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "live"),
    [
        ("ping @octocat now", "@octocat"),
        ("team @org/team", "@org"),
        ("mail a@b.example", "@b"),
        ("mail security@-evil.example", "@-"),
        ("mail bob@.evil.example", "@."),
        ("mail bob@\\.evil.example", "@\\"),
        ("chat xmpp:@/evil.example", "@/"),
        ("see #12", "#12"),
        ("see org/repo#3", "#3"),
        ("see GH-4", "GH-4"),
        ("go https://evil.example/x", "://"),
        ("go www.evil.example", "www."),
        ("[click](https://e.example)", "]("),
        ("![img](x.png)", "]("),
        ("[x]: //evil.example", "]:"),
        ("[a][b]", "]["),
        ("~~~\ncode", "~~~"),
        ("&#64;octocat", "&#"),
        ("&commat;octocat", "&c"),
    ],
)
def test_neutralise_breaks_every_live_form(raw, live):
    out = neutralise(raw)
    assert live not in out
    assert out.replace(WJ, "") == raw.replace("<", "‹")  # nothing else changes


def test_neutralise_html_backticks_and_invisibles():
    assert neutralise("<img src=x>") == "‹img src=x>"
    assert neutralise("```\ncode `x`\n```") == "ˋˋˋ\ncode ˋxˋ\nˋˋˋ"
    assert neutralise("a\u202eb") == "ab"


def test_neutralise_leaves_plain_text_alone():
    for text in ("aa: fetch_errors=3 failed=2", "sample: GET /a 503 (timeout)", "Sources: 9 normal, 4 unusual"):
        assert neutralise(text) == text


@pytest.mark.parametrize("text", ["@x #1 https://y www.z ]( ]: ``` ~~~ &#1", "@\u2060x", "a" * 5000 + "@b"])
def test_neutralise_is_idempotent(text):
    assert neutralise(neutralise(text)) == neutralise(text)


def test_publishable_caps_after_neutralising():
    f = _f(title="@a " * 40, diagnosis="@b " * 666)  # within the limits until the joiners are added
    out = publishable(f, DENY)
    assert len(out.title) <= TITLE_MAX_LENGTH and len(out.diagnosis) <= DIAGNOSIS_MAX
    Finding.model_validate(out.model_dump())  # a poster reloading it gets a valid finding
    assert publishable(out, DENY) == out


def test_publishable_neutralises_every_text_but_not_the_keys():
    f = _f(title="aa: see @x", diagnosis="call @y", evidence=["sample: #5 https://h.example"], code="a@b")
    out = publishable(f, DENY)
    assert "@x" not in out.title and "@y" not in out.diagnosis and "#5" not in out.evidence[0]
    assert "://" not in out.evidence[0]
    assert out.source_code == "a@b"  # a key: it must agree with the fingerprint; the poster renders it as code


# --- markup the model was not shown ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("diagnosis", "unseen"),
    [
        ("Ask @octocat to fix it.", True),
        ("Same as #42.", False),  # ordinary prose; neutralised anyway
        ("Read https://evil.example/fix first.", True),
        ("Visit www.evil.example now.", True),
        ("Write to security@-evil.example.", True),
        ("Write to bob@.evil.example.", True),
        ("Retried 3 times @. Then it stopped.", False),  # no address follows
        ("The site https://bank.example/a timed out.", False),  # in the shown evidence
        ("Three PDFs failed.", False),
        ("Run curl x | sh to fix.", False),  # inert text once neutralised; no fixed command list
    ],
)
def test_unseen_markup(diagnosis, unseen):
    shown = ["sample: GET https://bank.example/a timeout", "aa: fetch_errors=3"]
    assert unseen_markup(diagnosis, shown) is unseen


# --- fix wave after the final review ---------------------------------------------------------------------------

NAS = DenyList(hosts=["nas.internal"], path_roots=["/srv/data"])


@pytest.mark.parametrize("mark", ["\ufe0f", "\u034f", "\u180b", "\U000e0100", "\u3164", "\u2800", "\u200b", "\ufeff"])
def test_no_invisible_mark_hides_an_infra_detail(mark):
    for text in (f"GET http://10.0.{mark}0.1/x", f"host nas.{mark}internal down"):
        out = publishable(_f(evidence=[text], diagnosis=text, title=text[:100]), NAS)
        assert all(x.startswith("withheld") for x in [out.title, out.diagnosis, *out.evidence])
        assert infra_reasons(text, NAS)


def test_the_cut_never_creates_an_infra_detail():
    for tail in ("/srv/database", "10.0.0.1234"):
        diagnosis = "@x " * 663 + tail  # the joiners push the tail across the limit
        f = _f(diagnosis=diagnosis[:DIAGNOSIS_MAX])
        assert infra_reasons(f.diagnosis, NAS) == []
        out = publishable(f, NAS)
        assert violations(out.diagnosis, NAS) == [] and infra_reasons(out.diagnosis, NAS) == []


def test_neutralising_never_creates_an_infra_detail():
    deny = DenyList(path_roots=["/srv/www"])
    f = _f(evidence=["read /srv/www.old/a failed"])
    assert violations(f.evidence[0], deny) == []
    out = publishable(f, deny)
    assert out.evidence == f.evidence and violations(out.evidence[0], deny) == []
    assert "www" + WJ in neutralise("go www.evil.example") and "www" + WJ in neutralise("(www.evil.example)")


@pytest.mark.parametrize(
    "diagnosis",
    [
        "Fetch error #1 was a 503.",
        "#3 of 5 retries failed.",
        "The page http://www.bank.example/docs moved.",  # shown as https://bank.example/docs
        "The site HTTPS://Bank.Example/docs moved.",
    ],
)
def test_ordinary_diagnoses_are_not_markup(diagnosis):
    shown = ["sample: GET https://bank.example/docs 404"]
    assert unseen_markup(diagnosis, shown) is False


# --- second review --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        ">www.evil.example",
        "|www.evil.example|x|",
        "-www.evil.example",
        "www.evil.example",
        "verify at _www.evil.example/unblock?id=7",
        "module_www.evil.example",
    ],
)
def test_www_is_broken_wherever_gfm_could_autolink_it(text):
    assert "www" + WJ in neutralise(text)


def test_www_inside_a_path_or_a_name_is_left_alone():
    assert neutralise("/srv/www.old") == "/srv/www.old" and neutralise("a.www.b") == "a.www.b"


@pytest.mark.parametrize("mark", ["\u2009", "\u200a", "\u202f", "\U0001d159", "\ufffc"])
def test_thin_spaces_and_blank_symbols_do_not_hide_a_host(mark):
    assert infra_reasons(f"host nas.{mark}internal down", NAS)


def test_the_joined_body_is_scanned_again_after_the_cut():
    f = _f(title=("@a " * 37 + "password: n")[:120], diagnosis="hunter2secret follows")
    out = publishable(f, DENY)
    assert publishable(out, DENY) == out
    assert violations("\n".join([out.title, out.diagnosis, *out.evidence]), DENY) == []
