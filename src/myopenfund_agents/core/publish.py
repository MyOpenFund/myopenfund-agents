"""What A1 hands to a poster: texts with no infrastructure detail and no live GitHub markup.

Order matters: invisible characters go first (a zero-width space inside an address hides it from the sanitiser),
then texts carrying an infra detail are withheld, then markup is neutralised, then texts are cut to the finding's
limits. Neutralising inserts U+2060 WORD JOINER, which GitHub renders as nothing, where a mention, an issue
reference, an autolink, a link or an HTML entity would start; `<` becomes `‹` as in the prompt, and a backtick
becomes `ˋ` (U+02CB), so no code span or fence can hide or reshape text. Runs of tildes get joiners too (no tilde
fence); a strikethrough may still render, which is cosmetic. Checked through GitHub's own renderer
(`gh api markdown`, gfm mode, repo context) on 2026-12-22.

Keys are left raw: `source_code`, and the fingerprint and repo built from it, must agree with each other and with
open issues. A poster renders them as code, never as markdown.
"""

import re
import unicodedata

from myopenfund_agents.core.findings import DIAGNOSIS_MAX_LENGTH, TITLE_MAX_LENGTH, Finding
from myopenfund_agents.sanitise import DenyList, violations, withheld

DIAGNOSIS_MAX = DIAGNOSIS_MAX_LENGTH
WJ = "\u2060"
_TO_SPACE = frozenset("\t\u2028\u2029\x0b\x0c")
_DROPPED = frozenset({"Cc", "Cf", "Co", "Cs", "Cn"})

# Where a joiner goes: right after the character a live form starts with, when what follows would make it live.
_BREAKS = [
    re.compile(r"@(?=[A-Za-z0-9_])"),  # mentions, team mentions, e-mail autolinks
    re.compile(r"#(?=[0-9])"),  # issue and pull request references, owner/repo#1 included
    re.compile(r"(?i)(?<![A-Za-z0-9])GH-(?=[0-9])"),
    re.compile(r"&(?=[#A-Za-z])"),  # HTML entities (&#64; is @)
    re.compile(r":(?=/)"),  # scheme://
    re.compile(r"(?i)www(?=\.)"),  # www. autolinks
    re.compile(r"\](?=[(:\[])"),  # inline, reference and full-reference links and images; link definitions
    re.compile(r"~(?=~)"),  # tilde fences, strikethrough
]

# The same forms, as tokens: what a model may only repeat when it was shown them.
_PUNCT_TAIL = ".,;:!?'\")]}"
_TOKENS = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>()\[\]]+"
    r"|(?i:www)\.[^\s<>()\[\]]+"
    r"|@[A-Za-z0-9_][A-Za-z0-9_-]*"
    r"|#[0-9]+"
    r"|(?i:(?<![A-Za-z0-9])GH-[0-9]+)"
)


def strip_invisible(text: str) -> str:
    """Remove control and format characters (bidi overrides, zero-width), except line breaks; tabs and Unicode line
    or paragraph separators become a space."""
    out = []
    for ch in text:
        if ch == "\n":
            out.append(ch)
        elif ch in _TO_SPACE or unicodedata.category(ch) in ("Zl", "Zp"):
            out.append(" ")
        elif unicodedata.category(ch) not in _DROPPED:
            out.append(ch)
    return "".join(out)


def withhold_lines(text: str, deny: DenyList) -> str:
    """Each line of the (stripped) text, or a withheld marker naming its reasons."""
    return "\n".join(withheld(line, deny) for line in strip_invisible(text).split("\n"))


def withhold_finding(f: Finding, deny: DenyList) -> Finding:
    """The finding with each text, and each diagnosis line, withheld when it carries an infra detail. When the
    texts are clean alone but not joined (a detail split over two lines), every text becomes the marker."""
    title = withheld(strip_invisible(f.title), deny)
    diagnosis = withhold_lines(f.diagnosis, deny)
    evidence = [withhold_lines(e, deny) for e in f.evidence]
    joined = violations("\n".join([title, diagnosis, *evidence]), deny)
    if joined:
        marker = f"withheld ({', '.join(joined)})"
        title, diagnosis, evidence = marker, marker, [marker]
    if (title, diagnosis, evidence) == (f.title, f.diagnosis, f.evidence):
        return f
    return f.model_copy(update={"title": title[:TITLE_MAX_LENGTH], "diagnosis": diagnosis, "evidence": evidence})


def neutralise(text: str) -> str:
    """The text with no live GitHub markup; idempotent."""
    out = strip_invisible(text).replace("<", "‹").replace("`", "ˋ")
    for pattern in _BREAKS:
        out = pattern.sub(lambda m: m.group() + WJ, out)
    return out


def _cut(text: str, limit: int) -> str:
    return text[:limit].rstrip(WJ)  # a joiner left last would be dropped by the next pass: keep it idempotent


def publishable(f: Finding, deny: DenyList) -> Finding:
    """The finding as a poster may publish it: withheld, neutralised, then cut to the finding's limits."""
    w = withhold_finding(f, deny)
    out = w.model_copy(
        update={
            "title": _cut(neutralise(w.title), TITLE_MAX_LENGTH),
            "diagnosis": _cut(neutralise(w.diagnosis), DIAGNOSIS_MAX),
            "evidence": [neutralise(e) for e in w.evidence],
        }
    )
    return f if out == f else out


def unseen_markup(diagnosis: str, shown: list[str]) -> bool:
    """True when the diagnosis has a link, a mention or an issue reference that none of the shown texts has."""
    for token in _TOKENS.findall(strip_invisible(diagnosis)):
        token = token.rstrip(_PUNCT_TAIL)
        if token and not any(token in s for s in shown):
            return True
    return False
