"""What A1 hands to a poster: texts with no infrastructure detail and no live GitHub markup.

Order matters: invisible characters go first (a zero-width space inside an address hides it from the sanitiser),
then texts carrying an infra detail are withheld, then markup is neutralised, then texts are cut to the finding's
limits. Neutralising inserts U+2060 WORD JOINER, which GitHub renders as nothing, where a mention, an issue
reference, an autolink, a link or an HTML entity would start; `<` becomes `‹` as in the prompt, and a backtick
becomes `ˋ` (U+02CB), so no code span or fence can hide or reshape text. Runs of tildes get joiners too (no tilde
fence); a strikethrough may still render, which is cosmetic. Checked through GitHub's own renderer
(`gh api markdown`, gfm mode, repo context) on 2026-12-22; the forms `_www.`, `@-`, `@.`, `@\\.` and `xmpp:@/`, added
later, with cmark-gfm, its parser.

Keys: `source_code`, and the fingerprint and repo built from it, must agree with each other and with open issues,
so they are not neutralised; `triage()` replaces a code carrying an infra detail by a stable `withheld-<hash>` key.
A poster renders keys as code, never as markdown.
"""

import re
import unicodedata

from myopenfund_agents.core.findings import DIAGNOSIS_MAX_LENGTH, TITLE_MAX_LENGTH, Finding
from myopenfund_agents.sanitise import DenyList, violations

DIAGNOSIS_MAX = DIAGNOSIS_MAX_LENGTH
WJ = "\u2060"
_TO_SPACE = frozenset("\t\u2028\u2029\x0b\x0c")
_DROPPED = frozenset({"Cc", "Cf", "Co", "Cs", "Cn"})
# Characters outside those categories that render as nothing or as a blank: the combining grapheme joiner, Hangul and
# Khmer fillers, Mongolian variation selectors, the braille blank; variation selectors are ranges (see `_blank`).
_BLANKS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180e\u180f\u2800\u3164\uffa0")
# Ignored by the last scan of `infra_reasons` (kept in the text): combining marks, symbols, spaces other than " ".
_SKELETON_DROPPED = frozenset({"Mn", "Me", "So", "Zs"})

# Where a joiner goes: right after the character a live form starts with, when what follows would make it live.
_BREAKS = [
    # mentions, team mentions, e-mail autolinks: there @ may be followed by . or -, by / (xmpp:) or by \ (as in \.)
    re.compile(r"@(?=[A-Za-z0-9_./\\-])"),
    re.compile(r"#(?=[0-9])"),  # issue and pull request references, owner/repo#1 included
    re.compile(r"(?i)(?<![A-Za-z0-9])GH-(?=[0-9])"),
    re.compile(r"&(?=[#A-Za-z])"),  # HTML entities (&#64; is @)
    re.compile(r":(?=/)"),  # scheme://
    # www. autolinks, also after _; never after a slash (a path), a dot (a dotted name), a letter or a digit
    re.compile(r"(?i)(?<![A-Za-z0-9/.\\])www(?=\.)"),
    re.compile(r"\](?=[(:\[])"),  # inline, reference and full-reference links and images; link definitions
    re.compile(r"~(?=~)"),  # tilde fences, strikethrough
]

# Links and mentions, as tokens: what a model may only repeat when it was shown them. Issue references are not
# tokens: "error #1" is ordinary prose, and `neutralise` makes a reference inert anyway.
_PUNCT_TAIL = ".,;:!?'\")]}/"
_TOKENS = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>()\[\]]+|(?i:www)\.[^\s<>()\[\]]+|@[.-]*[A-Za-z0-9_][A-Za-z0-9_-]*")
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://")
_WWW = re.compile(r"(?<![a-z0-9.-])www\.")


def _blank(ch: str) -> bool:
    o = ord(ch)
    return ch in _BLANKS or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF


def strip_invisible(text: str) -> str:
    """Remove control and format characters (bidi overrides, zero-width), except line breaks; tabs and Unicode line
    or paragraph separators become a space."""
    out = []
    for ch in text:
        if ch == "\n":
            out.append(ch)
        elif ch in _TO_SPACE or unicodedata.category(ch) in ("Zl", "Zp"):
            out.append(" ")
        elif unicodedata.category(ch) not in _DROPPED and not _blank(ch):
            out.append(ch)
    return "".join(out)


def infra_reasons(text: str, deny: DenyList) -> list[str]:
    """What the sanitiser finds in the text, or in it once every invisible character, combining mark, symbol and
    non-ASCII space is gone: nothing the strip keeps may hide an address either."""
    stripped = strip_invisible(text)
    skeleton = "".join(ch for ch in stripped if ch == " " or unicodedata.category(ch) not in _SKELETON_DROPPED)
    return sorted(set(violations(text, deny)) | set(violations(stripped, deny)) | set(violations(skeleton, deny)))


def withhold(text: str, deny: DenyList) -> str:
    """The stripped text, or a withheld marker naming the reasons when it carries an infra detail."""
    reasons = infra_reasons(text, deny)
    return f"withheld ({', '.join(reasons)})" if reasons else strip_invisible(text)


def withhold_lines(text: str, deny: DenyList) -> str:
    """Each line of the (stripped) text, or a withheld marker naming its reasons."""
    return "\n".join(withhold(line, deny) for line in strip_invisible(text).split("\n"))


def withhold_finding(f: Finding, deny: DenyList) -> Finding:
    """The finding with each text, and each diagnosis line, withheld when it carries an infra detail. When the
    texts are clean alone but not joined (a detail split over two lines), every text becomes the marker."""
    title = withhold(f.title, deny)
    diagnosis = withhold_lines(f.diagnosis, deny)
    evidence = [withhold_lines(e, deny) for e in f.evidence]
    joined = infra_reasons("\n".join([title, diagnosis, *evidence]), deny)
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


def _final(text: str, deny: DenyList) -> str:
    """Scan once more after neutralising and cutting: a cut can make one ("/srv/database" cut to "/srv/data")."""
    reasons = infra_reasons(text, deny)
    return f"withheld ({', '.join(reasons)})" if reasons else text


def publishable(f: Finding, deny: DenyList) -> Finding:
    """The finding as a poster may publish it: withheld, neutralised, cut to the finding's limits, scanned again."""
    w = withhold_finding(f, deny)
    out = w.model_copy(
        update={
            "title": _final(_cut(neutralise(w.title), TITLE_MAX_LENGTH), deny),
            "diagnosis": _final(_cut(neutralise(w.diagnosis), DIAGNOSIS_MAX), deny),
            "evidence": [_final(neutralise(e), deny) for e in w.evidence],
        }
    )
    joined = infra_reasons("\n".join([out.title, out.diagnosis, *out.evidence]), deny)
    if joined:  # a cut can also make a detail across two texts ("password: n" cut to "password: ")
        marker = f"withheld ({', '.join(joined)})"
        out = out.model_copy(update={"title": marker[:TITLE_MAX_LENGTH], "diagnosis": marker, "evidence": [marker]})
    return f if out == f else out


def unseen_markup(diagnosis: str, shown: list[str]) -> bool:
    """True when the diagnosis has a link or a mention that none of the shown texts has. Links compare without case,
    scheme or leading `www.`."""
    seen = [_WWW.sub("", _SCHEME.sub("", strip_invisible(s).lower())) for s in shown]
    for token in _TOKENS.findall(strip_invisible(diagnosis)):
        key = _WWW.sub("", _SCHEME.sub("", token.lower())).rstrip(_PUNCT_TAIL)
        if key and not any(key in s for s in seen):
            return True
    return False
