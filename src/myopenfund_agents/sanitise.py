"""Fail-closed sanitiser: detects infrastructure details; never edits text, never echoes matches."""

from __future__ import annotations

import dataclasses
import ipaddress
import re
import tomllib
from bisect import bisect_left
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path, PurePath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_V4_NETS = [
    ipaddress.ip_network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16")
]
_V6_NETS = [ipaddress.ip_network(n) for n in ("::1/128", "fc00::/7", "fe80::/10")]

_V4_RUN_RE = re.compile(r"[0-9]+(?:\.[0-9]+)+")
_V6_RUN_RE = re.compile(r"[0-9A-Fa-f:.]+")
_V6_MAX_LEN = 45
_CRED_WORDS = r"(?:api[_-]?key|apikey|token|secret|password|passwd)"
_CREDENTIAL_RE = re.compile(
    r"""(?:""" + _CRED_WORDS + r"""\\?["']?\s*[:=]|pwd\\?["']?\s*=)\s*\\?["']?[^\s"']{6,}""", re.I
)
_CRED_KEYS = (
    "password", "passwd", "pwd", "secret", "token", "api_key", "apikey", "api-key",
    "access_token", "auth_token", "secret_key", "client_secret", "authorization", "cookie", "set-cookie",
)  # fmt: skip
_USERINFO_RE = re.compile(r"[a-z][a-z0-9+.-]{0,30}://(?:[^/\s@:]{0,256}:[^\s@]{1,512}|[A-Za-z0-9_-]{8,128})@", re.I)
# A database or cache DSN names a deployment's user even without a password (postgresql://marc@db).
_DSN_USER_RE = re.compile(
    r"(?<![\w+.-])(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|clickhouse|mssql|sqlserver)"
    r"(?:\+[a-z0-9]{1,20})?://[A-Za-z0-9._%-]{1,128}(?::[^\s@/]{0,512})?@",
    re.I,
)
_BASIC_RE = re.compile(r"""authorization\\?["']?\s*[:=]\s*\\?["']?basic\s+[A-Za-z0-9+/=._~-]{6,}""", re.I)
_BEARER_RE = re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{8,}", re.I)
_GITHUB_RE = re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
_SIGNED_RE = re.compile(r"(?:x-amz-signature|signature|sig|token)=[^\s&\"']{8,}", re.I)
# The lookbehinds let a match start only at the start of a token, which keeps every scan linear.
_AWS_KEY_RE = re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:[A-Z0-9]{1,20} ){0,4}PRIVATE KEY(?: BLOCK)?-----")
_ANTHROPIC_RE = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}")
_JWT_RE = re.compile(r"(?<![\w-])eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}")
_SLACK_RE = re.compile(r"(?<![\w-])(?:xox[abposre]|xapp)-[A-Za-z0-9-]{10,}|hooks\.slack\.com/services/", re.I)
# a Cookie header in any form (`Cookie: a=b`, `'Cookie': 'a=b'`, `cookie=a=b`): any name=value pair, any length
_COOKIE_RE = re.compile(
    r"""(?<![\w-])(?:set-)?cookie\\?["']?\s{0,8}[:=]\s{0,8}\\?["']?[^\s=;"']{1,128}=""", re.I
)
# A home directory, wherever a deployment keeps it: built in, so an empty path_roots still fails closed. A site
# that uses `/home/...` as a URL path (`/home/html/index.en.html`) lists those directories in the deny-list's
# public_paths. A URL (`file:`, `sqlite:`) may write the path after up to five slashes.
_HOME_RE = re.compile(
    r"(?<![\w./-])/{1,5}(?:(?:var|export)/)?(?:(?P<dir>(?i:home|users)/[A-Za-z0-9._-]+)|root(?![\w-]))"
    r"|(?i:(?<![A-Za-z])[a-z]:\\users\\[^\\\s]+)"
)
_VPN_HOST_RE = re.compile(r"\.(?:ts\.net|tailscale\.net|netbird\.cloud|netbird\.selfhosted)(?![\w-])", re.I)
# Not after `//`: that is a URL's user, a credential check's business. `mailto:` and `From:` addresses are emails.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])(?<!//)[A-Za-z0-9._%+-]{1,64}@"
    r"(?P<domain>[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,8}\.[A-Za-z]{2,24})(?![\w-])"
)
# reason -> pattern, for the patterns that name their own reason
_NAMED = (
    ("aws_key", _AWS_KEY_RE),
    ("private_key", _PRIVATE_KEY_RE),
    ("anthropic_key", _ANTHROPIC_RE),
    ("jwt", _JWT_RE),
    ("slack_token", _SLACK_RE),
    ("cookie", _COOKIE_RE),
    ("vpn_host", _VPN_HOST_RE),
)


_PUBLIC_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/?")


class DenyList(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    hosts: list[str] = Field(default_factory=list)
    path_roots: list[str] = Field(default_factory=list)
    # Email addresses at these domains (or their subdomains) are public, e.g. a site's webmaster in an error page.
    public_email_domains: list[str] = Field(default_factory=list)
    # Home-level directories a site uses as URL paths (`/home/html`): whole directory names, never prefixes.
    public_paths: list[str] = Field(default_factory=list)

    @field_validator("public_paths")
    @classmethod
    def _home_level(cls, value: list[str]) -> list[str]:
        bad = [p for p in value if not _PUBLIC_PATH_RE.fullmatch(p)]
        if bad:
            raise ValueError(f"public_paths: each entry is /home/<dir> or /Users/<dir>, got {len(bad)} other(s)")
        return value

    @classmethod
    def load(cls, path: str | Path | None) -> DenyList:
        if path is None:
            return cls()
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        unknown = sorted(set(data) - set(cls.model_fields))
        if unknown:
            raise ValueError(f"unknown deny-list keys: {', '.join(unknown)}")
        return cls(**data)


def _v4_private(ip: ipaddress.IPv4Address) -> bool:
    return any(ip in n for n in _V4_NETS)


def _v6_private(ip: ipaddress.IPv6Address) -> bool:
    if ip.ipv4_mapped is not None:
        return _v4_private(ip.ipv4_mapped)
    return any(ip in n for n in _V6_NETS)


def _octet(x: str) -> int:
    z = x.lstrip("0")
    if not z:
        return 0
    return int(z) if len(z) <= 3 else 999  # over-long components are never an address octet


@lru_cache(maxsize=8192)
def _v6_private_text(cand: str) -> bool:
    try:
        return _v6_private(ipaddress.IPv6Address(cand))
    except ValueError:
        return False


def _v6_run_private(run: str) -> bool:
    colons = [i for i, c in enumerate(run) if c == ":"]
    if len(colons) < 2:
        return False
    ks = range(2, 9) if "::" in run else ((6, 7) if "." in run else (7,))
    starts = [0] + [i + 1 for i, c in enumerate(run) if c in ":."]
    for s in starts:
        j = bisect_left(colons, s)
        for k in ks:
            if j + k - 1 >= len(colons):
                break
            ck = colons[j + k - 1]
            if ck - s >= _V6_MAX_LEN:
                break
            nxt = colons[j + k] if j + k < len(colons) else len(run)
            for e in range(ck + 1, min(nxt, s + _V6_MAX_LEN) + 1):
                if (e == nxt or run[e] == ".") and _v6_private_text(run[s:e]):
                    return True
    return False


def _has_private_ip(text: str) -> bool:
    for m in _V4_RUN_RE.finditer(text):
        octets = [_octet(x) for x in m.group().split(".")]
        for i in range(len(octets) - 3):
            win = octets[i : i + 4]
            if max(win) <= 255 and _v4_private(ipaddress.IPv4Address(bytes(win))):
                return True
    return any(_v6_run_private(m.group()) for m in _V6_RUN_RE.finditer(text))


def _path_hit(root: str, text: str) -> bool:
    if not root:
        return False
    bare = root.rstrip("/")
    if not bare:
        return root in text
    return re.search(re.escape(bare) + r"(?:(?![\w.-])|(?=\.+(?![\w-])))", text) is not None


# What may follow a public path in the same token and still hide a home path: `..`, or another home or /root.
_GLUED_RE = re.compile(r"/\.\.|/(?i:home|users)/|/root(?![\w-])")
_TOKEN_END_RE = re.compile(r"[\s\"'<>]|$")


def _public_home(m: re.Match[str], text: str, public: set[str]) -> bool:
    """A `/home/<dir>` or `/Users/<dir>` match the deny-list names as a public URL path, with nothing glued after it
    in the same token that could reach another home (`/home/html/../alice`); `/root` and Windows never."""
    found = m.group("dir")
    if found is None or "/" + found not in public:
        return False
    end = _TOKEN_END_RE.search(text, m.end()).start()
    return _GLUED_RE.search(text, m.end(), end) is None


_GOES_ON_RE = re.compile(r"[.@][\w-]")


def _public_email(m: re.Match[str], text: str, deny: DenyList) -> bool:
    """The address is at a public domain, and the domain really ends there: the regex may have stopped early on a
    longer host (`w@ecb.europa.eu.my_host.lan`), which is never public."""
    if _GOES_ON_RE.match(text, m.end()):
        return False
    d = m.group("domain").lower()
    allowed = [p.lower().lstrip(".") for p in deny.public_email_domains if p.strip(".")]
    return any(d == p or d.endswith("." + p) for p in allowed)


def violations(text: str, deny: DenyList) -> list[str]:
    """Sorted unique reason names; never the matched value."""
    found: set[str] = set()
    if _has_private_ip(text):
        found.add("private_ip")
    if _CREDENTIAL_RE.search(text) or _USERINFO_RE.search(text) or _BASIC_RE.search(text) or _DSN_USER_RE.search(text):
        found.add("credential")
    if _BEARER_RE.search(text):
        found.add("bearer")
    if _GITHUB_RE.search(text):
        found.add("github_token")
    if _SIGNED_RE.search(text):
        found.add("signed_url")
    found.update(reason for reason, pattern in _NAMED if pattern.search(text))
    public = {p.rstrip("/") for p in deny.public_paths}
    if any(not _public_home(m, text, public) for m in _HOME_RE.finditer(text)):
        found.add("home_path")
    if any(not _public_email(m, text, deny) for m in _EMAIL_RE.finditer(text)):
        found.add("email")
    low = text.lower()
    if any(h and h.lower() in low for h in deny.hosts):
        found.add("deny_host")
    if any(_path_hit(p, text) for p in deny.path_roots):
        found.add("deny_path")
    return sorted(found)


def _as_text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, (bytes, bytearray)):
        return bytes(x).decode("utf-8", errors="replace")
    return str(x)


def _key_leaves(k: Any) -> list[str] | None:
    """Text leaves of a dict key, or None when the key contains an unsupported type."""
    if isinstance(k, (str, bytes, bytearray)):
        return [_as_text(k)]
    if k is None or isinstance(k, (bool, int, float)):
        return []
    if isinstance(k, (tuple, frozenset)):
        leaves: list[str] = []
        for x in k:
            sub = _key_leaves(x)
            if sub is None:
                return None
            leaves += sub
        return leaves
    return None


def _is_cred_key(key: str) -> bool:
    k = key.lower()
    return any(k == w or k.endswith(("_" + w, "-" + w)) for w in _CRED_KEYS)


def check_tree(obj: Any, deny: DenyList, where: str = "$", _cred: bool = False) -> list[str]:
    """Walk an object; return '<json path>: <reason>' per violation, in walk order.

    Fails closed: only None/bool/int/float/str/bytes/containers/pydantic models/dataclasses/paths are
    understood; any other type is reported as ``unsupported_type``.
    """
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    elif isinstance(obj, PurePath):
        obj = str(obj)
    out: list[str] = []
    if obj is None or isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if _cred and (isinstance(obj, float) or obj.bit_length() > 64 or abs(obj) >= 100_000):
            out.append(f"{where}: credential")
        return out
    if isinstance(obj, (str, bytes, bytearray)):
        text = _as_text(obj)
        reasons = set(violations(text, deny))
        if _cred and len(text) >= 6:
            reasons.add("credential")
        return [f"{where}: {r}" for r in sorted(reasons)]
    if isinstance(obj, (dict, list, tuple, set, frozenset)):
        if _cred and obj:
            out.append(f"{where}: credential")
        if isinstance(obj, dict):
            for k, v in obj.items():
                leaves = _key_leaves(k)
                if leaves is None:
                    child = f"{where}.<{type(k).__name__}>"
                    out.append(f"{child}: unsupported_type")
                    out += check_tree(v, deny, child, _cred=_cred)
                    continue
                child = f"{where}.{k if isinstance(k, str) else _as_text(k)}"
                for leaf in leaves:
                    out += [f"{child}: {r}" for r in violations(leaf, deny)]
                out += check_tree(v, deny, child, _cred=_cred or any(_is_cred_key(x) for x in leaves))
        else:
            for i, v in enumerate(obj):
                out += check_tree(v, deny, f"{where}[{i}]", _cred=_cred)
        return out
    return [f"{where}: unsupported_type"]


def redact_paths(found: Iterable[str], deny: DenyList) -> list[str]:
    """Keep '<path>: <reason>' from check_tree; a path that itself carries an infra detail (a dict key) is masked."""
    out = []
    for item in found:
        path, _, reason = item.rpartition(": ")
        out.append(f"{'<redacted path>' if violations(path, deny) else path}: {reason}")
    return out


def withheld(text: str, deny: DenyList) -> str:
    """The text, or a marker naming the reasons when it carries an infra detail."""
    reasons = violations(text, deny)
    return f"withheld ({', '.join(reasons)})" if reasons else text


def error_text(exc: BaseException, deny: DenyList, max_chars: int | None = None) -> str:
    """The error text cut to ``max_chars``, or a withheld marker (cut too) when it carries an infra detail.

    The full text is scanned, so a detail the cut would hide half of is caught, and so is the cut one, which may
    read as a detail the full text was not ("/srv/data" in "/srv/database"). The result is always clean.
    Never raises: an exception whose text cannot be read gives its type name."""
    name = type(exc).__name__
    try:
        text = str(exc)
        reasons = violations(text, deny)
    except Exception:  # noqa: BLE001 - a hostile __str__ must not break the caller; the type name says enough
        text, reasons = name, violations(name, deny)
    reasons = reasons or violations(text[:max_chars], deny)
    if not reasons:
        return text[:max_chars]
    for marker in (f"{name}: withheld ({', '.join(reasons)})", "withheld"):
        if not violations(marker[:max_chars], deny):
            return marker[:max_chars]
    return ""
