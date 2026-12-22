"""claude-code engine: `claude -p` on the subscription (CLAUDE_CODE_OAUTH_TOKEN), no tools, JSON-schema output.

Guards: refuses to start when any of the `BILLING_VARS` (API key or token, Bedrock, Vertex, Foundry) is set non-empty
(each would bill an API account instead of the subscription; a base URL is cut by the allow-list), requires
CLAUDE_CODE_OAUTH_TOKEN, never passes `--bare`, disables every tool (`--tools ""`), every MCP server
(`--strict-mcp-config`) and every skill or slash command, loads no settings file (`--setting-sources ""`: no `env`
block, `apiKeyHelper`, hook or plugin from user, project or local settings), saves no session to disk
(`--no-session-persistence`: the prompt is not kept under ~/.claude/projects), and runs each call in a fresh
private directory with an allow-listed environment plus the `CHILD_ENV_FORCED` switches (no telemetry, error
reports, auto-update or other non-essential traffic). Any other variable from the environment is cut.
Not guarded: managed (policy) settings, which the CLI always reads.
The work dir base must be absolute, owned by the current user, not group/other-writable and free of CLAUDE.md,
CLAUDE.local.md and .claude; with the default base, so must its app directory (`<cache>/myopenfund-agents`).
Directories above are not checked: the CLI also reads CLAUDE.md there, so the base must not sit under a directory
other users can write (e.g. /tmp).
The call is bounded by `A1Settings.engine_timeout_s` unless `timeout_s` is given.
`effort` (MOF_AGENTS_EFFORT) is passed as `--effort`; unset, the CLI picks the model's default, which reports cannot
name. A refusal (`stop_reason` "refusal") fails the call at once, without retry.
"""

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from myopenfund_agents.core.explanations import Explanations, id_error
from myopenfund_agents.core.prompt import explain_instructions
from myopenfund_agents.engines.base import EngineError, EngineResult
from myopenfund_agents.settings import A1Settings

Runner = Callable[[list[str], str, Mapping[str, str], float], subprocess.CompletedProcess]

TOKEN_VAR = "CLAUDE_CODE_OAUTH_TOKEN"
API_KEY_VAR = "ANTHROPIC_API_KEY"
# Each of these can divert the CLI off the subscription to billed usage (API key auth, Bedrock, Vertex).
BILLING_VARS = (
    API_KEY_VAR, "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
)  # fmt: skip
# ANTHROPIC_BASE_URL and the other provider settings are not refused (some shells set them for other tools):
# the allow-list cuts them, so the child never sees them.
SECRET_VARS = (TOKEN_VAR, API_KEY_VAR, "ANTHROPIC_AUTH_TOKEN")
DEFAULT_MODEL = "default"
EFFORT_VAR = "MOF_AGENTS_EFFORT"
EFFORTS = ("low", "medium", "high", "xhigh", "max")  # the CLI's `--effort` levels
REASON_CHARS = 300  # longest slice of CLI output quoted in an error message


# The only parent variables the child sees: what the CLI needs to run on the subscription and reach the network
# (proxy, CA certificates), plus the usual POSIX and Windows process basics; nothing else (no MCP or GitHub token,
# no cloud credentials). `LC_*` variables are passed too.
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY")
CHILD_ENV_VARS = frozenset(
    (
        "PATH", "HOME", "LANG", "TMPDIR", "XDG_CONFIG_HOME", "USER", "LOGNAME", "SHELL", "TZ",
        TOKEN_VAR, "CLAUDE_CONFIG_DIR",
        *_PROXY_VARS, *(var.lower() for var in _PROXY_VARS),
        "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR",
        "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PATHEXT", "COMSPEC", "TEMP", "TMP",
    )
)  # fmt: skip
# Set in the child whatever the parent says: a nightly job sends nothing but the request itself.
CHILD_ENV_FORCED = {
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "DISABLE_AUTOUPDATER": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
}
WORKDIR_VAR = "MOF_AGENTS_CLAUDE_WORKDIR"
APP_DIR = "myopenfund-agents"


def child_env(env: Mapping[str, str]) -> dict[str, str]:
    """The allow-listed subset of `env` handed to `claude -p`, plus `CHILD_ENV_FORCED`."""
    kept = {key: value for key, value in env.items() if key in CHILD_ENV_VARS or key.startswith("LC_")}
    return {**kept, **CHILD_ENV_FORCED}


def work_dirs(env: Mapping[str, str]) -> list[Path]:
    """The directories this app owns, outermost first; the last is the base of the per-call directories:
    `MOF_AGENTS_CLAUDE_WORKDIR` alone, else `<cache>/myopenfund-agents` and its `run`, where `<cache>` is
    `$XDG_CACHE_HOME`, else `~/.cache`. Never the shared temp dir: the CLI reads CLAUDE.md in parent directories."""
    if env.get(WORKDIR_VAR):
        chosen = Path(env[WORKDIR_VAR]).expanduser()
        if not chosen.is_absolute():  # a relative base would follow whatever directory the process starts in
            raise EngineError(f"claude-code: {WORKDIR_VAR} must be an absolute path")
        return [chosen]
    cache = env.get("XDG_CACHE_HOME")
    if cache and Path(cache).is_absolute():  # the XDG spec says to ignore a relative path
        root = Path(cache)
    else:
        root = (Path(env["HOME"]) if env.get("HOME") else Path.home()) / ".cache"
    if not root.is_absolute():  # a relative HOME would follow whatever directory the process starts in
        raise EngineError("claude-code: the work dir base must be an absolute path; set HOME or XDG_CACHE_HOME")
    return [root / APP_DIR, root / APP_DIR / "run"]


def work_base(env: Mapping[str, str]) -> Path:
    """Where the per-call directories go (see `work_dirs`)."""
    return work_dirs(env)[-1]


PLANTED = ("CLAUDE.md", "CLAUDE.local.md", ".claude")  # what the CLI would read in the parent of the per-call directory


def check_base(base: Path) -> None:
    """Refuse a work base another user could write to or has already seeded with CLAUDE.md or .claude: `mkdir` with
    `exist_ok` keeps an existing directory's owner and mode. The owner and mode check is POSIX only. Parent
    directories are not checked: the base must not sit under a directory other users can write (e.g. /tmp)."""
    if hasattr(os, "getuid"):
        info = base.stat()
        if info.st_uid != os.getuid():
            raise EngineError(f"claude-code: the work dir base {base} is not owned by the current user")
        if info.st_mode & 0o022:
            raise EngineError(f"claude-code: group or others can write to the work dir base {base}; chmod it 700")
    for name in PLANTED:
        if os.path.lexists(base / name):
            raise EngineError(f"claude-code: the work dir base {base} contains {name}; remove it")


def _run(cmd: list[str], stdin_text: str, env: Mapping[str, str], timeout_s: float) -> subprocess.CompletedProcess:
    """Run in a fresh private (0700) directory under `work_base(env)`, removed afterwards, so no planted CLAUDE.md
    or .claude/settings.json is picked up; the child gets only `child_env(env)`."""
    dirs = work_dirs(env)
    dirs[0].parent.mkdir(parents=True, exist_ok=True)  # not ours (e.g. ~/.cache): its mode is left to the user
    for owned in dirs:
        owned.mkdir(mode=0o700, exist_ok=True)  # leaves an existing directory as it is, hence the check
        check_base(owned)
    base = dirs[-1]
    with tempfile.TemporaryDirectory(prefix="mof-claude-", dir=base, ignore_cleanup_errors=True) as workdir:
        return subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            errors="replace",  # undecodable bytes must not raise UnicodeDecodeError
            timeout=timeout_s,
            cwd=workdir,
            env=child_env(env),
            check=False,
        )


def check_env(env: Mapping[str, str]) -> None:
    """Refuse an environment that would bill the API or has no subscription token. Never quotes the values."""
    for var in BILLING_VARS:
        if env.get(var):
            raise EngineError(f"claude-code: {var} is set; unset it (claude-code must run on the subscription)")
    if not env.get(TOKEN_VAR):
        raise EngineError(f"claude-code: {TOKEN_VAR} is required (run `claude setup-token` to create one)")


def _short(text: str) -> str:
    """The text on one line, cut between two words: `triage` scans the message, and half of an address, a host, a path
    or a token would pass that scan."""
    text = " ".join(text.split())
    return text if len(text) <= REASON_CHARS else text[:REASON_CHARS].rpartition(" ")[0] + "…"


class CLIError(EngineError):
    """The CLI itself reported `is_error` (rate limit, auth, execution error): not retried."""


class RefusalError(CLIError):
    """The model declined to answer (`stop_reason` "refusal"): the same input to the same model would be declined
    again, so it is not retried, and it is never reported as an invalid answer."""


_CATEGORY_MAX = 40  # longest refusal category quoted; the documented ones are short snake_case names


def _refusal(data: dict[str, Any]) -> RefusalError:
    details = data.get("stop_details")
    category = details.get("category") if isinstance(details, dict) else None
    plain = isinstance(category, str) and 0 < len(category) <= _CATEGORY_MAX and category.isascii()
    plain = plain and category.replace("_", "").isalnum()
    shown = f", category {category}" if plain else ""
    return RefusalError(f"the model refused to answer (stop_reason refusal{shown})")


class AnswerError(EngineError):
    """The model's answer is unusable. `str()` is the detailed reason (logs, EngineError); `feedback` is what the
    model is told on the next attempt: fixed wording and our own field names only, never its text or the CLI's."""

    def __init__(self, detail: str, feedback: str) -> None:
        super().__init__(detail)
        self.feedback = feedback


NOT_JSON = "not valid JSON"


REQUIRED = ("explanations", "observations")


def _field_names() -> frozenset[str]:
    """Every property name of the schema: the only strings of a validation error that are ours."""
    schema = Explanations.model_json_schema()
    names = set(schema.get("properties", {}))
    for definition in schema.get("$defs", {}).values():
        names |= set(definition.get("properties", {}))
    return frozenset(names)


def _schema_feedback(exc: ValidationError, limit: int) -> str:
    known = _field_names()
    places: list[str] = []
    kinds: list[str] = []
    for error in exc.errors()[:limit]:
        loc = error["loc"][:-1] if error["type"] == "extra_forbidden" else error["loc"]  # the last one is the model's
        place = ""
        for part in loc:
            place += f"[{part}]" if isinstance(part, int) else (f".{part}" if part in known else "")
        places.append(place.lstrip(".") or "the top level")
        kinds.append(error["type"])
    return f"does not match the schema at: {', '.join(places)} ({', '.join(sorted(set(kinds)))})"


def _validate(data: Any, where: str, limit: int) -> Explanations:
    # Both keys are required: a bare {} or a missing key is never "nothing to explain" (Review Focus 3).
    missing = [key for key in REQUIRED if not isinstance(data, dict) or key not in data]
    if missing:
        names = " and ".join(repr(key) for key in REQUIRED)
        raise AnswerError(f"{where} has no {names} key", f"missing key(s): {', '.join(missing)}")
    try:
        return Explanations.model_validate(data)
    except ValidationError as exc:
        raise AnswerError(f"{where} does not match the schema: {_short(str(exc))}", _schema_feedback(exc, limit)) from exc


def _loads(text: str, detail: str) -> Any:
    """json.loads that fails only with AnswerError: a huge integer (ValueError) or deep nesting (RecursionError)
    is an invalid answer like any other."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise AnswerError(detail, NOT_JSON) from exc


def _envelope(stdout: str) -> dict[str, Any]:
    data = _loads(stdout, f"output is not JSON: {_short(stdout) or '(empty)'}")
    if not isinstance(data, dict):
        raise AnswerError(f"output is not a JSON object: {_short(stdout)}", NOT_JSON)
    return data


def _identity(value: Any) -> Any:
    return value


def _parse_data(data: dict[str, Any], limit: int, clean: Callable[[Any], Any] = _identity) -> Explanations:
    """The answer of the envelope: `structured_output`, else the outermost {…} in `result` (decoded, then `clean`ed)."""
    if data.get("stop_reason") == "refusal":  # checked first: a refusal may also be flagged is_error
        raise _refusal(data)
    if data.get("is_error"):
        detail = data.get("result")
        detail = _short(detail) if isinstance(detail, str) else ""
        raise CLIError(f"CLI error ({data.get('subtype', 'unknown')}): {detail}".rstrip(": "))
    structured = data.get("structured_output")
    if isinstance(structured, dict):
        return _validate(structured, "structured_output", limit)
    result = data.get("result")
    if isinstance(result, str):
        start, end = result.find("{"), result.rfind("}")
        if start != -1 and end > start:
            obj = _loads(result[start : end + 1], f"result holds no valid JSON object: {_short(result)}")
            return _validate(clean(obj), "result", limit)
    raise AnswerError("output holds neither structured_output nor a JSON object in result", NOT_JSON)


def parse_explanations(stdout: str) -> Explanations:
    return _parse_data(_envelope(stdout), A1Settings.feedback_errors_max)


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _input_tokens(usage: dict[str, Any]) -> int | None:
    """Every input token; the CLI reports cached prompt tokens apart from `input_tokens`."""
    base = _int_or_none(usage.get("input_tokens"))
    if base is None:
        return None
    cached = ("cache_creation_input_tokens", "cache_read_input_tokens")
    return base + sum(_int_or_none(usage.get(name)) or 0 for name in cached)


def _usage_of(data: Any) -> tuple[int | None, int | None, int | None, int | None]:
    """Input (every class), output, cache read and cache write tokens of one attempt, when its output is a JSON
    envelope that reports them. The two cache classes are parts of the input."""
    usage = data.get("usage") if isinstance(data, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    return (
        _input_tokens(usage),
        _int_or_none(usage.get("output_tokens")),
        _int_or_none(usage.get("cache_read_input_tokens")),
        _int_or_none(usage.get("cache_creation_input_tokens")),
    )


def _add(total: int | None, value: int | None) -> int | None:
    return total if value is None else (value if total is None else total + value)


def _model_used(data: dict[str, Any], configured: str) -> str:
    """The model(s) the CLI says answered, so a report never says only `default`."""
    used = data.get("modelUsage")
    return "+".join(sorted(used)) if isinstance(used, dict) and used else configured


class ClaudeCodeEngine:
    name = "claude-code"

    def __init__(
        self,
        settings: A1Settings,
        model: str = DEFAULT_MODEL,
        binary: str = "claude",
        timeout_s: float | None = None,
        env: Mapping[str, str] | None = None,
        runner: Runner = _run,
        effort: str | None = None,
    ) -> None:
        if effort is not None and effort not in EFFORTS:
            raise EngineError(f"claude-code: {EFFORT_VAR} must be one of {', '.join(EFFORTS)}, got {effort!r}")
        self.model = model
        self.effort = effort
        self._settings = settings
        self._binary = binary
        self._timeout_s = settings.engine_timeout_s if timeout_s is None else timeout_s
        self._env: Mapping[str, str] = os.environ if env is None else env
        self._runner = runner
        check_env(self._env)

    def explain_command(self) -> list[str]:
        cmd = [
            self._binary,
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(Explanations.model_json_schema(), separators=(",", ":")),
            "--tools",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--system-prompt",
            explain_instructions(self._settings),
        ]
        if self.model != DEFAULT_MODEL:
            cmd += ["--model", self.model]
        if self.effort is not None:  # unset: the CLI's default for the model, which reports cannot name
            cmd += ["--effort", self.effort]
        return cmd

    def _redact(self, text: str) -> str:
        """Remove secret values from CLI output before anything is parsed, shortened or quoted."""
        for var in SECRET_VARS:
            secret = self._env.get(var)
            if secret:
                text = text.replace(secret, "<redacted>")
        return text

    def _redact_decoded(self, value: Any) -> Any:
        """Redact the decoded strings (keys included) of a parsed JSON value, in place and without recursion:
        `\\u` escapes hide a token from the text replacement."""
        if isinstance(value, str):
            return self._redact(value)
        stack = [value]
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                pairs = list(enumerate(node))
            elif isinstance(node, dict):
                pairs = list(node.items())
                node.clear()
            else:
                continue
            for key, item in pairs:
                if isinstance(item, str):
                    item = self._redact(item)
                elif isinstance(item, list | dict):
                    stack.append(item)
                if isinstance(node, list):
                    node[key] = item
                else:
                    node[self._redact(key)] = item
        return value

    def _fail(self, message: str) -> EngineError:
        return EngineError(f"{self.name} ({self.model}): {self._redact(message)}")

    def explain(self, prompt: str, ids: frozenset[str]) -> EngineResult:
        """Run the CLI until its answer parses and passes `id_error`, telling the model why an answer was rejected.

        The feedback is fixed wording about the last attempt only (see AnswerError); a failed process is retried
        with the original prompt. Seconds and tokens add up over every attempt."""
        cmd = self.explain_command()
        attempts = self._settings.max_schema_retries + 1
        limit = self._settings.feedback_errors_max
        reason, feedback = "", None
        tokens_in: int | None = None
        tokens_out: int | None = None
        cache_read: int | None = None
        cache_write: int | None = None
        start = time.monotonic()
        for attempt in range(attempts):
            sent = prompt
            if feedback:
                sent += f"\nYour previous answer was rejected: {feedback}.\nAnswer again, fixing this.\n"
            try:
                completed = self._runner(cmd, sent, self._env, self._timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise self._fail(f"timed out after {self._timeout_s:g} s") from exc
            except (OSError, ValueError) as exc:  # binary missing; ValueError covers UnicodeDecodeError
                raise self._fail(f"cannot run {self._binary!r}: {type(exc).__name__}: {exc}") from exc
            stdout = self._redact(completed.stdout or "")
            stderr = _short(self._redact(completed.stderr or ""))
            feedback = None
            try:
                data = self._redact_decoded(_envelope(stdout))
                used_in, used_out, used_read, used_write = _usage_of(data)
                tokens_in = _add(tokens_in, used_in)
                tokens_out = _add(tokens_out, used_out)
                cache_read = _add(cache_read, used_read)
                cache_write = _add(cache_write, used_write)
                parsed = _parse_data(data, limit, self._redact_decoded)
            except CLIError as exc:  # rate limit, auth, execution error, refusal: fail fast, no retry
                raise self._fail(f"{exc} (exit code {completed.returncode})") from exc
            except EngineError as exc:
                reason = str(exc)
                if completed.returncode != 0:
                    reason = f"exit code {completed.returncode}: {reason}" + (f"; stderr: {stderr}" if stderr else "")
                else:
                    feedback = exc.feedback if isinstance(exc, AnswerError) else NOT_JSON
                continue
            if completed.returncode != 0:
                reason = f"exit code {completed.returncode}" + (f"; stderr: {stderr}" if stderr else "")
                continue
            problem = id_error(parsed, ids, self._settings)
            if problem:
                reason = feedback = problem
                continue
            return EngineResult(
                engine=self.name,
                model=_model_used(data, self.model),
                seconds=time.monotonic() - start,
                retries=attempt,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                explanations=parsed,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                effort=self.effort,
            )
        raise self._fail(f"no valid explanations after {attempts} attempts; last failure: {reason}")
