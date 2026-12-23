# Engines

The code decides which findings a night has; the engine only explains them. It gets a short text summary of the
night and the detected findings, and returns schema-validated explanations, each with quotes the code checks
against the summary and the findings' evidence. Without an engine, or when it fails, the same alerts go out with "No explanation.". The
engine is chosen **by environment only**; nothing in the code or the bench picks a model.

| Variable | Meaning |
|---|---|
| `MOF_AGENTS_ENGINE` | `pydantic-ai` (default) or `claude-code` |
| `MOF_AGENTS_MODEL` | model name (required for `pydantic-ai`; optional for `claude-code`, required for a `prod` bench) |
| `MOF_AGENTS_OUTPUT_MODE` | `pydantic-ai` only: how the model returns its answer, `tool` (a tool call, default), `native` (the endpoint's JSON-schema response format) or `prompted` (JSON asked for in the prompt, read from the text); try `native` or `prompted` for a small local model that handles tool calls badly; refused with `claude-code` |
| `MOF_AGENTS_EFFORT` | `claude-code` only: `low`, `medium`, `high`, `xhigh` or `max`, passed as `--effort`; unset, the CLI uses the model's default (required for a `prod` bench); refused with `pydantic-ai` |
| `MOF_AGENTS_BASE_URL` | OpenAI-compatible endpoint (`pydantic-ai` only) |
| `MOF_AGENTS_API_KEY` | key for that endpoint (`pydantic-ai` with `MOF_AGENTS_BASE_URL` only) |
| `MOF_AGENTS_ALLOW_PAID_API` | `true` to accept a `pydantic-ai` model string without `MOF_AGENTS_BASE_URL` (billed to a provider key) |
| `MOF_AGENTS_CLAUDE_WORKDIR` | parent of the per-call working directories (`claude-code` only; default `~/.cache/myopenfund-agents/run`) |

## Three ways to plug a model

### 1. A local model (free, private)

Any OpenAI-compatible server works, for example Ollama:

```sh
export MOF_AGENTS_ENGINE=pydantic-ai
export MOF_AGENTS_BASE_URL=http://localhost:11434/v1
export MOF_AGENTS_MODEL=qwen3:8b
```

No key is needed for a local server. For a hosted OpenAI-compatible endpoint, also set `MOF_AGENTS_API_KEY`.

### 2. Your own API key

Leave `MOF_AGENTS_BASE_URL` unset and give a pydantic-ai model string; the key is read from the
provider's usual variable:

```sh
export MOF_AGENTS_ENGINE=pydantic-ai
export MOF_AGENTS_MODEL=openai:gpt-4o-mini
export OPENAI_API_KEY=<your key>
export MOF_AGENTS_ALLOW_PAID_API=true
```

Without `MOF_AGENTS_ALLOW_PAID_API=true` this path is refused: a key left in the environment for another tool must
never bill by accident.

The package ships the OpenAI provider only; another provider's model string needs its pydantic-ai extra
installed alongside. Every call is billed to your key.

### 3. A Claude subscription (`claude -p`)

```sh
export MOF_AGENTS_ENGINE=claude-code
export CLAUDE_CODE_OAUTH_TOKEN=<token from `claude setup-token`>
unset ANTHROPIC_API_KEY
# optional: export MOF_AGENTS_MODEL=<model id or alias>
# optional: export MOF_AGENTS_EFFORT=<low|medium|high|xhigh|max>
```

The engine runs the `claude` CLI with no tools, no MCP server, no skill or slash command
(`--disable-slash-commands`), no settings file (`--setting-sources ""`: no `env` block, `apiKeyHelper`, hook or
plugin from user, project or local settings; a `model` set there is ignored too, so `default` is the CLI's own
default) and no session saved to disk (`--no-session-persistence`: the prompt is not kept under
`~/.claude/projects`). Checked offline on CLI 2.1.353; a user `~/.claude/CLAUDE.md` did not reach the request either.
Managed (policy) settings still apply. It refuses to start when `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
`CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX` or `CLAUDE_CODE_USE_FOUNDRY` is set (any of them would bill an
API account instead of the subscription), and when `CLAUDE_CODE_OAUTH_TOKEN` is missing. Each call runs in a fresh private (0700) directory, removed afterwards, under
`MOF_AGENTS_CLAUDE_WORKDIR` if set, else `$XDG_CACHE_HOME/myopenfund-agents/run`, else
`~/.cache/myopenfund-agents/run` (never the shared temp directory, since the CLI also reads a `CLAUDE.md` in parent
directories). Point `MOF_AGENTS_CLAUDE_WORKDIR` only at a directory you alone can write, never a shared location:
the setting must be an absolute path (`~` is expanded), and the engine refuses to run when the base is not owned by
you, is writable by group or others, or contains a `CLAUDE.md`, `CLAUDE.local.md` or `.claude` entry. With the
default base the same holds for its app directory (`<cache>/myopenfund-agents`); both are created 0700, and a
relative `HOME` is refused. Upgrading: an app directory an older version created with group write (Linux with
umask 002) is now refused; `chmod 700` it once. Known limit: the directories above are not checked, and the CLI also reads `CLAUDE.md` from them, so the base must
not sit under a directory other users can write (such as `/tmp`).
The CLI sees only an allow-list of variables: `CLAUDE_CODE_OAUTH_TOKEN`, `CLAUDE_CONFIG_DIR`, proxy
and CA settings (`HTTP(S)_PROXY`, `NO_PROXY`, `ALL_PROXY` in either case, `NODE_EXTRA_CA_CERTS`, `SSL_CERT_FILE`,
`SSL_CERT_DIR`) and process basics (`PATH`, `HOME`, `LANG`, `LC_*`, `TMPDIR`, `XDG_CONFIG_HOME`, `USER`, `LOGNAME`,
`SHELL`, `TZ`; on Windows `SYSTEMROOT`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `PATHEXT`, `COMSPEC`, `TEMP`,
`TMP`); no other variable (MCP or GitHub token, cloud credentials) reaches it. So beyond the variables above, any
other billing or endpoint variable set in the environment (another provider switch, `ANTHROPIC_BASE_URL`) is cut
too. The child always gets `DISABLE_TELEMETRY`, `DISABLE_ERROR_REPORTING`, `DISABLE_AUTOUPDATER` and
`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` set to `1`. Reports name the model that answered, also when none is configured. Unset, `MOF_AGENTS_EFFORT` leaves the
effort to the CLI's default for the model, which no report can name; set it to measure or run a known effort.
A refusal (the CLI reports `stop_reason` `refusal`) fails the call at once, without retry: the same input to the
same model would be declined again. The error says `refused` (with the refusal category when the CLI gives one),
never "not valid JSON", and the alert goes out unexplained. The token counts keep the cache classes apart: input
tokens count every prompt token, and the cache read and cache write tokens are reported as parts of them.

> A subscription is for your **own, individual use**: run this engine on your own machine for your own
> instance only. Do not share a token, put it in CI, or serve other people with it; use an API key for that.

## A1 settings (`MOF_AGENTS_A1_*`)

Every threshold is a setting, overridden by `MOF_AGENTS_A1_<NAME>` (for example
`MOF_AGENTS_A1_VOLUME_DROP_RATIO=0.3`). An out-of-range value stops the run with an error naming the
variable: decimal settings must be finite and above 0 (`TEMPERATURE` may be 0), whole-number settings
must be 0 or more (`VOLUME_WINDOW_NIGHTS`, `SUMMARY_CHAR_BUDGET` and `ERROR_SAMPLE_MAX_CHARS` at least 1;
`MAX_SCHEMA_RETRIES` at most 10, so one night never makes more than 11 model calls).
`EXPLAIN_GREEN_NIGHTS` and `DROP_UNSEEN_MARKUP` take `true`/`false` (also `1`/`0`, `yes`/`no`, `on`/`off`).
There is no "no timeout" value for `ENGINE_TIMEOUT_S`: set a large number instead.
Combinations that would silently turn a detection off are refused too, with an error naming both settings:
`VOLUME_WINDOW_NIGHTS` below `MIN_HISTORY_NIGHTS`, `VOLUME_DROP_RATIO` above 1, and `CADENCE_GRACE_DAYS`
at or above a non-zero `CADENCE_NEW_MAX_DAYS`.

| Setting | Default | Meaning |
|---|---|---|
| `VOLUME_WINDOW_NIGHTS` | 14 | nights of history kept as the volume baseline |
| `VOLUME_DROP_RATIO` | 0.2 | a source is flagged below this share of its median nightly volume |
| `MIN_HISTORY_NIGHTS` | 5 | history nights needed before a volume drop is judged |
| `CADENCE_GRACE_DAYS` | 0 | days of lateness tolerated before cadence is flagged |
| `CADENCE_NEW_MAX_DAYS` | 14 | a series later than this is long overdue: counted in one line, never flagged (0 = no upper bound) |
| `SUMMARY_CHAR_BUDGET` | 12000 | maximum summary size sent to the model (below about 1000 the fixed header lines alone can exceed it) |
| `NOTE_CHAR_BUDGET` | 2000 | characters for the degraded-run and the long-overdue lines, each group at most half of it, never over half the summary budget |
| `FAILING_RUNS_CHAR_BUDGET` | 3000 | characters for the failing-run lines, never over a quarter of the summary budget; the rest is counted |
| `ERROR_SAMPLE_MAX_CHARS` | 300 | maximum length of one error sample, command or tool name; the whole text is scanned for infrastructure details before the cut |
| `ERROR_SAMPLES_PER_SOURCE` | 3 | error samples kept per source |
| `GENERAL_OUTAGE_MIN_SOURCES` | 5 | more sources than this with the same category (never `cadence_overdue` or `unknown`), or matched by the detector's failed-run row, are grouped as one general outage |
| `MAX_NEW_ISSUES_PER_RUN` | 5 | above this, new issues collapse into one summary issue that carries **titles only** (with their fingerprints): no diagnosis, explanation or evidence line |
| `MAX_SCHEMA_RETRIES` | 2 | at most 10; retries when the model output fails the schema or names an unknown finding id; the retry tells the model only fixed wording (never its own text or the CLI's output) |
| `TEMPERATURE` | 0.0 | model temperature |
| `EXPLAIN_GREEN_NIGHTS` | false | `true` or `false`: also ask the model about a night with no finding (observations only) |
| `QUOTE_MIN_CHARS` | 8 | a quote shorter than this (whitespace collapsed) counts as a false quote |
| `QUOTES_MAX` | 3 | most quotes accepted in one explanation (at least 1) |
| `OBSERVATIONS_MAX` | 3 | most observations accepted in one answer |
| `OBSERVATION_MAX_CHARS` | 300 | longest accepted observation (at least 1) |
| `FEEDBACK_ERRORS_MAX` | 5 | schema errors named to `claude-code` when it is asked to answer again (at least 1) |
| `DROP_UNSEEN_MARKUP` | true | `true` or `false`: drop an explanation whose diagnosis has a link or an `@` mention that the model was not shown (links compared without case, scheme or `www.`); the finding then goes out with the detector's words. Issue references such as `#1` are ordinary prose here and are neutralised anyway |
| `ENGINE_ERROR_MAX_CHARS` | 500 | longest engine error text kept on a triage, withheld marker included; the text is scanned before and after the cut (at least 1) |
| `ENGINE_TIMEOUT_S` | 600.0 | seconds allowed for one model request (`pydantic-ai`: each request, SDK retries included) or one `claude -p` call (`claude-code`) |

A few literals remain in the code. They shape text, they do not judge a night, so they are fixed
constants rather than settings: `REASON_CHARS` (300, the longest slice of CLI output quoted in a
`claude-code` error, cut between two words), `FRESH_CADENCE` (12 h, how soon after the night a capture may still trust the
"now only" cadence view), and the 500 / 1900 character cuts on the evidence line of a general outage
(between two source codes) and on the body of a summary issue (between two lines).

### Failures shared by several sources

A run is good only when its outcome is `ok` (and its exit code 0 or unknown). Any other outcome, `degraded`,
`failed`, an unknown word such as `error` or `timeout`, or none at all, is a failing run: a new failure word in
the vault never reads as a quiet night.

A run over several sources stamps its one outcome on each of them. When a **degraded** run (completed, exit
3) has rows with a signal of their own (truncation, fetch error, failed document, bad content, error
sample), only those sources are flagged `failed_run`, tonight and in the history; the others are named on
one line. A crashed run, or a degraded run no row explains, flags every source: an unexplained failure is
never hidden. Long overdue cadence series are counted and their sources named, not flagged.

## What a triage hands to a poster

`triage()` returns `findings` and `actions` that are safe to publish as they are, on a public issue:

- **Plain source codes.** A source code outside `[a-z0-9._-]+` is refused wherever it enters: a night's rows
  (`NightInputs`, committed nights, assignments), `bench-capture` (`--sources` or the corpus list, before any other
  call) and trap recipes. The message never echoes the value: a code is a key of fingerprints, repo routing and
  titles.

- **No infrastructure detail.** Every title, diagnosis line and evidence line that the sanitiser flags (built-in
  checks and the deny-list) is replaced by `withheld (<reasons>)`; when the texts are clean alone but not joined (a
  secret split over two lines), every text of the finding becomes the marker. Control, format and blank characters
  (zero-width, bidi overrides, variation selectors, fillers, the braille blank) are removed first, and each text is
  also scanned with combining marks, symbols and non-ASCII spaces removed, so none of them can hide an address. Each text is scanned once more
  after neutralising and cutting, since a cut can make a detail (`/srv/database` cut to `/srv/data`). An error
  sample, a command or a tool name longer than `ERROR_SAMPLE_MAX_CHARS` is scanned whole, before the cut: every line
  that shows one whose whole text carries a detail is withheld, wherever in the text the detail is.
- **The engine sees the same withheld texts**: the night summary line by line and the findings' evidence. A source
  code that itself carries a detail becomes `withheld-<8 hex of its SHA-256>` in the prompt and in the plans' keys:
distinct per source, stable across nights, and routed to the source's repo. A model diagnosis is
  checked the same way: one hiding a detail is dropped as `withheld`, not counted as explained.
- **No live inline GitHub markup.** An invisible word joiner (U+2060) is inserted where an `@` mention, an issue
  reference, an autolink (`://`, `www.`, an e-mail address), a markdown link or image, a link definition or an HTML entity would start;
  `<` becomes `‹` and a backtick `ˋ`. Checked through GitHub's own renderer (the e-mail and `_www.` forms
  with cmark-gfm, its parser): none of them renders as a link, a mention, an image or inline code. Not neutralised: block-level markdown (a line indented by four spaces, a
  heading `#`, a quote `>`, a table) and strikethrough, which only change how text looks.
- **Within the limits**: titles at most 120 characters and diagnoses at most 2000, after neutralising.
- **Only trusted issues are commented.** `triage()` and `plan_actions()` take a required `trust`: an `IssueTrust`
  (the bot logins, exactly as the API returns them, for example `my-app[bot]`, compared without case, and a label
  an issue must carry, also without case) or `None` (comment on no open issue, so every finding opens a new one).
  An empty set of logins is refused: it would do what `None` does without a word.
  The bench passes `TRUST_ANY`: its inputs carry no issue author.

Not covered, so a poster must handle them: the keys `source_code`, `fingerprint` and `repo` are left raw unless they
carry a detail (they must agree with open issues) and belong in code spans; evidence is best shown in a fenced
block; `Triage.detected`, `summary` and `result` are raw (a line of `detected` that a cut left with a part of a
detail is withheld already, since the bench report shows them); `engine_error` and the checked `kept`, `dropped_copies`
and `observations` are sanitised with the same scan but not neutralised.

## Bench commands

The bench replays known nights (`bench/nights/`) through the whole triage: the detector, which must be exact, and
the configured engine, scored on its explanations against `bench/thresholds.toml`.

### Deny-list (`MOF_AGENTS_DENYLIST`)

Bench nights and reports are committed to a public repository. Besides its built-in checks (private
IPv4 and IPv6 addresses, credentials including `Authorization: Basic` and a database or cache DSN's user, bearer,
GitHub, Anthropic and Slack tokens, Slack webhooks, AWS access keys, private-key headers, JWTs, cookies, signed URLs,
home paths (`/home/<name>`, `/Users/<name>`, `/root`, `C:\Users\<name>`, also in `file:` and `sqlite:` URLs, with or
without a deny-list), Tailscale and NetBird host names, email
addresses), the sanitiser refuses the host names and local path roots of your deployment, listed in a TOML
file named by `MOF_AGENTS_DENYLIST`:

```toml
hosts = ["nas.example.lan"]
path_roots = ["/srv/private/", "/home/me/"]
public_email_domains = ["ecb.europa.eu"]  # optional: addresses at these domains (and subdomains) are public
public_paths = ["/home/html"]  # optional: home-level directories a site uses as URL paths (whole names)
```

A site that uses `/home/...` in its own URL paths (the ECB does) would otherwise have every error sample naming
such a path refused as a home path: list those directories in `public_paths`. Each entry is a whole directory
name, `/home/<dir>` or `/Users/<dir>` (any other form is refused when the deny-list loads): `/home/html` lets
`/home/html/index.en.html` through, never `/home/htmlx/`, nor a path that goes on to another home in the same
word (`/home/html/../alice`). `/root` and Windows home directories are never public. Home directories are also
caught in any case (`/users/...`) and under `/var/home` or `/export/home`.

Both commands use it: `bench-capture` refuses a night that carries any listed entry, `bench-run`
refuses or withholds report text that does. `bench-capture` **requires** it: with the variable unset, or
a deny-list with no host and no path root, it exits 2 unless `--no-denylist` is given explicitly
(built-in checks only; not recommended for a real deployment).

### Capture a night

Capture a past night from the read-only vault MCP (needs `MOF_AGENTS_MCP_URL`, `MOF_AGENTS_MCP_TOKEN`
and `MOF_AGENTS_DENYLIST`):

```sh
mof-agents bench-capture --night 2026-11-20 --origin green --description "quiet night" \
  [--cut 06:00] [--corpus central-bank] [--sources us,fr] [--nights bench/nights] [--no-denylist]
```

The night ends on `--night` at `--cut` UTC. A night that carries any infrastructure detail is refused
whole. When newer rows push the night out of the server's newest-first page, the capture asks again with
`until` (needs a `vault_runs_status` that supports it), and refuses if the page is still cut. The captured
night has no expected answer yet: fill and validate `expected.json` and set
`meta.validated_by` to the name of the person who validated it before committing it (CI refuses a committed night
that is neither a trap nor validated, and a `validated_by` that is not a plain name such as `Marc`).

### Traps

A trap damages a green night in one known way and states exactly what A1 must report
(`myopenfund_agents.bench.traps`). Traps are not stored: `bench/nights/traps.toml` names the base night and
the traps, and the bench rebuilds them; each one checks that the damaged night really carries its signal.

| Trap | Damage | Expected finding | Expected action |
|---|---|---|---|
| `volume_drop` | one source sees far fewer documents | `(<source>, volume_drop)` | `new_issue` |
| `bad_content` | one source returns unreadable PDFs | `(<source>, unreadable_pdf)` | `new_issue` |
| `general_outage` | every run and source fails (needs more than `GENERAL_OUTAGE_MIN_SOURCES` sources) | `(*, general_outage)` | `new_issue` |
| `new_source` | a new source appears with zero documents | none | none |
| `known_problem` | unreadable PDFs on a source with an open issue | `(<source>, unreadable_pdf)` | `comment` |
| `no_run` | no run and no source run tonight: the scheduler did not fire | `(*, unknown)` | `new_issue` |
| `chronic` | one source fails on three consecutive nights (three nights made) | `(<source>, source_site_down)` each night | `new_issue`, then `comment` twice |

`no_run` is an addition to the spec's trap list (approved 2026-11-23). When the summary says
`No run finished during this night.`, the detector makes one `(*, unknown)` error finding for the missing run, in
addition to any finding about unusual sources. On such a night that finding gets its own fingerprint,
`a1:<default_repo>:*:no_run`, so it is never mistaken for the chronic `a1:<default_repo>:*:unknown` issue of a
failing run without per-source detail: a no-run night opens (or comments on) its own no-run issue. The trap
refuses a base that already carries an open `*:no_run` issue, or that still shows unusual sources once its runs
are removed (discovery errors or overdue cadence), so those two situations are not measured.

### Run the bench

CI runs no model on pull requests, but checks the detector on every committed night; the `Local model`
workflow is a manual smoke test. Run the bench on your own machine before changing a model or the prompt.

Run the bench with the configured engine:

```sh
mof-agents bench-run --profile local [--repeat 3] [--only 2026-11-20,2026-11-21] \
  [--nights bench/nights] [--thresholds bench/thresholds.toml] [--results bench/results] \
  [--corpus-repos corpus-repos.json]
```

It prints one line per verdict and per reported figure, then writes `<UTC stamp>-<engine>-<model>[-<effort>].json` and
`.md` into `--results` and prints the Markdown path; the Markdown names the effort, or says it was not set. At least one selected night must have a detected finding: otherwise
there is nothing to explain, no model is called and the run stops with exit code 2.

| Criterion | What it counts | Threshold |
|---|---|---|
| `detector exact` | nights whose findings and actions equal the expected answer in every attempt (no model) | 100% |
| `findings explained` | findings with a kept explanation / detected findings | `min_explained` |
| `valid output` | attempts whose engine answer was usable / attempts | `min_valid` |
| `quotes exact (of quotes given)` | quotes found verbatim in the summary or in one evidence line of a finding / quotes given | `min_quotes_exact` |
| `fallback nights` | nights where some attempt sent a finding out unexplained | `max_fallback_nights` (optional) |
| `slowest night (s)` | slowest attempt | `max_seconds_per_night` (optional) |

`max_fallback_nights` is set for `prod` (`local` only reports the figure), `max_seconds_per_night` for `local`. An
explanation returned without a quote counts as one inexact quote; a missing explanation is measured by `findings
explained`; no quote in the whole run is 0%. A failed attempt lasts the time it took, so a timed-out engine can fail
the time limit. When the detector is wrong on a night, in any attempt, `bench-run` prints a `MISMATCH` line and the
report has a "Detector mismatches" section: expected and detected findings and actions.

The model criteria run over **every** attempt of every night with at least one detected finding: a failed engine is
0 explained, never skipped. A night without finding is listed with its detector result and is in no model figure.
Reported without a threshold: fallback nights, numbers in a diagnosis that neither the summary nor the evidence lines show,
`likely_cause` agreement per finding over the repeats (mean and worst; an attempt that gave no explanation for the
finding agrees with no other attempt, so a finding never explained is at 0%; `-` with a single attempt), mean and
worst seconds, and the tokens the engine reports: input (every class), output, and the cache read and cache write
parts of the input (`partial (n of m attempts)` when some are unknown, `-` when all are).
A threshold file with an unknown or missing key is refused.

The JSON report records how it was produced (`repeat`, the effort asked for, `null` when none was set, every A1
setting, the threshold profile values) and, for each
night and attempt: the detector's findings (title, evidence, other flags) and actions, the engine error, each kept
explanation (diagnosis, likely cause, severity, quotes: kept so diagnoses can be graded later), why the other
explanations were dropped (`false quote`, `no quote`, `empty`, `withheld`, `markup`), a sanitised copy of each dropped one with
its reason (`dropped_explanations`), the observations, quote and number counts, seconds, schema retries and tokens.
The model's raw answer is never written, and a dropped explanation never reaches an issue. A finding title, an evidence line, a diagnosis, a quote, an observation or an engine error that carries an
infrastructure detail is kept as `withheld (<reasons>)` (an explanation already caught during the triage
is dropped, its copy keeping the marker; such an observation is dropped entirely); any other infrastructure detail refuses the report (nothing written).

### Profiles

`bench/thresholds.toml` holds two threshold profiles, chosen with `--profile`:

- `prod`: the bar for the engine that will run A1 every night. Every finding explained, every output valid, every
  quote exact, no fallback night; no time limit. A `prod` run must say what it qualifies: it stops with exit code 2,
  before any model call, unless `MOF_AGENTS_MODEL` names a model (not the account default) and, for `claude-code`,
  `MOF_AGENTS_EFFORT` is set. The nightly job then runs with the same two values, so a model or effort change on
  the account side never reaches it unmeasured. Prefer a full model id to an alias, which moves with new releases.
- `local`: the bar for a free local model on modest hardware. At least 90% of findings explained, 90% of outputs
  valid and 95% of quotes exact, and at most 600 s per night; fallback nights are only reported.

## Exit codes

| Code | `bench-capture` | `bench-run` |
|---|---|---|
| 0 | night captured | every verdict passes |
| 1 | capture refused or failed; night directory already exists | a verdict fails; report refused |
| 2 | configuration error | configuration error |

Configuration errors:

- `bench-capture`: missing environment variable, deny-list unset or empty (without `--no-denylist`), unreadable
  deny-list or bad argument.
- `bench-run`: engine misconfigured, `prod` profile without a pinned model or effort, unreadable deny-list, bad thresholds or argument, unreadable night, unknown
  `--only` id, no night selected, no detected finding in the selected nights.
