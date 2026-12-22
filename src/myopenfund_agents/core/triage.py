"""One night, end to end: the code detects and plans, the model only words what the code decided.

`Triage.findings` and `Triage.actions` are publishable (see `core.publish`): no infrastructure detail, no live
GitHub markup. The engine sees only withheld texts too. `Triage.detected`, `summary` and `result` are raw.

An alert never waits for the model: the actions are planned from the detected findings before the engine is
called, and any failure of the model leaves them as they are (spec sections 2 and 4).
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from myopenfund_agents.core.actions import Action, IssueTrust, plan_actions
from myopenfund_agents.core.detector import Detected, detect
from myopenfund_agents.core.explanations import WITHHELD, Checked, apply, check, id_error
from myopenfund_agents.core.findings import Finding, Findings
from myopenfund_agents.core.inputs import NightInputs
from myopenfund_agents.core.prompt import explain_prompt
from myopenfund_agents.core.publish import infra_reasons, publishable, withhold_finding, withhold_lines
from myopenfund_agents.core.summary import NightSummary, build_summary
from myopenfund_agents.engines.base import Engine, EngineResult
from myopenfund_agents.sanitise import DenyList, error_text
from myopenfund_agents.settings import A1Settings


@dataclass(frozen=True)
class Triage:
    detected: list[Detected]
    findings: list[Finding]  # the detected findings, with the model's words on those it explained
    actions: list[Action]
    checked: Checked | None = None
    engine_error: str | None = None  # sanitised; set when the engine was called and its answer was not used
    # the model's raw answer: unsanitised, never publish it
    result: EngineResult | None = field(default=None, repr=False)
    summary: NightSummary | None = field(default=None, repr=False)

    @property
    def unexplained(self) -> list[str]:
        kept = self.checked.kept if self.checked else {}
        return [d.finding_id for d in self.detected if d.finding_id not in kept]

    @property
    def degraded(self) -> bool:
        """True when a finding went out without the model's words, or the engine failed when it was called."""
        return bool(self.unexplained) or self.engine_error is not None


def _plan(
    findings: list[Finding],
    inputs: NightInputs,
    repo_of: Mapping[str, str],
    default_repo: str,
    settings: A1Settings,
    summary: NightSummary,
    trust: IssueTrust | None,
) -> list[Action]:
    return plan_actions(
        Findings(findings=findings),
        inputs.open_issues,
        dict(repo_of),
        default_repo,
        settings,
        no_run=summary.no_run,
        trust=trust,
    )


def _violations(f: Finding, deny: DenyList) -> set[str]:
    """What the sanitiser finds in the texts a poster publishes: each one, and the whole body as joined."""
    texts = [f.title, f.diagnosis, *f.evidence, "\n".join([f.title, f.diagnosis, *f.evidence])]
    return {r for t in texts for r in infra_reasons(t, deny)}


def _published(checked: Checked, detected: list[Detected], deny: DenyList) -> Checked:
    """Drop the explanations whose applied finding carries an infra detail: in its diagnosis, the model's own text,
    any at all; in the other texts and the whole body, one the detected finding did not have."""
    kept = dict(checked.kept)
    dropped = dict(checked.dropped)
    copies = dict(checked.dropped_copies)
    for d in detected:
        e = kept.get(d.finding_id)
        if e is None:
            continue
        applied = apply(d, e)
        found = set(infra_reasons(applied.diagnosis, deny)) | (_violations(applied, deny) - _violations(d.finding, deny))
        if found:
            del kept[d.finding_id]
            dropped[d.finding_id] = WITHHELD
            # `check` found each text clean alone: the diagnosis is what makes the body carry the detail
            copies[d.finding_id] = e.model_copy(update={"diagnosis": f"{WITHHELD} ({', '.join(sorted(found))})"})
    return replace(checked, kept=kept, dropped=dropped, dropped_copies=copies)


def _reworded(base: list[Action], explained: list[Action]) -> list[Action]:
    """The detector's actions, taking only the text and severity of the explained plan. Raises if they differ."""
    if len(base) != len(explained):
        raise ValueError("explained plan differs from the detected plan")
    out = []
    for b, e in zip(base, explained, strict=True):
        if (b.kind, b.fingerprint, b.repo, b.issue_number) != (e.kind, e.fingerprint, e.repo, e.issue_number):
            raise ValueError("explained plan differs from the detected plan")
        out.append(Action(b.kind, b.fingerprint, b.repo, e.finding, b.issue_number))
    return out


def safe_code(code: str, deny: DenyList) -> str:
    """The code, or `withheld-<8 hex of its SHA-256>` when it carries an infra detail: distinct per source and stable
    across nights, so fingerprints neither merge two sources nor change, and nothing of the code is shown."""
    if not infra_reasons(code, deny):
        return code
    return "withheld-" + hashlib.sha256(code.encode("utf-8")).hexdigest()[:8]


def _safe(f: Finding, deny: DenyList) -> Finding:
    """The finding with its texts withheld and its source code made safe (see `safe_code`), so a detail reaches
    neither the engine nor a key (fingerprint, repo lookup) of the plans."""
    w = withhold_finding(f, deny)
    code = safe_code(w.source_code, deny)
    return w if code == w.source_code else w.model_copy(update={"source_code": code})


def _publishable(t: Triage, deny: DenyList) -> Triage:
    """The triage with every text a poster reads made publishable; keys (fingerprint, repo, source) stay raw."""
    findings = [publishable(f, deny) for f in t.findings]
    actions = [replace(a, finding=publishable(a.finding, deny)) for a in t.actions]
    return replace(t, findings=findings, actions=actions)


def triage(
    inputs: NightInputs,
    engine: Engine | None,
    settings: A1Settings,
    repo_of: Mapping[str, str],
    default_repo: str,
    deny: DenyList,
    *,
    trust: IssueTrust | None,
) -> Triage:
    """`trust`: whose open issues may be commented (see `plan_actions`); required."""
    summary = build_summary(inputs, settings)
    detected = detect(summary, settings)
    # What the engine sees and the plans are built from: every text with an infra detail withheld.
    safe = [replace(d, finding=_safe(d.finding, deny)) for d in detected]
    repo_of = {**repo_of, **{safe_code(c, deny): r for c, r in repo_of.items()}}  # a withheld code keeps its repo
    safe_text = withhold_lines(summary.text, deny)
    safe_findings = [d.finding for d in safe]
    base = _plan(safe_findings, inputs, repo_of, default_repo, settings, summary, trust)
    plain = Triage(detected, safe_findings, base, summary=summary)
    if engine is None or not (detected or settings.explain_green_nights):
        return _publishable(plain, deny)
    result: EngineResult | None = None
    ids = frozenset(d.finding_id for d in safe)
    try:
        result = engine.explain(explain_prompt(safe_text, safe), ids)
        if result.explanations is None:
            raise ValueError("the engine returned no explanations")
        error = id_error(result.explanations, ids, settings)
        if error is not None:
            raise ValueError(error)
        checked = _published(check(result.explanations, safe, safe_text, settings, deny), safe, deny)
        findings = [apply(d, checked.kept.get(d.finding_id)) for d in safe]
        actions = _reworded(base, _plan(findings, inputs, repo_of, default_repo, settings, summary, trust))
    except Exception as exc:  # noqa: BLE001 - whatever the model side does, the alert goes out
        text = error_text(exc, deny, settings.engine_error_max_chars)
        if infra_reasons(text, deny):  # hidden from the plain scan by an invisible character
            text = f"withheld ({', '.join(infra_reasons(text, deny))})"[: settings.engine_error_max_chars]
        return _publishable(Triage(detected, safe_findings, base, None, text, result, summary), deny)
    return _publishable(Triage(detected, findings, actions, checked, None, result, summary), deny)
