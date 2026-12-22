"""Every committed bench night is clean and its expected answer is consistent with the pipeline."""

import re
from pathlib import Path

import pytest

from myopenfund_agents.bench.fixtures import Night
from myopenfund_agents.bench.runner import DEFAULT_CORPUS_REPOS, DEFAULT_REPO, repo_of, run_night
from myopenfund_agents.bench.traps import load_bench
from myopenfund_agents.core.actions import TRUST_ANY, plan_actions
from myopenfund_agents.core.detector import detect
from myopenfund_agents.core.findings import Findings
from myopenfund_agents.core.summary import build_summary
from myopenfund_agents.engines.base import EngineError
from myopenfund_agents.sanitise import DenyList, check_tree
from myopenfund_agents.settings import A1Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
NIGHTS = load_bench(REPO_ROOT / "bench" / "nights")
IDS = [n.inputs.night_id for n in NIGHTS]


def _validated_or_trap(night: Night) -> bool:
    """A trap carries its own ground truth; any other night needs a human validation of its expected answer."""
    return night.meta.origin == "trap" or bool(night.meta.validated_by)


@pytest.mark.parametrize("night", NIGHTS, ids=IDS)
def test_night_is_trap_or_validated(night: Night) -> None:
    assert _validated_or_trap(night), f"{night.inputs.night_id}: expected answer not validated (meta.validated_by)"


@pytest.mark.parametrize("night", NIGHTS, ids=IDS)
def test_night_passes_sanitiser(night: Night) -> None:
    assert check_tree(night, DenyList()) == []


class _NoModel:
    name = "none"
    model = "none"

    def explain(self, prompt, ids):
        raise EngineError("no model in CI")


@pytest.mark.parametrize("night", NIGHTS, ids=IDS)
def test_bench_scores_the_detector_exact_without_a_model(night: Night) -> None:
    score = run_night(night, _NoModel(), A1Settings(), repeat=1, corpus_repos=DEFAULT_CORPUS_REPOS)
    assert score.detector_exact is True
    assert score.explained == 0 and score.fallback is bool(night.expected.findings)


@pytest.mark.parametrize("night", NIGHTS, ids=IDS)
def test_detector_matches_every_committed_night(night: Night) -> None:
    settings = A1Settings()
    summary = build_summary(night.inputs, settings)
    detected = detect(summary, settings)
    assert {(d.finding.source_code, d.finding.category.value) for d in detected} == night.expected.keys()
    repos = repo_of(night, DEFAULT_CORPUS_REPOS)
    planned = plan_actions(
        Findings(findings=[d.finding for d in detected]),
        night.inputs.open_issues,
        repos,
        DEFAULT_REPO,
        settings,
        no_run=summary.no_run,
        trust=TRUST_ANY,
    )
    actions = [(a.kind.value, a.finding.source_code, a.finding.category.value) for a in planned]
    assert sorted(actions) == sorted((a.kind, a.source_code, a.category.value) for a in night.expected.actions)


def test_validation_rule_on_synthetic_nights():
    from conftest import night, src_run
    from myopenfund_agents.bench import traps
    from myopenfund_agents.bench.fixtures import Expected, Meta

    base = night(source_runs=[src_run("se")])
    pending = Night(inputs=base, expected=Expected(), meta=Meta(origin="incident", description="captured"))
    assert not _validated_or_trap(pending)
    validated = pending.model_copy(update={"meta": pending.meta.model_copy(update={"validated_by": "Marc"})})
    assert _validated_or_trap(validated)
    assert _validated_or_trap(traps.new_source(base))


@pytest.mark.parametrize("night", NIGHTS, ids=IDS)
def test_validation_names_a_person_only(night: Night) -> None:
    """D8 (Marc, 2026-12-22): the public file names who validated, nothing about an agent or a delegation."""
    if night.meta.origin == "trap":
        return
    assert re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+)*", night.meta.validated_by or ""), night.meta.validated_by
