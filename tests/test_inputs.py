"""Night inputs: a source code is a plain key, `[a-z0-9._-]+`, refused otherwise (Marc, 2026-12-22)."""

import pytest
from pydantic import ValidationError

from conftest import src_run
from myopenfund_agents.core.inputs import CadenceRow, DiscoveryError, NightInputs

BAD = ["US", "a b", "a@b", "", "*", "fr\n", "x#1", "ecb/", "é", "nas\u200b.internal", "<x>"]
GOOD = ["ecb", "us", "boe.uk", "x_1-2", "repec"]


@pytest.mark.parametrize("code", BAD)
def test_a_source_code_outside_the_charset_is_refused(code):
    with pytest.raises(ValidationError, match="source_code"):
        src_run(code)
    with pytest.raises(ValidationError, match="source_code"):
        CadenceRow(source_code=code)
    with pytest.raises(ValidationError, match="source_code"):
        DiscoveryError(fingerprint="f", source_code=code)


@pytest.mark.parametrize("code", GOOD)
def test_a_plain_source_code_is_accepted(code):
    assert src_run(code).source_code == code
    assert CadenceRow(source_code=code).source_code == code
    assert DiscoveryError(fingerprint="f", source_code=code).source_code == code


def test_a_discovery_error_may_have_no_source():
    assert DiscoveryError(fingerprint="f").source_code is None


def test_the_refused_value_is_never_echoed():
    with pytest.raises(ValidationError) as info:
        src_run("nas.internal 10.0.0.1")
    assert "10.0.0.1" not in str(info.value)


def test_a_night_with_a_bad_code_is_refused_without_echo():
    good = night_dict()
    good["source_runs"][0]["source_code"] = "nas 10.0.0.1"
    with pytest.raises(ValidationError, match="source_code") as info:
        NightInputs.model_validate(good)
    assert "10.0.0.1" not in str(info.value)


def night_dict():
    from conftest import night

    return night([src_run("ecb")]).model_dump(mode="json")
