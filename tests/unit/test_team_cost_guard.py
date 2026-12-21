"""The team does not share the budget of ordinary sessions. A money limit closes it,
unless the operator named the exact address and model of every called participant."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent import team_runtime as runtime

URL = "https://test.invalid/v1"


@pytest.fixture
def context(monkeypatch):
    monkeypatch.setattr(runtime.settings, "max_inference_steps", 6)
    monkeypatch.setattr(runtime.settings, "max_parallel_sessions", 2)
    monkeypatch.setattr(runtime.settings, "max_session_cost", Decimal("1"))
    monkeypatch.setattr(runtime.settings, "max_session_tokens", None)
    monkeypatch.setattr(runtime.settings, "team_free_models", {})
    monkeypatch.setattr(runtime.model_health, "health", lambda *args: "unknown")
    models = {
        name: SimpleNamespace(
            configured=True,
            kind=next(iter(runtime.SUPPORTED_TRANSPORTS)),
            base_url=URL + "/",
            model=name,
            pricing=None,
        )
        for name in ("a", "b", "c")
    }
    registry = SimpleNamespace(models=models, checksum="rev")
    room = SimpleNamespace(profiles={"analyst": "a", "critic": "c", "lead": "b"}, revision="rev")
    return registry, room


def trust(monkeypatch, allowlist):
    monkeypatch.setattr(runtime.settings, "team_free_models", allowlist)


@pytest.mark.parametrize(
    ("allowlist", "allowed"),
    [
        ({}, False),
        ({URL: ["a", "b"]}, False),
        ({"https://other.invalid/v1": ["a", "b", "c"]}, False),
        ({URL: ["a", "b", "c"]}, True),
    ],
)
def test_cost_guard(context, monkeypatch, allowlist, allowed):
    trust(monkeypatch, allowlist)
    if allowed:
        assert set(runtime.participants(*context)) == {"analyst", "critic", "lead"}
    else:
        with pytest.raises(runtime.TeamError):
            runtime.participants(*context)


def test_refusal_names_the_participant_and_the_way_to_fix_it(context):
    with pytest.raises(runtime.TeamError) as refused:
        runtime.participants(*context)
    assert "«a» (аналитик)" in str(refused.value)
    assert "AGENT_TEAM_FREE_MODELS" in str(refused.value)


def test_no_cost_limit_preserves_existing_behavior(context, monkeypatch):
    monkeypatch.setattr(runtime.settings, "max_session_cost", None)
    assert len(runtime.participants(*context)) == 3


def test_token_limit_still_blocks_trusted_models(context, monkeypatch):
    trust(monkeypatch, {URL: ["a", "b", "c"]})
    monkeypatch.setattr(runtime.settings, "max_session_tokens", 100)
    with pytest.raises(runtime.TeamError):
        runtime.participants(*context)


def test_unavailable_model_still_blocked(context, monkeypatch):
    trust(monkeypatch, {URL: ["a", "b", "c"]})
    context[0].models["a"].configured = False
    with pytest.raises(runtime.TeamError):
        runtime.participants(*context)


def test_changed_revision_still_blocked(context, monkeypatch):
    trust(monkeypatch, {URL: ["a", "b", "c"]})
    context[1].revision = "changed"
    with pytest.raises(runtime.TeamError):
        runtime.participants(*context)


def test_two_spellings_of_one_address_are_one_entry(context, monkeypatch):
    trust(monkeypatch, {"https://TEST.invalid/v1/": ["a"], URL: ["b", "c"]})
    assert set(runtime.participants(*context)) == {"analyst", "critic", "lead"}


def test_price_and_name_prove_nothing(context, monkeypatch):
    trust(monkeypatch, {"https://test.invalid/v1": ["a", "b", "c"]})
    analyst = context[0].models["a"]
    analyst.model = "free-tier"
    analyst.pricing = SimpleNamespace(input=Decimal("0"), output=Decimal("0"), cached_input=None)
    with pytest.raises(runtime.TeamError):
        runtime.participants(*context)


def test_one_participant_is_checked_alone(context, monkeypatch):
    trust(monkeypatch, {URL: ["c"]})
    registry, room = context
    # A question to the critic is possible; the others are not called and do not block it.
    assert runtime.participant(registry, room, "critic").model == "c"
    for role in ("analyst", "lead"):
        with pytest.raises(runtime.TeamError):
            runtime.participant(registry, room, role)


def test_one_participant_keeps_the_other_guards(context, monkeypatch):
    trust(monkeypatch, {URL: ["a", "b", "c"]})
    registry, room = context
    monkeypatch.setattr(runtime.settings, "max_session_tokens", 100)
    with pytest.raises(runtime.TeamError):
        runtime.participant(registry, room, "critic")
    monkeypatch.setattr(runtime.settings, "max_session_tokens", None)
    with pytest.raises(runtime.TeamError):
        runtime.participant(registry, SimpleNamespace(profiles=room.profiles, revision="old"), "c")
    registry.models["c"].configured = False
    with pytest.raises(runtime.TeamError):
        runtime.participant(registry, room, "critic")


def test_consent_fingerprint_follows_the_destination(context):
    registry, _ = context
    before = runtime.consent_key(registry.models)
    registry.models["b"].base_url = "https://other.invalid/v1"
    assert runtime.consent_key(registry.models) != before
    assert runtime.consent_key({"lead": registry.models["a"]}) != runtime.consent_key(
        {"lead": registry.models["c"]}
    )


def test_all_models_on_trusted_endpoint_only(context, monkeypatch):
    registry, _ = context
    model = registry.models["a"]
    trust(monkeypatch, {URL: ["*"], "http://127.0.0.1:1234/v1": ["local-only"]})
    model.model = "future-model"
    assert runtime.free_of_charge(model)
    for other in (
        "https://test.invalid.evil/v1",
        URL + "/other",
        "http://test.invalid/v1",
        "https://test.invalid:4433/v1",
        "http://127.0.0.1:1234/v1",
    ):
        model.base_url = other
        assert not runtime.free_of_charge(model)
    model.model = "local-only"
    assert runtime.free_of_charge(model)
