"""Exercise the real team API without contacting any provider."""

import httpx
import pytest

from agent.api import settings
from agent.config import LLMProfileSettings
from agent.llm import LLMClient, LLMError, LLMResponse
from agent.llm_errors import classify_http_error
from agent.team_protocol import compact_history, retry_after
from agent.team_runtime import round_timeout
from tests.integration.helpers import authed_client
from tests.integration.test_team import finish, models, setup  # noqa: F401
from tests.integration.test_team_roles import group, members, start_body  # noqa: F401


@pytest.fixture
def recovery(group, monkeypatch):  # noqa: F811
    url = "https://test.invalid/v1"
    monkeypatch.setattr(settings, "team_free_models", {url: ["*"]})
    monkeypatch.setattr(
        settings,
        "llm_profiles",
        settings.llm_profiles
        | {"d": LLMProfileSettings(base_url=url, model="d", api_key="private")},
    )
    return {"fallback": {"critic": "d"}, "allow_fallback": True, "retries": 2}


@pytest.mark.parametrize("failure", ["empty", "length", "network", 503, 429, "quota", 401])
def test_retry_and_failover(recovery, monkeypatch, tmp_path, failure):
    original = LLMClient.send
    calls = []

    async def send(client, request):
        if "verdict" in request.payload["messages"][0]["content"]:
            calls.append(client.model.id)
            if client.model.id == "c":
                if failure == "length":
                    return LLMResponse("SECRET", [], "length", 3, 2)
                if failure == "empty":
                    return LLMResponse(" ", [], "stop", 3, 2)
                if failure == "network":
                    raise httpx.ReadError("SECRET")
                quota = failure == "quota"
                info = classify_http_error(
                    429 if quota else failure,
                    '{"error":{"code":"insufficient_quota"}}' if quota else "",
                )
                raise LLMError("SECRET", info=info)
        return await original(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(unlimited=True, recovery=recovery)
        path = url + "/" + c.post(url, json=body).json()["id"]
        result = finish(c, path)
        assert "SECRET" not in str(result)
        assert sum(e["kind"] == "draft" for e in result["events"]) == 1
        if failure in ("quota", 401, 429):
            assert calls == (["c"] * 3 if failure == 429 else ["c"])
            assert result["status"] == "error"
        else:
            assert result["status"] == "completed", result
            assert calls == ["c", "c", "c", "d"]
            assert result["events"][-1]["profile"] == "d"
            assert sum(e["kind"] == "fallback" for e in result["events"]) == 1


def test_reject_unapproved_or_conflicting_reserve(recovery, tmp_path, monkeypatch):
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(unlimited=True)
        for policy in [
            recovery | {"allow_fallback": False},
            recovery | {"fallback": {"critic": "a"}},
            recovery | {"fallback": {"lead": "d", "critic": "d"}},
            recovery | {"fallback": {"wrong": "d"}},
            recovery | {"minutes": 0},
        ]:
            assert c.post(url, json=body | {"recovery": policy}).status_code in (409, 422)
        monkeypatch.setattr(
            settings, "team_free_models", {"https://test.invalid/v1": ["a", "b", "c"]}
        )
        assert c.post(url, json=body | {"recovery": recovery}).status_code == 409


def test_unresolved_loop_is_never_accepted(recovery, tmp_path, monkeypatch):
    original = LLMClient.send

    async def send(client, request):
        if "verdict" in request.payload["messages"][0]["content"]:
            return LLMResponse(
                '{"verdict":"revise","reason":"Нет доказательства"}', [], "stop", 3, 2
            )
        return await original(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(unlimited=True, recovery={"retries": 1})
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "blocked"
        assert any(e.get("error_kind") == "repetition" for e in result["events"])


def test_custom_dialogue_fallback(recovery, tmp_path, monkeypatch):
    original = LLMClient.send

    async def send(client, request):
        if client.model.id == "a":
            return LLMResponse("", [], "stop", 0, 0)
        return await original(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body = start_body(body, dict(members=members(2), writer="m1", reviewer="m2"))
        body.update(unlimited=True, recovery=recovery | {"fallback": {"m1": "d"}, "retries": 0})
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "completed"
        assert all(e["profile"] == "d" for e in result["events"] if e["role"] == "m1")


def test_limits_and_history(recovery, monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(base_url="https://test.invalid/v1", model="a")
    policy = {}
    room = SimpleNamespace(events=[{"recovery": policy}])
    monkeypatch.setattr(settings, "max_session_seconds", None)
    assert round_timeout(room, {"critic": model}) is None
    policy["minutes"] = 15
    assert round_timeout(room, {"critic": model}) == 900
    monkeypatch.setattr(settings, "max_session_seconds", 50)
    assert round_timeout(room, {"critic": model}) == 50
    response = httpx.Response(429, headers={"Retry-After": "8"})
    error = LLMError("limit")
    error.__cause__ = httpx.HTTPStatusError(
        "limit", request=httpx.Request("GET", model.base_url), response=response
    )
    assert retry_after(error) == 8
    data = {
        "context": [
            dict(kind=k, role="agent", text=str(i))
            for i, k in enumerate(["share", "note", "share", "followup"])
        ]
    }
    assert compact_history(data)
    assert [e["text"] for e in data["context"]] == ["1", "2", "3"]
