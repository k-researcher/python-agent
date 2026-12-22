"""A project owns role definitions. A round owns the exact assignments it used."""

import json
from uuid import uuid4

import pytest

from agent.api import settings
from agent.llm import LLMClient, LLMResponse
from tests.integration.helpers import authed_client
from tests.integration.test_team import finish, models, setup  # noqa: F401


@pytest.fixture
def group(models, monkeypatch):  # noqa: F811
    prompts = []

    async def send(client, request):
        system, user = [m["content"] for m in request.payload["messages"]]
        prompts.append((client.model.model, system, user))
        ctx = json.loads(user)["context"]
        if "Ответь только на вопрос" in system:
            text = "Есть пример"
        elif "вывод для итога" in system:
            if (
                "Ты m1." in system
                and "задай вопрос" in system
                and not any(e["kind"] == "peer_answer" for e in ctx)
            ):
                text = '{"kind":"ask","to":"m5","text":"Пример?"}'
            else:
                text = '{"kind":"ready","text":"Готово"}'
        elif "verdict" in system:
            text = '{"verdict":"accept","reason":"Совпало"}'
        else:
            text = "Ответ"
        return LLMResponse(text, [], "stop", 30, 20)

    monkeypatch.setattr(LLMClient, "send", send)
    return prompts


def start_body(body, lineup):
    return {k: v for k, v in body.items() if k not in ("lead", "critic", "analyst")} | {
        "lineup": lineup,
        "mode": "dialogue",
    }


def members(n):
    return [
        dict(id=f"m{i}", role="analyst", version=1, profile="a" if i % 2 else "b")
        for i in range(1, n + 1)
    ]


def test_project_library(group, tmp_path, monkeypatch):
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        other_dir = tmp_path / "other"
        other_dir.mkdir()
        other, other_body = setup(c, other_dir)
        roles = url + "/roles"
        data = dict(name="Логист", instruction="Рассчитай маршрут")
        role = c.post(roles, json=data)
        assert role.status_code == 201, role.text
        key = role.json()["id"]
        assert c.post(roles, json=data | {"name": " логист "}).status_code == 409
        assert c.post(roles, json=data | {"instruction": " "}).status_code == 422
        assert c.post(roles, json=data | {"instruction": "password=private"}).status_code == 422
        assert len(c.get(other + "/roles").json()) == 3
        edit = data | {"version": 1, "instruction": "Учти платные дороги"}
        assert c.put(other + "/roles/" + key, json=edit).status_code == 409
        line = {"members": [members(1)[0] | {"role": key}]}
        assert c.post(other, json=start_body(other_body, line)).status_code == 409
        assert c.put(roles + "/" + key, json=edit).json()["version"] == 2
        assert c.put(roles + "/" + key, json=edit).status_code == 409
        assert c.post(url, json=start_body(body, line)).status_code == 409
        monkeypatch.setattr(settings, "team_enabled", False)
        assert c.get(roles).status_code == 404
        assert not group


@pytest.mark.parametrize(
    ("writer", "reviewer", "status", "reserve"),
    [
        (None, None, "discussed", 0),
        ("m2", None, "unverified", 1),
        ("m2", "m1", "completed", 4),
    ],
)
def test_completion_modes(group, tmp_path, monkeypatch, writer, reviewer, status, reserve):
    monkeypatch.setattr(settings, "max_inference_steps", 2 + reserve)
    monkeypatch.setattr(settings, "max_parallel_sessions", 1)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        line = dict(members=members(2), writer=writer, reviewer=reviewer)
        request = start_body(body, line)
        r = c.post(url, json=request)
        assert r.status_code == 200, r.text
        path = url + "/" + r.json()["id"]
        result = finish(c, path)
        assert result["status"] == status and result["reserve"] == reserve
        assert len(group) == 2 + bool(writer) + bool(reviewer)
        assert c.post(url, json=request).json()["id"] == result["id"]
        if reviewer:
            assert result["events"][-1]["role"] == reviewer
        if writer:
            assert next(e for e in result["events"] if e["kind"] == "draft")["role"] == writer
        assert (
            c.post(
                path + "/ask",
                json=dict(
                    request_id=str(uuid4()), role="lead", text="?", share=True, consent="0" * 16
                ),
            ).status_code
            == 422
        )


def test_five_members_and_replacement(group, tmp_path):
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        data = {"name": "Специалист", "instruction": "Маркер ALPHA, задай вопрос"}
        role = c.post(url + "/roles", json=data).json()
        team = members(5)
        team[0]["role"] = role["id"]
        line = dict(members=team, writer="m2", reviewer="m5")
        start = c.post(url, json=start_body(body, line))
        path = url + "/" + start.json()["id"]
        room = finish(c, path)
        assert room["status"] == "completed", room
        assert "ALPHA" not in str(room)
        assert {e["role"] for e in room["events"] if e["kind"] == "ready"} == set(room["profiles"])
        (q,) = [e for e in room["events"] if e["kind"] == "ask"]
        (a,) = [e for e in room["events"] if e["kind"] == "peer_answer"]
        assert q["to"] == "m5" and a["role"] == "m5" and a["reply_to"] == q["seq"]
        assert {q["seq"], a["seq"]} <= set(room["events"][-1]["responds_to"])
        for _, system, user in group:
            assert ("ALPHA" in system) == ("Ты m1." in system)
            assert "ALPHA" not in user
        change = data | dict(version=1, instruction="Маркер BETA", name="Новый специалист")
        assert c.put(url + "/roles/" + role["id"], json=change).is_success
        ask = dict(
            request_id=str(uuid4()),
            role="m1",
            text="Личный вопрос",
            share=True,
            consent=room["consent"]["m1"],
        )
        assert c.post(path + "/ask", json=ask).is_success
        room = finish(c, path)
        assert "ALPHA" in group[-1][1] and "BETA" not in group[-1][1]
        team[0].update(version=2, profile="c")
        proposal = c.post(path + "/preview", json=line).json()
        payload = dict(
            request_id=str(uuid4()),
            profiles=line,
            revision=body["revision"],
            text="Продолжим",
            share=True,
            consent=room["consent"]["team"],
        )
        assert c.post(path + "/continue", json=payload).status_code == 409
        payload["consent"] = proposal["consent"]["team"]
        group.clear()
        assert c.post(path + "/continue", json=payload).is_success
        second = finish(c, path)
        assert second["status"] == "completed"
        assert second["events"][: len(room["events"])] == room["events"]
        assert any("BETA" in system and model == "c" for model, system, _ in group)
        assert "Личный вопрос" not in str(group) and "ALPHA" not in str(group)
        assert c.post(path + "/continue", json=payload).is_success
        assert second["titles"]["m1"] == "Новый специалист"


def test_no_calls_for_invalid_lineup(group, tmp_path):
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        for line in [
            dict(members=[]),
            dict(members=members(1) * 2),
            dict(members=[members(1)[0] | dict(id="user")]),
            dict(members=members(3), writer="m1", reviewer="m3"),
            dict(members=members(2), reviewer="m2"),
            dict(members=members(2), writer="m4"),
            dict(members=members(9), writer="m1", reviewer="m2"),
        ]:
            assert c.post(url, json=start_body(body, line)).status_code in (409, 422)
        assert not group


def test_local_and_dynamic_api_share_one_budget(group, tmp_path, monkeypatch):
    from decimal import Decimal

    local = "http://127.0.0.1:1234/v1"
    remote = "https://gateway.invalid/v1"
    for name, endpoint in (("a", local), ("b", remote)):
        profile = settings.llm_profiles[name].model_copy(update={"base_url": endpoint})
        monkeypatch.setitem(settings.llm_profiles, name, profile)
    monkeypatch.setattr(settings, "max_session_cost", Decimal("1"))
    monkeypatch.setattr(settings, "max_inference_steps", 24)
    monkeypatch.setattr(settings, "team_free_models", {local: ["a"], remote: ["*"]})
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        lineup = dict(members=members(2), writer="m1", reviewer="m2")
        response = c.post(url, json=start_body(body, lineup))
        assert response.is_success, response.text
        room = finish(c, url + "/" + response.json()["id"])
        assert room["steps"] == 24 and room["status"] == "completed"
        assert len(group) == 4
        lineup["members"][0]["profile"] = "c"
        assert (
            c.post(url, json=start_body(body, lineup) | {"request_id": str(uuid4())}).status_code
            == 409
        )
        assert len(group) == 4


def test_interrupted_lineup_keeps_versions_without_replay(group, tmp_path):
    from sqlalchemy import update

    from agent.database import session_factory
    from agent.models import TeamRoom
    from agent.team_runtime import recover_teams

    async def restart():
        async with session_factory() as db:
            await db.execute(update(TeamRoom).values(slot=1, status="dialogue"))
            await db.commit()
        await recover_teams()

    with authed_client() as c:
        url, body = setup(c, tmp_path)
        data = dict(name="Инженер", instruction="Проверь ALPHA")
        role = c.post(url + "/roles", json=data).json()
        m = members(1)[0] | {"role": role["id"]}
        response = c.post(url, json=start_body(body, dict(members=[m])))
        path = url + "/" + response.json()["id"]
        before = finish(c, path)
        assert before["status"] == "discussed"
        c.portal.call(restart)
        assert c.put(
            url + "/roles/" + role["id"], json=data | dict(version=1, instruction="Проверь BETA")
        ).is_success
        restored = c.get(path).json()
        assert restored["status"] == "interrupted" and restored["lineup"] == before["lineup"]
        assert len(group) == 1
        follow = dict(
            request_id=str(uuid4()),
            text="Продолжай",
            share=True,
            consent=restored["consent"]["team"],
            revision=body["revision"],
        )
        assert c.post(path + "/continue", json=follow).is_success
        assert finish(c, path)["status"] == "discussed"
        assert len(group) == 2 and "ALPHA" in group[-1][1] and "BETA" not in group[-1][1]
