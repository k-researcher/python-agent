"""A discussion that goes on: new rounds and questions to one participant."""

from __future__ import annotations

import asyncio
import json
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from agent import team_api, team_protocol, team_runtime
from agent.api import settings
from agent.config import LLMProfileSettings
from agent.database import session_factory
from agent.llm import LLMClient, LLMResponse
from agent.model_overrides import LLMModelOverride
from agent.wire import WireRequest
from tests.integration.helpers import authed_client, login
from tests.integration.test_team import Models, finish, setup

URL = "https://test.invalid/v1"
ACCEPT = '{"verdict":"accept","reason":"Совпадает с условием"}'
TASKS = [(name, text) for name, text in team_protocol.TASKS.items() if name != "recheck"]


class Dialog(Models):
    """Each call is known by its task, so a later round and a question work too."""

    def __init__(self) -> None:
        super().__init__()
        self.steps: list[tuple[str, str, list[dict[str, Any]]]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.refuse = False

    async def send(self, client: LLMClient, request: WireRequest) -> LLMResponse:
        assert client.model.max_retries == 0
        assert not request.payload.get("tools")
        system = request.payload["messages"][0]["content"]
        context = json.loads(request.payload["messages"][1]["content"])["context"]
        step = next(name for name, text in TASKS if text in system)
        # A revision of an earlier round is only a material, not the version to recheck.
        last = max((entry["round"] for entry in context), default=1)
        if any(entry["kind"] == "revision" and entry["round"] == last for entry in context):
            step = "recheck"
        model = client.model.model
        self.steps.append((model, step, context))
        self.calls.append((model, context))
        if step in ("analysis", "challenge"):
            if len(self.calls) == 2:
                self.parallel.set()
            async with asyncio.timeout(3):
                while not (self.parallel.is_set() and self.proceed.is_set()):
                    await asyncio.sleep(0.005)
            content = "Решение" if step == "analysis" else "Контрпример"
        elif step in ("review", "recheck"):
            content = self.reports.pop(0) if self.reports else ACCEPT
        elif step == "question":
            self.entered.set()
            async with asyncio.timeout(5):
                while not self.gate.is_set():
                    await asyncio.sleep(0.005)
            content = "" if self.refuse else f"Ответ профиля {model}"
        else:
            self.draft += 1
            content = f"Вариант {self.draft}"
        return LLMResponse(content, [], "length" if self.truncated else "stop", 31, 15, "private")


@pytest.fixture()
def dialog(monkeypatch: pytest.MonkeyPatch) -> Dialog:
    fake = Dialog()

    async def send(client: LLMClient, request: WireRequest) -> LLMResponse:
        return await fake.send(client, request)

    monkeypatch.setattr(settings, "team_enabled", True)
    monkeypatch.setattr(settings, "max_session_cost", None)
    monkeypatch.setattr(settings, "max_session_tokens", None)
    monkeypatch.setattr(settings, "team_free_models", {})
    monkeypatch.setattr(
        settings,
        "llm_profiles",
        {
            name: LLMProfileSettings(base_url=URL, model=name, api_key="private")
            for name in ("a", "b", "c")
        },
    )
    monkeypatch.setattr(settings, "default_llm_profile", "a")
    monkeypatch.setattr(LLMClient, "send", send)
    return fake


def revision(client: TestClient) -> str:
    return str(client.get("/api/config/public").json()["models_checksum"])


def follow(client: TestClient, path: str, text: str = "Добавь оценку рисков") -> dict[str, Any]:
    """Continue the discussion with what the page shows: settings and destinations."""
    room = client.get(path).json()
    return {
        "text": text,
        "revision": revision(client),
        "share": True,
        "consent": room.get("consent", {}).get("team") or "0" * 16,
        "request_id": str(uuid4()),
    }


def ask(client: TestClient, path: str, role: str, text: str) -> dict[str, Any]:
    room = client.get(path).json()
    return {
        "role": role,
        "text": text,
        "share": True,
        "consent": room.get("consent", {}).get(role) or "0" * 16,
        "request_id": str(uuid4()),
    }


def completed(client: TestClient, path: Path) -> tuple[str, str]:
    url, body = setup(client, path)
    room = client.post(url, json=body).json()
    room_path = url + "/" + room["id"]
    assert finish(client, room_path)["status"] == "completed"
    return room_path, url


def test_continuation_keeps_the_history_and_checks_the_new_answer(dialog, tmp_path):
    with authed_client() as client:
        path, url = completed(client, tmp_path)
        first = client.get(path).json()
        assert first["round"] == 1 and first["rounds_left"] == 3
        old_answer = next(
            e
            for e in first["events"]
            if e["seq"] in first["events"][-1]["responds_to"] and e["role"] == "lead"
        )
        body = follow(client, path)
        dialog.proceed.clear()
        started = client.post(path + "/continue", json=body)
        assert started.status_code == 200, started.text
        assert started.json()["round"] == 2 and started.json()["active"]
        # A repeated click and a lost answer do not start a second run.
        assert (
            client.post(path + "/continue", json=body).json()["version"]
            == (started.json()["version"])
        )
        changed = client.post(path + "/continue", json=body | {"text": "Другое"})
        assert changed.status_code == 409
        # Two calls of the new round are open and wait; nothing else was sent.
        assert sorted(step for _, step, _ in dialog.steps[4:]) == ["analysis", "challenge"]
        middle = client.get(path).json()
        assert middle["status"] == "parallel" and middle["rounds_left"] == 2
        dialog.proceed.set()
        second = finish(client, path)
        assert second["status"] == "completed" and second["round"] == 2

        assert sorted(m for m, step, _ in dialog.steps[4:6]) == ["a", "c"]
        assert [step for _, step, _ in dialog.steps[6:]] == ["draft", "review"]
        events = second["events"]
        assert [e["seq"] for e in events] == list(range(2, second["version"] + 1))
        assert events[: len(first["events"])] == first["events"]
        assert {e["round"] for e in events[: len(first["events"])]} == {1}
        assert {e["round"] for e in events[len(first["events"]) :]} == {2}
        # The old approval is not an approval of the new answer. The old answer is
        # only a material of the new round.
        final = events[-1]
        assert final["verdict"] == "accept" and final["round"] == 2
        assert first["events"][-1]["seq"] not in final["responds_to"]
        new_answer = next(
            e
            for e in events
            if e["seq"] in final["responds_to"] and e["role"] == "lead" and e["round"] == 2
        )
        assert new_answer["round"] == 2 and new_answer["text"] == "Вариант 2"
        assert old_answer["text"] == "Вариант 1"
        # The new round sees the accepted answer of the old one, and nothing older.
        draft = dialog.steps[6][2]
        assert [(e["kind"], e["round"]) for e in draft if e["round"] == 1] == [("draft", 1)]
        assert {e["kind"] for e in draft if e["round"] == 2} == {
            "analysis",
            "challenge",
            "followup",
        }
        # The first analysis and the first counterexample are not sent again.
        carried = {e["kind"] for _, _, ctx in dialog.steps[6:] for e in ctx if e["round"] == 1}
        assert carried == {"draft"}
        assert len(client.get(url).json()) == 1
        assert client.get(path).json()["rounds_left"] == 2


def test_continuation_after_an_objection_carries_the_objection(dialog, tmp_path):
    objection = '{"verdict":"revise","reason":"Нет оценки рисков"}'
    dialog.reports = [objection, objection, '{"verdict":"accept","reason":"Теперь верно"}']
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        path = url + "/" + room["id"]
        disputed = finish(client, path)
        assert disputed["status"] == "blocked" and len(dialog.steps) == 6
        body = follow(client, path, "Оцени риски по срокам и стоимости")
        assert client.post(path + "/continue", json=body).status_code == 200
        result = finish(client, path)
        assert result["status"] == "completed" and result["round"] == 2
        assert sorted(step for _, step, _ in dialog.steps[6:8]) == ["analysis", "challenge"]
        assert [step for _, step, _ in dialog.steps[8:]] == ["draft", "review"]
        draft = dialog.steps[8][2]
        carried = [(e["kind"], e["round"]) for e in draft if e["round"] == 1]
        assert carried == [("revision", 1), ("recheck", 1)]
        assert [e["text"] for e in draft if e["round"] == 1] == ["Вариант 2", "Нет оценки рисков"]
        assert {e["kind"] for e in draft if e["round"] == 2} == {
            "analysis",
            "challenge",
            "followup",
        }
        review = dialog.steps[9][2]
        assert any(e["kind"] == "recheck" and e["text"] == "Нет оценки рисков" for e in review)
        assert any(e["kind"] == "followup" and "Оцени риски" in e["text"] for e in review)


def test_question_is_answered_by_the_asked_participant_only(dialog, tmp_path):
    with authed_client() as client:
        path, _ = completed(client, tmp_path)
        before = client.get(path).json()
        assert before["questions_left"] == 12
        body = ask(client, path, "critic", "Почему принят второй вариант?")
        sent = client.post(path + "/ask", json=body)
        assert sent.status_code == 200 and sent.json()["status"] == "question"
        again = client.post(path + "/ask", json=body)
        assert again.status_code == 200 and again.json()["status"] == "question"
        assert client.post(path + "/ask", json=body | {"text": "Иное"}).status_code == 409
        result = finish(client, path)
        assert result["status"] == "completed" and result["round"] == 1
        assert result["questions_left"] == 11
        assert [(m, step) for m, step, _ in dialog.steps[4:]] == [("c", "question")]
        question, answer = result["events"][-2:]
        assert question["kind"] == "question" and question["to"] == "critic"
        assert answer["kind"] == "answer" and answer["role"] == "critic"
        assert answer["text"] == "Ответ профиля c" and "verdict" not in answer
        assert question["seq"] in answer["responds_to"]
        assert result["events"][: len(before["events"])] == before["events"]
        # The asked participant receives the materials of the discussion and its question.
        materials = dialog.steps[4][2]
        assert {e["kind"] for e in materials} >= {"draft", "review", "question"}
        # A question to another participant carries neither the earlier question nor the answer.
        second = ask(client, path, "analyst", "Какие допущения?")
        assert client.post(path + "/ask", json=second).status_code == 200
        result = finish(client, path)
        assert result["status"] == "completed" and result["events"][-1]["role"] == "analyst"
        materials = dialog.steps[5][2]
        assert not [e for e in materials if e["kind"] == "answer"]
        assert [e["text"] for e in materials if e["kind"] == "question"] == ["Какие допущения?"]
        # The team never receives a question or an answer.
        assert client.post(path + "/continue", json=follow(client, path)).status_code == 200
        assert finish(client, path)["status"] == "completed"
        kinds = {e["kind"] for _, step, context in dialog.steps[6:] for e in context}
        assert not kinds & {"question", "answer"}
        assert "Ответ профиля" not in str(dialog.steps[6:])


def test_question_waits_for_the_slot_and_can_be_stopped(dialog, tmp_path):
    dialog.proceed.clear()
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        path = url + "/" + room["id"]
        assert dialog.parallel.wait(2)
        busy = client.post(path + "/ask", json=ask(client, path, "lead", "Что дальше?"))
        assert busy.status_code == 409 and len(dialog.steps) == 2
        assert client.post(path + "/continue", json=follow(client, path)).status_code == 409
        dialog.proceed.set()
        assert finish(client, path)["status"] == "completed"
        dialog.gate.clear()
        assert (
            client.post(path + "/ask", json=ask(client, path, "lead", "Что дальше?")).status_code
            == 200
        )
        assert dialog.entered.wait(2)
        assert client.post(path + "/stop").json()["status"] == "stopped"
        dialog.gate.set()
        result = finish(client, path)
        assert result["status"] == "stopped" and result["rounds_left"] == 3
        # The late answer is dropped, and the call was made once.
        assert not [e for e in result["events"] if e["kind"] == "answer"]
        assert [step for _, step, _ in dialog.steps].count("question") == 1


def test_someone_else_cannot_continue_or_ask(dialog, tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "api_token", "test-token")
    with authed_client() as client:
        path, _ = completed(client, tmp_path)
        own = client.cookies.get("agent_session"), client.headers["X-Agent-CSRF"]
        client.cookies.clear()
        login(client)
        assert client.post(path + "/ask", json=ask_local(path, "lead")).status_code == 404
        assert client.post(path + "/continue", json=follow_local(path)).status_code == 404
        client.cookies.clear()
        client.cookies.set("agent_session", own[0])
        client.headers["X-Agent-CSRF"] = own[1]
        assert len(dialog.steps) == 4


def ask_local(path: str, role: str) -> dict[str, Any]:
    return {
        "role": role,
        "text": "Вопрос",
        "share": True,
        "consent": "0" * 16,
        "request_id": str(uuid4()),
    }


def follow_local(path: str) -> dict[str, Any]:
    return {
        "text": "Дальше",
        "revision": "x",
        "share": True,
        "consent": "0" * 16,
        "request_id": str(uuid4()),
    }


def test_failed_question_keeps_the_verified_result(dialog, tmp_path, monkeypatch):
    with authed_client() as client:
        path, _ = completed(client, tmp_path)
        before = client.get(path).json()["events"]
        dialog.refuse = True
        assert (
            client.post(path + "/ask", json=ask(client, path, "critic", "Почему?")).status_code
            == 200
        )
        result = finish(client, path)
        assert result["status"] == "completed" and result["round"] == 1
        assert result["events"][: len(before)] == before
        assert (
            result["events"][-2]["kind"] == "question" and result["events"][-1]["kind"] == "error"
        )
        assert "Критик · c — получен пустой ответ" in result["events"][-1]["text"]
        dialog.refuse = False
        monkeypatch.setattr(team_protocol, "estimate_wire", lambda request: 10**9)
        assert (
            client.post(path + "/ask", json=ask(client, path, "critic", "А теперь?")).status_code
            == 200
        )
        result = finish(client, path)
        assert result["status"] == "completed"
        assert (
            result["events"][-1]["text"]
            == "Критик · c — недостаточно контекста. Уменьшите объём материалов."
        )
        assert [step for _, step, _ in dialog.steps[4:]] == ["question"]


def test_new_destination_needs_a_new_consent(dialog, tmp_path, monkeypatch):
    with authed_client() as client:
        path, _ = completed(client, tmp_path)
        old = client.get(path).json()["consent"]
        other = settings.llm_profiles["b"].model_copy(
            update={"base_url": "https://other.invalid/v1"}
        )
        monkeypatch.setitem(settings.llm_profiles, "b", other)
        body = ask(client, path, "lead", "Что дальше?") | {"consent": old["lead"]}
        refused = client.post(path + "/ask", json=body)
        assert refused.status_code == 409 and "Адресат изменился" in refused.text
        assert len(dialog.steps) == 4
        fresh = client.get(path).json()["consent"]
        assert fresh["lead"] != old["lead"] and fresh["analyst"] == old["analyst"]
        assert client.post(path + "/ask", json=body | {"consent": fresh["lead"]}).status_code == 200
        assert finish(client, path)["status"] == "completed"
        stale = follow(client, path) | {"revision": "old"}
        assert client.post(path + "/continue", json=stale).status_code == 409
        assert "Настройки моделей изменились" in client.post(path + "/continue", json=stale).text
        assert client.post(path + "/continue", json=follow(client, path)).status_code == 200
        assert finish(client, path)["round"] == 2
        assert sorted(m for m, step, _ in dialog.steps[5:7]) == ["a", "c"]


def test_rounds_and_questions_are_bounded(dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(team_runtime, "MAX_QUESTIONS", 2)
    monkeypatch.setattr(team_api, "MAX_QUESTIONS", 2)
    with authed_client() as client:
        path, _ = completed(client, tmp_path)
        for _ in range(2):
            assert (
                client.post(path + "/ask", json=ask(client, path, "lead", "А если?")).status_code
                == 200
            )
            assert finish(client, path)["status"] == "completed"
        third = client.post(path + "/ask", json=ask(client, path, "lead", "А если?"))
        assert third.status_code == 409 and "предел вопросов" in third.text
        for _ in range(3):
            assert client.post(path + "/continue", json=follow(client, path)).status_code == 200
            assert finish(client, path)["status"] == "completed"
        last = client.post(path + "/continue", json=follow(client, path))
        assert last.status_code == 409 and "предел раундов" in last.text
        room = client.get(path).json()
        assert room["round"] == 4 and room["rounds_left"] == 0 and room["questions_left"] == 0
        # Every call is in the history: 4 rounds and 2 questions, nothing hidden.
        assert sum("prompt_tokens" in e for e in room["events"]) == len(dialog.steps) == 18


def test_money_limit_trusts_only_named_pairs(dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_session_cost", Decimal("1"))
    monkeypatch.setattr(settings, "team_free_models", {})
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        refused = client.post(url, json=body)
        assert refused.status_code == 409, refused.text
        detail = refused.json()["detail"]
        assert "«a» (аналитик)" in detail and "AGENT_TEAM_FREE_MODELS" in detail
        assert not dialog.steps
        # The client cannot declare a model free, whatever it sends.
        for field in ({"free": True}, {"team_free_models": {URL: ["a"]}}, {"cost": 0}):
            assert client.post(url, json=body | field).status_code == 422
        # One spelling of the address covers every profile of the pair.
        trusted = {"https://TEST.invalid/v1/": ["a", "b"]}
        monkeypatch.setattr(settings, "team_free_models", trusted)
        partial = client.post(url, json=body)
        assert partial.status_code == 409 and "«c» (критик)" in partial.text
        monkeypatch.setattr(settings, "team_free_models", trusted | {URL: ["c"]})
        room = client.post(url, json=body)
        assert room.status_code == 200, room.text
        assert finish(client, url + "/" + room.json()["id"])["status"] == "completed"
        # A question trusts its one participant; the others do not matter.
        path = url + "/" + room.json()["id"]
        monkeypatch.setattr(settings, "team_free_models", {URL: ["c"]})
        assert (
            client.post(path + "/ask", json=ask(client, path, "critic", "Почему?")).status_code
            == 200
        )
        assert finish(client, path)["status"] == "completed"
        assert (
            client.post(path + "/ask", json=ask(client, path, "analyst", "Почему?")).status_code
            == 409
        )
        assert [step for _, step, _ in dialog.steps[4:]] == ["question"]
        assert client.post(path + "/continue", json=follow(client, path)).status_code == 409


def test_database_override_changes_the_trusted_pair(dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_session_cost", Decimal("1"))
    monkeypatch.setattr(settings, "team_free_models", {URL: ["a", "b", "c"]})

    async def override() -> None:
        async with session_factory() as db:
            db.add(LLMModelOverride(id="a", fields={"model": "a2"}))
            await db.commit()

    with authed_client() as client:
        client.portal.call(override)
        shown = client.get("/api/config/public").json()["llm_profiles"]
        assert next(m["model"] for m in shown if m["name"] == "a") == "a2"
        url, body = setup(client, tmp_path)
        refused = client.post(url, json=body)
        assert refused.status_code == 409 and "«a» (аналитик)" in refused.text
        assert not dialog.steps
        # The operator names the pair that is really called.
        monkeypatch.setattr(settings, "team_free_models", {URL: ["a", "a2", "b", "c"]})
        room = client.post(url, json=body)
        assert room.status_code == 200 and finish(client, url + "/" + room.json()["id"]) is not None


def test_trust_is_checked_again_before_every_call(dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_session_cost", Decimal("1"))
    monkeypatch.setattr(settings, "team_free_models", {URL: ["a", "b", "c"]})
    dialog.proceed.clear()
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        path = url + "/" + room["id"]
        assert dialog.parallel.wait(2)
        monkeypatch.setattr(settings, "team_free_models", {})
        dialog.proceed.set()
        result = finish(client, path)
        assert result["status"] == "error" and len(dialog.steps) == 2
        assert "не объявил бесплатным" in result["events"][-1]["text"]
        assert client.post(path + "/continue", json=follow(client, path)).status_code == 409
        assert len(dialog.steps) == 2


def test_replace_participant_in_same_room(dialog, tmp_path, monkeypatch):
    with authed_client() as client:
        path, _ = completed(client, tmp_path)
        private = ask(client, path, "critic", "Личное")
        assert client.post(path + "/ask", json=private).is_success
        first = finish(client, path)
        old = first["profiles"]
        new = {"analyst": "a", "lead": "a", "critic": "b"}
        monkeypatch.setattr(settings, "max_session_cost", Decimal("1"))
        monkeypatch.setattr(settings, "team_free_models", {URL: ["a", "b"]})
        assert not client.get(path).json()["consent"]["team"]
        for invalid in (old, new | {"critic": "a"}, new | {"analyst": "unknown"}):
            assert not client.post(path + "/preview", json=invalid).json()["consent"]["team"]
        proposal = client.post(path + "/preview", json=new).json()
        assert proposal["consent"]["team"]
        body = follow(client, path) | {"profiles": new, "consent": first["consent"]["team"]}
        assert client.post(path + "/continue", json=body).status_code == 409
        assert client.get(path).json()["profiles"] == old
        assert len(dialog.calls) == 5
        body["consent"] = proposal["consent"]["team"]
        assert client.post(path + "/continue", json=body).is_success
        second = finish(client, path)
        assert second["status"] == "completed" and second["profiles"] == new
        assert second["events"][: len(first["events"])] == first["events"]
        assert second["events"][-1]["profile"] == "b"
        assert first["events"][-1]["profile"] == "c"
        assert "Личное" not in str(dialog.steps[5:])
        assert "Ответ профиля" not in str(dialog.steps[5:])
        assert client.post(path + "/continue", json=body).is_success
        assert client.post(path + "/continue", json=body | {"profiles": old}).status_code == 409
        assert (
            client.post(path + "/continue", json=body | {"request_id": str(uuid4())}).status_code
            == 409
        )
        assert len(dialog.calls) == 9
