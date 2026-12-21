"""Локальная имитация трёх API с разными форматами сообщений."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from agent.api import settings
from agent.llm import LLMError
from agent.models import TeamRoom
from agent.team_dialogue import Turn
from agent.team_protocol import Step, TeamError, messages
from agent.team_providers import _read
from tests.integration.helpers import authed_client
from tests.integration.test_team import finish, setup


class Peers:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.replied = threading.Event()
        self.applied = threading.Event()
        self.user_note = threading.Event()
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []
        self.storm = False

    async def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert not body.get("tools")
        path = request.url.path
        if path.endswith("/chat/completions"):
            role = "analyst"
            assert request.headers["authorization"] == "Bearer glm-test"
            instructions = body["messages"][0]["content"]
            prompt = body["messages"][-1]["content"]
        elif path == "/v1/messages":
            role = "critic"
            assert request.headers["x-api-key"] == "claude-test"
            assert "authorization" not in request.headers
            instructions = body["system"]
            prompt = body["messages"][0]["content"]
        else:
            assert path == "/v1/responses" and body["store"] is False
            role = "lead"
            assert request.headers["authorization"] == "Bearer codex-test"
            instructions = body["instructions"]
            prompt = body["input"]
        ctx = json.loads(prompt)["context"]
        self.calls.append((role, ctx))
        kinds = {x["kind"] for x in ctx}
        if "вывод для итога" in instructions or "Ответь только на вопрос" in instructions:
            if self.storm:
                text = json.dumps({"kind": "share", "to": "all", "text": f"Идея {len(self.calls)}"})
            elif role == "lead":
                async with asyncio.timeout(6):
                    while not self.release.is_set():
                        await asyncio.sleep(0.01)
                text = '{"kind":"ready","text":"Согласовал критерии"}'
            elif role == "analyst" and "peer_answer" not in kinds:
                text = '{"kind":"ask","to":"critic","text":"Что проверить?"}'
            elif role == "critic" and "Ответь только на вопрос" in instructions:
                self.replied.set()
                text = "Проверить повтор слова"
            else:
                if role == "analyst":
                    self.applied.set()
                if "note" in kinds:
                    self.user_note.set()
                text = '{"kind":"ready","text":"Замечание учтено"}'
        elif role == "lead":
            text = "Сверить повторы"
        else:
            text = '{"verdict":"accept","reason":"Проверил повторы"}'
        usage = {"input_tokens": 11, "output_tokens": 5}
        if role == "analyst":
            return httpx.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 5},
                },
            )
        if role == "critic":
            return httpx.Response(
                200,
                json={
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                    "usage": usage,
                    "stop_reason": "end_turn",
                },
            )
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "usage": usage,
                "output": [
                    {"type": "reasoning", "text": "скрыто"},
                    {
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    },
                ],
            },
        )


@pytest.fixture
def peers(monkeypatch: pytest.MonkeyPatch) -> Peers:
    peers = Peers()

    async def mock(_: Any, request: httpx.Request) -> httpx.Response:
        return await peers.respond(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", mock)
    monkeypatch.setattr(settings, "team_enabled", True)
    monkeypatch.setattr(settings, "models_file", str(Path("config/team.example.yaml").resolve()))
    monkeypatch.setenv("ZAI_API_KEY", "glm-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-test")
    monkeypatch.setenv("OPENAI_API_KEY", "codex-test")
    return peers


PROFILES = {"analyst": "glm", "critic": "claude", "lead": "codex", "mode": "dialogue"}


def test_consult_while_leader_is_busy(peers: Peers, tmp_path: Path) -> None:
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        body.update(PROFILES)
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        path = url + "/" + response.json()["id"]
        try:
            assert peers.replied.wait(3), client.get(path).json()
            assert peers.applied.wait(3)
            active = client.get(path).json()
            assert active["status"] == "dialogue"
            assert all(e["role"] != "lead" for e in active["events"])
            assert client.post(url, json=body).json()["id"] == active["id"]
            note = {"request_id": str(uuid4()), "text": "Проверь ещё раз", "to": "critic"}
            assert client.post(path + "/notes", json=note).is_success
            assert client.post(path + "/notes", json={**note, "to": "all"}).status_code == 409
            assert peers.user_note.wait(2)
        finally:
            peers.release.set()
        result = finish(client, path)
        assert result["status"] == "completed", result
        assert result["mode"] == "dialogue"
        assert "скрыто" not in str(result)
        entries = result["events"]
        (question,) = (e for e in entries if e["kind"] == "ask")
        (answer,) = (e for e in entries if e["kind"] == "peer_answer")
        assert answer["reply_to"] == question["seq"] and answer["to"] == "analyst"
        assert any(e["role"] == "analyst" and answer["seq"] in e["responds_to"] for e in entries)
        assert {e["kind"] for e in peers.calls[-2][1]} >= {"note", "ready", "peer_answer"}
        assert {e["kind"] for e in peers.calls[-1][1]} >= {"draft", "ask", "peer_answer"}
        assert len(peers.calls) == 8
        assert client.post(url, json={**body, "mode": "structured"}).status_code == 409
        assert len(peers.calls) == 8


def test_block_unanswered_at_limit(peers: Peers, tmp_path: Path) -> None:
    peers.storm = True
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        response = client.post(url, json=body | PROFILES)
        result = finish(client, url + "/" + response.json()["id"])
        assert result["status"] == "blocked"
        assert result["events"][-1]["kind"] == "limit"
        assert len(peers.calls) == 8


def test_stop_during_peer_exchange(peers: Peers, tmp_path: Path) -> None:
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        path = url + "/" + client.post(url, json=body | PROFILES).json()["id"]
        assert peers.applied.wait(3)
        stopped = client.post(path + "/stop").json()
        peers.release.set()
        assert stopped["status"] == "stopped"
        assert not any(e["kind"] == "draft" for e in client.get(path).json()["events"])


def test_no_key_no_fallback(peers: Peers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        assert client.post(url, json=body | PROFILES).status_code == 409
        assert not peers.calls


@pytest.mark.parametrize(
    "item",
    [
        {"kind": "ask", "to": "all"},
        {"kind": "ask", "to": "analyst"},
        {"kind": "share", "to": "outside"},
        {"kind": "ready", "role": "user"},
        {"kind": "peer_answer", "reply_to": 15},
    ],
)
def test_address_and_author_are_enforced(item: dict[str, Any]) -> None:
    with pytest.raises(TeamError):
        Turn("analyst", [], None, 5).message(json.dumps({"text": "test", **item}))


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        ("openai_responses", {"status": "incomplete"}),
        ("openai_responses", {"status": "completed", "output": [{"type": "function_call"}]}),
        ("anthropic", {"type": "message", "role": "assistant", "stop_reason": "max_tokens"}),
        (
            "anthropic",
            {
                "type": "message",
                "role": "assistant",
                "stop_reason": "end_turn",
                "content": [{"type": "tool_use"}],
            },
        ),
    ],
)
def test_non_text_replies_rejected(kind: str, body: dict[str, Any]) -> None:
    with pytest.raises(LLMError):
        _read(kind, body)


def test_dialogue_continues_once_without_private_questions(peers: Peers, tmp_path: Path) -> None:
    peers.release.set()
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        path = url + "/" + client.post(url, json=body | PROFILES).json()["id"]
        first = finish(client, path)
        question = {
            "request_id": str(uuid4()),
            "share": True,
            "role": "lead",
            "text": "Личный вопрос",
            "consent": first["consent"]["lead"],
        }
        assert client.post(path + "/ask", json=question).is_success
        settled = finish(client, path)
        assert client.post(path + "/ask", json=question | {"role": "critic"}).status_code == 409
        follow = {
            "request_id": str(uuid4()),
            "share": True,
            "text": "Добавь пример",
            "consent": settled["consent"]["team"],
            "revision": body["revision"],
        }
        before = len(peers.calls)
        assert client.post(path + "/continue", json=follow).is_success
        assert client.post(path + "/continue", json=follow).is_success
        second = finish(client, path)
        assert second["round"] == 2 and second["status"] == "completed"
        assert sum(e["kind"] == "ask" for e in second["events"]) == 2
        assert len(peers.calls) - before == 7
        for _, ctx in peers.calls[before:]:
            assert not any(e["kind"] in {"question", "answer"} for e in ctx)
            assert any(e["text"] == "Добавь пример" for e in ctx)


@pytest.mark.parametrize(("step", "kind"), [("review", "draft"), ("recheck", "revision")])
def test_critic_receives_own_current_pairs_only(step: Step, kind: str) -> None:
    def entry(seq: int, event: str, role: str, text: str, **links: Any) -> dict[str, Any]:
        return {"seq": seq, "kind": event, "role": role, "text": text, "round": 2, **links}

    room = TeamRoom(
        goal="Проверить расчёт",
        events=[
            entry(1, "dialogue", "system", "Обсуждение", round=1),
            entry(2, "ask", "critic", "Старый вопрос", to="lead", round=1),
            entry(3, "peer_answer", "lead", "Старый ответ", to="critic", reply_to=2, round=1),
            entry(4, "question", "user", "Личный вопрос", to="critic"),
            entry(5, "answer", "critic", "Личный ответ"),
            entry(6, "ask", "analyst", "Уточнение для ведущего", to="lead"),
            entry(7, "peer_answer", "lead", "Только аналитику", to="analyst", reply_to=6),
            entry(8, "ask", "analyst", "Есть пример?", to="critic"),
            entry(9, "ask", "critic", "Какие данные?", to="lead"),
            entry(10, "peer_answer", "lead", "Пустой ввод", to="critic", reply_to=9),
            entry(11, "peer_answer", "critic", "Деление на ноль", to="analyst", reply_to=8),
            entry(12, "ask", "critic", "Нет ответа", to="lead"),
            entry(13, "peer_answer", "analyst", "Чужая ссылка", to="critic", reply_to=12),
            entry(14, kind, "lead", "Решение"),
        ],
    )
    entries = json.loads(messages(room, step)[1]["content"])["context"]
    assert [e["text"] for e in entries] == [
        "Есть пример?",
        "Какие данные?",
        "Пустой ввод",
        "Деление на ноль",
        "Решение",
    ]
    assert [e["reply_to"] for e in entries if e["kind"] == "peer_answer"] == [9, 8]


@pytest.mark.parametrize(
    ("trusted", "steps", "limit"), [(True, 17, 17), (False, 17, 12), (True, 9, 9)]
)
def test_shared_step_budget(peers, tmp_path, monkeypatch, trusted, steps, limit):
    from agent.model_registry import load_registry

    peers.storm = True
    models = load_registry(settings).models
    free = {m.base_url: [m.model] for name, m in models.items() if trusted or name != "claude"}
    monkeypatch.setattr(settings, "team_free_models", free)
    monkeypatch.setattr(settings, "max_inference_steps", steps)
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        cfg = client.get("/api/config/public").json()
        assert min(p["team_dialogue_steps"] for p in cfg["llm_profiles"]) == limit
        assert client.post(url, json=body | PROFILES | {"steps": limit + 1}).status_code == 409
        assert not peers.calls
        response = client.post(url, json=body | PROFILES | {"steps": limit})
        result = finish(client, url + "/" + response.json()["id"])
        assert result["steps"] == limit
        assert result["status"] == "blocked" and len(peers.calls) == limit - 4


@pytest.mark.parametrize(
    ("suffix", "status", "code", "reason", "role"),
    [
        ("chat/completions", 429, "insufficient_quota", "исчерпана квота", "Аналитик"),
        ("messages", 429, "rate_limit_exceeded", "частота запросов", "Критик"),
        ("responses", 402, "billing", "требует оплату", "Ведущий"),
        ("responses", 429, "insufficient_quota", "исчерпана квота", "Ведущий"),
    ],
)
def test_quota_recovery(peers, monkeypatch, tmp_path, suffix, status, code, reason, role):
    peers.release.set()
    failing = False
    attempts = 0

    async def respond(_, request):
        nonlocal attempts
        if failing and request.url.path.endswith(suffix):
            attempts += 1
            return httpx.Response(status, json={"error": {"type": code, "message": "SECRET"}})
        return await peers.respond(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        path = url + "/" + client.post(url, json=body | PROFILES).json()["id"]
        first = finish(client, path)
        assert first["status"] == "completed"
        failing = True
        follow = {"revision": body["revision"], "share": True}
        second = dict(
            follow, request_id=str(uuid4()), text="Условие 2", consent=first["consent"]["team"]
        )
        assert client.post(path + "/continue", json=second).is_success
        stopped = finish(client, path)
        assert stopped["status"] == "error" and attempts == 1
        message = stopped["events"][-1]["text"]
        assert role in message and reason in message and "SECRET" not in str(stopped)
        assert stopped["profiles"] == first["profiles"]
        failing = False
        peers.calls.clear()
        third = dict(
            follow, request_id=str(uuid4()), text="Дальше", consent=stopped["consent"]["team"]
        )
        assert client.post(path + "/continue", json=third).is_success
        assert finish(client, path)["status"] == "completed"
        for _, ctx in peers.calls:
            assert {"Сверить повторы", "Условие 2", "Дальше"} <= {e["text"] for e in ctx}
