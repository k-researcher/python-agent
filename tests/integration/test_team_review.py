"""Project materials and per-step recovery through the real team endpoints."""

import base64
import io
import json
import zipfile
from uuid import uuid4

import httpx
import pytest

from agent.api import settings
from agent.config import Settings
from agent.llm import LLMClient, LLMResponse
from tests.integration.helpers import authed_client
from tests.integration.test_team import finish, models, setup  # noqa: F401
from tests.integration.test_team_roles import group, members, start_body  # noqa: F401


def test_clean_install(monkeypatch):
    monkeypatch.delenv("AGENT_TEAM_ENABLED", raising=False)
    assert Settings().team_enabled
    monkeypatch.setenv("AGENT_TEAM_ENABLED", "false")
    assert not Settings().team_enabled


@pytest.mark.parametrize("dialogue", [False, True])
def test_project_evidence(group, tmp_path, dialogue):  # noqa: F811
    code = tmp_path / "PaymentService.php"
    code.write_text("<?php\npassword='no-leak'\nfunction charge() { credit(); }\n")
    for file in [
        "storage/log.php",
        "data/example.py",
        ".env",
        "config/models.yaml",
        ".secret/creds.txt",
        "vendor/index.php",
        "node_modules/mod.js",
    ]:
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True)
        path.write_text("not-for-review")
    (tmp_path / "bad.php").symlink_to(tmp_path / "data/example.py")
    (tmp_path / "dup.php").hardlink_to(tmp_path / "data/example.py")
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        preview = c.post(url + "/materials", json={"goal": "Review PaymentService"})
        assert preview.status_code == 200
        assert "no-leak" not in preview.text and "not-for-review" not in preview.text
        assert "3: function charge" in preview.text and len(preview.json()) == 1
        assert not group
        if dialogue:
            body = start_body(body, dict(members=members(2), writer="m1", reviewer="m2"))
        body.update(
            project_context=True,
            attachments=[dict(name="trace.txt", text="evidence token=abc123")],
        )
        opened = c.post(url, json=body)
        assert opened.status_code == 200, opened.text
        path = url + "/" + opened.json()["id"]
        result = finish(c, path)
        assert result["status"] == "completed"
        assert result["sources"] == ["PaymentService.php"]
        assert "function charge" not in json.dumps(result)
        assert len(group) == 4
        for _, _, user in group:
            assert "3: function charge" in user and "evidence" in user
            assert "no-leak" not in user and "abc123" not in user and "new content" not in user
        assert c.post(url, json=body | {"project_context": False}).status_code == 409


def test_upload_preview(group, tmp_path):  # noqa: F811
    with authed_client() as c:
        url, _ = setup(c, tmp_path)

        def upload(name, content):
            return c.post(
                url + "/attachment", json={"name": name, "data": base64.b64encode(content).decode()}
            )

        assert upload(".env", b"LEAK").status_code == 422
        assert upload("models.yaml", b"LEAK").status_code == 422
        assert upload("data.bin", b"\0\1\2").json()["kind"] == "Только описание"
        assert "hidden" not in upload("logs.txt", b"token=hidden").text
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", "<root><t>Demo</t><t>password=hidden</t></root>")
        doc = upload("demo.docx", buf.getvalue())
        assert "Demo" in doc.text and "hidden" not in doc.text
        assert not group


@pytest.mark.parametrize("failure", ["timeout", "length", "bad_json"])
@pytest.mark.parametrize("free", [True, False])
def test_retry_only_review(group, monkeypatch, tmp_path, failure, free):  # noqa: F811
    calls = []
    if free:
        monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    original = LLMClient.send

    async def send(client, request):
        stage = "check" if "verdict" in request.payload["messages"][0]["content"] else "work"
        calls.append((stage, request.payload["max_tokens"]))
        if stage == "check" and len(calls) == 4:
            if failure == "timeout":
                raise httpx.ReadTimeout("DO_NOT_LOG")
            return LLMResponse("DO_NOT_LOG", [], "length" if failure == "length" else "stop", 9, 14)
        return await original(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        path = url + "/" + c.post(url, json=body).json()["id"]
        room = finish(c, path)
        if free:
            assert room["status"] == "completed", room
        else:
            assert room["status"] == "error" and len(calls) == 4
            assert room["can_retry"] and "Критик" in room["events"][-1]["text"]
            retry = dict(share=True, consent=room["consent"]["team"], request_id=str(uuid4()))
            assert c.post(path + "/retry", json=retry | {"consent": "0" * 16}).status_code == 409
            assert c.post(path + "/retry", json=retry).is_success
            room = finish(c, path)
            assert c.post(path + "/retry", json=retry).is_success
        assert room["status"] == "completed" and room["round"] == 1
        assert [k for k, _ in calls] == ["work"] * 3 + ["check"] * 2
        assert "DO_NOT_LOG" not in str(room)
        assert [e["kind"] for e in room["events"]].count("draft") == 1
        if free and failure == "length":
            assert calls[-1][1] > calls[-2][1]


def test_review_beyond_six(models, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    models.reports[:0] = [
        '{"verdict":"revise","reason":"First"}',
        '{"verdict":"revise","reason":"Second"}',
    ]
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "completed"
        assert len(models.calls) == 8
        last = models.calls[-1][1]["context"]
        assert [item["text"] for item in last if item["kind"] == "revision"] == ["Вариант 3"]
        assert "Second" in str(last) and "First" not in str(last)


def test_multiple_roots_and_lookup(group, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    roots = [tmp_path / value for value in ("project", "other", "contracts")]
    for n, root in enumerate(roots):
        root.mkdir()
        (root / "sample.py").write_text(f"unique_test_{n}")
    (roots[2] / "many.py").write_text("hello\n" * 710 + "specific_result")
    hidden = tmp_path / "storage"
    hidden.mkdir()
    (hidden / "many.py").write_text("leak-marker")
    (roots[2] / "external").symlink_to(hidden)
    old = LLMClient.send

    async def send(client, request):
        body = json.loads(request.payload["messages"][1]["content"])
        assert str(tmp_path) not in str(body) and "leak-marker" not in str(body)
        if client.model.model == "a":
            if not body.get("findings"):
                return LLMResponse('{"inspect":"@2/many.py","line":711}', [], "stop", 1, 1)
            assert "711: specific_result" in str(body["findings"])
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, roots[0])
        for path in [hidden, roots[2] / "external", "relative", "/"]:
            assert c.post(url + "/directory", json={"value": str(path)}).status_code == 422
        paths = [
            c.post(url + "/directory", json={"value": str(root)}).json()["path"]
            for root in roots[1:]
        ]
        body.update(project_context=True, directories=paths)
        opened = c.post(url, json=body)
        assert opened.is_success, opened.text
        room = finish(c, url + "/" + opened.json()["id"])
        assert room["status"] == "completed", room
        assert room["directories"] == paths and room["project_context"]
        assert {"sample.py", "@1/sample.py", "@2/sample.py"} <= set(room["sources"])
        assert [e["sources"] for e in room["events"] if e["kind"] == "inspection"] == [
            ["@2/many.py"]
        ]
        assert c.post(url, json=body | {"directories": []}).status_code == 409


def test_explicit_links(group, tmp_path, monkeypatch):  # noqa: F811
    from agent.tools.web_fetch import WebFetchTool

    monkeypatch.setattr(settings, "network_allowlist", [])
    with authed_client() as c:
        url, _ = setup(c, tmp_path)
        monkeypatch.setattr(settings, "allow_network_tools", False)
        assert (
            "Только адрес"
            in c.post(url + "/link", json={"value": "https://example.org/"}).json()["kind"]
        )
        monkeypatch.setattr(settings, "allow_network_tools", True)
        for value in (
            "file:///etc/hosts",
            "https://login:password@example.org",
            "https://127.0.0.1/",
            "https://example.org",
        ):
            assert c.post(url + "/link", json={"value": value}).status_code == 422

        async def fake(self, context, arguments):
            return {"markdown": "demo password=hidden", "status": 200, "truncated": False}

        monkeypatch.setattr(WebFetchTool, "execute", fake)
        page = c.post(
            url + "/link", json={"value": "https://example.org/test?local=discard"}
        ).json()
        assert (
            "demo" in page["text"]
            and "hidden" not in page["text"]
            and "discard" not in page["text"]
        )
        assert not group


@pytest.mark.parametrize("mode", ["read", "auto", "review", "conflict"])
def test_edits(group, tmp_path, monkeypatch, mode):  # noqa: F811
    project = tmp_path / "work"
    project.mkdir()
    code = project / "demo.py"
    code.write_text("x = 0\n")
    extra = tmp_path / "more"
    extra.mkdir()
    items = [
        dict(path="demo.py", old="x = 0", new="x = 1"),
        dict(path="@1/test.py", old="", new="assert x == 1"),
        dict(path="@copy1", old="demo", new="patched"),
    ]
    old = LLMClient.send

    async def send(client, request):
        if client.model.model == "b":
            return LLMResponse(
                "План\n```team-edit\n" + json.dumps(items) + "\n```\n\nПояснение", [], "stop", 1, 1
            )
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, project)
        grant = "review" if mode == "conflict" else mode
        body.update(
            project_context=True,
            project_access=grant,
            directories=[str(extra)],
            directory_access=[grant],
            attachments=[dict(name="demo.txt", text="demo")],
            copy_access=[grant],
        )
        room = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert room["status"] == "completed", room
        draft = next(e for e in room["events"] if e["kind"] == "draft")
        endpoint = url + "/" + room["id"] + "/apply"
        action = dict(version=room["version"], index=0, draft=draft["seq"], request_id=str(uuid4()))
        if mode != "auto":
            assert code.read_text() == "x = 0\n" and not (extra / "test.py").exists()
        if mode == "read":
            assert c.post(endpoint, json=action).status_code == 409
            return
        assert "change" not in draft["patches"][0] and "+x = 1" in draft["patches"][0]["diff"]
        if mode == "conflict":
            code.write_text("x = 0\ny=1\n")
            response = c.post(endpoint, json=action).json()
            assert "error" in response["events"][-1]["applied"][0]
            assert code.read_text() == "x = 0\ny=1\n"
            return
        if mode == "review":
            for i in range(3):
                action.update(index=i, version=room["version"], request_id=str(uuid4()))
                room = c.post(endpoint, json=action).json()
        assert code.read_text() == "x = 1\n"
        assert (extra / "test.py").read_text() == "assert x == 1"
        assert room["events"][-1]["applied"][-1]["copy"] == "patched"
        assert c.post(endpoint, json=action | {"version": room["version"]}).status_code == 409


def test_unlimited_for_trusted_only(models, tmp_path, monkeypatch):  # noqa: F811
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(unlimited=True)
        assert c.post(url, json=body).status_code == 409
        assert not models.calls
        monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
        monkeypatch.setattr(settings, "max_inference_steps", 6)
        models.reports[:0] = ['{"verdict":"revise","reason":"Проверь"}'] * 2
        room = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert room["unlimited"] and room["steps"] is None and len(models.calls) == 8


def test_no_escape_or_unintended_edits(tmp_path):
    from agent.team_changes import prepare

    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("a=2")
    (root / "link.py").symlink_to(outside)
    (root / "ref.py").hardlink_to(outside)
    child = root / "child"
    child.mkdir()
    (child / "readonly.py").write_text("a=2")
    scope = {"roots": [str(root), str(child)], "access": ["auto", "read"]}
    for name in [
        "../outside.py",
        str(outside),
        "link.py",
        "ref.py",
        "child/readonly.py",
        "@1/readonly.py",
        "@2/other.py",
        "storage/a.py",
        ".env",
        "@copy1",
    ]:
        proposal = json.dumps([dict(path=name, old="a=2", new="a=3")])
        assert "error" in prepare(scope, "```team-edit\n" + proposal + "\n```", [])[0]
    assert outside.read_text() == "a=2"


def test_continue_refreshes_project(group, tmp_path):  # noqa: F811
    code = tmp_path / "payment.py"
    code.write_text("original_value = 1")
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        path = url + "/" + c.post(url, json=body | {"project_context": True}).json()["id"]
        room = finish(c, path)
        code.write_text("updated_value = 2")
        response = c.post(
            path + "/continue",
            json=dict(
                text="Проверь ещё раз",
                consent=room["consent"]["team"],
                share=True,
                revision=body["revision"],
                request_id=str(uuid4()),
            ),
        )
        assert response.is_success, response.text
        assert finish(c, path)["status"] == "completed"
        assert all(
            "updated_value" in user and "original_value" not in user for _, _, user in group[4:]
        )


def test_exact_pages_cover_large_file(tmp_path):
    from agent.team_materials import Selection, collect

    path = tmp_path / "StatementAnalysis.php"
    rows = [f"// marker {n:03d} " + "x" * 65 for n in range(1, 435)]
    path.write_text("\n".join(rows))
    line = 1
    numbered = []
    while line is not None:
        (page,) = collect(tmp_path.resolve(), Selection(search=path.name, line=line), [])
        assert page.start_line == line and page.total_lines == 434
        assert page.exact and not page.truncated_line
        numbered.extend(page.text.splitlines())
        line = page.next_line
    assert numbered == [f"{n}: {row}" for n, row in enumerate(rows, 1)]
    assert not collect(tmp_path.resolve(), Selection(search=path.name, line=435), [])
    (constrained,) = collect(tmp_path.resolve(), Selection(search=path.name, page_chars=2048), [])
    assert constrained.start_line == 1 and len(constrained.text) <= 2048
    assert constrained.next_line == constrained.end_line + 1


@pytest.mark.parametrize("dialogue", [False, True])
def test_shared_pages_and_repeat_progress(group, tmp_path, monkeypatch, dialogue):  # noqa: F811
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    path = tmp_path / "StatementAnalysis.php"
    path.write_text("\n".join(f"// marker {n:03d} " + "x" * 65 for n in range(1, 435)))
    old = LLMClient.send
    reads = 0
    shared = []

    async def send(client, request):
        nonlocal reads
        system, user = [m["content"] for m in request.payload["messages"]]
        data = json.loads(user)
        findings = data.get("findings", [])
        if client.model.model == "a" and "verdict" not in system and reads < 4:
            reads += 1
            # Real failing pattern: same exact path and line over and over.
            return LLMResponse('{"inspect":"StatementAnalysis.php","line":1}', [], "stop", 1, 1)
        if client.model.model == "b" or "verdict" in system:
            shared.append(findings)
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        if dialogue:
            lineup = dict(members=members(2), writer="m2", reviewer="m1")
            body = start_body(body, lineup)
        body.update(project_context=True)
        opened = c.post(url, json=body)
        assert opened.is_success, opened.text
        result = finish(c, url + "/" + opened.json()["id"])
        assert result["status"] == "completed", result
        pages = [e for e in result["events"] if e["kind"] == "inspection"]
        assert len(pages) == 4
        assert pages[0]["line"] == 1 and pages[1]["line"] > 1
        assert pages[2]["line"] > pages[1]["line"]
        assert any("marker 434" in str(f) for f in shared)
        assert "marker 434" not in str(result)
        assert not any(e.get("error_kind") == "repetition" for e in result["events"])


def test_missing_material_not_a_dispute(group, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    old = LLMClient.send
    reads = []

    async def send(client, request):
        if client.model.model == "a":
            reads.append(request)
            return LLMResponse('{"inspect":"absent.php","line":1}', [], "stop", 1, 1)
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(project_context=True)
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "blocked", result
        assert len(reads) == 2
        assert "absent.php" in result["events"][-1]["text"]
        assert not any(e.get("error_kind") == "repetition" for e in result["events"])


def test_mixed_team_read_does_not_raise_paid_budget(group, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["a"]})
    (tmp_path / "sample.py").write_text("def value(): return 42\n")
    old = LLMClient.send
    calls = []
    read = False

    async def send(client, request):
        nonlocal read
        calls.append(client.model.model)
        if client.model.model == "a" and not read:
            read = True
            return LLMResponse('{"inspect":"sample.py","line":1}', [], "stop", 1, 1)
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(project_context=True)
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "completed", result
        assert len(calls) == 5 and calls.count("a") == 2
        assert calls.count("b") == 1 and calls.count("c") == 2


def test_changed_source_does_not_mix_pages(group, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    path = tmp_path / "sample.py"
    path.write_text("before\n" * 434)
    old = LLMClient.send
    read = False

    async def send(client, request):
        nonlocal read
        if client.model.model == "a":
            if not read:
                read = True
                return LLMResponse('{"inspect":"sample.py","line":1}', [], "stop", 1, 1)
            path.write_text("after\n" * 434)
            return LLMResponse('{"inspect":"sample.py","line":201}', [], "stop", 1, 1)
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(project_context=True)
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "blocked", result
        assert "изменился при чтении" in result["events"][-1]["text"]


def test_small_context_exact_read_is_bounded(group, tmp_path, monkeypatch):  # noqa: F811
    from agent.wire import estimate_wire

    monkeypatch.setattr(settings, "context_window", 4096)
    monkeypatch.setattr(settings, "context_reserved_tokens", 1024)
    monkeypatch.setattr(
        settings,
        "llm_profiles",
        {
            key: profile.model_copy(update={"max_tokens": 1024})
            for key, profile in settings.llm_profiles.items()
        },
    )
    monkeypatch.setattr(settings, "team_free_models", {"https://test.invalid/v1": ["*"]})
    (tmp_path / "sample.py").write_text("hello " + "x" * 75 + "\n" + ("x" * 80 + "\n") * 433)
    old = LLMClient.send
    read = False
    pages = []

    async def send(client, request):
        nonlocal read
        assert estimate_wire(request) + request.payload["max_tokens"] <= 4096
        data = json.loads(request.payload["messages"][1]["content"])
        if client.model.model == "a" and not read:
            read = True
            return LLMResponse('{"inspect":"sample.py","line":1}', [], "stop", 1, 1)
        pages.extend(item for finding in data.get("findings", []) for item in finding["results"])
        return await old(client, request)

    monkeypatch.setattr(LLMClient, "send", send)
    with authed_client() as c:
        url, body = setup(c, tmp_path)
        body.update(project_context=True)
        result = finish(c, url + "/" + c.post(url, json=body).json()["id"])
        assert result["status"] == "completed", result
        assert pages and all(len(item["text"]) <= 6144 for item in pages)
        assert all(item["next_line"] for item in pages)
