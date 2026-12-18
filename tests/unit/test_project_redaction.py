"""Check the projection that tools return, including reads of partial files."""

from pathlib import Path

import pytest

from agent.redaction import redact_project_text
from agent.tools.base import ToolContext
from agent.tools.builtin import ReadFileTool, ReadManyTool, SearchFilesTool


@pytest.mark.parametrize(
    "source",
    [
        "url = 'postgresql+asyncpg://demo:private_marker@db.invalid/app'",
        'DB_PASSWORD: str = "private_marker"',
        """{"apiKey": "private_marker", "other": true}""",
        "client_secret: 'two words private_marker'",
        "refresh_token=private_marker",
        "Authorization: Api-Key private_marker",
        "Authorization: Bearer private_marker",
        "Authorization: Bearer\nprivate_marker",
        'key = "sk-private_marker"',
        "https://app.invalid/?access_token=private_marker&ok=true",
        "-----BEGIN RSA PRIVATE KEY-----\nprivate_marker\n-----END RSA PRIVATE KEY-----",
    ],
)
def test_project_credentials_are_masked(source):
    masked = redact_project_text(source)
    assert "[REDACTED]" in masked and "private_marker" not in masked
    assert masked.count("\n") == source.count("\n")
    assert redact_project_text(masked) == masked


def test_normal_source_and_credential_references_are_preserved():
    source = (
        "def find_python(): return '.venv/bin/python'\n"
        "password = os.getenv('DB_PASSWORD')\n"
        "token = service.token()\n"
        "if token == other: print('basic instructions')\n"
        "url = 'https://example.invalid/path'\n"
    )
    assert redact_project_text(source) == source


async def test_masking_precedes_byte_and_line_limits(tmp_path: Path):
    context = ToolContext("test", tmp_path)
    path = tmp_path / "settings.py"
    source = (
        "url = 'db://user:private_marker" + "x" * 510 + "@server/db'\n"
        "-----BEGIN PRIVATE KEY-----\nprivate_marker\n-----END PRIVATE KEY-----\n"
        "public = 42\n"
    )
    path.write_text(source)
    part = await ReadManyTool().execute(context, {"paths": [path.name], "max_bytes_per_file": 40})
    assert "private_marker" not in str(part) and "[REDACTED]" in str(part)
    lines = await ReadFileTool().execute(context, {"path": path.name, "start_line": 3})
    assert "private_marker" not in str(lines) and lines["content"].endswith("public = 42")
    matches = await SearchFilesTool().execute(context, {"pattern": "url|public"})
    assert "private_marker" not in str(matches)
    assert [m["line"] for m in matches["matches"]] == [1, 5]
    assert path.read_text() == source
