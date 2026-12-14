import io
import tarfile

import pytest

from agent.autonomy import Rules, classify, limit_context, stamp
from agent.isolated_checks import snapshot
from agent.isolated_checks import test_project as run_test_image
from agent.models import Project, ToolCall
from agent.sandbox import SandboxPolicy, profile
from agent.tools.base import ToolContext, ToolError


def decide(root, name, args, **options):
    project = Project(id="project", root_path=str(root), name="Test")
    return stamp(Rules(enabled=True, **options), project, name, args, "local_write", "s", "c")


@pytest.mark.parametrize(
    "path",
    [
        "../file",
        "/outside",
        ".git/HEAD",
        "a/.GiT/hooks/run",
        ".env.example",
        ".agent/skills/x",
        "data/passport",
        "storage/report",
        "key.pem",
    ],
)
def test_restricted(tmp_path, path):
    with pytest.raises(ToolError):
        decide(tmp_path, "write_file", {"path": path, "content": "x"})


def test_link_and_patch_targets_checked_together(tmp_path):
    (tmp_path / "link").symlink_to(tmp_path.parent)
    with pytest.raises(ToolError):
        decide(tmp_path, "read_many", {"paths": ["a", "link/out"]})
    with pytest.raises(ToolError):
        decide(
            tmp_path,
            "apply_patch",
            {"patch": "--- /dev/null\n+++ b/.git/config\n@@ -0,0 +1 @@\n+bad\n"},
        )
    delete = "--- a/test.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
    assert decide(tmp_path, "apply_patch", {"patch": delete})["decision"] == "ask"


def test_decisions_distinguish_edits_writes_and_publication(tmp_path):
    (tmp_path / "existing").write_text("example")
    assert decide(tmp_path, "write_file", {"path": "existing"})["decision"] == "ask"
    assert decide(tmp_path, "write_file", {"path": "new"})["decision"] == "allow"
    assert decide(tmp_path, "shell", {"command": "git push"})["decision"] == "deny"
    assert decide(tmp_path, "shell", {"command": "git commit"}, commit="ask")["decision"] == "ask"
    assert decide(tmp_path, "shell", {"command": "/bin/rm -rf a"})["decision"] == "ask"
    assert (
        decide(tmp_path, "shell", {"command": "/bin/rm -rf a"}, blocked_programs=["rm"])["decision"]
        == "deny"
    )
    assert decide(tmp_path, "shell", {"command": "python example.py"})["decision"] == "ask"
    assert decide(tmp_path, "unknown", {})["decision"] == "ask"
    assert classify(tmp_path, "git_status", {}, "read_only") == "git_read"
    assert (
        decide(
            tmp_path,
            "multi_edit",
            {"path": "existing", "edits": [{"new_text": "x", "replace_all": True}]},
        )["decision"]
        == "ask"
    )


def test_shell_and_checks_require_isolation(tmp_path):
    ctx = ToolContext("s", tmp_path, sandbox=SandboxPolicy(mode="off", allow_network=True))
    limited = limit_context(ctx, ToolCall(name="run_checks", policy_stamp={"rule": "checks"}))
    assert limited.sandbox.mode == "required"
    assert not limited.sandbox.allow_network
    assert limited.sandbox.project_access == "read"
    scratch = tmp_path.parent / "data" / "scratch"
    rules = profile(tmp_path, scratch, [], project_access="read")
    assert f'(require-not (subpath "{scratch}"))' in rules
    assert "(deny file-write*" in rules
    assert "(allow network*)" not in rules


def test_snapshot_has_no_protected_or_linked_files(tmp_path):
    (tmp_path / "demo.py").write_text("1")
    (tmp_path / ".env.local").write_text("private")
    (tmp_path / "link").symlink_to(tmp_path.parent)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "hidden.txt").write_text("private")
    (tmp_path / "file.bin").write_bytes(b"\xff\xfe")
    with tarfile.open(fileobj=io.BytesIO(snapshot(tmp_path))) as archive:
        assert archive.getnames() == ["demo.py"]


def test_empty_snapshot_rejected(tmp_path):
    (tmp_path / "file.bin").write_bytes(b"\xff\xfe")
    with pytest.raises(ToolError):
        snapshot(tmp_path)


async def test_no_unpinned_image(tmp_path):
    with pytest.raises(ToolError):
        await run_test_image(ToolContext("s", tmp_path, test_image="changeable:tag"))
