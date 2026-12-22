import io
import os
import tarfile

import pytest

from agent.autonomy import Rules, classify, limit_context, stamp, write_targets
from agent.isolated_checks import snapshot
from agent.isolated_checks import test_project as run_test_image
from agent.models import Project, ToolCall
from agent.sandbox import SandboxPolicy, profile
from agent.tools.base import ToolContext, ToolError


def decide(root, name, args, **options):
    project = Project(id="project", root_path=str(root), name="Test")
    return stamp(Rules(enabled=True, **options), project, name, args, "local_write", "s", "c")


TEN_LINES = "".join(f"line {i}\n" for i in range(10))
NINE_REPLACED = "".join(f"row {i}\n" for i in range(9)) + "line 9\n"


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
    # A command never deletes in the project: the refusal names the file tool to use.
    with pytest.raises(ToolError, match="remove_file"):
        decide(tmp_path, "shell", {"command": "/bin/rm -rf a"})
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


@pytest.mark.parametrize(
    ("before", "after", "ask"),
    [
        ("Привет, мир!\n", "Привет, мир!\n", False),
        ("Привет, мир!\n", "Привет, мир!\nНовая строка\n", False),
        ("1\n2\n3\n", "1\n2\n3\n4\n", False),
        ("", "Первый текст\n", False),
        ("Весь документ.\n", "Совсем другой текст.\n", True),
        ("Удали всё.\nЭто всё.\n", "", True),
        ("ааа аа\n" * 3, "ааа аа\n" * 2 + "ааа за\n", False),
        ("x" * 100, "x\n", True),
        ("x" * 100, "  \t  \n", True),
        ("x\n" * 50, "x\n" * 20 + "y\n" * 30, True),
        ("value = 1", "value = 2", False),
        # Nine lines of ten leave the file, and the length stays the same.
        (TEN_LINES, NINE_REPLACED, True),
        ("a\nb\nc\nd\n", "a\nB\nC\nd\n", True),
        ("a\nb\nc\n", "a\nB\nc\n", False),
    ],
)
def test_actual_change(before, after, ask):
    from agent.autonomy import substantial_change

    assert substantial_change(before, after) is ask


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("edit_file", {"path": "a", "old_text": "hello", "new_text": "x"}),
        ("multi_edit", {"path": "a", "edits": [{"old_text": "hello", "new_text": "x"}]}),
        ("edit_by_lines", {"path": "a", "start_line": 1, "end_line": 1, "new_text": "x"}),
        ("apply_patch", {"patch": "--- a/a\n+++ b/a\n@@ -1 +1 @@\n-hello\n+x\n"}),
    ],
)
def test_full_replacement_is_never_a_minor_edit(tmp_path, tool, args):
    (tmp_path / "a").write_text("hello\n")
    assert decide(tmp_path, tool, args)["decision"] == "ask"
    assert decide(tmp_path, tool, args, overwrite="deny")["decision"] == "deny"


def test_write_area_applies_to_every_patch_target(tmp_path):
    scoped = {"write_paths": ["src", "tests/test.py"]}
    write = decide(tmp_path, "write_file", {"path": "src/module.py"}, **scoped)
    assert write["decision"] == "allow"
    with pytest.raises(ToolError):
        decide(tmp_path, "write_file", {"path": "src-other/file"}, **scoped)
    with pytest.raises(ToolError):
        decide(tmp_path, "remove_file", {"path": "tests/test-other.py"}, **scoped)
    with pytest.raises(ToolError):
        decide(tmp_path, "write_file", {"path": "src/module.py"}, write_paths=[])
    with pytest.raises(ToolError):
        decide(
            tmp_path,
            "apply_patch",
            {
                "patch": "--- /dev/null\n+++ b/src/a\n@@ -0,0 +1 @@\n+x\n"
                "--- /dev/null\n+++ b/other\n@@ -0,0 +1 @@\n+y\n"
            },
            **scoped,
        )


@pytest.mark.parametrize("command", ["rm -rf a", "git restore .", "git checkout -- a", "del a.txt"])
def test_terminal_deletion_is_refused_with_the_file_tool(tmp_path, command):
    with pytest.raises(ToolError, match="remove_file"):
        decide(tmp_path, "shell", {"command": command})


def test_git_is_classified_by_its_subcommand(tmp_path):
    project = Project(id="project", root_path=str(tmp_path), name="Test")

    def policy(command, risk="process_execution"):
        return stamp(Rules(enabled=True), project, "shell", {"command": command}, risk, "s", "c")

    # A revision named like an operation does not turn a read into a publication.
    assert policy("git show push", "read_only")["rule"] == "git_read"
    assert policy("git log push..origin/push", "read_only")["rule"] == "git_read"
    assert policy("git -C . push --force")["rule"] == "push"
    assert policy("git commit -m msg")["rule"] == "commit"
    assert policy("git-push origin main")["rule"] == "push"
    for cmd in [
        "git status -sb",
        "git diff --stat",
        "git diff --cached --check",
        "git log -1 --oneline",
    ]:
        assert policy(cmd)["decision"] == "allow"
    assert policy("git add -A")["decision"] == "ask"
    assert policy("git merge dev")["decision"] == "ask"
    assert policy("git clean -fd")["decision"] == "deny"
    assert policy("git reset --hard")["decision"] == "deny"
    for cmd in ["git add -- file", "git restore --staged file", "git reset HEAD -- file"]:
        assert policy(cmd)["decision"] == "allow"
        for choice in ("ask", "allow", "deny"):
            assert (
                decide(tmp_path, "shell", {"command": cmd}, git_index=choice)["decision"] == choice
            )
    for cmd in [
        "git add -- ../file",
        "git add -- .env",
        "git add -- .git/config",
        "git add -f file",
        "git add -- :(glob)*",
        "git -c core.hooksPath=abc add file",
        "git diff --output=other",
    ]:
        with pytest.raises(ToolError):
            policy(cmd)
    (tmp_path / "src").mkdir()
    (tmp_path / "src/token").write_text("api_key=very_private")
    for cmd in ["git add src/token", "git add src", "git add other"]:
        with pytest.raises(ToolError):
            decide(tmp_path, "shell", {"command": cmd}, write_paths=["src"])


def test_patch_gets_the_strictest_rule_of_all_its_parts(tmp_path):
    (tmp_path / "a").write_text("first\nsecond\nthird\n")
    (tmp_path / "b").write_text("keep\n")
    patch = (
        "--- a/a\n+++ b/a\n@@ -1,3 +1 @@\n-first\n-second\n-third\n+all new\n"
        "--- a/b\n+++ /dev/null\n@@ -1 +0,0 @@\n-keep\n"
    )
    assert decide(tmp_path, "apply_patch", {"patch": patch})["decision"] == "ask"
    assert decide(tmp_path, "apply_patch", {"patch": patch})["rule"] == "delete"
    # The deletion may be approved, the erasure of the other file is forbidden.
    assert decide(tmp_path, "apply_patch", {"patch": patch}, overwrite="deny")["decision"] == "deny"


def test_write_targets_cover_every_patch_file():
    patch = (
        "--- /dev/null\n+++ b/src/a\n@@ -0,0 +1 @@\n+x\n"
        "--- a/other\n+++ b/other\n@@ -1 +1 @@\n-y\n+z\n"
    )
    assert write_targets("apply_patch", {"patch": patch}) == ["src/a", "other"]
    assert write_targets("edit_file", {"path": "a", "old_text": "x", "new_text": "y"}) == ["a"]
    assert write_targets("todo_write", {}) == []


def test_hard_link_is_refused_on_the_open_file(tmp_path):
    from agent.safe_fs import project_fs

    (tmp_path / "demo.py").write_text("1")
    os.link(tmp_path / "demo.py", tmp_path / "same.py")
    fs = project_fs(tmp_path)
    assert fs.read_text("demo.py", max_bytes=100) == "1"
    with pytest.raises(ToolError, match="Hard links"):
        fs.read_text("demo.py", max_bytes=100, single_link=True)
    with pytest.raises(ToolError, match="жёсткая ссылка"):
        snapshot(tmp_path)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("write_file", {"path": "a", "content": "new"}),
        ("remove_file", {"path": "a"}),
        ("edit_file", {"path": "a", "old_text": "old", "new_text": "new"}),
        ("multi_edit", {"path": "a", "edits": [{"old_text": "old", "new_text": "new"}]}),
        ("edit_by_lines", {"path": "a", "start_line": 1, "end_line": 1, "new_text": "new\n"}),
        (
            "apply_patch",
            {
                "patch": "--- /dev/null\n+++ b/b\n@@ -0,0 +1 @@\n+extra\n"
                "--- a/a\n+++ b/a\n@@ -1 +1 @@\n-old\n+new\n"
            },
        ),
    ],
)
async def test_changed_after_recheck_keeps_new_work(tmp_path, name, args):
    from agent.tools.registry import ToolRegistry

    original = tmp_path / "a"
    original.write_text("old\nsecond\nthird\n")
    policy = decide(tmp_path, name, args)
    context = limit_context(
        ToolContext("s", tmp_path, sandbox=SandboxPolicy()),
        ToolCall(name=name, policy_stamp=policy),
    )
    # The old edit or patch would still apply, but the reviewed file has changed.
    changed = "old\nsecond\nother work\n"
    original.write_text(changed)
    with pytest.raises(ToolError, match="изменились"):
        await ToolRegistry().get(name, "dev").execute(context, args)
    assert original.read_text() == changed
    assert not (tmp_path / "b").exists()


def test_existing_git_denial_is_preserved():
    assert Rules.saved({"commit": "deny"}).history == "deny"
    assert Rules.saved({"commit": "deny", "history": "allow"}).history == "allow"
    assert Rules().history == Rules().commit == "ask"


def test_commit_approval_binds_index_and_head(tmp_path):
    git = tmp_path / ".git"
    ref = git / "refs" / "heads" / "dev"
    ref.parent.mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/dev\n")
    ref.write_text("a" * 40)
    (git / "index").write_bytes(b"staged")
    args = {"command": "git commit -m reviewed"}
    before = decide(tmp_path, "shell", args)
    assert before["decision"] == "ask"
    assert decide(tmp_path, "shell", args) == before
    (git / "index").write_bytes(b"different")
    after = decide(tmp_path, "shell", args)
    assert after != before
    ref.write_text("b" * 40)
    assert decide(tmp_path, "shell", args) != after


@pytest.mark.parametrize(
    "command, rule",
    [
        ("git commit -m reviewed", "commit"),
        ("git push origin dev", "push"),
        ("git merge dev", "history"),
        ("git rebase dev", "history"),
        ("git cherry-pick dev", "history"),
        ("git tag v1", "history"),
        ("git reset --hard", "git_reset"),
        ("git clean -fd", "git_reset"),
        ("git add -A", "git_bulk"),
    ],
)
def test_critical_git_rules_are_independent(tmp_path, command, rule):
    for choice in ("allow", "ask", "deny"):
        decision = decide(tmp_path, "shell", {"command": command}, **{rule: choice})
        assert decision["rule"] == rule
        assert decision["decision"] == choice
