"""Confinement and cleanup of single-use diagnostic workspaces."""

import dataclasses
import os
import shlex
import sys
import venv
from pathlib import Path

import pytest

from agent import isolated_checks, sandbox
from agent.sandbox import SandboxPolicy
from agent.tools.base import ToolContext, ToolError
from agent.tools.builtin import ShellTool


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    root = tmp_path / "source"
    root.mkdir()
    (root / "main.py").write_text("original")
    (root / ".env.local").write_text("hidden")
    (root / "data").mkdir()
    (root / "data/private").write_text("hidden")
    (root / "link").symlink_to(root / "main.py")
    return ToolContext(
        "sample",
        root,
        sandbox=SandboxPolicy(
            temp_root=tmp_path / "sandbox",
            allow_network=True,
            extra_read_paths=(str(tmp_path),),
        ),
        isolated_commands=True,
    )


async def test_copy_is_fresh_and_removed_on_error(context, monkeypatch):
    monkeypatch.setattr(isolated_checks, "available", lambda: True)
    with pytest.raises(ToolError, match="stop"):
        async with isolated_checks.command_copy(context) as child:
            first = child.project_root
            assert [item.name for item in first.iterdir()] == ["main.py"]
            assert child.sandbox.mode == "required"
            assert child.sandbox.hidden_project == context.project_root
            assert child.sandbox.extra_read_paths == ()
            assert not child.sandbox.allow_network
            (first / "main.py").unlink()
            raise ToolError("stop")
    assert not first.exists()
    async with isolated_checks.command_copy(context) as child:
        assert child.project_root != first
        assert (child.project_root / "main.py").read_text() == "original"
    assert not child.project_root.exists()


async def test_no_unconfined_fallback(context, monkeypatch):
    monkeypatch.setattr(isolated_checks, "available", lambda: False)
    monkeypatch.setattr(ShellTool, "_run", lambda *args: pytest.fail("must not run"))
    with pytest.raises(ToolError, match="Изоляция недоступна"):
        await ShellTool().execute(context, {"command": "pwd"})


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
async def test_process_writes_only_copy(context):
    root = context.project_root
    script = """
import os, sys, socket
from pathlib import Path
from subprocess import run
p = Path('main.py')
assert p.read_text() == 'original'
p.unlink()
Path('extra').write_text('ok')
assert not Path('.env.local').exists() and not Path('data').exists()
assert 'AGENT_API_TOKEN' not in os.environ
for path in sys.argv[1:]:
    assert run(['/bin/cat', path], capture_output=True).returncode != 0
    try:
        Path(path).write_text('bad')
    except OSError:
        pass
    else:
        raise AssertionError('write outside copy')
with socket.socket() as sock:
    try:
        sock.bind(('127.0.0.1', 0))
    except PermissionError:
        pass
    else:
        raise AssertionError('network')
print(Path.cwd())
"""
    python = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    other = root.parent / "other"
    other.write_text("private")
    command = shlex.join([python, "-c", script, str(root / "main.py"), str(other)])
    result = await ShellTool().execute(context, {"command": command})
    assert result["exit_code"] == 0, result
    assert result["workspace"] == "disposable_copy"
    assert not Path(result["stdout"].strip()).exists()
    assert (root / "main.py").read_text() == "original"
    assert other.read_text() == "private"
    assert not (root / "extra").exists()


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            r'grep -rn "bin/\|Scripts/\|npm.cmd\|sys.path" backend/scripts '
            r"frontend/package.json",
            "allow",
        ),
        (".venv/bin/python -c 'print(42)'", "allow"),
        ("git diff", "allow"),
        ("git push", "deny"),
    ],
)
def test_project_policy(context, command, expected):
    from agent.autonomy import Rules, limit_context, stamp
    from agent.models import Project, ToolCall

    project = Project(id="p", root_path=str(context.project_root), name="Demo")
    args = {"command": command}
    shell = ShellTool()
    shell.check_arguments(args)
    risk = shell.call_risk(args, context.project_root)
    policy = stamp(Rules(enabled=True), project, "shell", args, risk.value, "s", "c")
    assert policy["decision"] == expected
    limited = limit_context(context, ToolCall(name="shell", policy_stamp=policy))
    # No command may write in the project itself, whatever the owner decides.
    assert limited.sandbox.project_access == "read"
    assert limited.isolated_commands == (policy["rule"] == "copy")
    assert stamp(Rules(), project, "shell", args, risk.value, "s", "c") is None
    if policy["rule"] == "copy":
        for option in ("read", "checks", "shell"):
            rules = Rules(enabled=True, **{option: "deny"})
            assert stamp(rules, project, "shell", args, risk.value, "s", "c")["decision"] == "deny"


def test_terminal_deletion_is_refused_before_any_command(context, monkeypatch):
    from agent.autonomy import Rules, stamp
    from agent.models import Project

    monkeypatch.setattr(ShellTool, "_run", lambda *args: pytest.fail("must not run"))
    project = Project(id="p", root_path=str(context.project_root), name="Demo")
    args = {"command": "rm main.py"}
    risk = ShellTool().call_risk(args, context.project_root)
    with pytest.raises(ToolError, match="remove_file"):
        stamp(Rules(enabled=True), project, "shell", args, risk.value, "s", "c")
    # The owner's own list keeps its reason: the program is forbidden, not misplaced.
    blocked = stamp(
        Rules(enabled=True, blocked_programs=["rm"]), project, "shell", args, risk.value, "s", "c"
    )
    assert blocked["rule"] == "blocked_programs" and blocked["decision"] == "deny"


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
@pytest.mark.parametrize("command", [".venv/bin/python", "python3"])
async def test_clean_python_never_runs_the_original_venv(context, command):
    root = context.project_root
    original = root / ".venv"
    (original / "bin").mkdir(parents=True)
    fake = original / "bin/python"
    fake.write_text("#!/bin/sh\necho ORIGINAL\n")
    fake.chmod(0o700)
    (original / "pyvenv.cfg").write_text("include-system-site-packages = true\n")
    (root / "local_module.py").write_text("ANSWER = 42\n")
    script = """
import os, sys, local_module, importlib.util
from pathlib import Path
assert Path(sys.prefix) == Path.cwd() / '.venv' == Path(os.environ['VIRTUAL_ENV'])
assert not importlib.util.find_spec('pip')
print(local_module.ANSWER)
"""
    result = await ShellTool().execute(context, {"command": shlex.join([command, "-c", script])})
    assert result["exit_code"] == 0, result
    assert result["stdout"].strip() == "42"
    assert result["python_environment"] == "stdlib"
    assert fake.read_text() == "#!/bin/sh\necho ORIGINAL\n"
    assert not (root / "__pycache__").exists()


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
async def test_configured_dependencies_take_priority_and_are_read_only(context):
    trusted = context.project_root.parent / "trusted"
    venv.EnvBuilder(symlinks=True, with_pip=False).create(trusted)
    packages = next(trusted.glob("lib/python*/site-packages"))
    marker = packages / "only_in_trusted.py"
    marker.write_text("VALUE = 123\n")
    command = "python3 -c 'import only_in_trusted as dep; print(dep.VALUE)'"
    result = await ShellTool().execute(context, {"command": command})
    assert result["exit_code"] != 0 and "AGENT_AUTONOMY_PYTHON_ENVS" in result["hint"]
    context = dataclasses.replace(context, python_env=trusted)
    result = await ShellTool().execute(context, {"command": command})
    assert result["python_environment"] == "configured"
    assert result["stdout"].strip() == "123"
    result = await ShellTool().execute(
        context, {"command": "python3 -c 'import only_in_trusted as m; open(m.__file__, \"w\")'"}
    )
    assert result["exit_code"] != 0
    assert marker.read_text() == "VALUE = 123\n"


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
async def test_search_and_python_diagnostics(context):
    root = context.project_root
    scripts = root / "backend/scripts"
    scripts.mkdir(parents=True)
    (scripts / "run_dev.py").write_text(
        "def find_python(): return 'bin/python'\nDATABASE_URL = 'db://tester:example@test/local'\n"
    )
    (root / "frontend").mkdir()
    (root / "frontend/package.json").write_text('{"test":"npm.cmd"}')
    shell = ShellTool()
    query = r'grep -rn "bin/\|Scripts/\|npm.cmd\|sys.path" backend/scripts frontend/package.json'
    result = await shell.execute(context, {"command": query})
    assert result["exit_code"] == 0, result
    assert "run_dev.py" in result["stdout"] and "package.json" in result["stdout"]
    script = """
import importlib.util
spec=importlib.util.spec_from_file_location('rd','backend/scripts/run_dev.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print(m.find_python(), m.DATABASE_URL)
"""
    python = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    result = await shell.execute(context, {"command": shlex.join([python, "-c", script])})
    assert result["exit_code"] == 0, result
    assert "bin/python" in result["stdout"] and "tester:example" not in str(result)
    assert not (scripts / "__pycache__").exists()


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
async def test_original_stays_hidden_inside_an_allowed_tree(context):
    """A readable runtime tree may cover the original project: the copy still cannot read it."""
    root = context.project_root
    allowed = dataclasses.replace(
        context.sandbox, runtime_read_paths=(*sandbox.runtime_paths(), str(root.parent))
    )
    script = """
import sys
from pathlib import Path
try:
    Path(sys.argv[1]).read_text()
except PermissionError:
    print('original hidden')
else:
    print('original visible')
"""
    python = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    context = dataclasses.replace(context, sandbox=allowed)
    result = await ShellTool().execute(
        context, {"command": shlex.join([python, "-c", script, str(root / "main.py")])}
    )
    assert result["exit_code"] == 0, result
    assert result["stdout"].strip() == "original hidden"
