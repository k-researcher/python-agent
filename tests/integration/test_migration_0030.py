"""Session data survives the optional progress column in both directions."""

import sqlite3
from pathlib import Path

from tests.integration.test_migration_0010 import _alembic, _insert_project_and_session


def test_progress_upgrade_and_downgrade(tmp_path: Path) -> None:
    path = tmp_path / "progress.db"
    _alembic(path, "upgrade", "0015")
    with sqlite3.connect(path) as db:
        _insert_project_and_session(db)
    _alembic(path, "upgrade", "0030")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id, tool_progress FROM sessions").fetchall() == [("s1", None)]
        db.execute("UPDATE sessions SET tool_progress = '{}'")
    _alembic(path, "downgrade", "0029")
    with sqlite3.connect(path) as db:
        assert "tool_progress" not in {r[1] for r in db.execute("PRAGMA table_info(sessions)")}
        assert db.execute("SELECT id, status FROM sessions").fetchall() == [("s1", "completed")]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
