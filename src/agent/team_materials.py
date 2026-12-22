"""Local, bounded selection of project excerpts. No model, embedding or shell calls."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from agent.model_config import ResolvedModel
from agent.rag.lexical import Bm25Index, tokenize
from agent.redaction import redact, redact_project_text
from agent.safe_fs import project_fs
from agent.security import PathSecurityError, restricted_files, restricted_path
from agent.tools.base import ToolError
from agent.tools.builtin import MAX_TEXT_BYTES

SOURCE = frozenset(
    [
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".vue",
        ".rs",
        ".php",
        ".rb",
        ".go",
        ".c",
        ".cpp",
        ".h",
        ".java",
        ".kt",
        ".swift",
        ".cs",
        ".sql",
        ".sh",
        ".scala",
        ".dart",
        ".html",
        ".css",
        ".scss",
        ".svelte",
        ".ex",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".md",
        ".rst",
        ".txt",
    ]
)
EXCLUDED = {
    "vendor",
    "dist",
    "build",
    "out",
    "target",
    "coverage",
    "venv",
    "__pycache__",
    "cache",
    "tmp",
    "logs",
    "backups",
    "secrets",
    "uploads",
    "fixtures",
    "dumps",
}
PROTECTED = {
    "models.yaml",
    "models.yml",
    "package-lock.json",
    "composer.lock",
    "auth.json",
    "secrets.json",
    "credentials.json",
    "service-account.json",
}
MAX_PATHS = 25000
MAX_READ = 256
MAX_EXCERPT = 3200


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(default="", max_length=4000)
    search: str = Field(default="", max_length=512)
    line: int = Field(default=1, ge=1, le=10000000)


class Excerpt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1, max_length=MAX_EXCERPT)


def _allowed(path: Path) -> bool:
    return not restricted_path(path) and not any(
        s.startswith((".", "~"))
        or s.casefold() in EXCLUDED | PROTECTED
        or any(ord(c) < 32 for c in s)
        or "\\" in s
        for s in path.parts
    )


def _paths(root: Path) -> list[str]:
    result: list[str] = []
    scanned = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        relative = Path(directory).relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if _allowed(relative / d) and not (root / relative / d).is_symlink()
        )
        scanned += 1
        if scanned > MAX_PATHS:
            break
        for f in sorted(files):
            path = relative / f
            if not _allowed(path) or len(str(path)) > 512 or path.suffix.lower() not in SOURCE:
                continue
            if f.endswith((".min.js", ".min.css")) or (root / path).is_symlink():
                continue
            result.append(path.as_posix())
            if len(result) >= MAX_PATHS:
                return result
    return result


def masked(text: str, models: list[ResolvedModel]) -> str:
    keys = tuple(v for m in models for v in (m.api_key, m.auth_secret))
    return redact(redact_project_text(text), keys)


def _excerpt(content: str, terms: set[str], line: int = 1) -> str:
    lines = content.splitlines()
    # Anchor on a useful hit and keep real line numbers for code review.
    anchor = max(
        range(len(lines)),
        key=lambda i: len(terms.intersection(tokenize(lines[i][:500]))),
        default=0,
    )
    start = max(0, anchor - 6) if len(content) > MAX_EXCERPT else 0
    if line > 1:
        start = line - 1
    block = "\n".join(
        f"{n}: {line}" for n, line in enumerate(lines[start : start + 100], start + 1)
    )
    return block[:MAX_EXCERPT]


def collect(root: Path, selection: Selection, models: list[ResolvedModel]) -> list[Excerpt]:
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Project unavailable")
    target = Path(selection.search)
    if target.is_absolute() or ".." in target.parts or restricted_path(target):
        return []
    exact = (
        selection.search
        and not target.is_absolute()
        and _allowed(target)
        and target.suffix.lower() in SOURCE
        and not any((root / part).is_symlink() for part in (*reversed(target.parents), target))
        and (root / target).is_file()
    )
    paths = [selection.search] if exact else _paths(root)
    terms = {word for word in tokenize(selection.search or selection.goal) if len(word) > 2}
    index = Bm25Index()
    preferred: list[str] = []
    for path in paths:
        if selection.search.casefold() in path.casefold() and selection.search:
            preferred.append(path)
        name = re.sub("([a-z])([A-Z])", r"\1 \2", path)
        index.add(path, name + " " + path)
    query = " ".join(sorted(terms))
    priority = [name for name, _ in index.search(query, limit=MAX_READ)]
    common = {"readme.md", "pyproject.toml", "package.json", "composer.json", "architecture.md"}
    paths.sort(key=lambda p: (p.count("/"), Path(p).name.casefold() not in common, p))
    candidates = list(dict.fromkeys(preferred + priority + paths))
    fs = project_fs(root)
    sources: dict[str, str] = {}
    matched = Bm25Index()
    token = restricted_files.set(True)
    try:
        size = 0
        for path in candidates[:MAX_READ]:
            if size >= 12_000_000:
                break
            try:
                raw = fs.read_text(path, max_bytes=MAX_TEXT_BYTES, single_link=True)
            except (OSError, UnicodeError, ToolError, PathSecurityError):
                continue
            size += len(raw)
            if not raw.strip() or "\x00" in raw or masked(path, models) != path:
                continue
            sources[path] = raw
            # Store only query terms, not a persistent index of the codebase.
            if terms:
                hits = [w for w in tokenize(raw[:50000]) if w in terms]
                if hits:
                    matched.add(path, " ".join(hits[:100]))
    finally:
        restricted_files.reset(token)
    ranked = [name for name, _ in matched.search(query, limit=MAX_READ)]
    featured = [p for p in sources if Path(p).name.casefold() in common]
    order = list(
        dict.fromkeys(
            preferred + priority[:3] + ranked[:3] + featured[:2] + priority + ranked + list(sources)
        )
    )
    result: list[Excerpt] = []
    for path in order:
        if path not in sources:
            continue
        if (
            selection.search
            and path not in preferred
            and path not in ranked
            and path not in priority
        ):
            continue
        snippet = _excerpt(masked(sources[path], models), terms, selection.line if exact else 1)
        if snippet.strip():
            result.append(Excerpt(path=path, text=snippet))
        if len(result) >= 18:
            break
    return result


def directory(value: str) -> Path:
    """Only the operator can grant an additional root. Never resolve a model query here."""
    path = Path(value).expanduser()
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError
    root = path.resolve(strict=True)
    if (
        not root.is_dir()
        or root in (Path(root.anchor), Path.home())
        or root in Path.home().parents
        or restricted_path(root)
        or any(part.startswith(".") or part.casefold() in EXCLUDED - {"tmp"} for part in root.parts)
        or any(d.is_symlink() and str(d) not in {"/tmp", "/var"} for d in (path, *path.parents))
    ):
        raise ValueError
    return root


def evidence(
    roots: list[str], selection: Selection, models: list[ResolvedModel]
) -> list[dict[str, str]]:
    """Give roots stable aliases. Do not put absolute host paths in a prompt."""
    result: list[dict[str, str]] = []
    for i, path in enumerate(roots):
        if not path:
            continue
        alias = f"@{i}/" if i else ""
        query = selection.search
        if query.startswith("@") and not (alias and query.startswith(alias)):
            continue
        local = selection.model_copy(update={"search": query.removeprefix(alias)})
        chunks = collect(Path(path), local, models)
        count = 4 if selection.search else (6 if not i else 2)
        result.extend({"path": alias + item.path, "text": item.text} for item in chunks[:count])
    return result
