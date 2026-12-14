from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path

restricted_files: ContextVar[bool] = ContextVar("restricted_files", default=False)


def restricted_path(path: Path) -> bool:
    return (
        is_sensitive_path(path)
        or any(
            part.casefold().rstrip(". ")
            in {
                ".git",
                ".ssh",
                ".aws",
                ".gnupg",
                ".docker",
                ".codex",
                ".agent",
                ".agents",
                ".claude",
                ".github",
                ".gitlab",
                ".gitlab-ci.yml",
                ".gitmodules",
                ".gitattributes",
                "data",
                "storage",
                ".venv",
                "node_modules",
            }
            or part.casefold().startswith(".env")
            or ":" in part
            for part in path.parts
        )
        or path.suffix.lower() in {".pem", ".kdbx"}
    )


class PathSecurityError(ValueError):
    pass


def is_sensitive_path(path: Path) -> bool:
    for part in path.parts:
        lowered = part.lower()
        if lowered == ".env" or (lowered.startswith(".env.") and lowered != ".env.example"):
            return True
        if lowered in {
            ".npmrc",
            ".pypirc",
            ".netrc",
            "credentials",
            "credentials.json",
            "id_rsa",
            "id_dsa",
            "id_ecdsa",
            "id_ed25519",
        }:
            return True
    return path.suffix.lower() in {".key", ".p12", ".pfx"}


class PathGuard:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise PathSecurityError(f"Project root is not a directory: {self.root}")

    def resolve(
        self,
        value: str,
        *,
        must_exist: bool = True,
        allow_sensitive: bool = False,
    ) -> Path:
        raw = Path(value).expanduser()
        candidate = raw if raw.is_absolute() else self.root / raw

        if must_exist:
            resolved = candidate.resolve(strict=True)
        else:
            candidate.parent.resolve(strict=True)
            # Non-strict resolve also follows dangling symlinks to their target, so a link
            # pointing outside the project is rejected below instead of being written through.
            resolved = candidate.resolve(strict=False)

        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise PathSecurityError("Path is outside the selected project") from exc
        if restricted_files.get() and (
            restricted_path(resolved.relative_to(self.root))
            or resolved != candidate
            or (resolved.is_file() and resolved.stat().st_nlink > 1)
        ):
            raise PathSecurityError("Защищённый путь или ссылка")
        if not allow_sensitive and is_sensitive_path(resolved):
            raise PathSecurityError("Access to secret-bearing files is blocked")
        return resolved
