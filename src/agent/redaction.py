"""Remove credentials before text reaches the model, logs, audit or UI."""

from __future__ import annotations

import re

# Generic credential shapes; the configured key is also removed by exact match.
_SECRET_PATTERNS = (
    re.compile(r"\b(sk|pk|rk|key)-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-~+/]{8,}=*"),
)


def _mask(match: re.Match[str]) -> str:
    """Keep source line numbers even for a credential that spans several lines."""
    return "[REDACTED]" + "\n" * match[0].count("\n")


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Return the text with known secrets and credential shapes replaced."""
    for secret in secrets:
        if len(secret) >= 4:
            text = text.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_mask, text)
    return text


_URL_CREDENTIALS = re.compile(r"""(?i)(\b[a-z][a-z0-9+.-]{0,63}://)[^/\s'"]+@""")
_ASSIGNMENT = re.compile(
    r"""(?ix)
    ( \b(?:[\w-]{1,64}[_-])?
      (?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)
      ["']?(?:[ \t]*:[ \t]*str(?:[ \t]*\|[ \t]*None)?(?=[ \t]*=))?
      [ \t]*[:=](?!=)[ \t]* )
    (?: (["'])(?:\\[^\r\n]|(?!\2)[^\\\r\n])*(?:\2|(?=\r?\n|\Z))
      | (?!os\.environ|[\w.]+\(|\$\{|(?:None|True|False|str)\b)[^\s,;&'"<>]+ )
    """
)
_AUTH_HEADER = re.compile(
    r"""(?i)(\bauthorization["']?[ \t]*[:=][ \t]*["']?)"""
    r"(?:api-key|basic)[ \t]+[A-Za-z0-9._~+/-]+=*"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----.*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)


def redact_project_text(text: str) -> str:
    """Mask whole values before slicing lines or truncating a file for display."""
    if "-----BEGIN " in text:
        text = _PRIVATE_KEY.sub(_mask, text)
    text = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", text)
    text = _AUTH_HEADER.sub(r"\1[REDACTED]", text)
    text = _ASSIGNMENT.sub(r"\1\2[REDACTED]\2", text)
    return redact(text)
