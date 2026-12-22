"""Preview locally supplied files as text, without passing original binaries to models."""

from __future__ import annotations

import base64
import io
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict, Field

from agent.attachments import MAX_FILE_BYTES, clean_name
from agent.model_config import ResolvedModel
from agent.security import restricted_path
from agent.team_materials import PROTECTED, masked

MAX_UPLOAD = 10 * 1024 * 1024
MAX_CHARS = 32000


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=255)
    data: str = Field(max_length=4 * ((MAX_UPLOAD + 2) // 3))


def _convert(tool: str, args: list[str], data: bytes) -> bytes:
    # No user-supplied paths, shell, environment credentials or project cwd.
    binary = next(
        (
            p
            for root in ("/usr/bin", "/opt/homebrew/bin", "/usr/local/bin")
            if (p := Path(root) / tool).is_file()
        ),
        None,
    )
    if not binary:
        return b""
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as output:
        result = subprocess.run(
            [str(binary), *args],
            input=data,
            stdout=output,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
            cwd=work,
            env={"HOME": work, "TMPDIR": work, "OMP_THREAD_LIMIT": "1"},
        )
        if result.returncode:
            return b""
        output.seek(0)
        return output.read(MAX_FILE_BYTES + 1)


def _office(data: bytes) -> tuple[str, str]:
    with zipfile.ZipFile(io.BytesIO(data)) as source:
        items = source.infolist()
        if len(items) > 1500 or sum(i.file_size for i in items) > 25_000_000:
            raise ValueError("Слишком большой архив.")
        parts: list[str] = []
        shared: list[str] = []
        for item in sorted(items, key=lambda f: f.filename != "xl/sharedStrings.xml"):
            if not re.fullmatch(
                r"word/document\.xml|ppt/slides/slide\d+\.xml|content\.xml|xl/(sharedStrings|worksheets/sheet\d+)\.xml",
                item.filename,
            ):
                continue
            xml = source.read(item).decode("utf-8-sig")
            if "<!" in xml or "\x00" in xml:
                raise ValueError("Неподдерживаемая разметка документа.")
            tree = ElementTree.fromstring(xml)
            if item.filename == "xl/sharedStrings.xml":
                shared = ["".join(e.itertext()) for e in tree]
            elif item.filename.startswith("xl/worksheets/"):
                parts.append(item.filename)
                for row in tree.iterfind(".//{*}row"):
                    cells = []
                    for cell in row.iterfind("{*}c"):
                        value = cell.findtext("{*}v") or "".join(cell.itertext())
                        if cell.get("t") == "s" and value.isdecimal() and int(value) < len(shared):
                            value = shared[int(value)]
                        cells.append(f"{cell.get('r', '')}={value}")
                    parts.append(" | ".join(cells))
            else:
                parts.extend(t.strip() for t in tree.itertext() if t.strip())
        if parts:
            return "Текст документа", "\n".join(parts)
        return "Список файлов архива", "\n".join(
            i.filename for i in items if not restricted_path(Path(i.filename))
        )


def _extract(data: bytes) -> tuple[str, str]:
    if data.startswith(b"%PDF-"):
        text = _convert("pdftotext", ["-enc", "UTF-8", "-", "-"], data).decode("utf8", "ignore")
        return "Текст PDF", text
    if data.startswith(
        (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF89a", b"GIF87a", b"II*\x00", b"MM\x00*")
    ):
        langs = _convert("tesseract", ["--list-langs"], b"").splitlines()
        lang = "rus+eng" if b"rus" in langs else "eng"
        return "OCR " + lang, _convert("tesseract", ["stdin", "stdout", "-l", lang], data).decode()
    if data.startswith(b"PK\x03\x04"):
        return _office(data)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "Текст", data.decode("utf-16")
    if b"\x00" not in data:
        return "Текст", data.decode("utf-8-sig")
    return "", ""


def preview_upload(payload: Upload, models: list[ResolvedModel]) -> dict[str, str]:
    name = clean_name(payload.name)
    if restricted_path(Path(name)) or name.casefold() in PROTECTED or masked(name, models) != name:
        raise ValueError("Защищённое имя файла.")
    data = base64.b64decode(payload.data, validate=True)
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError("Пустой или слишком большой файл.")
    try:
        kind, text = _extract(data)
    except (
        OSError,
        ValueError,
        RuntimeError,
        zipfile.BadZipFile,
        ElementTree.ParseError,
        subprocess.TimeoutExpired,
    ):
        kind, text = "", ""
    if not text.strip() or "\x00" in text or len(text.encode()) > MAX_FILE_BYTES:
        kind = "Только описание"
        text = f"Файл {name}, размер {len(data)} байт. Содержимое не распознано."
    text = masked(text, models).strip()
    if len(text) > MAX_CHARS:
        kind += " · фрагмент"
        text = text[:MAX_CHARS]
    return {"name": name, "text": text, "kind": kind}
