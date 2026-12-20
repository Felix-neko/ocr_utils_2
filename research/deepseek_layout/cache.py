"""Дисковый кэш запросов к DeepSeek API по SHA-256 от payload (с хэшами байтов картинок).

Адаптировано из ``ocr_utils/external_ocr_services/cache.py``. Каждый уникальный запрос хранится в
отдельной папке (``request.json`` + ``response.json``); сетевые ошибки пишутся в ``errors.jsonl``.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

from research.deepseek_layout.client import ChatResponse

logger = logging.getLogger(__name__)

REQUEST_FILE = "request.json"
RESPONSE_FILE = "response.json"
ERRORS_FILE = "errors.jsonl"
KEY_PREFIX_LEN = 12


class CacheVerdict(StrEnum):
    """Оценка сохранённого ответа."""

    OK = "ok"
    FORMAT_ECHO = "format_echo"
    EMPTY_CONTENT = "empty_content"
    TRUNCATED = "truncated"


@dataclass(frozen=True)
class CachedResponse:
    """Найденная в кэше запись."""

    response: ChatResponse
    verdict: CacheVerdict
    path: Path


def tile_digest(data: bytes) -> str:
    """SHA-256 байтов отправленной картинки."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _b64_decode(data: bytes) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except Exception:
        return data


def strip_images(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Заменить base64 data-URL картинок в payload на их SHA-256 дайджесты."""
    digests: list[str] = []
    messages: list[dict[str, Any]] = []
    for message in payload.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            messages.append(message)
            continue
        parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                img_obj = part.get("image_url") or {}
                url = str(img_obj.get("url") or "")
                raw = url.split(",", 1)[1].encode("ascii") if url.startswith("data:") else url.encode("utf-8")
                digest = tile_digest(_b64_decode(raw))
                digests.append(digest)
                parts.append({"type": "image_url", "tile": digest, "detail": img_obj.get("detail")})
            else:
                parts.append(part)
        messages.append({**message, "content": parts})
    return {**payload, "messages": messages}, digests


def request_key(payload: dict[str, Any]) -> str:
    """Канонический SHA-256 ключ кэша для payload."""
    stripped, _ = strip_images(payload)
    canonical = json.dumps(stripped, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class RequestCache:
    """Хранилище запросов и ответов на диске."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def entry_dir(self, item_id: str, tag: str, key: str) -> Path:
        safe_tag = tag.replace("/", "_")
        return self.root / item_id / f"{safe_tag}.{key[:KEY_PREFIX_LEN]}"

    def lookup(self, entry: Path) -> CachedResponse | None:
        file = entry / RESPONSE_FILE
        if not file.is_file():
            return None
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            verdict = CacheVerdict(data.pop("verdict"))
            data.pop("received_at", None)
            response = ChatResponse(**data)
        except (ValueError, TypeError, KeyError) as error:
            logger.warning("кэш %s повреждён (%s), перевыполняем запрос", entry, error)
            return None
        return CachedResponse(response=response, verdict=verdict, path=entry)

    def store(
        self,
        entry: Path,
        request_info: dict[str, Any],
        payload: dict[str, Any],
        response: ChatResponse,
        verdict: CacheVerdict,
    ) -> None:
        stripped, tiles = strip_images(payload)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        _write_json(entry / REQUEST_FILE, {**request_info, "tiles": tiles, "created_at": now, "payload": stripped})
        _write_json(entry / RESPONSE_FILE, {**asdict(response), "verdict": verdict.value, "received_at": now})

    def record_error(self, entry: Path, error: str, body: str) -> None:
        page_dir = entry.parent
        page_dir.mkdir(parents=True, exist_ok=True)
        line = {
            "entry": entry.name,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "error": error,
            "body": body[:300],
        }
        with (page_dir / ERRORS_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
