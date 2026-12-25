"""Клиент Messages API DeepSeek (``/anthropic/v1/messages``): картинки в ``tool_result``, кэш ответов, стоп-кран.

Почему не ``research.deepseek_layout.client``: тот говорит на Chat Completions, а картинки в ответах инструментов
документация обещает для Messages API.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import httpx
from research.deepseek_layout.client import (
    RETRY_STATUSES,
    BudgetGuard,
    ChatResponse,
    DeepSeekError,
    estimate_cost_usd,
    is_peak_utc,
)

URL = "https://api.deepseek.com/anthropic/v1/messages"
FILES_URL = "https://api.deepseek.com/anthropic/v1/files"
# Энкодер ужимает картинку до ~1300×1300 px; отправляем столько же и в WebP: исходящий канал узкий.
MAX_PIXELS = 1_690_000
WEBP_QUALITY = 70
MODEL = "deepseek-flash"
ATTEMPTS = 5
BETA = "files-api-2025-04-14"
TIMEOUT_S = 600.0


class Effort(StrEnum):
    """Сколько модели рассуждать; ``OFF`` выключает рассуждения."""

    OFF = "off"
    LOW = "low"
    HIGH = "high"


@dataclass(frozen=True)
class Usage:
    """Токены и цена одного ответа (цена — по пиковому тарифу)."""

    miss: int
    hit: int
    output: int
    usd_peak: float


@dataclass(frozen=True)
class Reply:
    """Ответ модели: блоки содержимого как есть (их надо вернуть в историю целиком), причина остановки, расход."""

    content: list[dict[str, Any]]
    stop_reason: str
    usage: Usage
    cached: bool

    @property
    def text(self) -> str:
        """Весь текст ответа без рассуждений."""
        return "".join(str(b.get("text", "")) for b in self.content if b.get("type") == "text")

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        """Вызовы инструментов по порядку."""
        return [b for b in self.content if b.get("type") == "tool_use"]


def image_block(path: Path) -> dict[str, Any]:
    """Картинка как блок содержимого: WebP не больше ``MAX_PIXELS``."""
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"не читается картинка {path}")
    scale = math.sqrt(MAX_PIXELS / (image.shape[0] * image.shape[1]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, encoded = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, WEBP_QUALITY])
    data = base64.b64encode(encoded.tobytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": data}}


def text_block(text: str) -> dict[str, Any]:
    """Текст как блок содержимого."""
    return {"type": "text", "text": text}


def thinking_fields(effort: Effort) -> dict[str, Any]:
    """Поля запроса, которые задают рассуждения."""
    if effort is Effort.OFF:
        return {"thinking": {"type": "disabled"}}
    return {"thinking": {"type": "enabled"}, "output_config": {"effort": effort.value}}


def parse_usage(raw: dict[str, Any]) -> Usage:
    """Расход из поля ``usage``: ``input_tokens`` — мимо кэша, ``cache_read_input_tokens`` — из кэша."""
    miss = int(raw.get("input_tokens") or 0) + int(raw.get("cache_creation_input_tokens") or 0)
    hit = int(raw.get("cache_read_input_tokens") or 0)
    output = int(raw.get("output_tokens") or 0)
    return Usage(miss, hit, output, estimate_cost_usd(miss, hit, output, peak=True))


class ActualBudget(BudgetGuard):
    """Стоп-кран по действующему тарифу (вне пика вдвое ниже), а не по пиковому; с балансом счёта сверено."""

    def _load_existing(self) -> float:
        if not self.log_path.is_file():
            return 0.0
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        return sum(float(json.loads(line)["cost_usd_est"]) for line in lines if line.strip())

    def record(self, tag: str, response: ChatResponse) -> None:
        """Записывает расход и прибавляет его по действующему тарифу."""
        super().record(tag, response)
        with self._lock:
            self._spent_usd += response.cost_usd_est - response.cost_usd_peak


class MessagesClient:
    """Синхронный клиент: повторы при сбоях, дисковый кэш, учёт бюджета.

    Attributes:
        cache_dir: Папка ответов; повторный прогон с теми же картинками и ``seed`` ничего не стоит.
    """

    def __init__(
        self,
        api_key: str,
        budget: BudgetGuard,
        cache_dir: Path,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "anthropic-beta": BETA}
        self._budget = budget
        self.cache_dir = cache_dir
        self._http = http_client or httpx.Client(timeout=TIMEOUT_S)
        self._sleep = sleep
        self._files: dict[str, str] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        """Удаляет с сервера картинки, загруженные этим клиентом.

        Raises:
            DeepSeekError: Не удалились; в тексте — сколько.
        """
        failed = 0
        for file_id in self._files.values():
            try:
                failed += self._http.delete(f"{FILES_URL}/{file_id}", headers=self._headers).status_code != 200
            except httpx.TransportError:
                failed += 1
        self._files.clear()
        if failed:
            raise DeepSeekError(f"на сервере остались загруженные картинки: {failed}")

    def _upload(self, data: str) -> str:
        """Загружает картинку один раз и возвращает её ``file_id``."""
        digest = hashlib.sha256(data.encode()).hexdigest()
        if digest not in self._files:
            file = {"file": ("page.webp", base64.b64decode(data), "image/webp")}
            answer, _ = self._post(FILES_URL, files=file, data={"purpose": "user_data"})
            with self._lock:
                self._files[digest] = str(answer["id"])
        return self._files[digest]

    def _by_reference(self, node: Any) -> Any:
        """Копия содержимого, где вместо base64 стоят ``file_id``: история с картинками не уходит заново каждый ход."""
        if isinstance(node, list):
            return [self._by_reference(item) for item in node]
        if isinstance(node, dict):
            if node.get("type") == "base64":
                return {"type": "file", "file_id": self._upload(node["data"])}
            return {key: self._by_reference(value) for key, value in node.items()}
        return node

    def send(self, payload: dict[str, Any], tag: str, seed: int = 0) -> Reply:
        """Отправляет запрос или берёт ответ из кэша.

        Args:
            payload: Тело запроса Messages API.
            tag: Метка для журнала расхода.
            seed: Номер повтора: входит в ключ кэша, в API не уходит.

        Returns:
            Ответ модели.

        Raises:
            DeepSeekError: Сбой API после всех повторов или отказ, который повторять бесполезно.
            BudgetExceededError: Лимит исчерпан.
        """
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256(f"{seed}\n{body}".encode()).hexdigest()
        file = self.cache_dir / f"{key[:24]}.json"
        if file.is_file():
            return self._reply(json.loads(file.read_text(encoding="utf-8")), cached=True)
        self._budget.check()
        started = time.monotonic()
        data, attempts = self._post(URL, json=self._by_reference(payload))
        reply = self._reply(data, cached=False)
        self._record(tag, reply, data, time.monotonic() - started, attempts)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return reply

    def _post(self, url: str, **body: Any) -> tuple[dict[str, Any], int]:
        last = DeepSeekError("запрос не отправлялся")
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self._http.post(url, headers=self._headers, **body)
            except httpx.TransportError as exc:
                last = DeepSeekError(f"сеть: {type(exc).__name__}")
            else:
                if response.status_code == 200:
                    data: dict[str, Any] = response.json()
                    return data, attempt
                last = DeepSeekError(
                    f"HTTP {response.status_code}: {response.text[:300]}", response.status_code, response.text[:300]
                )
                if response.status_code not in RETRY_STATUSES:
                    raise last
            if attempt < ATTEMPTS:
                self._sleep(2.0**attempt)
        raise last

    def _reply(self, data: dict[str, Any], cached: bool) -> Reply:
        return Reply(data["content"], str(data.get("stop_reason") or ""), parse_usage(data.get("usage") or {}), cached)

    def _record(self, tag: str, reply: Reply, data: dict[str, Any], latency_s: float, attempts: int) -> None:
        usage = reply.usage
        est = estimate_cost_usd(usage.miss, usage.hit, usage.output, peak=is_peak_utc())
        self._budget.record(
            tag,
            ChatResponse(
                text="",
                reasoning_text="",
                finish_reason=reply.stop_reason,
                model=data.get("model"),
                request_id=None,
                prompt_tokens=usage.miss + usage.hit,
                prompt_cache_hit_tokens=usage.hit,
                prompt_cache_miss_tokens=usage.miss,
                completion_tokens=usage.output,
                reasoning_tokens=0,
                cost_usd_peak=usage.usd_peak,
                cost_usd_est=est,
                latency_s=latency_s,
                attempts=attempts,
            ),
        )
