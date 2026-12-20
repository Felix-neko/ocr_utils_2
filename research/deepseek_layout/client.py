"""Прямой клиент DeepSeek API (https://api.deepseek.com) с ретраями, учётом токенов и стоп-краном бюджета.

В отличие от ``ocr_utils/external_ocr_services/client.py`` (OpenRouter SDK), работает напрямую по HTTP
через ``httpx.Client`` с OpenAI-совместимым эндпоинтом ``/chat/completions`` и нативным полем
``thinking: {"type": "disabled" | "enabled"}``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import random
import threading
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
PRO_MODEL = "deepseek-v4-pro"
ENV_KEY = "DEEPSEEK_API_KEY"
DEFAULT_TIMEOUT = 240.0
DEFAULT_ATTEMPTS = 5
RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

# Справочные цены DeepSeek V4.1 Flash и DeepSeek V4 Pro ($ за 1M токенов).
# Peak: 01:00–04:00 и 06:00–10:00 UTC пн–пт; off-peak — вдвое дешевле.
PRICE_PEAK_MISS_PER_M = 0.30
PRICE_PEAK_HIT_PER_M = 0.006
PRICE_PEAK_OUT_PER_M = 1.20

PRO_PRICE_PEAK_MISS_PER_M = 1.32
PRO_PRICE_PEAK_HIT_PER_M = 0.044
PRO_PRICE_PEAK_OUT_PER_M = 3.96

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CRED_CANDIDATES = (
    PROJECT_ROOT / "creds" / "deekseek_platform_api_key.txt",
    PROJECT_ROOT / "creds" / "deepseek_platform_api_key.txt",
)


class DeepSeekError(RuntimeError):
    """Сбой запроса к DeepSeek API: HTTP-статус (если был) и начало тела ответа."""

    def __init__(self, message: str, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class BudgetExceededError(RuntimeError):
    """Достигнут лимит бюджета стенда на запросы к API."""


@dataclass
class ChatResponse:
    """Разобранный ответ ``/chat/completions``: текст, рассуждения, токены, оценка цены, латентность."""

    text: str
    reasoning_text: str
    finish_reason: str | None
    model: str | None
    request_id: str | None
    prompt_tokens: int
    prompt_cache_hit_tokens: int
    prompt_cache_miss_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd_peak: float
    cost_usd_est: float
    latency_s: float
    attempts: int
    raw_usage: dict[str, Any] = field(default_factory=dict)


def load_api_key(explicit: str | None = None) -> str:
    """Найти ключ API: явный аргумент → ``$DEEPSEEK_API_KEY`` → файл в ``creds/``.

    В логи и repr ключ не попадает.
    """
    if explicit and explicit.strip():
        return explicit.strip()
    env_val = os.environ.get(ENV_KEY, "").strip()
    if env_val:
        return env_val
    for path in CRED_CANDIDATES:
        if path.is_file():
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return key
    raise DeepSeekError(f"не найден ключ DeepSeek API: задайте ${ENV_KEY} или положите ключ в {CRED_CANDIDATES[0]}")


def is_peak_utc(now: datetime | None = None) -> bool:
    """Попадает ли момент UTC в пиковые часы тарификации DeepSeek (пн–пт 01:00–04:00, 06:00–10:00)."""
    dt = now or datetime.now(UTC)
    if dt.weekday() >= 5:
        return False
    hour = dt.hour
    return (1 <= hour < 4) or (6 <= hour < 10)


def estimate_cost_usd(
    prompt_cache_miss: int,
    prompt_cache_hit: int,
    completion_tokens: int,
    *,
    peak: bool = True,
    model: str | None = None,
) -> float:
    """Оценить стоимость запроса в USD по тарифам DeepSeek V4.1 Flash или DeepSeek V4 Pro."""
    factor = 1.0 if peak else 0.5
    is_pro = "pro" in (model or "").lower()
    miss_rate = PRO_PRICE_PEAK_MISS_PER_M if is_pro else PRICE_PEAK_MISS_PER_M
    hit_rate = PRO_PRICE_PEAK_HIT_PER_M if is_pro else PRICE_PEAK_HIT_PER_M
    out_rate = PRO_PRICE_PEAK_OUT_PER_M if is_pro else PRICE_PEAK_OUT_PER_M
    cost = (prompt_cache_miss * miss_rate + prompt_cache_hit * hit_rate + completion_tokens * out_rate) / 1_000_000.0
    return cost * factor


class BudgetGuard:
    """Потокобезопасный учёт расходов в JSONL с жёсткой остановкой при превышении ``max_usd``."""

    def __init__(self, log_path: Path, max_usd: float = 5.0) -> None:
        self.log_path = Path(log_path)
        self.max_usd = max_usd
        self._lock = threading.Lock()
        self._spent_usd = self._load_existing()

    def _load_existing(self) -> float:
        if not self.log_path.is_file():
            return 0.0
        total = 0.0
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                total += float(rec.get("cost_usd_peak", 0.0))
            except (ValueError, TypeError):
                continue
        return total

    @property
    def spent_usd(self) -> float:
        """Суммарный консервативный (peak) расход, USD."""
        with self._lock:
            return self._spent_usd

    def check(self) -> None:
        """Проверить, не превышен ли лимит бюджета; при превышении выбросить ``BudgetExceededError``."""
        with self._lock:
            if self._spent_usd >= self.max_usd:
                raise BudgetExceededError(
                    f"превышен бюджет стенда: потрачено ${self._spent_usd:.4f} >= лимита ${self.max_usd:.2f}"
                )

    def record(self, tag: str, response: ChatResponse) -> None:
        """Записать стоимость выполненного сетевого запроса."""
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "tag": tag,
            "model": response.model,
            "request_id": response.request_id,
            "prompt_tokens": response.prompt_tokens,
            "prompt_cache_hit_tokens": response.prompt_cache_hit_tokens,
            "completion_tokens": response.completion_tokens,
            "reasoning_tokens": response.reasoning_tokens,
            "cost_usd_peak": round(response.cost_usd_peak, 6),
            "cost_usd_est": round(response.cost_usd_est, 6),
            "latency_s": round(response.latency_s, 3),
        }
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._spent_usd += response.cost_usd_peak


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("text"):
                parts.append(str(part["text"]))
        return "".join(parts)
    return ""


class DeepSeekClient:
    """Синхронный клиент прямого DeepSeek API поверх ``httpx.Client``."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        attempts: int = DEFAULT_ATTEMPTS,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        budget: BudgetGuard | None = None,
    ) -> None:
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.attempts = max(1, attempts)
        self._sleep = sleep
        self.budget = budget
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> DeepSeekClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def list_models(self) -> list[dict[str, Any]]:
        """Запросить ``GET /models`` для проверки доступных идентификаторов моделей."""
        resp = self._http.get(f"{self.base_url}/models", headers=self._headers())
        if resp.status_code != 200:
            raise DeepSeekError(f"GET /models HTTP {resp.status_code}", resp.status_code, resp.text[:1000])
        data = resp.json()
        models = data.get("data", [])
        return list(models) if isinstance(models, list) else []

    def user_balance(self) -> dict[str, Any]:
        """Запросить ``GET /user/balance`` для сверки остатка на счёте."""
        resp = self._http.get(f"{self.base_url}/user/balance", headers=self._headers())
        if resp.status_code != 200:
            raise DeepSeekError(f"GET /user/balance HTTP {resp.status_code}", resp.status_code, resp.text[:1000])
        return dict(resp.json())

    def chat(self, payload: dict[str, Any], budget_tag: str = "") -> ChatResponse:
        """Выполнить ``POST /chat/completions`` с ретраями и записью в ``BudgetGuard``."""
        if self.budget is not None:
            self.budget.check()

        url = f"{self.base_url}/chat/completions"
        started = time.monotonic()
        last_error: DeepSeekError | None = None

        for attempt in range(1, self.attempts + 1):
            try:
                resp = self._http.post(url, headers=self._headers(), json=payload)
            except httpx.HTTPError as error:
                last_error = DeepSeekError(f"сеть: {error!r}")
            else:
                if resp.status_code == 200:
                    try:
                        body_json = resp.json()
                    except ValueError as error:
                        raise DeepSeekError(f"невалидный JSON ответа: {error}", 200, resp.text[:1000]) from error
                    if "error" in body_json and not body_json.get("choices"):
                        err = body_json["error"]
                        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                        last_error = DeepSeekError(f"ошибка в теле 200: {msg}", 200, resp.text[:500])
                    else:
                        parsed = self._parse(body_json, time.monotonic() - started, attempt)
                        if self.budget is not None:
                            self.budget.record(budget_tag, parsed)
                        return parsed
                elif resp.status_code in RETRY_STATUSES:
                    last_error = DeepSeekError(f"HTTP {resp.status_code}", resp.status_code, resp.text[:500])
                else:
                    raise DeepSeekError(
                        f"HTTP {resp.status_code}: {resp.text[:300]}", resp.status_code, resp.text[:2000]
                    )

            if attempt < self.attempts:
                delay = min(60.0, 2.0 * (2**attempt)) + random.uniform(0.0, 1.0)
                logger.warning(
                    "попытка %d/%d не удалась (%s), пауза %.1f сек", attempt, self.attempts, last_error, delay
                )
                self._sleep(delay)

        assert last_error is not None
        raise last_error

    @staticmethod
    def _parse(data: dict[str, Any], latency_s: float, attempts: int) -> ChatResponse:
        choices = data.get("choices") or []
        if not choices:
            raise DeepSeekError(f"в ответе нет choices: {json.dumps(data, ensure_ascii=False)[:500]}")
        choice = choices[0]
        message = choice.get("message") or {}
        text = _extract_content_text(message.get("content"))
        reasoning_text = str(message.get("reasoning_content") or "")
        usage = data.get("usage") or {}

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)

        prompt_details = usage.get("prompt_tokens_details") or {}
        cache_hit = int(usage.get("prompt_cache_hit_tokens") or prompt_details.get("cached_tokens") or 0)
        cache_miss = int(usage.get("prompt_cache_miss_tokens") or max(0, prompt_tokens - cache_hit))

        comp_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)

        model_name = str(data.get("model") or "")
        cost_peak = estimate_cost_usd(cache_miss, cache_hit, completion_tokens, peak=True, model=model_name)
        cost_est = estimate_cost_usd(cache_miss, cache_hit, completion_tokens, peak=is_peak_utc(), model=model_name)

        return ChatResponse(
            text=text,
            reasoning_text=reasoning_text,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model"),
            request_id=data.get("id"),
            prompt_tokens=prompt_tokens,
            prompt_cache_hit_tokens=cache_hit,
            prompt_cache_miss_tokens=cache_miss,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_usd_peak=cost_peak,
            cost_usd_est=cost_est,
            latency_s=latency_s,
            attempts=attempts,
            raw_usage=dict(usage),
        )
