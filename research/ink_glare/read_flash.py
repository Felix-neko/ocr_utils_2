"""Чтение вырезок моделью DeepSeek Flash: python research/ink_glare/read_flash.py ПАПКА ВЫХОД.json

Картинки уходят в API DeepSeek (клиент и ключ — как в ``deepseek_exclusions``). Лимит расхода — ``MAX_USD``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.deepseek_exclusions.messages import (
    MODEL,
    ActualBudget,
    Effort,
    MessagesClient,
    image_block,
    text_block,
    thinking_fields,
)
from research.deepseek_layout.client import load_api_key

MAX_USD = 0.5
PROMPT = Path(__file__).with_name("prompts") / "read_page.md.j2"


def main(folder: Path, out: Path) -> None:
    """Читает все PNG папки; ответы кэшируются, поэтому повтор бесплатный."""
    client = MessagesClient(
        load_api_key(), ActualBudget(out.parent / "flash_spend.jsonl", MAX_USD), out.parent / "flash_cache"
    )
    prompt = PROMPT.read_text(encoding="utf-8")

    def read(path: Path) -> str:
        content = [image_block(path), text_block(prompt)]
        payload = {"model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": content}]}
        reply = client.send(payload | thinking_fields(Effort.OFF), "ink_glare")
        if reply.stop_reason != "end_turn":
            print(path.name, "остановка:", reply.stop_reason)
        return reply.text

    paths = sorted(folder.glob("*.png"))
    try:
        with ThreadPoolExecutor(8) as pool:
            texts = dict(zip([p.name for p in paths], pool.map(read, paths), strict=True))
    finally:
        client.close()
    out.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    print("прочитано", len(texts))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
