"""Чтение картинок локальной DeepSeek-OCR-2: python read_deepseek.py МОДЕЛЬ ПАПКА ВЫХОД.json [free|markdown]

Второй судья рядом с tesseract. Снимки не покидают машину. Нужны torch и transformers 4.46.3 (временное окружение).
Модель языковая: пропавшую букву она может угадать по контексту, поэтому сравнивается с её же чтением чистой копии.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import time

# Оба промпта — из карточки модели; третий, «OCR this image», пишет кириллицу латиницей.
PROMPTS = {
    "free": "<image>\nFree OCR. ",
    "markdown": "<image>\n<|grounding|>Convert the document to markdown. ",
}


def main(weights: str, folder: Path, out: Path, prompt: str = "markdown") -> None:
    """Читает все PNG папки, уже прочитанные пропускает."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    done: dict[str, str] = json.loads(out.read_text()) if out.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        weights, trust_remote_code=True, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    )
    model = model.eval().to(torch.bfloat16).cuda()  # Сначала bfloat16: в float32 модель не влезает в 16 ГБ
    for path in sorted(folder.glob("*.png")):
        if path.name in done:
            continue
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            done[path.name] = model.infer(
                tokenizer,
                prompt=PROMPTS[prompt],
                image_file=str(path),
                output_path=str(out.parent / "deepseek_tmp"),
                base_size=1024,
                image_size=768,
                crop_mode=True,
                eval_mode=True,
            )
        out.write_text(json.dumps(done, ensure_ascii=False))
        print(path.name, len(done[path.name]), f"{time.time() - start:.1f} с", flush=True)  # noqa: RUF001


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
