"""Чтение колонтитулов через системный Tesseract."""

import os
import subprocess

import numpy as np

from ocr_utils_2._review import Array


def tesseract_tsv(gray: Array, lang: str = "rus", psm: int = 11) -> list[str]:
    """Передаёт полосу как PGM и возвращает строки TSV без заголовка."""
    height, width = gray.shape
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    try:
        process = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", str(psm), "-l", lang, "tsv"],
            input=header + np.ascontiguousarray(gray, dtype=np.uint8).tobytes(),
            capture_output=True,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            timeout=60,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode("utf-8", errors="replace")) from exc
    return process.stdout.decode("utf-8").splitlines()[1:]
