"""Общее для XMP-сайдкаров кадров: имена, хеш кадра, атомарная запись, xpacket.

Сайдкаров у кадра бывает три вида:
- ``IMG_0001.xmp`` — отметки ``spread_marks`` (его читает XnView);
- ``IMG_0001.baseline_exclusions.xmp`` — запретные зоны для опорных линий (``baseline_exclusions``);
- ``IMG_0001.library_marks.xmp`` — зоны закраса библиотечных помет (``library_marks``).

Второй и третий — «спутники»: при переносе кадра в ``.removed`` они едут вместе с кадром, а ``spread_marks status`` не
считает их осиротевшими сайдкарами. Модуль без opencv и сторонних зависимостей.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re

# Расширения кадров, рядом с которыми бывают сайдкары.
FRAME_SUFFIXES = frozenset({".jpg", ".jpeg", ".tif", ".tiff", ".png"})
# Запретные зоны размечают и на RAF (газеты сняты только в нём), spread_marks — нет.
EXCLUSION_FRAME_SUFFIXES = FRAME_SUFFIXES | {".raf"}
# Хвост имени сайдкара запретных зон: ``IMG_0001.baseline_exclusions.xmp``.
EXCLUSIONS_SUFFIX = ".baseline_exclusions.xmp"
# Хвост имени сайдкара библиотечных помет: ``IMG_0001.library_marks.xmp``.
LIBRARY_MARKS_SUFFIX = ".library_marks.xmp"
# Хвосты сайдкаров-спутников, которые едут вместе с кадром и не считаются сайдкарами spread_marks.
COMPANION_SUFFIXES = (EXCLUSIONS_SUFFIX, LIBRARY_MARKS_SUFFIX)

XPACKET_BEGIN = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
XPACKET_END = '\n<?xpacket end="w"?>\n'


def file_sha256(path: Path) -> str:
    """SHA-256 байтов файла в шестнадцатеричном виде.

    Args:
        path: Файл кадра.

    Returns:
        64 шестнадцатеричных символа.
    """
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def glob_escape(text: str) -> str:
    """Экранирует метасимволы glob в имени файла."""
    return re.sub(r"([\[\]*?])", r"[\1]", text)


def basename_is_ambiguous(image: Path) -> bool:
    """Есть ли рядом кадр с тем же именем без расширения (``IMG_0001.jpg`` и ``IMG_0001.tif``).

    Args:
        image: Путь кадра.

    Returns:
        ``True``, если имя ``IMG_0001.xmp`` подошло бы двум кадрам.
    """
    siblings = [
        p
        for p in image.parent.glob(f"{glob_escape(image.stem)}.*")
        if p != image and p.suffix.lower() in FRAME_SUFFIXES
    ]
    return bool(siblings)


def is_companion(path: Path) -> bool:
    """Сайдкар-спутник (не spread_marks) по имени файла."""
    return path.name.endswith(COMPANION_SUFFIXES)


def companion_candidates(image: Path, suffix: str) -> list[Path]:
    """Возможные пути спутника кадра в порядке поиска.

    Args:
        image: Путь кадра.
        suffix: Хвост имени спутника (``EXCLUSIONS_SUFFIX``).

    Returns:
        ``[IMG_0001.jpg<suffix>, IMG_0001<suffix>]`` — сначала однозначное имя.
    """
    return [image.with_name(image.name + suffix), image.with_name(image.stem + suffix)]


def companion_path(image: Path, suffix: str) -> Path:
    """Путь, по которому писать спутник кадра.

    Уже существующий спутник используется как есть. Короткое имя ``IMG_0001<suffix>`` заменяется полным
    ``IMG_0001.jpg<suffix>``, если рядом лежит одноимённый кадр с другим расширением.

    Args:
        image: Путь кадра.
        suffix: Хвост имени спутника.

    Returns:
        Путь спутника.
    """
    fullname, basename = companion_candidates(image, suffix)
    if fullname.is_file():
        return fullname
    if basename_is_ambiguous(image):
        return fullname
    return basename


def own_companions(image: Path) -> list[Path]:
    """Существующие спутники кадра всех видов.

    Короткое имя (``IMG_0001<suffix>``) при соседнем ``IMG_0001.tif`` не берётся: оно может быть чужим.

    Args:
        image: Путь кадра.

    Returns:
        Пути существующих спутников.
    """
    found: list[Path] = []
    for suffix in COMPANION_SUFFIXES:
        fullname, basename = companion_candidates(image, suffix)
        if fullname.is_file():
            found.append(fullname)
        elif basename.is_file() and not basename_is_ambiguous(image):
            found.append(basename)
    return found


def companion_target(companion: Path, image: Path, target: Path) -> Path:
    """Куда переносится спутник, когда кадр ``image`` переезжает в ``target``.

    Args:
        companion: Путь спутника рядом с ``image``.
        image: Прежний путь кадра.
        target: Новый путь кадра.

    Returns:
        Путь спутника рядом с ``target`` с тем же видом имени (полным или коротким).
    """
    if companion.name.startswith(image.name):
        return target.with_name(target.name + companion.name[len(image.name) :])
    return target.with_name(target.stem + companion.name[len(image.stem) :])


def wrap_xpacket(body: str) -> bytes:
    """XMP-пакет в UTF-8 с обёрткой xpacket."""
    return (XPACKET_BEGIN + body + XPACKET_END).encode("utf-8")


def atomic_write(path: Path, data: bytes) -> None:
    """Пишет файл через временный рядом и переименование: обрыв не оставит полусайдкар."""
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
