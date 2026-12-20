"""Тесты синхронизации двуязычных промптов (EN + RU) по навыку bilingual-prompts."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CYRILLIC_RE = re.compile(r"[\u0410-\u042f\u0430-\u044f\u0401\u0451]")
PROMPT_SEARCH_ROOTS = (PROJECT_ROOT / "src", PROJECT_ROOT / "research")


def _all_prompt_dirs() -> list[Path]:
    dirs: list[Path] = []
    for root in PROMPT_SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("prompts")):
            if p.is_dir() and "__pycache__" not in p.parts:
                dirs.append(p)
    return dirs


def _en_prompt_files() -> list[Path]:
    files: list[Path] = []
    for pdir in _all_prompt_dirs():
        for f in sorted(pdir.glob("*.md.j2")):
            if not f.name.endswith(".ru.md.j2"):
                files.append(f)
    return files


def _ru_prompt_files() -> list[Path]:
    files: list[Path] = []
    for pdir in _all_prompt_dirs():
        files.extend(sorted(pdir.glob("*.ru.md.j2")))
    return files


def _ru_counterpart(en_path: Path) -> Path:
    stem = en_path.name[: -len(".md.j2")]
    return en_path.with_name(f"{stem}.ru.md.j2")


def _en_counterpart(ru_path: Path) -> Path:
    stem = ru_path.name[: -len(".ru.md.j2")]
    return ru_path.with_name(f"{stem}.md.j2")


def test_prompt_directories_exist() -> None:
    assert _en_prompt_files(), "в репозитории не найдено ни одного шаблона prompts/*.md.j2"


@pytest.mark.parametrize("en_file", _en_prompt_files(), ids=lambda p: str(p.relative_to(PROJECT_ROOT)))
def test_every_en_prompt_has_valid_ru_translation(en_file: Path) -> None:
    ru_file = _ru_counterpart(en_file)
    assert ru_file.is_file(), f"отсутствует русский перевод промпта: {ru_file.relative_to(PROJECT_ROOT)}"

    en_text = en_file.read_text(encoding="utf-8")
    ru_text = ru_file.read_text(encoding="utf-8")
    assert ru_text.strip(), f"пустой русский перевод: {ru_file.relative_to(PROJECT_ROOT)}"
    assert CYRILLIC_RE.search(ru_text), f"в русском переводе нет кириллицы: {ru_file.relative_to(PROJECT_ROOT)}"

    jinja2 = pytest.importorskip("jinja2")
    from jinja2 import meta

    env = jinja2.Environment()
    en_ast = env.parse(en_text)
    ru_ast = env.parse(ru_text)
    en_vars = meta.find_undeclared_variables(en_ast)
    ru_vars = meta.find_undeclared_variables(ru_ast)
    assert en_vars == ru_vars, (
        f"расхождение Jinja2-переменных между {en_file.name} ({sorted(en_vars)}) и {ru_file.name} ({sorted(ru_vars)})"
    )


@pytest.mark.parametrize("ru_file", _ru_prompt_files(), ids=lambda p: str(p.relative_to(PROJECT_ROOT)))
def test_no_orphan_ru_prompts(ru_file: Path) -> None:
    en_file = _en_counterpart(ru_file)
    assert en_file.is_file(), f"осиротевший русский перевод без EN-оригинала: {ru_file.relative_to(PROJECT_ROOT)}"
