"""Тесты документов для агентов: лимиты размера, полнота записей об исследованиях, статусы и ссылки.

Каждая проверка — функция, которая возвращает список проблем: её же запускаем на намеренно испорченных файлах.
"""

from pathlib import Path
import re

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = PROJECT_ROOT / "research"
STATUS_FILE = PROJECT_ROOT / "docs" / "status.md"
TEMPLATE_FILE = RESEARCH_DIR / "_template" / "README.md"

MAX_AGENTS_LINES = 200
MAX_STATUS_LINES = 150
MAX_STATUS_LINE_CHARS = 300
MAX_RECORD_LINES = 200
ALLOWED_STATUSES = {"идея", "в работе", "принято", "отвергнуто", "заморожено"}

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
CODE_RE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
DIRECTIONS_HEADING = "## Направления"


def size_problems(file: Path, max_lines: int, max_chars: int | None = None) -> list[str]:
    lines = file.read_text(encoding="utf-8").splitlines()
    problems = []
    if len(lines) > max_lines:
        problems.append(f"{file.name}: строк {len(lines)}, лимит {max_lines}")
    if max_chars is not None:
        problems += [
            f"{file.name}:{number}: символов {len(line)}, лимит {max_chars}"
            for number, line in enumerate(lines, start=1)
            if len(line) > max_chars
        ]
    return problems


def headings(file: Path) -> list[str]:
    text = CODE_RE.sub("", file.read_text(encoding="utf-8"))
    return [line.strip() for line in text.splitlines() if line.startswith("## ")]


def status_rows(status_file: Path) -> dict[str, str]:
    """Вернуть {направление: статус} из таблицы раздела «Направления»."""
    _, found, rest = status_file.read_text(encoding="utf-8").partition(f"{DIRECTIONS_HEADING}\n")
    assert found, f"{status_file}: нет раздела «{DIRECTIONS_HEADING}»"
    section = rest.split("\n## ")[0]
    table = [line for line in section.splitlines() if line.startswith("|")]
    rows: dict[str, str] = {}
    for line in table[2:]:  # первые две строки — шапка и разделитель
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        rows[cells[0]] = cells[1]
    return rows


def research_problems(research_dir: Path, status_file: Path, template_file: Path) -> list[str]:
    required = headings(template_file)
    rows = status_rows(status_file)
    directions = [path for path in sorted(research_dir.iterdir()) if path.is_dir() and path.name[0] not in "._"]
    problems = []
    for direction in directions:
        record = direction / "README.md"
        if direction.name not in rows:
            problems.append(f"{direction.name}: нет строки в {status_file.name}")
        if not record.is_file():
            problems.append(f"{direction.name}: нет README.md")
            continue
        present = headings(record)
        problems += [f"{direction.name}: нет раздела «{section}»" for section in required if section not in present]
        problems += [f"{direction.name}: {problem}" for problem in size_problems(record, MAX_RECORD_LINES)]
    names = {direction.name for direction in directions}
    problems += [f"{name}: есть в {status_file.name}, но нет папки" for name in rows if name not in names]
    problems += [
        f"{name}: неизвестный статус «{status}»" for name, status in rows.items() if status not in ALLOWED_STATUSES
    ]
    return problems


def link_problems(file: Path) -> list[str]:
    text = CODE_RE.sub("", file.read_text(encoding="utf-8"))
    targets = [target.split("#")[0] for target in LINK_RE.findall(text) if "://" not in target]
    return [f"{file}: битая ссылка {target}" for target in targets if target and not (file.parent / target).exists()]


# --- документы проекта


def test_agents_file_is_short() -> None:
    assert size_problems(PROJECT_ROOT / "AGENTS.md", MAX_AGENTS_LINES) == []


def test_status_file_is_short() -> None:
    assert size_problems(STATUS_FILE, MAX_STATUS_LINES, MAX_STATUS_LINE_CHARS) == []


def test_research_records_are_complete() -> None:
    assert headings(TEMPLATE_FILE), "в шаблоне нет разделов, проверять записи не по чему"
    assert research_problems(RESEARCH_DIR, STATUS_FILE, TEMPLATE_FILE) == []


def test_relative_links_are_valid() -> None:
    files = [PROJECT_ROOT / "AGENTS.md", PROJECT_ROOT / "README.md"]
    files += sorted((PROJECT_ROOT / "docs").rglob("*.md")) + sorted(RESEARCH_DIR.rglob("*.md"))
    problems = [problem for file in files for problem in link_problems(file)]
    assert problems == []


# --- сами проверки ловят поломки


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Исправный мини-проект с одним направлением."""
    template = TEMPLATE_FILE.read_text(encoding="utf-8")
    for name in ("_template", "deskew"):
        (tmp_path / "research" / name).mkdir(parents=True)
        (tmp_path / "research" / name / "README.md").write_text(template, encoding="utf-8")
    write_status(tmp_path, "| `deskew` | в работе | проверяем | [README](research/deskew/README.md) |")
    return tmp_path


def write_status(project: Path, *rows: str) -> None:
    table = "\n".join(["| Направление | Статус | Итог | Запись |", "|---|---|---|---|", *rows])
    (project / "status.md").write_text(f"# Статус\n\n{DIRECTIONS_HEADING}\n\n{table}\n\n## Вопросы\n", encoding="utf-8")


def problems_of(project: Path) -> list[str]:
    research = project / "research"
    return research_problems(research, project / "status.md", research / "_template" / "README.md")


def test_valid_project_has_no_problems(project: Path) -> None:
    assert problems_of(project) == []
    assert link_problems(project / "status.md") == []


def test_missing_section_is_reported(project: Path) -> None:
    record = project / "research" / "deskew" / "README.md"
    text = record.read_text(encoding="utf-8")
    record.write_text(text.replace("## Что не сработало", "## Прочее"), encoding="utf-8")
    assert problems_of(project) == ["deskew: нет раздела «## Что не сработало»"]


def test_missing_record_is_reported(project: Path) -> None:
    (project / "research" / "deskew" / "README.md").unlink()
    assert problems_of(project) == ["deskew: нет README.md"]


def test_too_long_record_is_reported(project: Path) -> None:
    record = project / "research" / "deskew" / "README.md"
    record.write_text(record.read_text(encoding="utf-8") + "строка\n" * MAX_RECORD_LINES, encoding="utf-8")
    assert len(problems_of(project)) == 1


def test_direction_without_status_row_is_reported(project: Path) -> None:
    write_status(project)
    assert problems_of(project) == ["deskew: нет строки в status.md"]


def test_status_row_without_direction_is_reported(project: Path) -> None:
    write_status(project, "| `deskew` | в работе | - | - |", "| `ghost` | идея | - | - |")
    assert problems_of(project) == ["ghost: есть в status.md, но нет папки"]


def test_unknown_status_is_reported(project: Path) -> None:
    write_status(project, "| `deskew` | почти готово | - | - |")
    assert problems_of(project) == ["deskew: неизвестный статус «почти готово»"]


def test_size_limits_are_reported(tmp_path: Path) -> None:
    file = tmp_path / "status.md"
    file.write_text("x\n" * 3 + "y" * 11 + "\n", encoding="utf-8")
    assert len(size_problems(file, max_lines=3, max_chars=10)) == 2
    assert size_problems(file, max_lines=4, max_chars=11) == []


def test_broken_link_is_reported_but_code_and_urls_are_not(tmp_path: Path) -> None:
    file = tmp_path / "doc.md"
    file.write_text("[a](missing.md) [b](https://example.com/x) [c](doc.md#part) `[d](code.md)`\n", encoding="utf-8")
    assert link_problems(file) == [f"{file}: битая ссылка missing.md"]
