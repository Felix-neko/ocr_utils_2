"""Тесты переносимости Agent Skills: скиллы из .agents/skills не должны зависеть от конкретной ИИ-среды."""

from pathlib import Path
import re
import tomllib

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = PROJECT_ROOT / ".agents" / "skills"
CLAUDE_DIR = PROJECT_ROOT / ".claude"

SKILL_DIRS = sorted(path for path in SKILLS_DIR.iterdir() if path.is_dir())
# Субагенты разных сред: тонкие обёртки над общим навыком
SUBAGENT_DIRS = {
    "claude": (CLAUDE_DIR / "agents", "*.md"),
    "codex": (PROJECT_ROOT / ".codex" / "agents", "*.toml"),
    "gemini": (PROJECT_ROOT / ".gemini" / "agents", "*.md"),
    "opencode": (PROJECT_ROOT / ".opencode" / "agents", "*.md"),
}
SUBAGENT_FILES = sorted(path for folder, pattern in SUBAGENT_DIRS.values() for path in folder.glob(pattern))
# Субагенты, которые обязаны быть во всех средах (остальные пока только у Claude Code)
CROSS_PLATFORM_SUBAGENTS = ("spread-marker", "bx-triage", "bx-marker")

# Поля и ограничения открытого стандарта (https://agentskills.io/specification)
STANDARD_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
NAME_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024

# Подстановки и имена инструментов, которые понимает только Claude Code
CLAUDE_ONLY_RE = re.compile(
    r"\$ARGUMENTS|\$\{?CLAUDE_|\.claude/|\bAskUserQuestion\b|\bTodoWrite\b|\b(?:Read|Edit|Write|Bash|Task|Agent) tool\b"
)
SKILL_REF_RE = re.compile(r"\.agents/skills/[\w-]+/SKILL\.md")


def read_frontmatter(skill_file: Path) -> dict[str, str]:
    """Разобрать верхний уровень YAML-шапки; многострочные значения склеиваются через пробел."""
    lines = skill_file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "---", f"{skill_file}: нет YAML-шапки"
    end = lines.index("---", 1)
    fields: dict[str, str] = {}
    key = ""
    for line in lines[1:end]:
        if line.startswith((" ", "\t")):
            fields[key] = f"{fields[key]} {line.strip()}".strip()
            continue
        key, _, value = line.partition(":")
        fields[key] = re.sub(r"^[>|][+-]?$", "", value.strip())
    return fields


def test_skills_exist() -> None:
    assert SKILL_DIRS


def test_claude_skills_is_relative_symlink_to_shared_dir() -> None:
    link = CLAUDE_DIR / "skills"
    assert link.is_symlink()
    assert not link.readlink().is_absolute(), "абсолютная ссылка сломается в другом клоне"
    assert link.resolve() == SKILLS_DIR.resolve()


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda path: path.name)
def test_skill_frontmatter_follows_standard(skill_dir: Path) -> None:
    fields = read_frontmatter(skill_dir / "SKILL.md")
    name = fields.get("name", "")
    description = fields.get("description", "")

    assert name == skill_dir.name
    assert NAME_RE.fullmatch(name)
    assert len(name) <= MAX_NAME_CHARS
    assert 0 < len(description) <= MAX_DESCRIPTION_CHARS
    assert set(fields) <= STANDARD_FIELDS


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda path: path.name)
def test_skill_has_no_claude_only_syntax(skill_dir: Path) -> None:
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    found = CLAUDE_ONLY_RE.findall(text)
    assert found == []


@pytest.mark.parametrize("subagent_file", SUBAGENT_FILES, ids=lambda path: f"{path.parent.parent.name}/{path.stem}")
def test_subagent_points_to_shared_skill(subagent_file: Path) -> None:
    references = SKILL_REF_RE.findall(subagent_file.read_text(encoding="utf-8"))
    missing = [ref for ref in references if not (PROJECT_ROOT / ref).is_file()]
    assert references, "инструкции субагента должны жить в общем скилле"
    assert missing == []


@pytest.mark.parametrize("name", CROSS_PLATFORM_SUBAGENTS)
@pytest.mark.parametrize("platform", sorted(SUBAGENT_DIRS))
def test_cross_platform_subagent_exists(name: str, platform: str) -> None:
    folder, pattern = SUBAGENT_DIRS[platform]
    path = folder / pattern.replace("*", name)
    assert path.is_file(), f"нет субагента {name} для {platform}: {path}"


@pytest.mark.parametrize("name", CROSS_PLATFORM_SUBAGENTS)
def test_codex_subagent_has_required_fields(name: str) -> None:
    folder, _ = SUBAGENT_DIRS["codex"]
    data = tomllib.loads((folder / f"{name}.toml").read_text(encoding="utf-8"))
    assert data["name"] == name
    assert data["description"].strip()
    assert data["developer_instructions"].strip()
