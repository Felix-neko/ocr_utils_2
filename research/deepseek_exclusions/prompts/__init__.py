"""Шаблоны промптов опыта (EN + RU)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_ENV = Environment(loader=FileSystemLoader(str(Path(__file__).parent)), undefined=StrictUndefined, autoescape=False)


def render(name: str, **variables: object) -> str:
    """Рендерит шаблон ``<name>.md.j2``."""
    return _ENV.get_template(f"{name}.md.j2").render(**variables).strip() + "\n"
