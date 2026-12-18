@AGENTS.md

<!-- Ниже только то, что относится к Claude Code; всё общее должно быть в AGENTS.md. -->
Claude Code: хуки заданы в `.claude/settings.json` (они вызывают `scripts/agent_hooks/hooks.py`), навыки берутся из
`.claude/skills` (симлинк на `.agents/skills`), субагенты — из `.claude/agents/`.
Личные настройки кладите в `.claude/settings.local.json` (в git-ignore).
