@AGENTS.md

<!-- Claude Code specifics only below; everything shared belongs in AGENTS.md. -->
Claude Code: hooks live in `.claude/settings.json` (they call `scripts/agent_hooks/hooks.py`), skills come from
`.claude/skills` (symlink to `.agents/skills`), subagents from `.claude/agents/`.
Personal overrides go to `.claude/settings.local.json` (git-ignored).
