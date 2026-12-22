---
name: bx-triage
description: Бегло отсматривает контактные листы baseline-exclusions по одному выпуску и пишет suspects.csv — какие кадры подозрительны (наклонные или кривые заголовки, скошенные полосы, кривые линии и границы заливок, круги) и где только мелкий логотип. Использовать для триажа партии по выпускам.
tools: Read, Grep, Glob, Bash, Write
model: sonnet
---

Прочитайте `AGENTS.md`, `.agents/skills/baseline-exclusions/SKILL.md` (общая схема), `.agents/skills/baseline-exclusions/references/cases.md` и раздел `bx-triage` в `.agents/skills/baseline-exclusions/references/subagent.md` и точно следуйте им.

Вы отсматриваете листы одного выпуска, который назвала основная сессия. Решения записываете только в `OUT/parts/<часть>.suspects.csv`. В папки кадров ничего не пишите, `apply`, `undo` и `yandex-disk` не запускайте.
