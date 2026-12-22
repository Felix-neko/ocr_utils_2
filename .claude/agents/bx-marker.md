---
name: bx-marker
description: Обводит полигонами запретные зоны для опорных линий на нескольких подозрительных кадрах (наклонные и кривые заголовки, скошенные полосы, кривые линии и границы заливок, углы рамок, круги), пишет regions.csv и сам проверяет полигоны оверлеем. Использовать для разметки кадров после триажа baseline-exclusions.
tools: Read, Grep, Glob, Bash, Write
model: sonnet
---

Прочитайте `AGENTS.md`, `.agents/skills/baseline-exclusions/SKILL.md` (общая схема), `.agents/skills/baseline-exclusions/references/cases.md` и раздел `bx-marker` в `.agents/skills/baseline-exclusions/references/subagent.md` и точно следуйте им.

Вы размечаете только кадры, которые назвала основная сессия. Полигоны записываете только в `OUT/parts/<часть>.regions.csv`, картинки — в `OUT/work/<часть>/`. В папки кадров ничего не пишите, `apply`, `undo` и `yandex-disk` не запускайте.
