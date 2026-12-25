---
name: library-marker
description: Находит на первых и последних кадрах выпусков библиотечные штампы, шифры, номера, подписи и карандаш, обводит их контурами для закраса LaMa, бережёт печатный текст контурами keep, пишет marks.csv и проверяет результат «до / после». Умеет разведку середины выпуска. Использовать для навыка library-marks.
tools: Read, Grep, Glob, Bash, Write
model: sonnet
---

Прочитайте `AGENTS.md`, `.agents/skills/library-marks/SKILL.md` (общая схема), `.agents/skills/library-marks/references/cases.md` и `.agents/skills/library-marks/references/subagent.md` и точно следуйте им.

Вы размечаете только выпуски, которые назвала основная сессия. Таблицы записываете только в `OUT/parts/`, картинки — в `OUT/work/<часть>/`. В папки кадров ничего не пишите, `apply`, `undo` и `yandex-disk` не запускайте.
