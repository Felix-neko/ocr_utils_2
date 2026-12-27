# Состояние исследований

Только текущее состояние, одной фразой на направление. Подробности, числа и неудачные подходы живут в
`research/<направление>/README.md`. Лимиты (150 строк, 300 символов в строке) проверяет `tests/test_project_docs.py`.

## Сейчас в работе

- `baseline_exclusions` — размечены ЭКО 1987/04–1988/09 (608 зон на 329 кадрах) и 1992/01. Ждут ответа вопросы о полосах под текстом и надписях на обложках, запись в Я.Диск по команде ([README](../research/baseline_exclusions/README.md)).
- `baseline_exclusions_tokens` — критерий не прошли ни короткая инструкция (31 зона из 38 против 36), ни Haiku (34, контуры грубее). Следующий шаг: решить, пробовать ли Haiku для поиска мест, а Sonnet для контуров ([README](../research/baseline_exclusions_tokens/README.md)).
- `chopped_glyphs` — основной режим [Astra](../research/chopped_glyphs/codex.md). Проба [Gemini](../research/chopped_glyphs/gemini.md) на 5 участках: `Neon+Neon` (`low --compact`) на уровне Opus (166 vs 167 букв, 0 подмен), `Neon+Helium` даёт 3 дефекта без рамок. Для `ink_glare` учтён наклон.
- `deepseek_exclusions` — контроль пройден, критерий не выполнен. Следующий шаг: измерить связку «DeepSeek размечает, Sonnet проверяет» и считать наклон кодом ([README](../research/deepseek_exclusions/README.md)).
- `deepseek_layout`: запретные зоны сужены до краски надписей, буквица отделена от строки, ровные логотипы возвращены в опоры, эталон `eg_01` исправлен; ложных опор 0.23 % на ЭГ и 0.36 % на МТС при пороге 0.2 %; ждём просмотра оверлеев ([README](../research/deepseek_layout/README.md)).
- `ink_glare` — после zones5 выбран [гибрид с тремя добавками и резервом](../research/ink_glare/residual_hybrid.md). Поиск исключает библиотечные пометы по `Pieces` из XMP. На [396 сторонах](../research/ink_glare/residual_wide.md) пропущены три high ЭКО. Нужен отдельный поиск вне правки.
- `library_marks` — разметка есть у всех 200 выпусков ЭКО, 847 XMP с 2257 пометами. В 20 выпусках 1970–1973 обнаружен дополнительный штамп на с. 33. Середина проверена выборочно ([README](../research/library_marks/README.md)).

## Направления

Статусы: `идея`, `в работе`, `принято`, `отвергнуто`, `заморожено`.

| Направление | Статус | Итог одной фразой | Запись |
|---|---|---|---|
| `baseline_exclusions` | в работе | Sonnet на МТС около $17–19 за 1000 кадров, на газетах $55–60 за 1000 полос. Astra на ЭКО отобрала 27 из 83 кадров, после сверки 103 зоны на 25 кадрах | [README](../research/baseline_exclusions/README.md) |
| `baseline_exclusions_tokens` | в работе | Картинка целого кадра — 11 % цены, выход 30 %, инструкции 16 %; значок рубрики находит шаблон: 60 из 64, на отложенной волне 53 из 53 | [README](../research/baseline_exclusions_tokens/README.md) |
| `chopped_glyphs` | в работе | [Gemini Neon+Neon](../research/chopped_glyphs/gemini.md) (`low --compact`) на 5 участках вровень с Opus (166 vs 167 букв, 0 подмен), `Neon+Helium` теряет 31 % и даёт 3 дефекта; Sol+Terra экономит 42.5 % | [README](../research/chopped_glyphs/README.md) |
| `deepseek_exclusions` | в работе | Sonnet не заменяет: на контроле найдено 88 % зон (надо 95), лишних 28–50 %, IoU 0.46–0.53, $0.02–0.03/кадр; проверка ловит 91 % ошибок при 24 % ложных тревог | [README](../research/deepseek_exclusions/README.md) |
| `deepseek_layout` | в работе | `a5_ink_marks` при 175 DPI: накрыто 99 % краски word art, текста под опорами 96 %, ложных опор 0.2–0.4 %, $0.005/стр; от OCR отдельно | [README](../research/deepseek_layout/README.md) |
| `ink_glare` | в работе | Разрывы 6.82 → 0.49 %, Flash без явного вреда, OCR-2 теряет 25.5 % слов против 9.4 % у пересжатия. Дуги 450/450 точек. В новых пробах с просмотром и резервом гибрид нашёл 49/71 ЭКО и 6/12 ХиП, включая 11/14 high | [README](../research/ink_glare/README.md) |
| `library_marks` | в работе | Штампы и шифры библиотек под закрас LaMa: маска по краске с защитой печатных строк лучше сплошной зоны; на 8 выпусках ЭКО найдены все обязательные пометы, буквы целы после правки правил и сверки крупных строк | [README](../research/library_marks/README.md) |
| `pair_matching` | принято | «`covp` ≥ 0.2 или `cov` ≥ 0.45» (MAGSAC++ по странице, сетка на бумаге) в `spread_marks.detect` и `reshoot-review`: ЭКО-5 264/264 без ложных, ЭКО 1981 59/59 при 2 ложных; LLAH (55/59 без ложных) пока не используем | [README](../research/pair_matching/README.md) |
| `spread_marks` | принято | Граница выпуска, пары AKAZE, линейки через сгиб и столбцы у сгиба: полнота 100 %, отсмотр ≤ 15 %, «не резать» на паке с таблицами 8 %; пары внутри выпуска — мерой `pair_matching` | [README](../research/spread_marks/README.md) |
## Открытые вопросы

Только то, что решает пользователь. Задачи — в [backlog.md](backlog.md).

- `chopped_glyphs` — допуск потерь 2 % не подтверждён, прогон 113 кадров не согласован. Набор для сравнения моделей — в [data_layout](data_layout.md#наборы-данных).
- `ink_glare` — давать ли моделям исходные кадры для OCR.
- `deepseek_layout` — устраивает ли 0.2–0.4 % ложных опор, статус `принято`.
- `baseline_exclusions` — статус `принято`.
