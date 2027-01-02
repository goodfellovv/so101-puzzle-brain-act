# Перенос сборки SO-101 на новые рисунки

Каждый новый лист создавался после фиксации соответствующей модели и протокола в Git. Комплект регистрируется один раз из шести команд и 24 изображений сторон. Проекции для регистрации обучены заранее. Для неизвестных рисунков не подбирались веса или раскладки. Фрукты служат проверкой на знакомом наборе. В каждой серии десять самостоятельных запусков MuJoCo, охвачены все шесть видов, команда постоянна до конца эпизода.

## Что удалось проверить

В таблице только завершённые серии с повторной проверкой физики всех записанных команд. У каждой версии свой результат. Порог для полных сборок составляет 8/10 в одной серии. При 0–3 доступных частях задача состоит в сборке всего доступного и сохранении остальных кубиков на месте. Столбец «Состав» учитывает и число деталей, и их номера.

| Опыт | Пакет | Набор | Доступно | Успех | Детали | Состав | Проверка |
|---|---|---|---:|---:|---:|---:|---|
| [U15](u15/results.json) | U14 | Транспорт | 4 | **[6/10](u15/verified.json)** | 33/40 | 8/10 | [Такт](u15/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u15.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u15.html?download=true) |
| [U16](u16/results.json) | U14 | Транспорт | 0–3 | **[9/10](u16/verified.json)** | 17/17 | 10/10 | [Такт](u16/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u16.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u16.html?download=true) |
| [U22](u22/results.json) | U22 | Зоопарк | 4 | **[5/10](u22/verified.json)** | 25/40 | 9/10 | [Такт](u22/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u22.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u22.html?download=true) |
| [U23](u23/results.json) | U22 | Зоопарк | 0–3 | **[7/10](u23/verified.json)** | 13/17 | 9/10 | [Такт](u23/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u23.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u23.html?download=true) |
| [U24](u24/results.json) | U22 | Фрукты | 4 | **[7/10](u24/verified.json)** | 32/40 | 10/10 | [Такт](u24/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u24.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u24.html?download=true) |
| [U45](u45/results.json) | U43 | Птицы | 4 | **[7/10](u45/verified.json)** | 33/40 | 10/10 | [Такт](u45/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u45.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u45.html?download=true) |
| [U46](u46/results.json) | U43 | Птицы | 0–3 | **[10/10](u46/verified.json)** | 17/17 | 10/10 | [Такт](u46/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u46.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u46.html?download=true) |
| [U61](u61/results.json) | U58 | Морские животные | 4 | **[7/10](u61/verified.json)** | 34/40 | 10/10 | [Такт](u61/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u61.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u61.html?download=true) |
| [U62](u62/results.json) | U58 | Морские животные | 0–3 | **[9/10](u62/verified.json)** | 16/17 | 9/10 | [Такт](u62/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u62.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u62.html?download=true) |
| [U81](u81/results.json) | U78 | Лесные животные | 4 | **[5/10](u81/verified.json)** | 28/40 | 10/10 | [Такт](u81/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u81.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u81.html?download=true) |
| [U82](u82/results.json) | U78 | Лесные животные | 0–3 | **[7/10](u82/verified.json)** | 13/17 | 10/10 | [Такт](u82/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u82.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u82.html?download=true) |
| [U104](u104/results.json) | U99 | Цветы | 4 | **[3/10](u104/verified.json)** | 22/40 | 7/10 | [Такт](u104/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u104.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u104.html?download=true) |
| [U105](u105/results.json) | U99 | Цветы | 0–3 | **[8/10](u105/verified.json)** | 16/17 | 9/10 | [Такт](u105/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u105.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u105.html?download=true) |
| [U106](u106/results.json) | U99 | Фрукты | 4 | **[9/10](u106/verified.json)** | 36/40 | 10/10 | [Такт](u106/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u106.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u106.html?download=true) |
| [U140](u140/results.json) | U137 | Острова | 4 | **[5/10](u140/verified.json)** | 32/40 | 9/10 | [Такт](u140/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u140.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u140.html?download=true) |
| [U141](u141/results.json) | U137 | Острова | 0–3 | **[8/10](u141/verified.json)** | 16/17 | 10/10 | [Такт](u141/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u141.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u141.html?download=true) |
| [U142](u142/results.json) | U137 | Фрукты | 4 | **[9/10](u142/verified.json)** | 37/40 | 10/10 | [Такт](u142/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u142.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u142.html?download=true) |
| [U194](u194/results.json) | U191 | Игрушки | 4 | **[7/10](u194/verified.json)** | 31/40 | 10/10 | [Такт](u194/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u194.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u194.html?download=true) |
| [U195](u195/results.json) | U191 | Игрушки | 0–3 | **[6/10](u195/verified.json)** | 15/17 | 10/10 | [Такт](u195/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u195.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u195.html?download=true) |
| [U196](u196/results.json) | U191 | Фрукты | 4 | **[6/10](u196/verified.json)** | 30/40 | 10/10 | [Такт](u196/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u196.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u196.html?download=true) |
| [U223](u223/results.json) | U205 | Инструменты | 4 | **[7/10](u223/verified.json)** | 34/40 | 10/10 | [Такт](u223/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u223.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u223.html?download=true) |
| [U224](u224/results.json) | U205 | Инструменты | 0–3 | **[8/10](u224/verified.json)** | 14/17 | 10/10 | [Такт](u224/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u224.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u224.html?download=true) |
| [U225](u225/results.json) | U205 | Фрукты | 4 | **[9/10](u225/verified.json)** | 37/40 | 10/10 | [Такт](u225/tick-54.md) · [Видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u225.mp4?download=true) · [Кадры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u225.html?download=true) |

[Как запустить и подключить свой набор](USAGE.md) · [Обучающие данные](DATA.md) · [Журнал гипотез, ограничений и расходов](LOG.md)

## Пять наборов в одной модели и изменение крепления

В [U207](u207/results.json) зарегистрировали фрукты, сказки, овощи, собак и игрушки. Один файл содержит 30 команд. Для каждого набора генератор один раз выбрал задание, положение основания в пределах ±3 мм по каждой оси, разворот в пределах ±0,7° и начальные углы с отклонением до 1,2°. Параметры установки сетям не передаются. [План](u207/plan.json) с seed `290849965850097093398873865292818681098`.

| Набор | Команда | На месте | Такты движения | STOP | Успех |
|---|---|---:|---:|---|---|
| Сказки | Собери колобка. | 0/4 | 5000 | нет | нет |
| Фрукты | Собери виноград. | 0/4 | 5000 | нет | нет |
| Собаки | Собери пуделя. | 3/4 | 4337 | да | нет |
| Овощи | Собери тыкву. | 0/4 | 5000 | нет | нет |
| Игрушки | Собери робота. | 0/4 | 5000 | нет | нет |

Результат **0/5**, расставлено 3/20, состав распознан в 5/5. [Перепроверены](u207/verified.json) все 24337 отправленных команд. Зачёт U207 использует исходный допуск 2 мм от выбранного места в системе координат сцены. Оценка с вычитанием общего сдвига в JSON служит только для разбора ошибок. Это отдельное испытание на изменённой установке. Испытания U194–U196 проводились со штатным креплением и новыми параметрами камер и света.

[Видео пяти попыток](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u207.mp4?download=true) · [Веса пяти наборов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u207.pt?download=true) · [Запись команд и наблюдений](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u207-traces.zip?download=true)

## Четыре комплекта в одном файле весов

В U146 к пакету U137 добавлены овощи и собаки. Вместе с фруктами и сказками доступно 24 команды. По [120 первым наблюдениям](results/u146-first.json) сеть выбрала правильный комплект 120 раз и верно оценила всю задачу 115 раз. При отсутствии подходящих частей все 24 решения верны.

В [24 физических захватах U147](results/u147-check.json) одна и та же пара сетей получила каждую команду по одному разу. Фрукты, сказки, овощи и собаки дали по шесть правильных первых захватов. Во всех пробах нужный предмет поднят выше 55 мм в контакте с обеими губками. Чужие кубики остались в допуске в 23 из 24 случаев. При запросе кукурузы чужая деталь сдвинулась на 2,385 мм. В [плане](results/u147-plan.json) зафиксирован seed `214287154236238837217300056554973421427`. Здесь проверены первые 220 тактов каждой команды. Наклейки каждого набора уменьшены до 128×128 для внутреннего хранения в симуляторе. Камеры те же, что в основной проверке.

В [U153](u153/results.json) проверяли частичные сборки до конца для всех 12 упорядоченных пар наборов. [Проверены](u153/verified.json) все 30033 отправленных команд. Успех 7/12, размещено 19/24 деталей, состав определён правильно в 11/12, чужие кубики в допуске в 8/12, самостоятельных остановок 10/12. По четыре опыта с одной, двумя и тремя подходящими частями дали 3, 1 и 3 успехов соответственно. [Seed](u153/plan.json) `15262137230132345826955288891147046841`. Это дополнительный тест совместного исполнения на знакомых комплектах.

[24 первых захвата](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u147.mp4?download=true) · [Все 12 смешанных раскладок](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u153.mp4?download=true)

## Как проходит управление

```text
Текст + верхний RGB + память  →  KitBrain
                                   ↓ цель и решение
Кистевой RGB + 6 углов + память →  MultiViewACT или ResponsiveACT
                                   ↓ 6 абсолютных команд в радианах
                              Пределы приводов → MuJoCo → новые RGB и углы
```

Мозг при первом наблюдении определяет состав и место квадратной сборки без метки на столе. На каждом такте сравнивает содержимое четырёх клеток с образцами и решает, когда пересмотреть цель. Два блока GRU учитывают историю. Цель остаётся в памяти, пока мозг не выбрал другую часть, повтор или остановку. Исполнитель использует свёртки, внимание, рекуррентный выбор выученных запросов движения и декодер шести суставных команд. Он обучен на демонстрациях и результатах физического моделирования. Набор действий специализирован. Операции внимания, чтения и записи памяти внутри сетей реализованы в PyTorch.

Код исполнения получает наблюдения, запускает сети, ограничивает выход допустимыми углами, передаёт команды и записывает журнал. При STOP приводам ничего не посылается. Колонки «Такт» содержат запись от исходных кадров до приводов с перечислением вызовов. Контрольная замена изображения кисти оценивает влияние пикселей при неизменных углах и памяти. Влияние меняется от такта к такту. Успешная подмена на одном такте не доказывает одинаковой чувствительности на всей траектории.

В [U106 на фруктах](u106/verified.json) выполнено 40 213 пар вызовов сетей, из них девять раз мозг ответил STOP. Пять суставов во всех 40 204 отправленных командах получили выход ACT без изменений. Только у захвата сработало ограничение диапазона на 17 643 тактах, максимальное изменение 0,00023804 рад. На [такте 54](u106/tick-54.md) замена снимка кисти первым кадром при неизменных углах и памяти изменила один из выходов на 0,00662965 рад. Все шесть исходных и фактических команд для каждого такта находятся в журнале NPZ.

Сеть ошиблась на яблоке. Перед повторным захватом в такте 4381 расстояния от центров клеток составляли 0,54, 0,36, 0,42 и 3,07 мм. Мозг выбрал четвёртую часть снова. Перехват сместил соседей, и к 5000 команд весь квадрат был за пределами допуска.

## Проверка и ограничения

[Генератор](../../pixel_layout.py) выбирает верхнюю грань из шести и поворот по всему кругу. Допустимая область ограничена видимостью, отсутствием пересечений и расстоянием центра кубика 96–280 мм от основания. [Разброс камер и света](../../training/closed_mount.py) применяется заново в каждом эпизоде. В основных сериях крепление основания и начальное состояние суставов фиксированы. В [отдельных шести парах U110](u110/summary.json) проверялся первый подъём с помощью U99. Для каждой пары выбраны сдвиг основания до ±3 мм по осям стола, поворот до ±0,7° и начальные углы с отклонением до ±1,2°. В пределах первых 220 тактов нужная деталь поднята выше 55 мм в 5/6 исходных и 6/6 изменённых сцен. [Контакт обеих губок](u110/contacts.json) в конце сохранялся в 4/6 и 6/6 соответственно. Такой малый тест первого подъёма не доказывает устойчивость всей сборки. Перенос на реальный стол остаётся открытым.

[Критерии проверки](../../library_trial.py) требуют правильных целей, совпадения доступных деталей, смещения каждой детали от её клетки не более 2 мм, поворота не более 5°, нужной грани сверху и опоры на стол. Рука должна уйти от кубиков. Чужие детали не должны подняться на 5 мм или более либо сместиться в итоге более чем на 2 мм. Приёмка требует самостоятельной остановки в пределах 5000 команд. Для разбора результата используются координаты симулятора, скрытые от обеих сетей.

Условия переноса — кубики 40 мм, одинаковая схема наклеек и заранее известная карточка. По одному виду сверху невозможно однозначно определить рисунок на скрытой стороне у двух внешне одинаковых кубиков. Система не осматривает все скрытые стороны для самостоятельного изучения новой расклейки. Сборка всегда 2×2 с нулевым целевым поворотом картинки. Словарь состоит из зарегистрированных команд, свободный язык и незнакомые названия не проверены. Оценка наличия деталей сохраняется на эпизод, и ошибка первого кадра может сохраниться до конца.

## Что произошло при внешнем сдвиге

В [парном опыте U17](u17/verified.json) на овощах кубик сдвинули на 100,26 мм и изменили его ориентацию после 934 команд. До вмешательства обе траектории совпали. На такте 3837 мозг вернулся к изменённой детали, робот собрал все четыре и остановился на 4721. В [другой версии U41](u41/verified.json) мозг сразу выбрал повтор, но к концу лимита были готовы три части. Это два отдельных опыта за пределами приёмки. Один успешный возврат не даёт оценки надёжности восстановления.

В [U101](u101/summary.json) проверяли реакцию на сдвиг на 19 мм до смыкания захвата. U78 застряла в трёх из четырёх случаев. С дополнительной памятью сопротивления U99 отвела кисть и вернула выбор мозгу во всех трёх. В четвёртом случае обе сети одинаково отреагировали на пустой захват. Все 3 760 кадров [сверены](results/u102-verify.log). В [контроле без сдвига](results/u103.log) за 820 тактов команды и решения совпали, рука подняла все четыре детали. Проверялся выход из блокировки. Дальнейшая сборка в U101 не проверялась.

Видео испытаний со сдвигом — [U17](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u17.mp4?download=true) · [U41](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u41.mp4?download=true) · [U101](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u101.mp4?download=true)

В [U127](u127/summary.json) после третьей команды убрали единственный подходящий кубик. Обе версии успели задеть посторонние предметы при первой попытке. Новая память U126 завершила попытки на такте 959, старая U120 дошла до лимита 1600. В U137 изменено распознавание состава первого кадра. Защита при внезапном исчезновении цели не подтверждена.

## Самостоятельная коррекция постановки

В [неполной серии U195](u195/results.json) в эпизоде 5 сеть нашла одну подходящую деталь мяча. На такте 884 она лежала правильной гранью с отклонением 2,21 мм от цели. Мозг выбрал ту же деталь повторно. В такте 2339 сеть остановилась, ошибка составила 0,61 мм, остальные три кубика остались на месте. Расстояния получены из записанной траектории после сборки и недоступны сетям. В [видео обеих камер](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u195-retry.mp4?download=true) показаны исходные шесть выходов ACT и команды после ограничения.

## Как U191 реагирует на заклинивание

В [U188](u188/summary.json) сравнили две версии ACT при одинаковом сдвиге детали на 19 мм на такте 66. Во время отвода прежняя сеть в трёх из четырёх случаев сдвигала кубик дальше 35 мм от его положения в начале отвода. После обучения на новых состояниях контакта максимальное смещение в этих четырёх случаях сократилось с 58,27 до 2,88 мм. Измерялся короткий отрезок выхода из контакта. В [предыдущем опыте U184](u184/summary.json) проверяли ещё один вариант отвода. [Видео U184](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u184.mp4?download=true) · [Видео U188](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u188.mp4?download=true).

## Случайные планы

В каждом плане сохранены seed, команды, хеши кода, весов, сцены и комплекта. Порядок заданий определяет evaluate.py. Прежние планы служат только для проверки журнала. Приёмка новой версии использует новый случайный план.

| Опыт | Seed | Отправлено команд | Самостоятельных STOP |
|---|---|---:|---:|
| [U15](u15/plan.json) | `272522991527231838312538396899656576985` | 37646 | 9 |
| [U16](u16/plan.json) | `339829993458263903906835583428706861809` | 16752 | 10 |
| [U22](u22/plan.json) | `173420125200018366802311334476885556591` | 44399 | 5 |
| [U23](u23/plan.json) | `251855549381341578893519848709545244996` | 19921 | 9 |
| [U24](u24/plan.json) | `285576953340413409228433903949444801665` | 42892 | 7 |
| [U45](u45/plan.json) | `305211699731523979658232764867464078348` | 41925 | 7 |
| [U46](u46/plan.json) | `212990137784275492105257891919373196899` | 17510 | 10 |
| [U61](u61/plan.json) | `213756472822401217516174795567382956876` | 43261 | 8 |
| [U62](u62/plan.json) | `240957808607008480414554793317179631568` | 15237 | 10 |
| [U81](u81/plan.json) | `233496914535259607277857969559558850287` | 43342 | 6 |
| [U82](u82/plan.json) | `333300959222757935786609391195207214842` | 22480 | 8 |
| [U104](u104/plan.json) | `270088324549024044412616320659013090703` | 41528 | 6 |
| [U105](u105/plan.json) | `271054066519690274458883095905396742542` | 15666 | 10 |
| [U106](u106/plan.json) | `201418177187514051533584554730369625250` | 40204 | 9 |
| [U140](u140/plan.json) | `260889545721733098772691749819734042375` | 39356 | 8 |
| [U141](u141/plan.json) | `267870270380791390746159273023396238625` | 20159 | 9 |
| [U142](u142/plan.json) | `238127280438752133617647317952622740042` | 38953 | 9 |
| [U194](u194/plan.json) | `321878573020401509291033458165219694805` | 44034 | 7 |
| [U195](u195/plan.json) | `207592403949536754140017726908761951549` | 21637 | 9 |
| [U196](u196/plan.json) | `191781007402772494124719127820023047019` | 45172 | 6 |
| [U223](u223/plan.json) | `307624147196281603053664986482307638477` | 42958 | 7 |
| [U224](u224/plan.json) | `174865644289697447767000396970450964021` | 23092 | 8 |
| [U225](u225/plan.json) | `239769906592263911132998346284370239058` | 40312 | 9 |
