# Данные SO-101 для сборки рисунков

Используются четыре кубика 40 мм с наклейками на шести сторонах. В симуляции меняются положения на столе, верхние грани и повороты, освещение и калибровка камер. У стола нет разметки места сборки. Обучение и приёмку разделяют по эпизодам и по рисункам.

## Обучающие архивы

| Архив | Содержимое | Назначение |
|---|---|---|
| SO101-print-training.zip | 26 пакетов по 192 кадра кисти и по 24 образца процедурных рисунков, два массива измерений постановки | Сопоставление граней в захвате и оценка риска перехвата |
| SO101-visual-training.zip | Признаки внимания цветовых и текстурных каналов, разметка комплектности, параметры U13 и U18, результаты постановок | Определение состава и оценка положения деталей |
| SO101-skill-training.zip | Признаки серий перехватов и результаты физического моделирования | Обучение выбора площадки и проверка точности удержания |
| SO101-focus-training.zip | Признаки свёрток кисти, запросы внимания, оценки и учебные цели | Уточнение наведения на свободную деталь |
| SO101-boundary-training.zip | Соседние свёрточные признаки на краю рабочей зоны и метки, контрольные выходы и признаки проверки постановки | Дообучение U55, сборка U58, диагностика STOP |
| SO101-quadrants-training.zip | Признаки 12 процедурных коллекций с целыми и смещёнными частями | Обучение U69 и калибровка проверки U73 |
| SO101-resistance-training.zip | Цели и показания энкодеров в штатных и нарушенных захватах U94, U97 и в демонстрациях | Обучение обратной связи U96 и U98 |
| SO101-comparison-training.zip | Сравнения фрагментов в сценах с частично собранным квадратом, метки дальности и поворота на независимых процедурных наборах | Обучение и проверка выбора детали U109 в ACT |
| SO101-correction-guard-training.zip | Цели декодера, признаки изображений, данные суставов и метки присутствия | Воспроизведение семи файлов до U272 |
| SO101-pool-training.zip | Отклики двух вариантов внимания и эталонный состав сцен | Обучение U200 и сборка пакета U205 |
| SO101-extension-training.zip | Отклики внимания на новых сценах, записи контактов при захвате и ключи демонстраций | Обучение выхода отвода ACT и воспроизведение U191 |
| SO101-fragments-training.zip | Сигналы внимания, оценки U20 и метки присутствия четырёх частей, отдельные группы U72, U74, U91, U125 и U136 | Обучение соответствия фрагментов U132 и составление U137 |

Для повтора от U22 используйте Python 3.12 и чистый клон с установленным requirements-neural.txt. Поместите u22.pt и u22-package.pt в checkpoints/unseen. Скачайте архивы visual, skill, focus, boundary, quadrants, resistance, comparison и fragments в папку downloads. Установщик сверит SHA-256 и сохранит исходный README. Архив print нужен для более ранних опытов с перехватами. При несовпадении содержимого локальных файлов установка остановится.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.unseen_dataset downloads --sets visual skill focus boundary quadrants resistance comparison fragments
sha256sum --check unseen-skills.sha256
sha256sum --check unseen-focus.sha256
sha256sum --check unseen-boundary.sha256
sha256sum --check unseen-quadrants.sha256
sha256sum --check unseen-resistance.sha256
sha256sum --check unseen-comparison.sha256
sha256sum --check unseen-fragments.sha256
python -m training.unseen_destination
python -m training.unseen_overlap
python -m training.unseen_persistence
python -m training.unseen_ensemble
python -m training.unseen_integrate --package-only
python -m training.unseen_variants
python -m training.unseen_margin train
python -m training.unseen_margin_package --package-only
python -m training.unseen_quadrants
python -m training.unseen_calibrate
python -m training.unseen_calibrated_package --package-only
python -m training.unseen_stall_memory
python -m training.unseen_disengage --fit-only
python -m training.unseen_responsive --package-only
python -m training.unseen_compare
python -m training.unseen_cached_comparison
python -m training.unseen_reselect --package-only
python -m training.unseen_chance
python -m training.unseen_joint_policy --package-only
python -m training.unseen_fragment
python -m training.unseen_set_check replay
python -m training.unseen_set_check check
python -m training.unseen_combined --layers fragment --package-only
```

Контрольные суммы сборки U43 и U44 приведены в experiments/unseen/results/learning-variants.log. Для U55 и U58 используйте experiments/unseen/results/learning-boundary.log. Побайтовое совпадение U69, U73 и U78 проверено в [журнале повторного обучения](results/learning-reproduce78.log). В приёмках U45 и U61 эта версия проверки постановки не использовалась. Файлы с dev в названии служат для контроля. Учебные истории действий мозга U38 генерируются в training.unseen_persistence. Архивы позволяют повторить дообучение от опубликованных весов. Для повторения всего проекта с нуля потребуются более ранние демонстрации и оригиналы иллюстраций. Исходные ZIP владельца со сказками и собаками сюда не включены. В моделях сохраняются производные зрительные представления.

[Повтор обучения U96, U98 и сборки пакета U99](results/learning-reproduce99.log) дал побайтно одинаковые файлы в отдельном каталоге. Базовые зрительные представления и моторные навыки взяты из U22. Эти архивы позволяют повторить дообучение от U22. Исходные частные комплекты сказок и собак в них не входят.

[Проверка U109 и U120](results/u124.log) воспроизвела оба файла из U99 и архива comparison. Новая сеть сравнивает признаки исходного внимания с четырьмя наиболее выраженными альтернативами на кадре кисти. Метки расстояния и поворота доступны только при обучении и измерении ошибки.

[В проверке U130](results/u130.log) отдельно повторено обучение памяти решений U116 по синтетическим историям из training.unseen_chance. При объединении с U120 контрольные суммы U116 и U126 совпали. При исчезновении цели одна только память повторов не защитила от контакта с чужой деталью в [U127](u127/summary.json).

[В проверке U139](results/u139.log) из U126 и двух архивов fragments и visual повторены обучение U132, проверки U91 и U136 и объединение U137. Получены в точности те же веса. При обучении используется вероятность множества деталей по всем согласованным перестановкам. Во время движения модель выдаёт оценки наличия деталей напрямую.

## Воспроизведение U191 из U137

Из [архива расширения](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-extension-training.zip?download=true) восстанавливаются зафиксированные данные для обучения изменённых слоёв. Исходные кадры для расчёта всех активаций с нуля в нём отсутствуют. Для повтора в чистом клоне с установленными зависимостями скачайте в checkpoints/unseen файлы [u137-package.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u137-package.pt?download=true) и [u146.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u146.pt?download=true). Из корня проекта запустите следующие команды.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m zipfile -e downloads/SO101-extension-training.zip .
sha256sum --check unseen-extension.sha256
python -m training.unseen_extension_data --reproduce
sha256sum --check unseen-extension-models.sha256
```

## Воспроизведение U205 из U191

В [архиве U205](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u223/unseen/SO101-pool-training.zip?download=true) есть признаки обучения на 600 сценах и данные независимой проверки. Параметры ACT сохраняются. Скачайте в checkpoints/unseen следующие файлы модели — [u22.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u22.pt?download=true), [u58-package.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u58-package.pt?download=true), [u132.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u132.pt?download=true), [u191-package.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u191-package.pt?download=true). Из корня чистой копии с установленными зависимостями выполните команды ниже.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m zipfile -e downloads/SO101-pool-training.zip .
sha256sum --check unseen-pool.sha256
python -m training.unseen_pooled_data --reproduce
sha256sum --check unseen-pool-models.sha256
```

[Проверка U206](results/u206.log) подтверждает побайтовое совпадение двух файлов.

## Воспроизведение U272 и U277 из U205

Из чистой копии распакуйте [обновление тренировочных данных](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-correction-guard-training.zip?download=true) и положите [u205-package.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u205-package.pt?download=true) в checkpoints/unseen. Воспроизведение ожидает отсутствие производных весов. Для повторного обучения используйте пустой каталог вывода.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m zipfile -e downloads/SO101-correction-guard-training.zip .
sha256sum --check unseen-correction.sha256
python -m training.unseen_corrective_data --reproduce
sha256sum --check unseen-correction-models.sha256
python -m training.unseen_byte_attention train
python -m training.unseen_joint_package build
echo "0bbfdde95e4ce2ced966f3a8d387efb06b69c1a45eb9216817e7b34cf2438515  checkpoints/unseen/u277-package.pt" | sha256sum --check
```

[U273](results/u273.log) проверяет все семь файлов, включая U272. [U283](results/u283.log) проверяет обучение языка на синтетических словах и воспроизводимость общего пакета. Для рабочего запуска достаточно готовых весов.

## Проверочные данные

В архиве SO101-uNN-traces.zip для каждой серии evaluate.py лежат все десять записей NPZ и соответствующие JSON, план с исходным seed, контрольные суммы, журнал вызовов, повторный расчёт физики и карточка подключения комплекта. При проверке фруктов используется тот же контроллер с зарегистрированным дополнительным набором. Строки с нулём доступных деталей оцениваются по правильному отказу от движения.

В NPZ поле raw хранит шесть выходов сети, action — фактически переданные команды, sha256 — хеши обоих исходных RGB по тактам. Кадры в ключевых точках сохраняются в массивах top и wrist с номером такта в имени. На STOP выходы вычислены, команда не отправляется. Поле qpos и вычисленные после симуляции ошибки предназначены для оценки и воспроизведения.

В дополнительной проверке захватов SO101-u147-traces.zip лежат 24 журнала первых 220 тактов, план и результат физического повтора. В массивах obs хранятся входные углы, шесть выходов ACT, шесть команд после ограничения, код решения и вектор цели. Поле hashes содержит хеши двух исходных RGB. Первая оценка состава записана в initial. Пользовательские исходники сказок и собак в архивы не включены.

Архивы с окончанием -pair.zip содержат испытания с внешним возмущением. В U17 и U41 сдвигали одну поставленную деталь. В U101 сохранены четыре пары захватов со сдвигом на 19 мм при подходе кисти. U101 проверяет отвод руки после застревания. Случайные приёмочные раскладки в этом опыте не использованы. Все записи с окончанием -traces.zip и -pair.zip хранятся отдельно от обучения. Повторный запуск тех же записей служит только для проверки журнала. Для новой приёмки evaluate.py создаёт свежий план.

### Острова и смешанные комплекты

Один файл u140.pt общий для [островов](u140/verified.json), [частичных сборок](u141/verified.json) и [фруктов](u142/verified.json). Архивы SO101-u140-traces.zip, SO101-u141-traces.zip и SO101-u142-traces.zip содержат все 30 записей, включая попытки с превышением лимита и неверными ответами. Первый кадр из каждой записи можно подать через `python -m training.unseen_smoke` по [инструкции](USAGE.md). В каждой серии данные проверены повтором динамики. Перезапуск `evaluate.py` создаёт собственное случайное задание.

В SO101-u153-traces.zip записаны 12 эпизодов с частичными наборами и двумя зарегистрированными комплектами одновременно на столе. Их [общий план](u153/plan.json) отличается от стандартной приёмки. Веса u146.pt содержат четыре комплекта. В эти 12 заданий не входят полные сборки. Обучение и приёмку следует держать раздельно.

### Игрушки и подвижка основания

[U194](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u194-traces.zip?download=true), [U195](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u195-traces.zip?download=true) и [U196](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u196-traces.zip?download=true) выполнены с одним файлом u194.pt. Шесть изображений и метаданные содержатся в cards/toys.png и cards/toys.json. В каждой серии по десять записей. Новая регистрация использует 24 изображения граней. Для подключения этих сторон обучение не запускалось.

[U207](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u207-traces.zip?download=true) содержит пять трасс на едином u207.pt при разных положениях крепления и начальных углах. [U184](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u184-paired.zip?download=true) и [U188](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u188-paired.zip?download=true) содержат парные сравнения действий после внешнего сдвига. Все архивы с записями предназначены только для проверки.

### Музыкальные инструменты

На тех же весах u223.pt выполнены [полная серия](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u223/unseen/SO101-u223-traces.zip?download=true), [проверка неполных наборов](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u223/unseen/SO101-u224-traces.zip?download=true) и [фруктовый контроль](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u223/unseen/SO101-u225-traces.zip?download=true). В каждом архиве есть по десять траекторий, параметры сцен, команды и данные сверки. Новый лист хранится в [cards/music.png](cards/music.png). При разрезании поровну у границы рядов местами остаётся узкая полоса фона соседнего изображения. Для всех проверок используется первый лист без ретуши. Установка по [шести командам](cards/music.json) и 24 образцам выполняется без настройки весов на новых раскладках.

### Кухонный набор

Полные трассы — [посуда](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-u285-traces.zip?download=true), [частичные задачи](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-u286-traces.zip?download=true), [фрукты](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-u287-traces.zip?download=true). Новые условия зафиксированы [до создания листа](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/a5d6081). При установке использованы [24 части](cards/kitchen.png) и [названия](cards/kitchen.json). Отдельно доступны [U256](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-u256-traces.zip?download=true) с искусственным перемещением и [U284](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-u284-traces.zip?download=true) с повтором эпизода 06 из U223. В зачёт эти повторы не включены.
