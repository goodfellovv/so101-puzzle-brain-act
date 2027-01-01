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

## Проверочные данные

В каждом SO101-uNN-traces.zip лежат все десять записей NPZ и соответствующие JSON, план с исходным seed, контрольные суммы, журнал вызовов, повторный расчёт физики и карточка подключения комплекта. При проверке фруктов используется тот же контроллер с зарегистрированным дополнительным набором. Строки с нулём доступных деталей оцениваются по правильному отказу от движения.

В NPZ поле raw хранит шесть выходов сети, action — фактически переданные команды, sha256 — хеши обоих исходных RGB по тактам. Кадры в ключевых точках сохраняются в массивах top и wrist с номером такта в имени. На STOP выходы вычислены, команда не отправляется. Поле qpos и вычисленные после симуляции ошибки предназначены для оценки и воспроизведения.

Архивы с окончанием -pair.zip содержат испытания с внешним возмущением. В U17 и U41 сдвигали одну поставленную деталь. В U101 сохранены четыре пары захватов со сдвигом на 19 мм при подходе кисти. U101 проверяет отвод руки после застревания. Случайные приёмочные раскладки в этом опыте не использованы. Все записи с окончанием -traces.zip и -pair.zip хранятся отдельно от обучения. Повторный запуск тех же записей служит только для проверки журнала. Для новой приёмки evaluate.py создаёт свежий план.
