# SO-101 · Сборка картинок из четырёх кубиков в MuJoCo

## Общая проверка на десяти разных коробках

В [испытании одной модели на десяти разных коробках](experiments/unseen/u352/results.json) U343 собрала **9/10** картинок. В допуске 36/40 деталей. Верно определён состав в 10/10. Самостоятельная остановка в 9/10. Порог 8/10 достигнут. [Скачать видео всех попыток](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-variety-u352/variety/SO101-u352.mp4?download=true) · [Кадры и команды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-variety-u352/variety/SO101-u352.html?download=true)

[Как запустить и проверить](experiments/unseen/VARIETY.md) · [Код с весами и примерами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-variety-u352/variety/SO101-unseen-variety-u352.zip?download=true) · [Подключение своих кубиков по снимкам](experiments/unseen/SCAN.md)

## Знакомство с коробкой по шести снимкам

[Как подключить свои кубики](experiments/unseen/SCAN.md). По шести снимкам каждого набора и исходным рисункам восстановлены 18/18 схем печати в MuJoCo. Верны все 432 наклейки, отклонены все 36 контрольных подмен. Веса U334 и U343 воспроизведены с точным совпадением. [Скачать отчёт с фотографиями](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-scans-u349/scans/SO101-registration.html?download=true).

## Общий каталог U343

Один файл весов обслуживает 14 наборов с 84 изображениями. Для посуды и островов заданы **две разные схемы наклеек**. При одном названии в двух наборах сеть выбирает по наблюдению сверху или останавливается. [На 20 столах](experiments/unseen/u344/results.json) верны состав и первое решение в 120/120 запросов. Это испытания отдельных навыков. Серии полных сборок опубликованы с указанием конкретных весов. [Запуск и подключение своего набора](experiments/unseen/MULTI.md)

## Кубики с разной схемой наклеек

[Регистрация и проверка U334](experiments/unseen/LAYOUT.md) поддерживает другой порядок сторон, повороты печати и смену четверти физического кубика от рисунка к рисунку. [Первые решения на одних и тех же кадрах](experiments/unseen/u335/results.json) стали точнее с 64/120 до 111/120.

В [десяти новых раскладках](experiments/unseen/u339/results.json) с изменённой оклейкой модель U334 собрала **9/10** картинок. В допуске 39/40 деталей. Верно определён состав в 10/10. Робот сам остановился в 10/10. Порог 8/10 достигнут. [Скачать видео всех попыток](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-layouts-u339/layouts/SO101-u339.mp4?download=true) · [Кадры и команды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-layouts-u339/layouts/SO101-u339.html?download=true)

## Собаки на контроллере с 14 наборами

В [десяти новых раскладках с собаками](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/u329/results.json) модель U318 выполнила **9/10 полных сборок**, поставила 39/40 деталей и правильно определила состав в 10/10. Сеть выдала STOP в 9/10. Приёмочный порог — восемь полных сборок. [Скачать видео всех десяти сцен](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/SO101-u329.mp4?download=true) · [Кадры и команды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/SO101-u329.html?download=true) · [Как проверить расчёты и запустить](experiments/unseen/DOGS.md)

[U318. Один контроллер для 84 картинок](experiments/unseen/BINDING.md) выбирает между одинаковыми названиями по изображению стола. На 96 первых наблюдениях 64/64 верных первых целей и 32/32 остановок, точный состав в 62/64 однозначных случаях. Это отдельная проверка распознавания до движения.

[Добавление новых комплектов и отказ от незнакомого названия, модель на 42 картинки](experiments/unseen/OPEN.md)

## Посуда и новые способы исправления ошибок

[Модель и команды](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/a5d6081) зафиксированы до генерации [шести новых рисунков](experiments/unseen/cards/kitchen.png). Сеть получает по одному образцу каждой грани до запуска. Мозг использует текст, верхнюю камеру и память. ACT получает цель, изображение кисти, шесть углов и свою память. При повторном запросе сеть может выбрать короткую коррекцию по изображению. Условия успешной сборки включают STOP и точность до 2 мм и 5°. Стол без разметки, место сборки выбирает сеть.

| Проверка в MuJoCo | Успех | Установлено | Правильный состав | Все попытки |
|---|---:|---:|---:|---|
| [Посуда](experiments/unseen/u285/verified.json) | **8/10** | 32/40 | 10/10 | [Скачать видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u285.mp4?download=true) |
| [От нуля до трёх подходящих кубиков](experiments/unseen/u286/verified.json) | **8/10** | 17/17 | 10/10 | [Скачать видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u286.mp4?download=true) |
| [Фрукты](experiments/unseen/u287/verified.json) | **10/10** | 40/40 | 10/10 | [Скачать видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u287.mp4?download=true) |

[Скачать исправление с двух камер](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u285-correction.mp4?download=true). В опыте 03 с кастрюлей сеть сама повторно выбрала правую верхнюю часть. Ошибка уменьшилась с 5,07 до 0,27 мм, у соседней части с 2,50 до 1,25 мм. На видео видны шесть выходов ACT и шесть команд приводам. [Проверка всех 4421 тактов](experiments/unseen/u326/u326.json).

[Установочная модель и код](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-unseen-kits-u285.zip?download=true) · [Запуск и свои кубики](experiments/unseen/USAGE.md) · [Управление на одном такте](experiments/unseen/u285/tick-54.md) · [Данные](experiments/unseen/DATA.md) · [Все серии и seed](experiments/unseen/REPORT.md)

[Отдельная версия для 36 команд](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u280.pt?download=true) на фруктах, сказках, овощах, собаках, игрушках и музыкальных инструментах выбрала правильный состав и первое действие в [180/180 сценах](experiments/unseen/u281/results.json). Это проверка первого такта. Оценка полного движения выше относится к модели с одним дополнительным комплектом посуды. Предполагаются кубики 40 мм с известной схемой сторон, зарегистрированное название и фиксированная ориентация картинки. Перенос в реальную сцену пока не подтверждён.

## Музыкальные инструменты и контроль на фруктах

Пакет U205 зафиксировали [до создания рисунков](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/acbcd950408b0477326d4d20f7c100979cdf6994). Из [листа](experiments/unseen/cards/music.png) и шести команд получили образцы 24 сторон. Новые раскладки в обучении не использовались.

| Проверка в MuJoCo | Успех | Установлено | Правильный состав | Все попытки |
|---|---:|---:|---:|---|
| [Шесть музыкальных инструментов](experiments/unseen/u223/verified.json) | **7/10** | 34/40 | 10/10 | [Скачать видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u223.mp4?download=true) |
| [От нуля до трёх подходящих кубиков](experiments/unseen/u224/verified.json) | **8/10** | 14/17 | 10/10 | [Скачать видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u224.mp4?download=true) |
| [Шесть фруктов](experiments/unseen/u225/verified.json) | **9/10** | 37/40 | 10/10 | [Скачать видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u225.mp4?download=true) |

[Скачать фрагмент с четырьмя повторами на двух камерах](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u223-retry.mp4?download=true). В U223/02 сеть с пятой попытки перенесла последнюю часть скрипки. В U223/06 лишние повторы нарушили положение уже собранного квадрата.

Во всех трёх сериях использованы одни веса U223. Для зачёта требуются самостоятельная остановка и точность до 2 мм и 5°. В неполных наборах дополнительно проверяется сохранность остальных кубиков. Приёмочный порог полной серии 8/10. Камеры и освещение меняются, положение основания в этих трёх сериях фиксировано. Схема сторон и ориентация целевого рисунка известны. Перенос на физический стол остаётся открытой задачей.

[Код и веса в ZIP](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-unseen-kits-u223.zip?download=true) · [Запуск и подключение набора](experiments/unseen/USAGE.md) · [Один такт](experiments/unseen/u223/tick-54.md) · [Обучающие данные](experiments/unseen/DATA.md) · [Все результаты с seed](experiments/unseen/REPORT.md)

## Перенос на игрушки и 30 команд в одной модели

После фиксации U191 создали [шесть новых рисунков](experiments/unseen/cards/toys.png) и зарегистрировали 24 грани без обучения. Три серии по десять новых раскладок выполнены с одними весами U194. [Полные сборки игрушек](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u194.mp4?download=true) дали **7/10**, [неполные комплекты](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u195.mp4?download=true) — **6/10**, [все шесть фруктов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u196.mp4?download=true) — **6/10**. Подтверждение включает остановку сети и физическое воспроизведение команд. Порог полной серии 8/10.

В [отдельном опыте U207](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u207.mp4?download=true) с подвижкой основания и новыми стартовыми углами одна модель работала с фруктами, сказками, овощами, собаками и игрушками. Получено **0/5**. По одному испытанию на комплект. Для произвольной незнакомой коробки нужны образцы граней и известная схема наклеек. Проверка проводилась в MuJoCo.

[Код и веса в ZIP](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-unseen-kits-u194.zip?download=true) · [Как запустить](experiments/unseen/USAGE.md) · [Один такт](experiments/unseen/u194/tick-54.md) · [Обучающие данные](experiments/unseen/DATA.md) · [Все результаты с seed](experiments/unseen/REPORT.md)

## Предыдущая проверка на фруктах с U106

**[Приёмка U106](experiments/unseen/u106/verified.json)** охватывает все шесть фруктов. На десяти новых раскладках робот сам собрал девять квадратов 2×2 и остановился. Состав верен в 10/10. В опыте с яблоком перехват ради исправления сдвига 3,07 мм разрушил квадрат. [План](experiments/unseen/u106/plan.json) с seed `201418177187514051533584554730369625250`. Все 40 204 отправленные команды повторно исполнены в физике.

[Видео десяти раскладок](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-fruits-u106/unseen/SO101-u106.mp4?download=true) · [Такт от двух RGB до приводов](experiments/unseen/u106/tick-54.md) · [Код с весами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-fruits-u106/unseen/SO101-unseen-fruits-u106.zip?download=true) · [Модели](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/tree/unseen-fruits-u106/unseen) · [Данные](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/unseen-fruits-u106/unseen)

## Одна модель с разными рисунками

С новым [островным набором](experiments/unseen/cards/islands.png) сеть получила [5/10 полных](experiments/unseen/u140/verified.json) и [8/10 частичных сборок](experiments/unseen/u141/verified.json). С теми же весами на [всех шести фруктах](experiments/unseen/u142/verified.json) получено **9/10**. В одном успешном эпизоде U140 во время повторного захвата рука подняла кубик примерно на 295 мм. На оборудовании этот режим не проверялся.

[Код, веса и установка](experiments/unseen/USAGE.md) · [Видео всех десяти фруктовых попыток](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u142.mp4?download=true) · [Один такт U142](experiments/unseen/u142/tick-54.md)

В дополнительном опыте [на четырёх комплектах](experiments/unseen/u153/verified.json) одна модель распознала состав в 11 из 12 случаев, правильно завершила 7 из 12 частичных сборок. [Видео всех двенадцати](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u153.mp4?download=true) включает фрукты, сказки, собак и овощи.

## Перенос на новые рисунки

В U106 фрукты знакомы сети. Один файл весов u104.pt на новых цветах дал [3/10 полных](experiments/unseen/u104/verified.json) и [8/10 частичных сборок](experiments/unseen/u105/verified.json). Файл подготовлен один раз до всех трёх серий. В [отдельной конфигурации с 24 названиями](experiments/unseen/results/u147-check.json) сеть подняла нужную деталь в 24/24 первых захватах. В одной пробе посторонний кубик сдвинулся на 2,385 мм. Первые захваты не входят в счёт сборки.

Ветка `feature/unseen-kits` проверяет перенос на новые иллюстрации для четырёх кубиков 40 мм. Мозг получает текст и верхний RGB, выбирает площадку, цель и момент остановки. ACT получает RGB кисти, углы и цель, выдаёт шесть команд. Набор подключается из 24 JPEG без нового обучения. Нужна известная расклейка сторон. Работа за реальным столом пока не проверялась.

[Результаты повторной проверки](experiments/unseen/REPORT.md) · [Инструкция для своего комплекта](experiments/unseen/USAGE.md) · [Состав данных](experiments/unseen/DATA.md) · [Журнал всех опытов](experiments/unseen/LOG.md)

У птиц [7/10 полных сборок](experiments/unseen/u45/verified.json) и [10/10 при наличии 0–3 подходящих кубиков](experiments/unseen/u46/verified.json). У морских животных [7/10 полных сборок](experiments/unseen/u61/verified.json) и [9/10 на неполных комплектах](experiments/unseen/u62/verified.json). Порог для новой печати составляет 8/10 полных сборок одной версией. Прежняя серия K62 ниже относится к знакомым рисункам.

---

# SO-101 · K62 · 8/10 полных сборок в MuJoCo

На десяти новых раскладках с четырьмя кубиками K62 собрала **пять из шести фруктов и три из четырёх собак**. 35/40 деталей в допуске. Вишня остановлена после ошибочной оценки состава, повторный захват при сборке пуделя не помог уложиться в лимит. Приёмку и повторный расчёт физики прошла одна фиксированная пара сетей.

[Отчёт и запуск](experiments/library/COMBINED.md) · [Все вызовы такта управления](experiments/library/results/k62-tick.json) · [Видео всех десяти раскладок](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/conditioned-grip-k62/combined/SO101-k64.mp4?download=true) · [Веса](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/tree/conditioned-grip-k62/combined) · [Данные](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/conditioned-grip-k62/combined)

Изображения в этой серии знакомы модели. [Проверка переноса на новые рисунки](experiments/library/REFERENCE.md) выполнена с отдельными весами по карточке. После подключения овощей без дообучения 187 из 200 верных первых решений, одна успешная частичная сборка из трёх задач с движением и правильный отказ при нуле. Универсальность на неизвестных кубиках и работа за реальным столом не подтверждены.

[Проверка после сдвига одного кубика](experiments/library/COMBINED.md#когда-повторная-попытка-мешает) вне приёмки. Сеть дважды восстановила обе нужные части, но пропустила момент остановки. К лимиту осталась одна из двух. [Экспериментальная K67](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/assembly-feedback-k67/experiments/library/FEEDBACK.md) в той же сцене остановилась на 2/2. Эта проверка посвящена исправлению одной ошибки. Новая версия не проходила серию из десяти полных сборок. [Скачать видеосравнение с контрольной сценой](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/assembly-feedback-k67/feedback/SO101-k68.mp4?download=true).

---

# K30 · Незнакомые рисунки на посторонних кубиках

Ветка `feature/unknown-distractors` добавляет проверку новых подмен. K30 верно определила состав в 20/20 физических сценах, выполнила 6/10 заданий с незнакомыми посторонними деталями и 7/10 полных сборок. [Отчёт, ошибки и воспроизведение](experiments/library/K30.md). Сборка неизвестных целевых рисунков в этой серии не проверялась.

---

# SO-101 · фрукты, сказки и неполные наборы

Ветка `feature/kit-aware-assembly` проверяет, сможет ли двухуровневая сеть собрать доступные части рисунка, если на столе есть чужие кубики. KitBrain выбирает цель по русской команде, верхнему RGB и памяти. KitACT получает цель, RGB с кисти, углы и память и выдаёт шесть команд. На столе нет разметки.

**K22 в MuJoCo** собрала **10/10 полных картинок** и выполнила **8/10 заданий с подменами**. В первой серии 40/40 деталей, во второй в допуске 19/21, все 19 чужих остались на месте. Состав и количество верны на всех 20 раскладках. Два неуспеха в неполных наборах связаны с превышением лимита и поворотом за допуск. Каждая серия включает все шесть сказок и четыре случайных фрукта.

Картинки и расположение сторон знакомы модели. В отдельной проверке K27 с незнакомыми узорами на чужих кубиках верны лишь 36 из 160 первых решений K22. Сборка незнакомого целевого рисунка и перенос на физическую руку пока не проверены. Изображения из пользовательского архива и веса с эталонами хранятся отдельно от публичного кода.

[Отчёт и разбор ошибок](experiments/library/REPORT.md) · [Архитектура и запуск](experiments/library/USAGE.md) · [Протокол и стоимость](experiments/library/README.md) · [Входы, выходы и порядок вызовов](experiments/library/results/k22-tick.json) · [Пилоты](experiments/library/pilots)

---

# SO-101 · выбор действий и сборка незнакомых рисунков

Ветка `feature/visual-puzzle-policy` ведёт два раздельных эксперимента.

* **Управление рукой V03.** Новый мозг хранит непрерывную историю действий. Две успешные отладочные сборки в MuJoCo из двух, вишня и яблоко. Сохранены шесть знакомых команд, кодирование цели, фруктовые образцы и ACT модели C37. [Скачать видео с двух камер](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/25a6340470b1e983791375fbd75f8e818554a2a6/visual/SO101-Visual-V03.mp4?download=true).
* **Перенос зрительного решения V09.** Новая сеть училась на четырёх фруктах. Для разработки использована груша. Виноград оставили для однократной проверки. Все четыре нужные грани видны сверху. На полном RGB-кадре сеть нашла все детали в 128/128 сценах, верно определила взаимное положение и поворот всех четырёх в 14/128. С готовыми фрагментами 39/256. Порог переноса не пройден. Эта сеть ещё не управляет рукой.

[Протокол, ограничения и запуск V03–V09](experiments/visual/README.md) · [Веса и записи](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/tree/25a6340470b1e983791375fbd75f8e818554a2a6/visual) · [Код и критерии до проверки](https://github.com/goodfellovv/so101-puzzle-brain-act/commit/635795508f808d5abc8fdfe4cfe4d1150056d0eb)

---

# Базовая модель C37 · приёмка C46

**8 полных сборок из 10** на независимой приёмке C46 в MuJoCo. В допуске 38 из 40 деталей. Испытана одна случайная серия с весами C37, десять новых раскладок и все шесть фруктов. Отдельная сцена содержит четыре кубика и одну неизменную команду. Сеть выбирает место сборки на неразмеченном столе. После сигнала STOP проверяется ещё 30 тактов покоя.

[Скачать видео всех десяти сцен](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/567ed77052c6e2a39277df84cf4fa5f6e5092344/closed/c46/SO101-C46.mp4?download=true) · [веса C37](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/c1517e46b391aeec7f68a1bf3b0f57d143f7df91/closed/focus.pt?download=true) · [учебный архив](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/b133fd5547a5e73d1f97b4f34163d851f8fa1eb1/closed/training-c37.zip?download=true) · [отчёт с кадрами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/567ed77052c6e2a39277df84cf4fa5f6e5092344/closed/c46/SO101-C46.html?download=true) · [исходные журналы](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/567ed77052c6e2a39277df84cf4fa5f6e5092344/closed/c46/SO101-C46.zip?download=true)

[Вызовы и физический счёт](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/feature/autonomous-vla/experiments/closed/c46/REPORT.md) · [код на момент приёмки](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/346467b114e46db6778ae0c43b23545bf6776ce7) · [журнал обучения](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/autonomous-vla/experiments/closed)

Seed `285107882183459188806670724624898231259`. Оценщик `evaluate.py`, распределение `floating-v1`. Приёмка проверяет ошибки центра до 2 мм, поворота до 5°, наклона до 3°, правильные грани, опору, отвод руки и самостоятельную остановку.

В последней сцене с виноградом мозг сам запросил повтор той же цели. Ошибка постановки снизилась с 3,127 до 1,035 мм. В двух незачтённых сборках сеть приняла неточную постановку за успешную. Одна деталь яблока отклонилась на 2,387 мм, одна деталь груши на 2,036 мм. В [протоколе](experiments/closed/README.md) сохранены все результаты, включая отклонённые эксперименты.

## Как принимаются решения

~~~text
Одна команда + RGB сверху ──► ComparisonBrain ◄── память верхних кадров
                                    │
                          решение, цель и центр
                                    ▼
       RGB кисти + 6 углов ──► SensorACT ◄── память наблюдений
                                    │
                           6 абсолютных углов
                                    ▼
                     пределы приводов → SO-101
                                    │
                           следующие два кадра
~~~

* **Мозг** выбирает деталь, грань, целевой поворот, клетку и место сборки. Он анализирует сходство с образцами рисунков в клетках и историю возвращения руки по верхним кадрам. Выходы включают продолжение, повтор, пропуск, смену цели и остановку.
* **ACT** извлекает зрительные признаки из свежего кадра, хранит два обзора сцены, оценивает захват и ориентацию детали. Выбор перехвата и способа постановки обучен на наградах за успешные исходы с учётом числа поворотов. Transformer обрабатывает обратную связь по суставам, рекуррентное внимание читает предсказанные группы команд. У модели C37 состояние чтения из 48 чисел. Входа времени нет.
* **Обвязка** читает датчики, приводит RGB к формату сети, вызывает модели, обрезает шесть выходов по диапазонам приводов, применяет их за исключением STOP и записывает журнал. [Цикл управления](neural_trial.py) проверяет совпадение входов и необработанного выхода с вызовами сетей. [Сами сети](brain_act/closed.py) не импортируют симулятор, планировщик, IK или эксперт. [Оценщик](floating_scene.py) читает реальные положения кубиков только для начисления баллов.

### Контрольная запись

На каждом из 40 207 тактов мозг выдал решение, а ACT предсказала шесть углов. В 10 случаях мозг подал STOP, остальные 40 197 выходов переданы приводам после ограничения диапазона. Ограничение изменило только выход захвата, максимум на 0,000291 рад. [Отчёт с шестью числами и всеми вызовами](experiments/closed/c46/REPORT.md) включает замену одного кистевого кадра в отдельном проверочном расчёте. В [видео](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/autonomous-vla-c46/closed/c46/SO101-C46.mp4?download=true) десять траекторий показаны одновременно с ускорением 4×.

## Область применимости

Это специализированная иерархическая политика. Есть шесть заданных русских команд. У каждого фрукта фиксирован рисунок, ориентация цели для всех шести равна нулю, поэтому отдельное поле поворота не управляет ACT. Набор типов действий задан архитектурой. Двигательные примеры получены в симуляции, в том числе из ранее обученной F47. Порядок деталей и решения о перехватах обучены по результатам действий. Геометрия установки и начальное состояние робота остаются близкими к учебным. Перенос или поворот основания и произвольная начальная поза в этот результат не входят. Сигнал о возврате руки помогает оценивать исход по серии кадров. Если рука зависнет до возврата, сеть может ждать до лимита. Экспериментальный наблюдатель C40 прерывал нормальные перехваты и исключён из принятой модели.

В обучении меняются наклон камер, их положение, яркость, оттенок и азимут света. Допуски при генерации кадров — до ±2 мм поперёк оптической оси сверху и ±0,6 мм на кисти, до ±1 и ±0,3 мм по глубине соответственно. Углы наклона до ±1,575° и ±2,625°, вращение до ±3,15°. Яркость в части обучения от 70 до 125%, направление света до ±40°. Изменения постоянны внутри каждой попытки. Стандартная проверка floating-v1 меняет наклон и свет. Сдвиг креплений проверен в отдельных отладочных эпизодах, включая [клубнику с C37](experiments/closed/dev/c42/09.json). Для реального SO-101 испытаний ещё не было.

## Запуск из свежего клона

Linux, Python 3.12, OSMesa и curl. Для роликов требуются FFmpeg и DejaVu Sans. Обычный запуск C37 не нуждается в обучающих весах F47.

~~~bash
git clone --branch autonomous-vla-c46 --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git
cd so101-puzzle-brain-act
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.closed_fetch --only focus
python -m pytest -q tests/test_closed.py -k 'interface or focus'
python -m training.closed_trial focus 9
~~~

Новая независимая серия сама получает случайный seed. Критерии для каждой детали — не более 2 мм от центра клетки, 5° ошибки поворота и 3° наклона, правильная грань и опора. Дополнительно необходимы отвод руки, сигнал STOP и сохранность после 30 тактов покоя. Лимит 5000 команд. В исходном evaluate.py порог статуса passed равен 7/10, для этой ветки требуется отдельно проверить число полных сборок ≥ 8.

~~~bash
python evaluate.py --distribution floating-v1 --factory brain_act.floating:load --checkpoint checkpoints/closed/focus.pt --out runs/closed --workers 2
~~~

Чтобы сверить скачанные журналы без новой случайной серии, распакуйте ZIP в `runs/c46-recorded` и выполните

~~~bash
python verify_neural.py runs/c46-recorded checkpoints/closed/focus.pt --output verification.json
python -m training.closed_video runs/c46-recorded SO101-C46.mp4
python floating_report.py runs/c46-recorded verification.json SO101-C46.html
~~~

Для дообучения C31 и C37 доступны [данные и схема](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/autonomous-vla-c46/closed). В отдельном учебном клоне выполните

~~~bash
python -m training.closed_fetch --training
python -m training.closed_risk
python -m training.closed_focus
~~~

Первая команда загружает также промежуточные версии. Две следующие перезаписывают локальные `reliable.pt` и `focus.pt` результатами обучения. Для повтора приёмки нужна зафиксированная версия `focus.pt` с SHA-256 `573861183046eabc4d9546cf693d563cfcd5412154858931849a8686bb30690f`.

<details>
<summary>Серии C17 и C26 до улучшения распознавания и перехвата</summary>

Первая независимая серия C17 с весами C14 дала **5/10**. Строгий аудит обнаружил четыре ошибки сообщения о пропуске в эпизоде 07. [Исходный результат](experiments/closed/c17/results.json) · [скачать видео всех попыток C17](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/254b19d8990203e14415c4d12377095697e16aa9/closed/c17/SO101-C17.mp4?download=true). В C21 обучены распознавание возврата по парным кадрам, повтор при потере захвата и согласование события со сменой цели.

**Независимая серия C26 с весами C21 — 7/10, 31/40 деталей.** Каждая из шести команд хотя бы раз привела к полной сборке. Пройден строгий повтор всех состояний и команд. В следующей версии C37 изменено обучение выбора перехвата и поиска нужной детали в частично собранном квадрате.

[Скачать видео всех десяти эпизодов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/209117cc8576003edeb84fd24c2d1bc39f78cd43/closed/c26/SO101-C26.mp4?download=true) · [скачать HTML с кадрами и вызовами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/209117cc8576003edeb84fd24c2d1bc39f78cd43/closed/c26/SO101-C26.html?download=true) · [скачать журналы](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/209117cc8576003edeb84fd24c2d1bc39f78cd43/closed/c26/SO101-C26.zip?download=true) · [отчёт об управлении](experiments/closed/c26/REPORT.md)

</details>

<details>
<summary>Предыдущие этапы U01–U19 и видео экспериментов с одним кубиком</summary>

[Журнал экспериментов, гипотезы и ограничения](experiments/autonomous/README.md) · [Скачать видео восьми захватов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/3be395f556b08ebd0202f74e5ab562684240f8a1/autonomous/SO101-U06-grasp.mp4?download=true) · [Веса](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/tree/3be395f556b08ebd0202f74e5ab562684240f8a1/autonomous) · [Учебные данные](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/d8dd0a5f6eebbd38105f5409617a167dcf7b0776/autonomous)

## Результат по первому кубику

[**Скачать сравнение двух стратегий с обеих камер**](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/2f83a1223f446cb9999d578414a1bcbb7d2084c3/autonomous/comparison/SO101-U17-U19.mp4?download=true) · [Видео успешной первой постановки](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/2f83a1223f446cb9999d578414a1bcbb7d2084c3/autonomous/comparison/SO101-U19-attempt.mp4?download=true) · [Массив команд и наблюдений](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/2f83a1223f446cb9999d578414a1bcbb7d2084c3/autonomous/comparison/u19.npy?download=true)

Команда «Собери клубнику.», одна отладочная сцена с seed 318583, одинаковые веса ACT. Обе попытки начинаются с четырьмя предметами на столе и заканчиваются после работы с первым предметом.

| Вариант мозга | Что произошло | Оценка первой детали |
| --- | --- | --- |
| [U17](experiments/autonomous/results/trace17.log) выбирает свободное место | Выбран кубик 2, ACT подняла кубик 3 и поставила его в клетку для кубика 2 | 0/1 |
| [U19](experiments/autonomous/results/trace19.log) учитывает и доступ к предмету | Выбран кубик 1, после трёх переворотов он поставлен в клетку 1. Ошибка 1,37 мм и 0,43°. Рука отведена | 1/1 |

Из чистого клона воспроизведены [первые 52 предсказания U19](experiments/autonomous/results/proof19.log) и все 1370 наблюдений в повторе физики. Успех на одном кубике не решает проблему путаницы соседних деталей и не даёт оценки полных сборок.

## Как работала U19

Одна попытка с одним кубиком на столе с четырьмя деталями. Верхняя камера и камера кисти выдают RGB 320 × 240. Раскладки без ленты с произвольной гранью и поворотом в зоне [pixel_layout](pixel_layout.py). Освещение и ракурсы меняются между эпизодами. Перенос основания, произвольные начальные углы и реальный робот в этих результатах не проверены.

~~~text
Команда и верхний RGB  →  OpeningBrain
                                  ↓
                 кубик, грань, поворот, клетка, центр сборки
                                  ↓
Кадр кисти и углы      →  OneCubeACT  →  шесть абсолютных углов
       ↑                                             ↓
       └────────────────── SO-101 в MuJoCo ─────────┘
~~~

* [Мозг](brain_act/autonomous.py) выбирает первый предмет и один из 33 центров по верхней камере. Обучение использует штрафы за пересечения с оставшимися предметами. По одной из шести знакомых команд сеть определяет нужную грань и клетку. Во всех заданиях требуемый поворот равен нулю, исполнитель пока не использует это поле.
* ACT по актуальному кадру кисти, измеренным углам, цели и памяти предсказывает опорные позы, продвижение движения, вариант перехвата и намерение поставить кубик. Порядок и число перехватов выбирает обученная по награде Q-сеть внутри ACT. Последний обученный слой общий и выдаёт шесть команд. Номер такта и длительности движений в политику не поступают.
* Внешний [цикл](training/auto_attempt.py) получает кадры и углы, вызывает модель, регистрирует результат, ограничивает команды пределами приводов и передаёт их в MuJoCo. Он завершает проверку по сигналу модели либо по лимиту испытания. Оценщик доступа к управлению не имеет. Наблюдения из симулятора о положении деталей нужны при подготовке учебных сцен и проверке результата. [Пример такта с заменой RGB](experiments/autonomous/results/audit.log).

**Остались заданные ограничения.** Архитектура начинает с захвата. Память удерживает первую цель на время попытки. Внутренние последовательности опорных поз обучены по демонстрациям. Возможны три вида перехвата и три способа отпускания. Сеть может застрять. Пока нет обученной оценки результата всей сборки по истории верхних кадров, самостоятельного перехода к следующим кубикам, повторов и пропуска после неудач. Общая языковая модель здесь не используется.

## Измерения на отладочных сценах

| Проверка | Результат | Условия |
| --- | --- | --- |
| [Захват U06](experiments/autonomous/results/u06.log) | 8/8 | Заданный предмет, удержание после подъёма на 40 мм, seed 318580 |
| [Задержка U06](experiments/autonomous/results/u06delay.log) | 4/4 | Те же первые четыре раскладки при потере 15 команд |
| [Одиночный перехват U10](experiments/autonomous/results/u10.log) | 8/8 | После захватов U06, проверены поворот и контакт двух губок |
| [Стратегия U07](experiments/autonomous/results/u07.log) | 384/384 | Конечная учебная модель поворотов, без физики |
| [Первое решение U12](experiments/autonomous/results/u12.log) | 64/64 верных целей, 63/64 свободных мест | Только верхний кадр и текст, без движения, seed 318582 |
| [Цепочка U15](experiments/autonomous/results/u15.log) | 3/4 | От захвата до верной ориентации перед постановкой, seed 318581 |
| [Совместный выбор U19](experiments/autonomous/results/u19open.log) | 62/64 против 57/64 у U12 | И зазор для захвата, и свободное место по геометрическому критерию, seed 318582 |
| [Отдельная постановка U16](experiments/autonomous/results/u16.log) | 4/7 | Без соседних кубиков, допуск 2 мм и 5°, остановка при третьей ошибке |

В таблице разные эксперименты. Их оценки нельзя перемножать или считать результатом полной сборки. Обучение перенесло зрительные слои F47 и использовало демонстрации движений. При исполнении не загружаются траектории и не вызывается контроллер F47. Обучение и тесты в этой серии выполнены на локальном CPU, аренда $0.

## Воспроизведение U19

Linux, Python 3.12, OSMesa и curl. Для записи видео установите FFmpeg с libx264, для сравнения также нужны drawtext и шрифты DejaVu Sans. Веса скачиваются с закреплённой ревизии и проверяются по SHA-256. Установка в каталог с отличающимися файлами прервётся без перезаписи.

~~~bash
git clone --branch feature/autonomous-vla --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git
cd so101-puzzle-brain-act
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.auto_fetch
python -m training.auto_attempt u16 --record
python -m training.auto_attempt u16 --opening u19 --record
python -m training.auto_compare
~~~

Две попытки используют одну и ту же раскладку. В папке `outputs/autonomous` сохраняются два ролика с обеих камер при двукратном ускорении, их сравнение `SO101-U17-U19.mp4` и журналы `u17.npy`, `u19.npy`. Для каждой строки столбцы 0–5 содержат наблюдение суставов, 6–11 выход модели, 12–31 цель, 32–37 решение о перевороте или постановке, 38–43 память отпускания и последний столбец сигнал окончания. На последнем наблюдении с сигналом завершения новая команда в руку не отправляется.

Для проверки с учебными данными и весами источника выполните следующие команды в том же окружении. [Полный порядок переобучения](experiments/autonomous/README.md) вынесен в журнал. Финальная приёмка через [evaluate.py](evaluate.py) требует политики, способной выполнить все четыре постановки. Здесь она не запускалась.

~~~bash
python -m training.auto_fetch --training
python -m pytest -q tests/test_autonomous.py tests/test_floating.py
python -m training.auto_test u06 --seed 318580 --count 1
python -m training.auto_audit
python -m training.auto_opening
~~~

</details>
