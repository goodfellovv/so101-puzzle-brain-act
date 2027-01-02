# Как подключить собственный набор

Проверяем перенос между разными рисунками четырёх одинаковых 40-миллиметровых кубиков. Участник опыта приносит карточку набора, затем даёт одну команду. Карта стола, исходные положения кубиков, верхние грани и повороты в карточку не входят.

## Релиз unseen-kits-u285

[Скачать исправление с двух камер](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u285-correction.mp4?download=true). В опыте 03 с кастрюлей сеть сама повторно выбрала правую верхнюю часть. Ошибка уменьшилась с 5,07 до 0,27 мм, у соседней части с 2,50 до 1,25 мм. На видео видны шесть выходов ACT и шесть команд приводам. [Проверка всех 4421 тактов](u326/u326.json).

[Скачать код и веса одним ZIP](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-unseen-kits-u285.zip?download=true) · [Базовая модель](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u277-package.pt?download=true) · [С установленным набором](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u285.pt?download=true) · [Результаты](REPORT.md)

| Задание | Успех | Поставлено | Состав | Остановка | Повтор |
|---|---:|---:|---:|---:|---|
| [Посуда](u285/results.json) | 8/10 | 32/40 | 10/10 | 8/10 | [U285](u285/verified.json) |
| [Неполные наборы](u286/results.json) | 8/10 | 17/17 | 10/10 | 10/10 | [U286](u286/verified.json) |
| [Фрукты](u287/results.json) | 10/10 | 40/40 | 10/10 | 10/10 | [U287](u287/verified.json) |

Видеозаписи всех десяти попыток в каждой серии — [Посуда](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u285.mp4?download=true) · [Неполные наборы](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u286.mp4?download=true) · [Фрукты](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/SO101-u287.mp4?download=true).

Клонируйте [тег на GitHub](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-kits-u285) либо распакуйте ZIP и перейдите в его корень. Нужны Linux, Python 3.12 и OSMesa. Для скачанного ZIP пропустите команды клонирования и оба скачивания файлов из раздела моделей.

```bash
git clone --branch unseen-kits-u285 --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git so101-u285
cd so101-u285
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p data/unseen checkpoints/unseen downloads
package=checkpoints/unseen/u277-package.pt
weights=checkpoints/unseen/u285.pt
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u277-package.pt -o "$package"
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u285.pt -o "$weights"
echo "0bbfdde95e4ce2ced966f3a8d387efb06b69c1a45eb9216817e7b34cf2438515  $package" | sha256sum --check
echo "aea246ae70a444660126d6d9f1469cc75b0ee7815a8a667a37f0f94dac15bcb5  $weights" | sha256sum --check
kit=(data/unseen/kitchen.zip experiments/unseen/cards/kitchen.json)
test -s "${kit[0]}" || python -m training.unseen_card "${kit[1]}" "${kit[0]}"
curl --fail --location --retry 3 https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u285/unseen/SO101-u285-traces.zip -o downloads/u285.zip
python -m training.unseen_smoke downloads/u285.zip "$weights" u285
```

Команда проверки десять раз подаёт на вход сохранённые первые кадры. Она сопоставляет с записью состав набора, выбор цели, место сборки и шесть команд ACT. Для новых случайных раскладок выполните следующие команды в той же среде.

```bash
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u285 --workers 2
python evaluate.py --distribution unseen-partial-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u286 --workers 2
python evaluate.py --distribution reference-fruits-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u287 --workers 2

```

Для своей карточки укажите другие ZIP и JSON. Установщик извлекает зрительные признаки, добавляет текстовые ключи и записывает отдельный файл модели. Существующий файл он не перезаписывает.

```bash
kit=(data/unseen/custom.zip data/unseen/custom.json)
weights=checkpoints/unseen/custom.pt
python unseen_setup.py --package "$package" --kit "${kit[@]}" --output "$weights"
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/custom --workers 2
```

### Что изменилось в U277

Модель читает команду через обученные локальные признаки байтов. Краткие положительные просьбы должны содержать зарегистрированное название в той же падежной форме. Длина входа до 96 байт UTF-8. Отрицания, синонимы и неизвестные имена не проверены. Модель может выбрать другую инструкцию из памяти.

У ACT появился дополнительный обученный выход для небольшого смещения уже ориентированной детали около цели. Выбор зависит от двух снимков кисти и зрительного соответствия картинки. Сеть учитывает изменения измеренных углов при выборе следующей команды. Эта версия сохраняет специальное устройство внимания, памяти и декодирования движений для кубиков. Способ сборки произвольного объекта из одной фразы она не выводит.

[Модель для 36 названий](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u285/unseen/u280.pt?download=true) содержит фрукты, сказки, овощи, собак, игрушки и музыкальные инструменты. Это отдельная конфигурация без кухонного комплекта. В [проверке U281](u281/results.json) измеряется первое решение без продолжения движения. Карточка каждого нового набора нужна до запуска. Поддерживаются четыре кубика 40 мм с принятой схемой наклейки, фиксированной нумерацией четвертей и одинаковой ориентацией готовых картинок. На реальном SO-101 результаты не подтверждены.

## Предыдущий релиз unseen-kits-u223

[Скачать код и веса одним ZIP](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-unseen-kits-u223.zip?download=true) · [Базовая модель](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u205-package.pt?download=true) · [С установленным набором](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u223.pt?download=true) · [Результаты](REPORT.md)

| Задание | Успех | Поставлено | Состав | Остановка | Повтор |
|---|---:|---:|---:|---:|---|
| [Инструменты](u223/results.json) | 7/10 | 34/40 | 10/10 | 7/10 | [U223](u223/verified.json) |
| [Неполные наборы](u224/results.json) | 8/10 | 14/17 | 10/10 | 8/10 | [U224](u224/verified.json) |
| [Фрукты](u225/results.json) | 9/10 | 37/40 | 10/10 | 9/10 | [U225](u225/verified.json) |

Видеозаписи всех десяти попыток в каждой серии — [Инструменты](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u223.mp4?download=true) · [Неполные наборы](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u224.mp4?download=true) · [Фрукты](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u225.mp4?download=true).

Клонируйте [тег на GitHub](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-kits-u223) либо распакуйте ZIP и перейдите в его корень. Нужны Linux, Python 3.12 и OSMesa. Для скачанного ZIP пропустите команды клонирования и оба скачивания файлов из раздела моделей.

```bash
git clone --branch unseen-kits-u223 --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git so101-u223
cd so101-u223
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p data/unseen checkpoints/unseen downloads
package=checkpoints/unseen/u205-package.pt
weights=checkpoints/unseen/u223.pt
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u205-package.pt -o "$package"
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/u223.pt -o "$weights"
echo "f125e4ca35bd17007757a361e813d9de6e32b2678d8e1dc30ca0f357222aee6c  $package" | sha256sum --check
echo "68d0a41ccf83efb799a88a0d419a19970b5812538579cb052e10709b1d48b77f  $weights" | sha256sum --check
kit=(data/unseen/music.zip experiments/unseen/cards/music.json)
test -s "${kit[0]}" || python -m training.unseen_card "${kit[1]}" "${kit[0]}"
curl --fail --location --retry 3 https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u223/unseen/SO101-u223-traces.zip -o downloads/u223.zip
python -m training.unseen_smoke downloads/u223.zip "$weights" u223
```

Команда проверки десять раз подаёт на вход сохранённые первые кадры. Она сопоставляет с записью состав набора, выбор цели, место сборки и шесть команд ACT. Для новых случайных раскладок выполните следующие команды в той же среде.

```bash
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u223 --workers 2
python evaluate.py --distribution unseen-partial-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u224 --workers 2
python evaluate.py --distribution reference-fruits-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u225 --workers 2

```

Для своей карточки укажите другие ZIP и JSON. Установщик извлекает зрительные признаки, добавляет текстовые ключи и записывает отдельный файл модели. Существующий файл он не перезаписывает.

```bash
kit=(data/unseen/custom.zip data/unseen/custom.json)
weights=checkpoints/unseen/custom.pt
python unseen_setup.py --package "$package" --kit "${kit[@]}" --output "$weights"
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/custom --workers 2
```

### Что изменилось в U205

Обученный механизм внимания объединяет признаки нескольких фрагментов изображения для оценки количества и состава кубиков. В [независимой выборке](results/u201.log) из 600 сцен ошибок стало 12 вместо 28. Проверка [выбора цели](results/u202.log) охватывает 3000 последовательностей наблюдений. Веса ACT в U205 совпадают с U191. Регистрация иллюстраций не меняет механизм движения.

[Повторный захват в двух камерах](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u223/unseen/SO101-u223-retry.mp4?download=true). В эпизоде U223/02 после установки трёх деталей скрипки сеть четыре раза повторила запрос на оставшуюся деталь. Состояние захвата видно на кадрах кисти. Под видео показаны исходные шесть выходов сети и фактически отправленные команды.

## Предыдущий релиз unseen-kits-u194

[Скачать код и веса одним ZIP](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-unseen-kits-u194.zip?download=true) · [Базовая модель](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u191-package.pt?download=true) · [С установленным набором](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u194.pt?download=true) · [Результаты](REPORT.md)

| Задание | Успех | Поставлено | Состав | Остановка | Повтор |
|---|---:|---:|---:|---:|---|
| [Игрушки](u194/results.json) | 7/10 | 31/40 | 10/10 | 7/10 | [U194](u194/verified.json) |
| [Неполные наборы](u195/results.json) | 6/10 | 15/17 | 10/10 | 9/10 | [U195](u195/verified.json) |
| [Фрукты](u196/results.json) | 6/10 | 30/40 | 10/10 | 6/10 | [U196](u196/verified.json) |

Видеозаписи всех десяти попыток в каждой серии — [Игрушки](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u194.mp4?download=true) · [Неполные наборы](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u195.mp4?download=true) · [Фрукты](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u196.mp4?download=true).

Клонируйте [тег на GitHub](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-kits-u194) либо распакуйте ZIP и перейдите в его корень. Нужны Linux, Python 3.12 и OSMesa. Для скачанного ZIP пропустите команды клонирования и оба скачивания файлов из раздела моделей.

```bash
git clone --branch unseen-kits-u194 --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git so101-u194
cd so101-u194
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p data/unseen checkpoints/unseen downloads
package=checkpoints/unseen/u191-package.pt
weights=checkpoints/unseen/u194.pt
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u191-package.pt -o "$package"
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u194.pt -o "$weights"
echo "9f6819ea82693544b727f066e3dcb4100d17de5a7f1c1c4433c37ac142375d18  $package" | sha256sum --check
echo "8db97d339d195f26d077cd698e33683e4d6d0839ce0330aaf008559602ec788e  $weights" | sha256sum --check
kit=(data/unseen/toys.zip experiments/unseen/cards/toys.json)
test -s "${kit[0]}" || python -m training.unseen_card "${kit[1]}" "${kit[0]}"
curl --fail --location --retry 3 https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u194-traces.zip -o downloads/u194.zip
python -m training.unseen_smoke downloads/u194.zip "$weights" u194
```

Команда проверки десять раз подаёт на вход сохранённые первые кадры. Она сопоставляет с записью состав набора, выбор цели, место сборки и шесть команд ACT. Для новых случайных раскладок выполните следующие команды в той же среде.

```bash
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u194 --workers 2
python evaluate.py --distribution unseen-partial-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u195 --workers 2
python evaluate.py --distribution reference-fruits-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u196 --workers 2

```

Для своей карточки укажите другие ZIP и JSON. Установщик извлекает зрительные признаки, добавляет текстовые ключи и записывает отдельный файл модели. Существующий файл он не перезаписывает.

```bash
kit=(data/unseen/custom.zip data/unseen/custom.json)
weights=checkpoints/unseen/custom.pt
python unseen_setup.py --package "$package" --kit "${kit[@]}" --output "$weights"
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/custom --workers 2
```

### Что изменилось в U191

У верхней камеры расширена область сравнения визуальных фрагментов. При сопротивлении захвата ACT использует дообученные веса выхода. Остальные 371 тензор [проверены на совпадение](results/u191.log) с U137. [Видео сравнения отвода](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u188.mp4?download=true) показывает четыре пары с намеренным сдвигом на 19 мм. Это короткий эксперимент в симуляции. Полной сборкой он не считается.

[Дополнительная модель на 30 команд](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/u207.pt?download=true) · [Пять заданий с изменённой установкой](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u194/unseen/SO101-u207.mp4?download=true) · [Протоколы и ограничения](REPORT.md).

[Контрольная сумма](u207/plan.json) u207.pt равна `08b5a5f637585874724d55ed11b6153dc8c8530a7019da95df92ba663babfed4`. Для отрисовки этих наборов в MuJoCo нужны исходные наклейки. Публичный пример с игрушками выше содержит все изображения для запуска из чистой копии.

## Предыдущий релиз unseen-kits-u140

[Скачать код и веса одним ZIP](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-unseen-kits-u140.zip?download=true) · [Базовая модель](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/u137-package.pt?download=true) · [С установленным набором](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/u140.pt?download=true) · [Результаты](REPORT.md)

| Задание | Успех | Поставлено | Состав | Остановка | Повтор |
|---|---:|---:|---:|---:|---|
| [Острова](u140/results.json) | 5/10 | 32/40 | 9/10 | 8/10 | [U140](u140/verified.json) |
| [Неполные наборы](u141/results.json) | 8/10 | 16/17 | 10/10 | 9/10 | [U141](u141/verified.json) |
| [Фрукты](u142/results.json) | 9/10 | 37/40 | 10/10 | 9/10 | [U142](u142/verified.json) |

Видеозаписи всех десяти попыток в каждой серии — [Острова](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u140.mp4?download=true) · [Неполные наборы](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u141.mp4?download=true) · [Фрукты](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u142.mp4?download=true).

Клонируйте [тег на GitHub](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-kits-u140) либо распакуйте ZIP и перейдите в его корень. Нужны Linux, Python 3.12 и OSMesa. Для скачанного ZIP пропустите команды клонирования и оба скачивания файлов из раздела моделей.

```bash
git clone --branch unseen-kits-u140 --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git so101-u140
cd so101-u140
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p data/unseen checkpoints/unseen downloads
package=checkpoints/unseen/u137-package.pt
weights=checkpoints/unseen/u140.pt
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/u137-package.pt -o "$package"
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/u140.pt -o "$weights"
echo "8f809387b4cb0c3b632397d397f5757a5da5bf4183bf410ab4fc7151274834ed  $package" | sha256sum --check
echo "59502f967874aa00391231f63d69fe68c7d98a3e43ae004246d3289479f189ce  $weights" | sha256sum --check
kit=(data/unseen/islands.zip experiments/unseen/cards/islands.json)
test -s "${kit[0]}" || python -m training.unseen_card "${kit[1]}" "${kit[0]}"
curl --fail --location --retry 3 https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u140/unseen/SO101-u140-traces.zip -o downloads/u140.zip
python -m training.unseen_smoke downloads/u140.zip "$weights" u140
```

Команда проверки десять раз подаёт на вход сохранённые первые кадры. Она сопоставляет с записью состав набора, выбор цели, место сборки и шесть команд ACT. Для новых случайных раскладок выполните следующие команды в той же среде.

```bash
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u140 --workers 2
python evaluate.py --distribution unseen-partial-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u141 --workers 2
python evaluate.py --distribution reference-fruits-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u142 --workers 2

```

Для своей карточки укажите другие ZIP и JSON. Установщик извлекает зрительные признаки, добавляет текстовые ключи и записывает отдельный файл модели. Существующий файл он не перезаписывает.

```bash
kit=(data/unseen/custom.zip data/unseen/custom.json)
weights=checkpoints/unseen/custom.pt
python unseen_setup.py --package "$package" --kit "${kit[@]}" --output "$weights"
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/custom --workers 2
```

### Общая память для четырёх комплектов

[Скачать u146.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/u146.pt?download=true) · [Видео всех 24 захватов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u147.mp4?download=true) · [Видео 12 частичных сборок](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-kits-u140/unseen/SO101-u153.mp4?download=true)

Один файл поддерживает фрукты, сказки, овощи и собак. В 24 коротких проверках первый подъём удался 24 раза. В [12 более длинных проверках](u153/verified.json) прошли только 7 заданий. Три попытки завершились с недостающими частями, ещё в двух при верной постановке сдвинуты чужие кубики. Для повторного рендера сцен с частными наклейками нужны архивы владельца.

## Как подготовить рисунки

Укажите в JSON шесть пар из префикса файла и команды. [Пример карточки](cards/transport.json). Команды должны различаться. Допустимы исходная строка, та же строка без конечной точки и обе формы в нижнем регистре. Размер команды до 96 байт UTF-8. Префикс определяет только имя файла в архиве.

Каждая строка задаёт одну сторону кубиков в порядке расклейки модели SO-101. К первому префиксу добавьте цифры 1–4 и расширение .jpg. Например, поезд1.jpg содержит левую верхнюю часть, поезд2.jpg правую верхнюю, поезд3.jpg левую нижнюю, поезд4.jpg правую нижнюю. Повторите для всех шести названий. В ZIP ровно 24 квадратных JPEG размером от 64 до 2048 пикселей, без каталогов. Все части с одним номером должны относиться к одному и тому же физическому кубику. Нулевой поворот соответствует целому рисунку, если смотреть сверху. На настоящем кубике важен и поворот наклеек на боковых сторонах.

Можно также передать лист PNG, где шесть квадратных рисунков стоят вплотную в два ряда по три. Порядок чтения слева направо, начиная с верхнего ряда. [Пример листа](cards/transport.png). Положите PNG рядом с одноимённым JSON. Упаковка создаёт новый ZIP без перезаписи имеющегося.

## Как запустить контроль U106 на фруктах

Для этой версии используется один файл [u104.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-fruits-u106/unseen/u104.pt?download=true) с фруктами, сказками и цветами. В [архиве кода с весами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-fruits-u106/unseen/SO101-unseen-fruits-u106.zip?download=true) есть и u104.pt, и garden.zip. При распаковке архива выполните команды создания окружения и пропустите загрузку u104.pt и создание garden.zip. Для запуска из Git выполните весь блок в Linux с Python 3.12 и OSMesa.

```bash
git clone --branch unseen-fruits-u106 --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git so101-u106
cd so101-u106
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p data/unseen checkpoints/unseen
weights=checkpoints/unseen/u104.pt
curl --fail --location --retry 3 https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-fruits-u106/unseen/u104.pt -o "$weights"
echo "280114deeb47932c7d4a6032c66cd97db8efe61fbd7f2113c141a54635a5c4c5  $weights" | sha256sum --check
python -m training.unseen_card experiments/unseen/cards/garden.json data/unseen/garden.zip
kit=(data/unseen/garden.zip experiments/unseen/cards/garden.json)
python evaluate.py --distribution reference-fruits-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u106 --workers 2
```

Команда создаёт новую проверку со случайным seed. Для сверки записанной серии U106 используйте [исходный код стенда](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/70149207a6aad6988afb065316d86c728cbcc06b) и [записи всех десяти запусков](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-fruits-u106/unseen/SO101-u106-traces.zip?download=true). Контроль архивных хешей требует именно сохранённой ревизии. На той же установке для U104 и U105 задайте соответственно `unseen-full-v1` и `unseen-partial-v1` и пустой выходной каталог. Счёт на фруктах нельзя переносить на новые рисунки.

Для быстрой проверки десяти первых решений в клоне тега после установки весов выполните следующий блок. Проверка использует реальные пары RGB и углы из записи и сверяет оба сетевых выхода с журналом.

```bash
mkdir -p downloads
curl --fail --location --retry 3 https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-fruits-u106/unseen/SO101-u106-traces.zip -o downloads/SO101-u106-traces.zip
python -m training.unseen_smoke downloads/SO101-u106-traces.zip checkpoints/unseen/u104.pt u106
```

## Запуск с пакетом U137

В чистом клоне Linux с Python 3.12, OSMesa и весами u137-package.pt в checkpoints/unseen выполните команды из корня проекта. Для рендера видео дополнительно нужны ffmpeg и шрифт DejaVu Sans.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p data/unseen checkpoints/unseen
python -m training.unseen_card experiments/unseen/cards/islands.json data/unseen/islands.zip
kit=(data/unseen/islands.zip experiments/unseen/cards/islands.json)
weights=checkpoints/unseen/u140.pt
python unseen_setup.py --package checkpoints/unseen/u137-package.pt --kit "${kit[@]}" --output "$weights"
python -m pytest -q tests/test_unseen.py tests/test_unseen_availability.py tests/test_unseen_fragment.py tests/test_unseen_catalogue.py tests/test_unseen_dataset.py
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u140 --workers 2
python evaluate.py --distribution unseen-partial-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u141 --workers 2
python evaluate.py --distribution reference-fruits-v1 --factory reference_policy:load --kit "${kit[@]}" --checkpoint "$weights" --out outputs/unseen/u142 --workers 2
```

Установленная U140 включает фрукты, сказки и островные рисунки. Для подключения собственного комплекта вместо островных укажите в массиве kit пути к своим ZIP и JSON и новый путь для weights. Контрольная сумма SHA-256 исходного пакета U137 равна `8f809387b4cb0c3b632397d397f5757a5da5bf4183bf410ab4fc7151274834ed`. При регистрации островов в файл u140.pt ожидаемая сумма `59502f967874aa00391231f63d69fe68c7d98a3e43ae004246d3289479f189ce`. Если уже скачан u140.pt, пропустите вызов unseen_setup.py. Если есть ZIP и соответствующий JSON, можно пропустить упаковку рисунков. При наличии только U137 тесты прежних пакетов пропускаются.

### Повтор регистрации предыдущих наборов

Установленная U104 включает фрукты, сказки и цветы. Пакет U99 с SHA-256 `8e2a7020fe60786198e57a5aa8d531a13b59f53b728f05ee37151a1c367df07f` и garden.json дают u104.pt с хешем `280114deeb47932c7d4a6032c66cd97db8efe61fbd7f2113c141a54635a5c4c5`.

Установленная U81 включает фрукты, сказки и лесных животных. Пакет U78 позволяет подключить собственный набор вместо лесных животных. Контрольная сумма SHA-256 пакета `e1fefdc3e560a40510be7dd2f6fa864f0bfc092a14257b45d5236a81b4445440`. Контрольная сумма u81.pt после установки лесного комплекта `5ec659a61859164cb99cbb41af92ff6f5f8bf5e89cce0354f17024506c25350c`. Для вычисления одинакового хеша файла PyTorch сохраняйте имя u81.pt. Если установлен только U78, часть тестов прежних версий будет пропущена.

Для повтора регистрации морских животных U61 используйте пакет U58 с SHA-256 `e9440d1fa0eb497f8b1f5a2014d3d8bf6ebec098b9f7cacdb65116af9182d3ba`, файл ocean.json и лист ocean.png. Ожидаемая сумма u61.pt после регистрации `d67c52cfd58e652bac1cb694c5a85699e5b3cf104f51f0c4d733baa5ec48863d`.

Для повтора регистрации птиц U45 используйте пакет U43 с SHA-256 `af7be5f4ff4f8f4de00479d3e7826e621c8a8b959e3f850638d9792adc9a866a`, файл birds.json и лист birds.png. Ожидаемая сумма u45.pt после регистрации `068abfd31dee7b06608774d6b19c4fecb5b2ac58cbfc34d2ed683275afd6c159`.

Если есть готовые ZIP и JSON, пропустите упаковку и замените оба пути в переменной kit. Выберите новое имя файла весов для регистрации. Архив рисунков всё равно нужен симулятору. Свежий запуск порождает новый seed. Прерванную проверку продолжают командой python -m library_series --resume с путём к каталогу, где лежит plan.json, и аргументами --checkpoint и --workers. Существующие завершённые эпизоды проверяются по хешам.

В каждом из трёх каталогов выбирайте папку конкретной серии с plan.json. Для физического воспроизведения всех команд и повтора первых 281 такта обеих сетей укажите эту папку в переменной run. В неполной серии для подробной проверки движения укажите --episode с индексом опыта, где робот двигался.

```bash
python -m training.unseen_check "$run" --weights "$weights" --ticks 281 --episode 0
python -m training.unseen_report "$run" "$run/inspection.html" --name "SO-101"
python -m training.kit_video --series "$run" --kit "${kit[@]}" "$run/all.mp4"
```

Для отчёта выбирайте эпизод с движением не короче 281 такта. В отчёте отображены исходные верхние кадры в начале и конце каждого опыта, оба входа на такте 54, углы, команды, контрольная подмена снимка кисти и трасса вызовов. В третьей серии проверяются шесть фруктов с теми же весами.

## Одновременная регистрация нескольких наборов

Для подключения нескольких карточек к одной сети передайте каждую через отдельный аргумент --kit. Например, при наличии исходных архивов овощей и собак можно получить 24 команды.

```bash
python unseen_catalogue.py --package checkpoints/unseen/u137-package.pt \
  --kit data/library/vegetables.zip experiments/library/cards/vegetables.json \
  --kit data/library/dogs.zip experiments/library/cards/dogs.json \
  --output checkpoints/unseen/u146.pt
```

Эта команда меняет объём памяти образцов и расширяет словарь. Никакая внешняя программа не выбирает сеть по запросу. Код исполнения общий. Для модели U146 отдельно проверены [первое решение на 120 сценах](results/u146-first.json) и [подъём нужного кубика для всех 24 названий](results/u147-check.json). На каждый набор пришлось шесть захватов. В одном случае посторонняя деталь сдвинулась на 2,385 мм, что превышает допуск 2 мм при сборке. Измерение захвата ограничено первыми 220 тактами. Для рендера в этих дополнительных проверках стороны уменьшены до 128×128, разрешение входов обеих камер остаётся 320×240. Стандартная приёмка с движением проверяет один дополнительный набор за раз с его ZIP и JSON. Для неё используйте установку с одним --kit. Владелец сохранил оригиналы сказок и собак отдельно от публичного архива.

## Где принимаются решения

1. Один раз при регистрации [install](../../unseen_setup.py) кодирует JPEG обученными проекциями. В память поступают признаки для обзора сверху, наведения кисти, сравнения частей рисунка и распознавания стороны в захвате. Модель сопоставляет кадр сразу с несколькими видимыми гранями. Проекции обучены до регистрации. Для установки не требуются оптимизатор, симуляция движения, архивы сказок и собак.
2. При каждом вызове [control_tick](../../neural_trial.py) приходят два новых RGB 320×240 и шесть измеренных углов. [KitBrain](../../brain_act/kit.py) получает текст и верхний RGB. В начале он оценивает состав, число доступных деталей и место сборки. Свёрточные признаки и внимание сравнивают цвет и текстуру с признаками карточек. На четырёх наиболее вероятных участках выполняется более подробное сравнение. Область и оценка исходного состава сохраняются в памяти. Каждым верхним кадром [нейронный модуль проверки](../../brain_act/placement.py) повторно оценивает четыре места. В U78 [обученная сеть](../../brain_act/reliability.py) объединяет исходную оценку с оценкой взаимного расположения фрагментов, чтобы замечать малые повороты и смещения. Два рекуррентных модуля выбирают момент пересмотра и дальнейший запрос. Мозг выдаёт часть, грань, целевой поворот, клетку, место сборки и код коллекции.
3. [ResponsiveACT](../../reference_policy.py) на основе MultiViewACT получает только кадр кисти, шесть углов, запрос мозга и свою память. В версиях начиная с U58 на левом краю изображения три перекрывающихся поля свёртки объединены обученной MLP. Свёрточные признаки, внимание к рисункам, четыре обученные ветви уточнения наведения, MLP выбора перехвата и рекуррентное внимание к запросам движения работают внутри сети. [ChunkReadout](../../brain_act/closed.py) использует латентное представление фрагмента движения, текущую зрительную информацию и углы для выдачи шести абсолютных команд. Контроллер передаёт их после ограничения по пределам приводов. Сеть может сохранить цель и латентное представление движения на нескольких тактах. Кадр кисти поступает в сеть каждый такт. На отдельных тактах замена кадра оставляет текущую команду прежней, если действие уже устойчиво определено памятью и показаниями суставов. При STOP новая команда не отправляется. Контрольная запись сохраняет кадры в выбранные моменты, хеши всех кадров и выходы сети.
4. В U99 внутри ACT [GRU с 12 скрытыми признаками](../../brain_act/resistance.py) сравнивает историю запросов со скоростью и ошибкой отслеживания суставов. Обученная MLP может выбрать отвод кисти при сопротивлении. Это можно увидеть в [парных испытаниях](u101/summary.json). При штатных поднятиях [на четырёх примерах](results/u103.log) команды двух версий совпали.
5. MuJoCo создаёт сцену, моделирует физику и отдельно измеряет итог. Ни одна поза кубика из симулятора не направляется в сеть. При подготовке учебных примеров использовались демонстрации, данные о геометрии и физические результаты альтернативных действий. Внешнего измерителя изображения и внешней последовательности движений в цикле нет.

## Ограничения

Нужны известная расклейка, различимые рисунки и совместимая кинематика. Идентичные видимые грани могут скрывать разные оборотные стороны. По одному виду сверху информация о них неоднозначна. Здесь нет обучения новой расклейке путём самостоятельного осмотра каждой стороны. Ошибки исходной оценки состава могут пережить последующие попытки. Положение для сборки свободное в пределах обученной области, сохраняется на эпизод. Набор нейронных действий и размер задачи фиксированы. ACT обучалась по демонстрациям и использует рекуррентное внимание к выученным запросам движения. Память калибровки и место сборки сохраняются на эпизод. Для всех рисунков целевой поворот нулевой, поле поворота ACT не использует. Входной поворот кубика произвольный. Система не понимает произвольную речь.

Проверки в MuJoCo используют случайные допустимые позиции на столе, шесть возможных верхних граней, непрерывный поворот по кругу. Верхняя камера смещается до 2 мм в плоскости и до 1 мм по глубине. Для кистевой камеры соответствующие величины 0,6 и 0,3 мм. Углы меняются до 3°, яркость в пределах 0,75–1,20, азимут света до ±30°. Основание и начальная поза руки не меняются. Перенос в физическую установку и работа в реальном времени остаются отдельными проверками.
