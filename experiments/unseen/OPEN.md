# Добавление нового набора без дообучения

Модель U296 хранит 36 картинок из шести комплектов. В U298 добавлены шесть морских животных. [Один архив с кодом, U296, установщиком и примером](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u298/open/SO101-unseen-open-u298.zip?download=true) · [Модель на 42 картинки](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u298/open/u298.pt?download=true) · [Код](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-open-u298).

На одинаковых парах кадров U61 без морских образцов мозг 10 раз выбрал STOP. После подключения морских образцов он 10 раз выбрал правильную коллекцию, состав и первую цель. В каждом случае ACT вычислила шесть конечных чисел. В этом опыте в привод ничего не отправляли. Это проверка первого такта. Счёт полных сборок к U298 пока не относится.

## Повторить на Linux

Распакуйте архив и откройте его корень. Нужны Python 3.12 и OSMesa. Исходные архивы владельца с собаками и сказками не требуются.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p downloads
curl --fail --location --retry 3 https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-kits-u194/unseen/SO101-u61-traces.zip -o downloads/u61.zip
python -m training.unseen_widen downloads/u61.zip
```

Команда создаёт или сверяет `checkpoints/unseen/u298.pt`. При использовании чистого Git вместо архива сначала скачайте исходные веса и восстановите карточку из листа в репозитории.

```bash
base=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u298/open
mkdir -p checkpoints/unseen data/unseen
for file in u296.pt u297-package.pt; do
    curl --fail --location --retry 3 "$base/$file" -o "checkpoints/unseen/$file"
done
python -m training.unseen_card experiments/unseen/cards/ocean.json data/unseen/ocean.zip
```

## Свои шесть картинок

Для другого комплекта подготовьте ZIP с 24 квадратными JPEG и JSON из шести пар по образцу [ocean.json](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u298/experiments/unseen/cards/ocean.json). На каждый префикс требуются четыре фрагмента с номерами от 1 до 4 в порядке чтения. Файлы должны лежать в корне ZIP. Порядок шести пар задаёт наклейку граней согласно [правилам сцены](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u298/experiments/unseen/USAGE.md). Положение на столе не задаётся. Нужны разные имена.

```bash
python unseen_catalogue.py --package checkpoints/unseen/u297-package.pt \
    --existing checkpoints/unseen/u296.pt \
    --kit data/unseen/custom.zip data/unseen/custom.json \
    --output checkpoints/unseen/custom.pt
```

В качестве `--existing` можно взять U298 или уже расширенный файл из той же версии. Расширение сохраняет исходные параметры и добавляет обученные представления новых образцов без градиентных шагов. Веса загружаются через `reference_policy.load`. Исторический протокол `unseen-full-v1` принимает один дополнительный набор. Для него запустите `unseen_setup.py` с тем же общим пакетом и одной карточкой.

## Что определяют сети

- Текст и RGB сверху поступают в мозг. Свёрточный кодировщик UTF-8 выбирает название. Дополнительная обученная свёртка сопоставляет запрос с четырьмя написаниями выбранного названия. Выход «нет названия» даёт пустой запрос к зрительной памяти. Остановку выбирает прежняя рекуррентная сеть. Отдельной блокировки приводов по словам нет.
- Мозг оценивает комплект и части, выбирает место сборки и цель. ACT получает свежий RGB кисти, углы, цель и свою память. Она выдаёт шесть команд. В контроллере нет программного измерения положения кубиков или вычисления IK.
- Поддержаны утвердительные просьбы с одним названием в знакомой форме. Перефразировки проверены на фиксированном списке. Отрицания, совпадение части названия и сложные команды могут давать неверное решение. Поворот готовых картинок в принятой схеме равен нулю. Значения скрытых граней определены стандартной оклейкой. Работа на реальном столе не проверена.

[Протоколы и ограничения](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u298/experiments/unseen/LOG.md) · [Отказы](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u298/experiments/unseen/results/u296-absent.log) · [Расширение](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u298/experiments/unseen/results/u297.log) · [Парные кадры](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u298/experiments/unseen/results/u298.log).
