# Одинаковая команда для двух разных картинок

В U318 один контроллер хранит 84 картинки из 14 наборов. Среди 82 разных названий есть два совпадения. «Собери краба» подходит морской серии и островам, «Собери парусник» подходит транспорту и островам. Мозг использует видимые части, чтобы различать такие запросы.

[Скачать код, веса и примеры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u318/open/SO101-unseen-open-u318.zip?download=true) · [Только веса U318](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u318/open/u318.pt?download=true) · [Код на GitHub](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-open-u318)

## Что проверено

В 96 раскладках MuJoCo у сети были только текст, RGB двух камер, шесть углов и начальная память. Менялись рисунки, стороны, повороты, положение кубиков, свет, ракурсы, крепление руки и начальные углы. Проверка касается **первого такта**. Обе сети выдали ответы, команды в приводы не отправлялись.

| Что лежало на столе | Проверка | Успех |
|---|---|---:|
| Один из двух вариантов, 1–4 детали | Правильные набор, первая деталь, грань и клетка | 64/64 |
| Те же сцены | Точный состав и число деталей | 62/64 |
| Оба варианта | STOP до движения | 16/16 |
| Ни одного подходящего варианта | STOP до движения | 16/16 |

В случаях 73 и 75 завышено число частей парусника из набора с транспортом. В случае 75 сеть дополнительно указала отсутствующую часть. [Все решения и выходы ACT](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u318/experiments/unseen/u319/results.json) · [Раскладки с seed 90148921](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u318/experiments/unseen/u319/plan.json) · [Журнал экспериментов](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u318/experiments/unseen/LOG.md)

## Как выбирается картинка

1. При регистрации в общую память попадают 24 образца граней и шесть команд на набор. Полностью совпадающие формы имени в разных дополнительных комплектах получают общий адрес. Повторный импорт одного архива запрещён. Для неполных совпадений форм нужна другая подпись.
2. Во время работы обученный кодировщик UTF-8 выбирает имя с возможностью отказа. Мозг оценивает наличие каждой части по верхней камере. [Обученный слой](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u318/brain_act/name_evidence.py) сопоставляет имя с вероятностями четырёх деталей каждого комплекта и выбирает конкретную картинку либо пустую цель. Веса одинаковы для всех вариантов. Эти вероятности остаются в памяти на время запроса. Для выбора действия сеть продолжает получать новые верхние кадры.
3. Рекуррентный блок мозга решает, продолжать ли работу, сменить цель или остановиться. Выбор пустой цели не блокирует приводы программно. ACT получает свежий RGB кисти, углы, цель и память, выдаёт шесть чисел. В исходной задаче целевой поворот всех собранных картинок равен нулю.

Модель обучалась воздерживаться при двух разных вариантах одного названия, даже если деталей одного комплекта больше. Если подходит только один комплект, она может выбрать доступные детали. Регистрация предполагает известную схему оклейки и команды с одним именем. Произвольная оклейка, распознавание скрытых сторон без образцов, сложные указания и работа на реальном столе не проверены.

## Повторить из распакованного архива

Нужны Linux, Python 3.12 и OSMesa. Исходные архивы со сказками и собаками не нужны.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.unseen_linked_catalogue
for step in plan render infer; do
    python -m training.unseen_shared_scene "$step"
done
cmp experiments/unseen/u319/results.json outputs/unseen/u319/results.json
```

При запуске из чистого Git до этих проверок скачайте открытые веса и восстановите наклейки из листов.

```bash
base=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u318/open
mkdir -p checkpoints/unseen data/unseen
for file in u297-package.pt u298.pt u317.pt; do
    curl --fail --location --retry 3 "$base/$file" -o "checkpoints/unseen/$file"
done
for card in ocean kitchen birds forest garden zoo transport islands; do
    python -m training.unseen_card "experiments/unseen/cards/$card.json" "data/unseen/$card.zip"
done
```

Для подключения нового набора к U318 используйте [формат архива](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u318/experiments/unseen/OPEN.md). Укажите ещё один ZIP с 24 квадратными JPEG и JSON с шестью парами имён и команд.

```bash
python unseen_catalogue.py --package checkpoints/unseen/u297-package.pt \
    --existing checkpoints/unseen/u318.pt \
    --kit data/unseen/custom.zip data/unseen/custom.json \
    --output checkpoints/unseen/custom.pt
```

Этот шаг создаёт память для новых образцов без обучения на раскладках. Сеть загружается функцией `reference_policy.load`. Каждый пример команды должен укладываться в 96 байтов UTF-8.
