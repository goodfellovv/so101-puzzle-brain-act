"""Bundle the numerical features and physics labels used to retrain skill heads."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from evaluate import checksum

INSTRUCTIONS = """# Производные данные навыков

В этом архиве нет исходных рисунков владельца и записей приёмки. В data/unseen/u32-features.pt сохранены два разбиения для обучения и оценки. В каждом находятся две пары тензоров, для прежних коллекций и процедурных узоров. Вход — 480 значений яркости после усреднения в сети. Цель — одно число в миллиметрах, положение фрагмента внутри захвата в момент наблюдения, измеренное при создании данных. Строки с первоначальными захватами исключены. Обучение использует 5496 строк и проверяет 3192.

Для проверки выбора площадки использованы два файла landing-learn-compare из учебной физики D040, а также scatter.npy из SO101-visual-training.zip. Для раздельной оценки риска служат depth-rgb.npy и scatter-dev.npy. Файл u33.npy содержит сравнение фактической ошибки постановки при двух разных зрительных входах. Это контрольные наблюдения D048.

Распакуйте этот архив и SO101-visual-training.zip в корень чистой копии проекта. Установите requirements-neural.txt и скачайте в checkpoints/unseen файл u22.pt. Из корня проекта в окружении с MUJOCO_GL=osmesa и однопоточными BLAS запустите в указанном порядке.

```bash
python -m training.unseen_destination
python -m training.unseen_overlap
python -m training.unseen_feedback --cached
```

Команды отказываются перезаписывать файлы с результатами. Контрольные суммы сверяйте по experiments/unseen/results/learning-reproduce.log. Модель U32 оставлена для анализа переноса ошибки после перехвата. В проверку полной сборки она не включена.
"""

INPUTS = [
    "data/closed/landing-learn-compare-0.npy",
    "data/closed/landing-learn-compare-1.npy",
    "data/unseen/depth-rgb.npy",
    "data/unseen/u32-features.pt",
    "data/unseen/u33.npy",
]


FOCUS = [
    f"data/unseen/u35-{split}.pt"
    for split in (
        "dev",
        "trio-dev",
        "neighbors",
        "train",
        "trio-train",
        "procedural",
        "synthetic-train",
    )
]
GUIDE = """# Наведение кисти и обучение оценки действий

Признаки U35 и U37 извлечены из учебных и отладочных изображений без кадров приёмки. В каждом файле находятся четыре тензора PyTorch. Они содержат 576 выходов замороженных свёрток, четыре числа запроса внимания, прогноз первого блока и цель обучения наведения. Файлы train и trio-train — две группы обучающих сцен, dev и trio-dev — контроль выбора шага. В synthetic-train находятся 16 семейств процедурных узоров, первые 13 для обучения, остальные три для выбора шага. Таблицы procedural и neighbors применяются для проверки выбранных параметров.

Для проверки нужна чистая копия кода с пакетами u22-package.pt и u22.pt в checkpoints/unseen. Распакуйте этот архив, SO101-skill-training.zip и SO101-visual-training.zip. Сначала воспроизведите U28 и U29 по инструкции unseen-skills.md. После этого из корня проекта в том же окружении выполните следующие команды.

```bash
python -m training.unseen_persistence
python -m training.unseen_ensemble
python -m training.unseen_integrate --package-only
python -m training.unseen_variants
```

Первая команда генерирует учебные последовательности абстрактных зрительных оценок для GRU U38. Вторая обучает ветви наведения U42 на опубликованных признаках. Остальные команды собирают обе заранее зарегистрированные версии. Архив рассчитан на воспроизведение дообучения от U22. Обучение базовой руки с нуля требует более ранних наборов и симуляционных демонстраций.
"""


BOUNDARY = [
    "data/unseen/u55-features.pt",
    "data/unseen/u54.npy",
    "data/unseen/u55.npy",
    "data/unseen/u56.pt",
]
BORDER_GUIDE = """# Наведение у края стола

В u55-features.pt находятся признаки зрительного слоя ACT и учебная разметка 576 наблюдений. Их первые 480 служат для обучения, остальные 96 для выбора шага. В u54.npy и u55.npy сохранено сравнение 288 наведений у края рабочей зоны до и после обучения. u56.pt содержит признаки и метки раздельных обучающих и отладочных пар для диагностики и настройки решения об остановке. Изменения этого решения в U58 не включены. В архиве отсутствуют записи приёмки.

Из корня чистого проекта с установленным requirements-neural.txt и u43-package.pt в checkpoints/unseen выполните следующие команды после распаковки архива.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check unseen-boundary.sha256
python -m training.unseen_margin train
python -m training.unseen_margin_package --package-only
```

Контрольные суммы результата приведены в experiments/unseen/results/learning-boundary.log.
"""


QUADRANTS = [f"data/unseen/u68-{i:02d}.pt" for i in range(12)]
QUADRANT_GUIDE = """# Решение об окончании по локальным признакам

12 групп новых процедурных рисунков содержат по 180 сцен. Каждая группа содержит тензоры признаков четырёх деталей с четырьмя поворотами внутренних карт внимания, порядок размещения и метки четырёх деталей. Метки 0, 1, 2 и 3 означают правильную постановку, сдвиг, поворот и другую сторону. Первые восемь групп использованы для обучения, остальные четыре для выбора шага. Данные оценки U67 и U70 не использованы.

Для повторного дообучения нужны чистый клон с установленным requirements-neural.txt и u22.pt в checkpoints/unseen. Распакуйте этот архив и SO101-boundary-training.zip из корня проекта и выполните команды.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check unseen-boundary.sha256
sha256sum --check unseen-quadrants.sha256
python -m training.unseen_quadrants
```

Контрольную сумму сверьте по experiments/unseen/results/u69.log. Эта проверка воспроизводит обучение оценки постановки. Официальные прогоны птиц и морских животных проходили без этой ветви.
"""


RESISTANCE = [
    "data/closed/attention.npy",
    "data/unseen/u94-train.npz",
    "data/unseen/u94-dev.npz",
    "data/unseen/u97.npz",
]
SENSOR_GUIDE = """# Обучение обратной связи захвата

Численные наблюдения ACT из отдельных физических проб. В строке каждой записи NPZ по шесть углов внутреннего запроса, предыдущего и текущего показания энкодеров. Метки в result описывают удержание, блокировку и длину последовательности. U94 train используется для обучения, U94 dev для выбора шага, U97 для проверки. Первая колонка attention.npy содержит индекс учебного запроса, остальные 18 — те же сенсорные признаки. Веса U78 должны быть в checkpoints/unseen. Отдельные запуски проверки U81–U83 не содержат этого наблюдателя.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check unseen-resistance.sha256
python -m training.unseen_stall_memory
python -m training.unseen_disengage --fit-only
python -m training.unseen_responsive --package-only
```
"""


COMPARISON = [
    "data/unseen/u108train.pt",
    "data/unseen/u108.pt",
    "data/unseen/u80.pt",
    "data/unseen/u112.pt",
]
COMPARISON_GUIDE = """# Сравнение кандидатов внутри ACT

U108train содержит 864 независимые сцены, U108 и U80 по 384, U112 ещё 768.
Входы обучения — численные признаки зрительного внимания к четырём деталям, яркости и структуры для нескольких поворотов.
Команда обучения использует только U108train и проверяет U108 для выбора шага.
U80 и U112 служат для повторной независимой проверки.
Требуется исходный пакет U99 в checkpoints/unseen.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check unseen-comparison.sha256
python -m training.unseen_compare
python -m training.unseen_cached_comparison
python -m training.unseen_reselect --package-only
```
"""


FRAGMENTS = [
    f"data/unseen/u{key}-{idx:02d}.pt"
    for key, n in (("125-fit", 16), ("125-dev", 8), ("91", 12), ("136", 8))
    for idx in range(n)
] + [f"data/unseen/u{key}-{i}.pt" for key, n in ((72, 4), (74, 8)) for i in range(n)]

FRAGMENT_GUIDE = """# Распознавание состава по признакам внимания

U74 и U125-fit служат для обучения. U72 и U125-dev служат для выбора шага.
U91 и U136 используются только для проверки после фиксации весов.
В тензорах U125, U91 и U136 находятся первые четыре зрительных признака, прогноз сети U20 и четыре метки принадлежности добавленному набору.
Для запуска требуются архив visual и файл u126-package.pt.
Параметры U20 извлекаются из замороженной модели.

```bash
sha256sum --check unseen-fragments.sha256
python -m training.unseen_fragment
python -m training.unseen_set_check replay
python -m training.unseen_set_check check
```
"""

VISIBILITY = ["data/unseen/u133-fit.pt", "data/unseen/u133-dev.pt"]
VISIBILITY_GUIDE = """# Обнаружение отсутствующей цели в ACT

Два независимых разбиения по 16 и 8 процедурных комплектов.
Для каждого примера сохранены 26 признаков каждой пары кандидат–деталь, наличие четырёх деталей и факт снятия одной из них при подготовке учебной сцены.
При выполнении последние два тензора в сеть не подаются.
Дополнительно нужен архив comparison для сохранения обычных захватов.

```bash
sha256sum --check unseen-visibility.sha256
python -m training.unseen_support --kit
python -m training.unseen_approval
```
"""


def build(
    dest,
    focus=False,
    boundary=False,
    quadrants=False,
    resistance=False,
    comparison=False,
    fragments=False,
    visibility=False,
):
    items = FOCUS if focus else INPUTS
    name = "unseen-focus" if focus else "unseen-skills"
    guide = GUIDE if focus else INSTRUCTIONS
    if boundary:
        name, items, guide = "unseen-boundary", BOUNDARY, BORDER_GUIDE
    if quadrants:
        name, items, guide = "unseen-quadrants", QUADRANTS, QUADRANT_GUIDE
    if resistance:
        name, items, guide = "unseen-resistance", RESISTANCE, SENSOR_GUIDE
    if comparison:
        name, items, guide = "unseen-comparison", COMPARISON, COMPARISON_GUIDE
    if fragments:
        name, items, guide = "unseen-fragments", FRAGMENTS, FRAGMENT_GUIDE
    if visibility:
        name, items, guide = "unseen-visibility", VISIBILITY, VISIBILITY_GUIDE
    manifest = "".join(f"{checksum(Path(f))}  {f}\n" for f in items)
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in items:
            z.write(path, path)
        z.writestr(name + ".md", guide)
        z.writestr(name + ".sha256", manifest)
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid archive")
    print(dest, dest.stat().st_size, checksum(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--focus", action="store_true")
    options.add_argument("--boundary", action="store_true")
    options.add_argument("--quadrants", action="store_true")
    options.add_argument("--resistance", action="store_true")
    options.add_argument("--comparison", action="store_true")
    options.add_argument("--fragments", action="store_true")
    options.add_argument("--visibility", action="store_true")
    args = p.parse_args()
    build(
        args.zip,
        args.focus,
        args.boundary,
        args.quadrants,
        args.resistance,
        args.comparison,
        args.fragments,
        args.visibility,
    )
