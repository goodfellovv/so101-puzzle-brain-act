"""Bundle the numerical features and physics labels needed for U28, U29 and U32."""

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


def build(dest, focus=False):
    items = FOCUS if focus else INPUTS
    name = "unseen-focus" if focus else "unseen-skills"
    manifest = "".join(f"{checksum(Path(f))}  {f}\n" for f in items)
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in items:
            z.write(path, path)
        z.writestr(name + ".md", GUIDE if focus else INSTRUCTIONS)
        z.writestr(name + ".sha256", manifest)
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid archive")
    print(dest, dest.stat().st_size, checksum(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    p.add_argument("--focus", action="store_true")
    args = p.parse_args()
    build(args.zip, args.focus)
