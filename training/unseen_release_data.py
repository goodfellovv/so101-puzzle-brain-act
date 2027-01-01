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


def build(dest):
    manifest = "".join(f"{checksum(Path(f))}  {f}\n" for f in INPUTS)
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in INPUTS:
            z.write(path, path)
        z.writestr("unseen-skills.md", INSTRUCTIONS)
        z.writestr("unseen-skills.sha256", manifest)
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid archive")
    print(dest, dest.stat().st_size, checksum(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    build(p.parse_args().zip)
