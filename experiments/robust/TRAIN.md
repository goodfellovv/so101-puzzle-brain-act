# Дообучение зрения обеих сетей

## Что изменилось

Основа — [N55](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/neural-control). Сохранены все её параметры. Внутри Brain и ACT появились отдельные обучаемые входные слои [Appearance](../../brain_act/adapted.py). Каждая сеть получает только свою камеру. Первая оценка ракурса и освещения сохраняется до сброса всей системы. На каждом такте сеть применяет пространственный трансформер и обученную нелинейную цветовую коррекцию к **новому** изображению.

При обучении доступны реальные параметры виртуальных камер. Поворот задан меткой в виде трёх компонент локального вектора вращения. Для обучения пространственного преобразования генерируется поле смещений проекции для сетки 24×32. Обучение использует AdamW и линейную регрессию с регуляризацией. Функции проекции доступны только в [скрипте обучения](../../training/robust_fit.py). В прогоне сети сами предсказывают код условий из RGB и получают сетку из него через два линейных слоя с нелинейностью и увеличение разрешения. Выборка из кадра выполняется оператором PyTorch `grid_sample`. Сеть не получает углов камеры, освещённости, координат кубиков или номера сцены.

Оценка условий зависит от сходства первого кадра со стартовой позой при обучении. Для контрастных признаков сверху используется левая полоса кадра, на кисти используется участок с захватом. Для оценки света берутся средние RGB фиксированных областей внутри каждой сети. Это сильное допущение о видимом фоне, положении руки и области кадра. Обновление позы камеры или освещения в середине попытки не поддерживается.

## Подготовка

Выполните из корня ветки с Python 3.12 и OSMesa. Нужен запас около 4 ГБ для данных, промежуточных результатов и весов. Для повторения только приёмки достаточно [инструкции запуска](../../README.md).

```bash
python -m pip install -r requirements-train.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads outputs/robust checkpoints/neural checkpoints/robust data/robust
url=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural
curl -fL "$url/n55.pt" -o checkpoints/neural/policy.pt
echo 'd253ac4ecc8ca62a47a36eedc33207b7362e4f8dd1e22bcb9bc9885b1f1774b8  checkpoints/neural/policy.pt' | sha256sum --check
data_url=https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/neural-light-view/robust
for name in training.zip probe.zip SHA256SUMS; do
  curl -fL "$data_url/$name" -o "downloads/$name"
done
(cd downloads && sha256sum --check SHA256SUMS)
python -m zipfile -e downloads/training.zip .
python -m zipfile -e downloads/probe.zip .
```

## Откуда берутся данные

* `data/robust/start.npy` — RGB uint8 размера 4608×2×240×320×3. Первые 4096 пар используются при подгонке, последние 512 для оценки. У 85% примеров меняются оба фактора, ещё по 5% приходится на исходную установку, отдельное изменение ракурса и отдельное изменение освещения. В обучающей части амплитуда углов увеличена на 10% для запаса. Метки расположены в `rot.npy`, параметры света воспроизводятся по seed.
* `data/robust/colors.pt` — на каждом из 384 примеров для каждой камеры 2048 соответствий пикселей при разном свете плюс значения RGB областей, наблюдаемых на старте. Обучение использует первые 352 примера, контроль ошибки — 32. Часть кистевых кадров получена из положений захвата исходного учебного набора.
* `probe.zip` содержит только диагностику. Для 64 сцен есть четыре режима с одними и теми же положениями предметов. Шесть кадров в каждом режиме дают стартовую пару, два вида при движении кисти, вид выложенных клеток и вид захвата. На каждом режиме 256 оценок внимания для каждой камеры и 256 ответов о готовности отдельных клеток. Измерение внимания сравнивает с разметкой координат только в офлайн-проверке. Проверка готовности использует отступы до 1,55 мм и от 2,6 до 8 мм. Для ориентации и сдвига используются 64 состояния рук из учебной базы под новыми условиями съёмки. Новые ракурсы отделены от обучения, сами состояния захвата могут повторяться.
* `data/D040.npz`, `data/D048.npz` и `data/pixel/lattice.npz` — состояния симулятора и позы для генерации изображений. Архивы не содержат приёмочных эпизодов.

Чтобы регенерировать данные, оставьте три файла из предыдущего пункта и запустите следующие команды в чистом каталоге проекта с пустой `data/robust`. При использовании готовых архивов пропустите этот блок.

```bash
python -m training.robust_data
python -m training.robust_color collect
python -m training.robust_probe
```

## Обучение и проверка

```bash
python -m training.robust_probe
python -m training.robust_fit
python -m training.robust_probe checkpoints/robust/a02.pt
python -m training.robust_color
python -m training.robust_probe checkpoints/robust/a03.pt
python -m training.robust_trial checkpoints/robust/a03.pt 6
python -m training.robust_trial checkpoints/robust/a03.pt 6 --clean
python -m training.robust_trial checkpoints/robust/a03.pt 7
python -m training.robust_trial checkpoints/robust/a03.pt 7 --clean
python audit_neural.py checkpoints/robust/a03.pt outputs/robust/a03/robust-v1/06.npz outputs/robust/audit.json --adapted
```

A02 учит признаки контраста, оценку света и ракурса, пространственное преобразование. Для A03 обучаются слои Palette для обеих камер. Оба этапа сохраняют отдельные чекпоинты. Сравнивайте численные результаты и параметры, упаковка PyTorch может различаться. Стоимость, критерии переходов и результаты приведены в [журнале](README.md).
