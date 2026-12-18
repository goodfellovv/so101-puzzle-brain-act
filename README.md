# SO-101 собирает фрукт по двум RGB-камерам

**Pixel v7 прошёл приёмку в MuJoCo.** 7/10 полных сборок с самостоятельной остановкой и отводом руки. 32/40 кубиков в допуске. На каждом из 41 785 тактов с записью в приводы проверено совпадение свежего RGB и шести углов на входе ACT, его выхода и фактической команды.

Seed `310964749239738848750547066217573266784`. Все шесть фруктов вошли в серию. Успешны две клубники, две сборки винограда, вишня, яблоко и груша. В первых трёх эпизодах истёк лимит. Из них на вишне верна одна клетка, на банане две и на яблоке одна. Предыдущая версия [v2](experiments/pixel/v2) получила 0/10 на другом случайном seed. Приёмка не даёт оценки вероятности успеха на любой будущей раскладке.

[Все результаты v7](experiments/pixel/v7) · [Видео сборки клубники](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/pixel-act/pixel/so101-pixel-v7-03.mp4?download=true) · [Веса обеих сетей](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/pixel-act/pixel/pixel-v7.pt?download=true) · [Обучающий архив](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/pixel-act/pixel/pixel-training.zip?download=true) · [Десять записей v7](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/pixel-act/pixel/pixel-v7-trials.zip?download=true)

[Скачать PDF](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/pixel-act/pixel/so101-pixel-v7.pdf?download=true) · [Сводное видео десяти эпизодов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/pixel-act/pixel/so101-pixel-v7-all.mp4?download=true) · [Кадр и шесть команд на такте 120](experiments/pixel/v7#команда-на-такте-120)

В чистом клоне повторно предсказаны все 3 475 действий эпизода 03. Исходная физическая модель воспроизвела все десять записей с совпадением состояний на каждом такте. В эпизоде 03 после двух перезапусков цель сохранилась и клубника была собрана. При частичном сдвиге без попадания в клетку мозг иногда слишком долго ждёт следующего повтора.

## Архитектура

Ветка `feature/pixel-act`. Две сети обучены заново для MuJoCo. Код запускает их, хранит решение между тактами и передаёт шесть чисел из ACT в приводы. Для выбора действия доступны только изображения, одна команда, шесть углов и память сетей.

```text
«Собери вишню.» + top 6 Гц → PixelBrain → кубик, грань, поворот, клетка
                                    ↑                     ↓
                            новые кадры top          цель попытки
                                    ↑                     ↓
                                  SO-101 ← 6 углов ← PixelACT ← wrist 30 Гц + q
```

[Путь от кадра до углов](experiments/pixel/CONTROL.md) · [Обе сети](brain_act/pixel.py) · [Проверка каждой записи](pixel_trial.py) · [Журнал экспериментов](experiments/pixel/README.md)

PixelBrain видит серию кадров сверху. Он выбирает один фрагмент, продолжает попытку, повторяет её, откладывает кубик или завершает эпизод. На каждом такте PixelACT получает текущий кадр кисти целиком, шесть измеренных углов и неизменную цель. При перезапуске очищается память движения. Снаружи нет извлечения контура, центра или поворота. Внутри сети есть свёрточные головы локализации, калиброванное пространственное внимание и вычисление полярных признаков из их выхода. Перехват и постановка обучены на демонстрациях. Сильнее всего картинка влияет на выбор подхода и на перехват. Между этими решениями действует обученная визуальная коррекция движения.

## Как проверяется результат

В `evaluate.py` режим `pixel-v1` выбирает новый случайный seed и до первого действия записывает план десяти эпизодов со всеми шестью фруктами. У каждого из четырёх кубиков независимо выбираются верхняя грань и непрерывный поворот. Расположение случайное, допускается занятое место сборки. Границы видимой передней рабочей зоны и допуски приведены в [описании протокола](experiments/pixel/CONTROL.md#протокол). Свет, крепление и начальная поза фиксированы. Команда из шести русских фраз задаётся один раз. Физическая установка и другие команды не проверялись.

Засчитывается только полная сборка с самостоятельным STOP, отводом руки и сохранением результата спустя 30 тактов без новых команд. Допуски составляют 2 мм по центру, 5° по повороту и 3° по наклону. Время ограничено 5 000 действиями. Порог для этой ветки — 7 из 10.

## Запуск

В Linux использовались Python 3.12, OSMesa и один поток PyTorch. Для записи видео нужны FFmpeg и шрифты DejaVu.

```bash
git clone --branch feature/pixel-act --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git
cd so101-puzzle-brain-act
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p outputs/pixel checkpoints downloads
url=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/pixel-act/pixel
curl -fL "$url/pixel-v7.pt" -o checkpoints/pixel-v7.pt
echo '490428658dc2529cef673c1744c9a308b51274d1d5ac85eba5e82cf49022b872  checkpoints/pixel-v7.pt' | sha256sum --check
python -m pytest -q tests/test_pixel.py tests/test_starter.py
```

Воспроизведение опубликованной серии и новая проверка запускаются раздельно. Для воспроизведения всех записей и нового вычисления 3 475 команд эпизода 03 выполните следующие команды в том же окружении.

```bash
curl -fL "$url/pixel-v7-trials.zip" -o downloads/pixel-v7-trials.zip
echo '7ec589a7730179c54306a332eb5be61965ebb4d2c15674227886c5e6ad238c86  downloads/pixel-v7-trials.zip' | sha256sum --check
python -m zipfile -e downloads/pixel-v7-trials.zip downloads/v7
python verify_pixel.py downloads/v7 checkpoints/pixel-v7.pt --episode 3 --prefix 3475 --output outputs/pixel/audit.json
```

Для новой приёмки на случайных раскладках выполните команду ниже. Результат может отличаться. Аргумент `--development` переключает оценку на прежний отладочный набор, который не засчитывается в приёмку.

```bash
python -u evaluate.py --factory brain_act.pixel:load --checkpoint checkpoints/pixel-v7.pt --distribution pixel-v1 --out runs/pixel
```

Для обучения из демонстраций см. [последовательность обучения](training/reproduce_pixel.sh). Данные симулятора, эксперт и метки доступны во время обучения. Исполнение и оценка разделены. Записи приёмки в обучающий архив не входят. S20 и VLA3R не загружаются. [Предыдущие эксперименты с другим интерфейсом](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/sim2real) сохранены в отдельной ветке.
