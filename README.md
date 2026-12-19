# SO-101 собирает фрукт по двум RGB-камерам

**N55 · 8/10 полных сборок, 33/40 клеток.** Все шесть фруктов собраны хотя бы один раз. В эпизодах 06 и 08 истёк лимит команд.

[Все десять эпизодов](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n55-all.mp4) · [Сборка винограда с двух камер](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n55-00.mp4) · [Скачать отчёт с кадрами и вызовами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n55-report.html?download=true)

Ветка `feature/neural-control`. Обе сети обучены заново. Исходные веса S20, VLA3R и Pixel v7 не используются. Доступны [обе сети](brain_act/neural.py), [управление](neural_trial.py), [один такт с перечнем вызовов](experiments/neural/CONTROL.md), [обучение](experiments/neural/TRAIN.md) и [журнал экспериментов](experiments/neural/README.md).

```text
«Собери вишню.» + top  ───► Brain ───► решение и память попытки
              ▲               │
              │               ▼
              │         кубик, грань, поворот, клетка
              │               │
              │               ▼
        новые кадры          ACT ◄─── wrist и 6 текущих углов
              │               │
              │               ▼
             SO-101 ◄── 6 абсолютных углов
```

Каждый такт включает обе камеры и обе сети. Мозг принимает решение о продолжении, переходе к следующей цели, повторе, пропуске или остановке. При повторе сохраняет цель и сбрасывает память движения ACT. Сеть запоминает, какой вариант захвата уже пробовала. Энкодеры кисти входят в выбор действия и в саму проекцию на команды суставов. Код получает шесть чисел из ACT, ограничивает диапазоном приводов и записывает. Нет очереди старых команд или программного переключателя движений.

## Проверка

Режим `neural-v1` в [evaluate.py](evaluate.py) сохраняет seed, порядок фруктов и контрольные суммы до первого такта. В каждой из десяти сцен независимый выбор четырёх верхних граней, непрерывные повороты и положения в [видимой передней зоне стола](pixel_layout.py). Расстояние от оси основания 96–280 мм, кубики в пределах стола, без взаимного пересечения при сбросе. Разрешено занятое место сборки. Физика и допуски проекта сохранены. Центр до 2 мм, поворот до 5°, наклон до 3°, все кубики на опоре, рука отведена. Нужен самостоятельный STOP и устойчивый результат через 30 тактов без новых команд. Лимит 5 000 команд. Порог 7 из 10.

Поддерживаются шесть команд на русском. Произвольные формулировки, изменение крепления, света, камер и перенос на реальную установку здесь не проверялись. Обучение использует синтетическую разметку и экспертные демонстрации. В прогоне модуль сетей зависит только от PyTorch. Все решения и цели предсказываются заново, но не любое изменение RGB меняет выбранный класс или команду.

## Запуск

Нужны системная OSMesa и Python 3.12. FFmpeg и шрифты DejaVu нужны только для видео.

```bash
git clone --branch feature/neural-control --single-branch https://github.com/goodfellovv/so101-puzzle-brain-act.git
cd so101-puzzle-brain-act
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p checkpoints/neural outputs/neural
url=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural
curl -fL "$url/policy.pt" -o checkpoints/neural/policy.pt
echo 'd253ac4ecc8ca62a47a36eedc33207b7362e4f8dd1e22bcb9bc9885b1f1774b8  checkpoints/neural/policy.pt' | sha256sum --check
python -m pytest -q tests/test_neural.py tests/test_starter.py
```

Проверка на фиксированной отладочной вишне с независимым вмешательством в зрение и экспортом графа.

```bash
python neural_trial.py checkpoints/neural/policy.pt 0
python audit_neural.py checkpoints/neural/policy.pt outputs/neural/dev0.npz outputs/neural/audit.json --export outputs/neural/net.pt
```

Новая приёмка генерирует случайный seed и создаёт отдельную папку в `runs`. Для последовательного исполнения задайте `--workers 1`.

```bash
python evaluate.py --distribution neural-v1 --factory brain_act.neural:load --checkpoint checkpoints/neural/policy.pt --workers 2
```

## Результаты последовательных версий

| Серия | Код Git | Полные сборки | Клетки | Seed | Файлы |
|---|---|---|---|---|---|
| [N14](experiments/neural/n14) | `08f039b` | [6/10](experiments/neural/n14/results.json) | 28/40 | `296950695165698230190534921408816235550` | [n14.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n14.pt) · [эпизоды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n14-trials.zip) |
| [N18](experiments/neural/n18) | `61033cc` | [5/10](experiments/neural/n18/results.json) | 24/40 | `306283840913851886175440888663048522920` | [n18.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n18.pt) · [эпизоды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n18-trials.zip) |
| [N23](experiments/neural/n23) | `eba43c4` | [3/10](experiments/neural/n23/results.json) | 20/40 | `313196407202798677996608506795139120441` | [n23.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n23.pt) · [эпизоды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n23-trials.zip) |
| [N32](experiments/neural/n32) | `3eaeb25` | [6/10](experiments/neural/n32/results.json) | 28/40 | `325405238883595333577153289973475927888` | [n32.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n32.pt) · [эпизоды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n32-trials.zip) |
| [N51](experiments/neural/n51) | `b84d364` | [6/10](experiments/neural/n51/results.json) | 32/40 | `286882814360200994804265475948644623251` | [n51.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n51.pt) · [эпизоды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n51-trials.zip) |
| [N55](experiments/neural/n55) | `647cb93` | [8/10](experiments/neural/n55/results.json) | 33/40 | `317096694277647063246852845529070635839` | [n55.pt](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n55.pt) · [эпизоды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural/n55-trials.zip) |

Каждая строка — все десять эпизодов отдельной зафиксированной версии. У каждой свой случайный набор, это не парное сравнение. Для воспроизведения ранних версий нужен коммит из таблицы. [Датасет](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/neural-control/neural) и приёмочные журналы хранятся отдельно. В `policy.pt` сохранена N55. Контрольная сумма приведена в инструкции запуска.

N55 дала **8/10**. Зафиксировано 43415 вызовов каждой сети и 43407 записей в приводы. На 19 438 тактах предел привода ограничил только захват. Максимальное изменение менее 0,0002 рад. Терминальный такт содержит выход ACT и решение STOP без записи в приводы. Повторены все десять эпизодов по сохранённым командам с исходной физикой, для эпизода 00 также пересчитаны кадры и предсказания за 341 такт.

```bash
url=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural
curl -fL "$url/n55-trials.zip" -o outputs/neural/trials.zip
python -m zipfile -e outputs/neural/trials.zip outputs/neural/trials
python verify_neural.py outputs/neural/trials checkpoints/neural/policy.pt --episode 00 --output outputs/neural/verification.json
```

## От камеры к руке

[Такт 270 эпизода 00](experiments/neural/n55/verification.json) с командой «Собери виноград». Решение `continue`, цель `[2, 5, 0, 5]` в порядке кубик, грань, целевой поворот, клетка. Индексы с нуля. Клетки 0–3 входят в рисунок. Мозг также может выбрать промежуточную позицию 4–7 при освобождении места до сборки. В данном эпизоде он вернулся к детали 2 на такте 2375, уже с конечной клеткой 2. Для всех рисунков итоговый поворот равен нулю. ACT получает это поле, но в этой версии не использует его.

| Сверху | Кисть |
|---|---|
| ![Вход мозга](experiments/neural/n55/top270.png) | ![Вход ACT](experiments/neural/n55/wrist270.png) |

```text
Измерено   -0.895264  -0.340128  0.355910  1.555746  0.045760  0.296360
ACT        -0.910843  -0.340466  0.355521  1.555742  0.045758  -0.174530
Приводы    -0.910843  -0.340466  0.355521  1.555742  0.045758  -0.174530
```

Порядок в радианах — основание, плечо, локоть, наклон, вращение кисти, захват. При повторном вычислении с теми же углами и памятью подмена только текущего кадра кисти на кадр такта 0 изменила выход до 0.674530 рад. Эта подмена в руку не отправлялась. В поле `calls` сохранён порядок вызовов при повторе. [Описание слоёв](experiments/neural/CONTROL.md) и [проверка влияния предыдущих кадров](experiments/neural/metrics/audit54.json).

Это специализированная иерархия с дискретной памятью и фиксированной калибровкой. На обучении есть геометрические метки, демонстрации, синтетические метки переходов и подбор линейных слоёв методом наименьших квадратов. ACT учится выбирать скрытый код и выдаёт 16×6 абсолютных команд в одной билинейной проекции. Отдельный запрос сети выбирает одну строку заново каждый такт. При исполнении обе сети видят RGB. Углы поступают напрямую из ACT. Положение и ориентация кубиков из симулятора доступны генератору данных и оценке. При прогоне полное состояние сохраняется в журнале для проверки физики.

## Проверка свежего клона

В новом виртуальном окружении прошли [14 тестов и повтор физики всей серии](experiments/neural/n55/clean-replay.txt). Из открытых весов повторно предсказаны все решения и выходы ACT в [успешном эпизоде 00](experiments/neural/n55/full-00.json) и [неудачном эпизоде 08](experiments/neural/n55/full-08.json). На 9 562 тактах двух эпизодов заново получены те же кадры обеих камер. Сверка выполнялась до STOP или исчерпания лимита. Для такого повтора после загрузки архива по инструкции выше используйте следующие команды. В каждом вызове также повторяется проверка физики всех десяти эпизодов.

```bash
for episode in 0 8
do
    python verify_neural.py outputs/neural/trials checkpoints/neural/policy.pt --episode "$episode" --prefix 5001 --output "outputs/neural/full-$episode.json"
done
```

[Ревизия модели](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/tree/38390de62803e5a4bd521cb132075656d33c5121/neural) · [Ревизия датасета](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/d1a1ee8489ab1466ae479713fe3e9957e6492bb6/neural). Код и журналы в этой ветке, основная ветка проекта не менялась.
