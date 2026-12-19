# SO-101 собирает фрукт по двум RGB-камерам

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
python -m pip install -r requirements-train.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p checkpoints/neural outputs/neural
url=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/neural-control/neural
curl -fL "$url/policy.pt" -o checkpoints/neural/policy.pt
echo '25e2061de87a64002dab6ed5c9826eeacb41440a856033b0a4989ab212503f9c  checkpoints/neural/policy.pt' | sha256sum --check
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
