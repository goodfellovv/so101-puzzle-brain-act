# SO-101 собирает фрукт в месте, которое выбирает сеть

Ветка **без разметки стола**. Приёмка F27 в MuJoCo — **6/10 полных сборок, 26/40 клеток**. Порог 7/10 пока не пройден. Старая [версия A06](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/neural-light-view-a06) с фиксированной площадкой и результатом 7/10 сохранена отдельно.

[Скачать все 10 попыток на одном экране](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f0addbb20ae1d2fa1cbf7c7be5e75f1f26aaddab/floating/f27-all.mp4?download=true) · [Одна сборка с двух камер](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f0addbb20ae1d2fa1cbf7c7be5e75f1f26aaddab/floating/f27-00.mp4?download=true) · [Отчёт с кадрами и командами](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f0addbb20ae1d2fa1cbf7c7be5e75f1f26aaddab/floating/f27.html?download=true)

[Ход экспериментов](experiments/float/README.md) · [Обучение](experiments/float/TRAIN.md) · [Веса и записи](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/tree/neural-free-assembly/floating) · [Данные](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/tree/neural-free-assembly/floating)

## Где будет картинка

Синяя лента невидима в обеих камерах и не участвует в контактах. Место будущей сборки в команду не входит. На первом кадре сверху [мозг](brain_act/floating.py) оценивает занятость стола по признакам четырёх кубиков. Внимание выбирает область и выдаёт непрерывные координаты центра. Эта пара остаётся в памяти до конца эпизода, даже при повторном захвате или смене кубика. Для выбора доступны центры **188–220 мм по X и от −86 до +86 мм по Y** в системе стола. Диапазон ограничен досягаемостью при разных поворотах запястья. Исходные кубики могут лежать и внутри, и вне этой области.

~~~text
текст + текущий RGB сверху + память мозга
                 ↓
              FreeBrain ──→ продолжить, повторить, пропустить, сменить цель, STOP
                 ↓
   кубик, грань, поворот, клетка и центр картинки
                 ↓
               FreeACT ←── текущий RGB кисти + 6 измеренных углов + память ACT
                 ↓
        6 абсолютных команд в радианах
                 ↓
    ограничения приводов → SO-101 → новые наблюдения
~~~

* Мозг сверяет четыре фрагмента кадра вокруг собственного центра с ожидаемой картинкой. Проверка приёмки использует этот же начальный центр. Подогнать его под фактически сложившийся квадрат после попытки нельзя.
* ACT заново вычисляет команды на каждом такте. Признаки кадра кисти, текущие углы и цель входят в нейронную проекцию, выдающую блок из 16×6 команд. Сеть выбирает текущую строку. [Цикл](neural_trial.py) передаёт обеим сетям RGB, ограничивает результат по пределам приводов и пишет журнал. При STOP команда в руку не уходит.
* Координаты предметов из физики нужны только для генерации демонстраций и независимой оценки. В исполнителе нет вычисления контуров, обратной кинематики, программного переключателя фаз или чтения записи эксперта. [Базовая модель](brain_act/neural.py) и [адаптация камер](brain_act/adapted.py) обучены ранее.
* Используются шесть конкретных команд. Целевой поворот всех шести картинок нулевой, поле поворота ACT не использует. Стартовые повороты кубиков произвольны. Промежуточный переворот остаётся в выученной зоне. Выбор центра не означает, что весь стол пригоден для итоговой сборки.

## Приёмка

[evaluate.py](evaluate.py) выбирает новый случайный seed и записывает план до начала серии. В десяти раскладках представлены все шесть фруктов. Между эпизодами меняются свет и ориентация обеих камер. Кубики независимо получают начальную грань и поворот, расстояние до оси основания составляет 96–280 мм, нет исключения вокруг будущей цели. У каждой детали проверяются опора, грань, положение с допуском 2 мм, поворот до 5° и наклон до 3°. Нужны отвод руки, решение STOP, устойчивость ещё 30 тактов и не более 5000 команд. Незавершённые попытки учитываются.

| Серия | Seed | Результат | Подробности |
|---|---|---|---|
| F15, веса F13 | 223325006849539824180769942048723597380 | 1/10, 15/40 | [План](experiments/float/f15/plan.json) · [Счёт](experiments/float/f15/results.json) · [Проверка](experiments/float/f15/verification.json) |
| F27, веса F26 | 271698420326809428094546222228401131959 | 6/10, 26/40 | [План](experiments/float/f27/plan.json) · [Счёт](experiments/float/f27/results.json) · [Проверка](experiments/float/f27/verification.json) |

### Пример такта

В F27 на такте 270 эпизода 00 подана команда «Собери клубнику». Решение мозга — continue, кубик 0, грань 0, поворот 0, клетка 0. Выбранный центр (188,00, -74,58) мм. Числа округлены до шести знаков.

~~~text
измерено   −1,469457  −0,272220   0,292064   1,551932  −1,185383   0,296868
ACT        −1,471404  −0,264531   0,283413   1,551924  −1,270707  −0,174531
приводы    −1,471404  −0,264531   0,283413   1,551924  −1,270707  −0,174530
~~~

Сначала вызываются control_tick, observe, sim.frames и оба рендера. Затем Controller.forward вызывает FreeBrain.forward и FreeACT.forward. Внутри ACT работают зрительные слои, память, Transformer и FreeDecoder.forward. После numpy.clip вызывается sim.step. [Полная последовательность вызовов](experiments/float/f27/verification.json) записана в calls. При замене кадра кисти на начальный в контрольном повторе с теми же углами и памятью наибольшее изменение команд составило 0.674531 рад. Эта команда в симулятор не отправлялась.

## Условия и ограничения

Кадры RGB 320×240, верхняя камера на высоте 620 мм, вертикальные углы поля зрения 30° сверху и 60° на кисти. [Вариации](robust_scene.py) включают повороты по поперечным осям до ±1,5° сверху и ±2,5° на кисти, вокруг оптической оси до ±3°, множитель света 0,75–1,20, изменение цвета и направления света. Положение основания, начальная поза, масштаб, расположение объективов и текстуры сохраняются. Реальные камеры, задержки приводов, смещение основания и произвольная начальная поза не проверены. Здесь только MuJoCo.

## Запуск

В Linux с Python 3.12 и OSMesa выполните из корня клона этой ветки.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p checkpoints/float outputs/float
base=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f0addbb20ae1d2fa1cbf7c7be5e75f1f26aaddab/floating
curl -fL "$base/policy.pt" -o checkpoints/float/policy.pt
echo 'e419c4c0912c5b69d15c473d780253974747c45c16c5eb243996c62ed6e482f5  checkpoints/float/policy.pt' | sha256sum --check
python -m pytest -q tests/test_floating.py
python evaluate.py --distribution floating-v1 --factory brain_act.floating:load --checkpoint checkpoints/float/policy.pt --workers 2 --out runs/float
~~~

Для повтора F27 без новой приёмки используйте [verify_neural.py](verify_neural.py). Он заново интегрирует все записанные команды на исходной модели и отдельно пересчитывает действия по RGB за первые 341 такт эпизода 00.

~~~bash
curl -fL "$base/f27-trials.zip" -o outputs/float/f27.zip
python -m zipfile -e outputs/float/f27.zip outputs/float/f27
python verify_neural.py outputs/float/f27 checkpoints/float/policy.pt --episode 0 --output outputs/float/f27.json
cmp outputs/float/f27.json experiments/float/f27/verification.json
~~~
