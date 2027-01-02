# Шесть пород собак на одном контроллере с 14 комплектами

В [десяти новых раскладках с собаками](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/u329/results.json) модель U318 выполнила **9/10 полных сборок**, поставила 39/40 деталей и правильно определила состав в 10/10. Сеть выдала STOP в 9/10. Приёмочный порог — восемь полных сборок. [Скачать видео всех десяти сцен](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/SO101-u329.mp4?download=true) · [Кадры и команды](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/SO101-u329.html?download=true)

[Установленные веса U318](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/u318.pt?download=true) · [Исходный код и веса до испытаний](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/SO101-unseen-open-u318.zip?download=true) · [Запись каждого шага и выборочные RGB](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-open-u329/open/SO101-u329-traces.zip?download=true) · [Такт от двух кадров до углов](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/u329/tick-54.md)

## Протокол

Модель хранит 84 картинки. Цель выбирается по команде и изображению с верхней камеры. В каждом вызове ACT получает цель, свежий кадр кисти, текущие углы и свою память. Приводы получают её шесть чисел после ограничения диапазона. Сами рисунки собак были предоставлены заранее и зарегистрированы в визуальной памяти. Проверяется движение на новых раскладках, без претензии на первое знакомство с этими изображениями.

Сначала в [отдельной диагностике](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/results/u329-first.json) выполнено 193/200 заданий по первому наблюдению. В зачёт сборок эти ответы не включены. Веса и исполняемый код [зафиксированы до испытаний](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-open-u318). Для новой серии использованы одна неизменная команда на задачу, [первый автоматически полученный план](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/u329/plan.json) с seed `195199843654121710011662956667280329461`, переменные свет, положения камер, места, повороты и стороны кубиков. Основание и начальная поза робота фиксированы. Место сборки сеть выбирает в начале задания. Требуются точность 2 мм и 5°, правильная грань, верный состав, убранная рука и остановка до лимита 5000 команд. Это симуляция MuJoCo.

| № | Запрос | Детали | Команды | STOP | Успех |
|---|---|---:|---:|---|---|
| 00 | Собери терьера. | 3/4 | 5000 | нет | нет |
| 01 | Собери мопса. | 4/4 | 3343 | да | да |
| 02 | Собери хаски. | 4/4 | 4402 | да | да |
| 03 | Собери корги. | 4/4 | 4115 | да | да |
| 04 | Собери терьера. | 4/4 | 4078 | да | да |
| 05 | Собери хаски. | 4/4 | 3841 | да | да |
| 06 | Собери корги. | 4/4 | 3513 | да | да |
| 07 | Собери далматина. | 4/4 | 4062 | да | да |
| 08 | Собери пуделя. | 4/4 | 4380 | да | да |
| 09 | Собери мопса. | 4/4 | 4395 | да | да |

[Все 41129 отправленных команд](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/u329/verified.json) повторно исполнены в физике. По RGB и углам [проверены вычисления за первые 281 такт](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/u329/control.json) обеих сетей в опыте 00. В опыте 00 на последнюю повторную попытку не хватило времени. Одна из четырёх частей осталась за пределом допуска. В опыте 04 терьер собран полностью. Обе попытки входят в зачёт. Результат с другим файлом весов на посуде опубликован [отдельно](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/unseen-kits-u285).

## Проверить без исходного архива

В новом каталоге с установленными Python 3.12 и OSMesa выполните следующие команды.

```bash
git clone --branch unseen-open-u329 --depth=1 https://github.com/goodfellovv/so101-puzzle-brain-act.git
cd so101-puzzle-brain-act
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p checkpoints/unseen
curl -fL 'https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-open-u329/open/u318.pt?download=true' -o checkpoints/unseen/u318.pt
curl -fL 'https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/unseen-open-u329/open/SO101-u329-traces.zip?download=true' -o u329.zip
python -m training.unseen_smoke u329.zip checkpoints/unseen/u318.pt u329
python -m training.unseen_public_trace u329.zip checkpoints/unseen/u318.pt u329
```

Первая команда проверки заново вычисляет обе сети на первом такте каждого опыта. Вторая исполняет все команды по очереди в физике, сверяет состояния и считает результат. Чтобы повторно отрисовать каждый кадр и запустить новые задания, владельцу потребуется исходный ZIP с SHA-256 `b57116bbc1fa55990f39a2c42fdb97eae1cf2169b6d71c0cf469865677a6539e`. Исходные наклейки пользователя в открытый архив не включены.

```bash
python evaluate.py --distribution unseen-full-v1 --factory reference_policy:load \
    --kit data/library/dogs.zip experiments/library/cards/dogs.json \
    --checkpoint checkpoints/unseen/u318.pt --out runs/dogs
```

[Как зарегистрировать другие изображения и как обрабатываются одинаковые названия](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/BINDING.md). Проверенная модель требует известной схемы сторон. При работе с изменённой оклейкой используется [отдельная экспериментальная ветка](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/unseen-layouts).
