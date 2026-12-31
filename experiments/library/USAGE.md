# Сборка рисунка из доступных частей

## Что проверяет ветка

На столе четыре кубика. Под каждым из восьми известных типов кубика понимается неизменный набор из шести рисунков на его гранях. Один тип даёт одну позицию в картинке. Порядок физических тел случаен. В тесте один комплект может быть подменён частями другого. Полный успех требует остановки с четырьмя деталями. В отдельной задаче с подменами нужны все разные доступные детали, а чужие остаются на столе. Дубликат не закрывает две позиции. Оценка числа и состава выполняется также при отсутствии подходящих частей.

Сеть знает два комплекта по шесть изображений. Для файлов сказок 1, 2, 3, 4 предполагаются верхняя левая, верхняя правая, нижняя левая и нижняя правая части. Грани +Z, −Z, +X, −X, +Y, −Y условно соответствуют Рябе, мишке, колобку, петуху, лягушке и репе. Архив отдельных изображений не задаёт реальные стороны и их ориентации. Перед переносом понадобится сверка с физической расклейкой. На скрытую грань модель указывает по знакомой видимой грани. Если один кубик переклеен с обратной стороны, его невозможно отличить по одному верхнему кадру. Обследование всех шести граней незнакомого кубика пока не обучено.

~~~text
Команда и RGB сверху → KitBrain → решение, деталь, грань, поворот, клетка, место, комплект
                         ↑                            ↓
                следующий кадр          KitACT ← RGB кисти и шесть углов
                         ↑                            ↓
                         └─────── SO-101 ← шесть целевых углов
~~~

* Словарь содержит 12 русских команд и четыре варианта написания каждой. Текстовый MLP выдаёт категорию. Визуальный кодировщик распознаёт детали по 48 ключам внешнего вида. Две обучаемые головы оценивают доступность каждой части и количество от нуля до четырёх. Голову числа читает журнал, при выборе целей используется вектор доступности.
* В K10 оценка места учитывает признаки занятости, принадлежности к комплекту и полезности ячеек для частичного рисунка. Кандидаты мест и допустимые движения ограничены областью, на которой учился ACT. Нет контура из изоленты. Состав и место записываются при первом наблюдении. Сеть не обновляет список при добавлении новых кубиков посреди эпизода.
* На каждом кадре сверху модель сравнивает четыре зрительные области с изученными образцами. Два GRU принимают решения о моменте пересмотра цели, выборе детали и завершении по истории попыток. Во время действия цель удерживается. Смена цели может означать переход после успеха или откладывание неудачной попытки. Порядок кубиков не записан в программе. Временной лимит оценщика не засчитывается как остановка.
* В ACT сохранены обученные компоненты V03/C37, в том числе выбор действия, рекуррентное внимание, Transformer обратной связи и декодер. Дообучены локализация на кисти и распознавание позы в захвате. Полный кадр поступает в сеть каждый такт. Детальное внимание к двум обзорам стола обновляется в выбранные сетью моменты. Команды читаются из предсказанной группы движений с учётом свежего кадра, углов и памяти. Пространство навыков специализированное. Целевая ориентация рисунков в этих данных всегда нулевая. Поворот кубика при захвате может быть любым.
* Код управления выполняет observe → ClosedController.forward → ограничение по допустимым диапазонам → Sim.step. На STOP выход ACT записывается и не передаётся. Проверка сверяет входы и выходы на каждом такте. Истинные позы MuJoCo нужны генератору, тренировочным меткам, записи и отдельному подсчёту результата. Сети их не получают. В контроллере нет IK, расчёта контура и геометрического решателя позы.
* В MuJoCo меняются видимые грани, повороты вокруг вертикали, центры, направление света, оттенок и яркость 75–120%. Меняются наклоны верхней и кистевой камер до 1,5° и 2,5°, вращение до 3°, поперечный сдвиг до 2 и 0,6 мм, глубина до 1 и 0,3 мм. Внутри эпизода оптика постоянна. Позиции выбираются в достижимой области pixel_layout с зазором между кубиками. Основание и старт руки фиксированы. Реальный стол, произвольная посадка руки и полностью новый комплект пока не проверены.

## Воспроизведение

Linux с OSMesa, DejaVu Sans и FFmpeg для видео. Требуются исходный пользовательский архив и комплект весов. Запускать из корневого каталога репозитория на Python 3.12.

~~~bash
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
mkdir -p data/library checkpoints/library
cp /path/to/1-кубики-сказки.zip data/library/tales.zip
cp /path/to/k07.pt /path/to/k10.pt checkpoints/library/
python -m library_scene
python -m pytest -q tests/test_catalogue.py
python -m library_trial 0 --model k10
python -m training.kit_audit outputs/library/k10 checkpoints/library/k10.pt outputs/library/audit.json
python -m training.kit_contrast k10
~~~

Для полного воспроизведения пилотов K07 и опыта со сдвигом нужны оба чекпоинта. K12 требует сохранённую пару файлов K07-1 для сверки одинакового префикса.

~~~bash
for i in 0 1 2 3; do python -m library_trial "$i"; done
python -m training.kit_repair
python -m training.kit_repair --separate
python -m training.kit_review outputs/library/{k07/0?,k10/00,k12/01}.json
python -m training.kit_video outputs/library/demo.mp4
~~~

Новая независимая оценка создаёт два разных плана. При ограниченной памяти использовать одного рабочего. Для повторной проверки незавершённого плана используйте python -m library_series --resume КАТАЛОГ --checkpoint checkpoints/library/k10.pt. Завершённые логи с теми же контрольными суммами пропускаются.

~~~bash
for kind in library-mixed-v1 library-full-v1; do
  python evaluate.py --factory brain_act.kit:load --checkpoint checkpoints/library/k10.pt \
    --distribution "$kind" --workers 2 --out outputs/library
done
~~~

## Обучение

Для обучения нужны исходные демонстрации и базовые веса из предыдущего открытого эксперимента. Запускать с чистыми каталогами data/library и checkpoints/library после добавления архива и генерации сцены. Не смешивать кэш от разных наборов. Код, оценки и семена генерации описаны в [протоколе](README.md).

~~~bash
python -m training.visual_fetch
python -m training.closed_fetch --only focus --training
python -m training.kit_data dev
python -m training.kit_data report
python -m training.kit_data train
python -m training.kit_contact
python -m training.kit_local
python -m training.kit_identity
python -m training.kit_inventory
python -m training.kit_board
python -m training.kit_board --refine
python -m training.kit_decision
python -m training.kit_site --partial
~~~

В журнале K01–K12 отдельно указаны проверки распознавания, разметки ориентаций, оценки доступности и физического управления. Файлы с иллюстрациями остаются у владельца.

Для реплея результатов K13 или K14 указать путь к полному каталогу с plan.json, results.json и десятью парами json и npz.

~~~bash
python -m training.kit_verify "$folder"
python -m training.kit_video --series "$folder" output.mp4
~~~

## Новая версия K22

У K22 два изменения по сравнению с K10. В обеих камерах небольшая сеть оценивает надёжность каждого пикселя по цвету перед сопоставлением с образцом. На верхнем обзоре обучаемое внимание сопоставляет свидетельства для каждого фрагмента с остальными предложениями. Поиск по известным рисункам и выбор места остаются внутри PyTorch. Кисть переобучена на смещениях собственного внимания. Двигательный декодер, библиотека действий и интерфейс двух сетей сохранены.

Для самостоятельного запуска K22 достаточно файла checkpoints/library/k22.pt, исходного архива в data/library/tales.zip и установки requirements-neural.txt. Для сравнения с прежними опытами нужны их прежние веса. Ветка имеет отдельный тег `kit-aware-k10` для сверки старых протоколов K13 и K14.

~~~bash
python -m library_scene
python -m library_trial 0 --model k22
python -m training.kit_audit outputs/library/k22 checkpoints/library/k22.pt outputs/library/audit-k22.json
python -m training.kit_contrast k22
python evaluate.py --distribution library-full-v1 --factory brain_act.kit:load \
  --checkpoint checkpoints/library/k22.pt --out outputs/library --workers 2
~~~

Последовательность для дообучения после создания K10 приведена ниже. Отдельные модели, которые не прошли итоговую проверку, сохраняют свои промежуточные компоненты для следующего опыта. В тренировках с K19 используется приближение, что рука у основания тёмная. Освещение и цвет реальной руки могут оказаться вне диапазона обучения.

~~~bash
python -m training.kit_refine --camera 0
python -m training.kit_refine --camera 1
python -m training.kit_precision
python -m training.kit_field
python -m training.kit_occlusion
python -m training.kit_transfer_mask
python -m training.kit_curriculum
python -m training.kit_occluded_fit
python -m training.kit_joint
~~~

## Проверка K22 и просмотр записей

При наличии архива с полными журналами K22 распакуйте его в корень проекта и запустите следующие команды после `python -m library_scene`. На свежем клоне для загрузки весов файлы архива с кодом и весами кладутся по путям, указанным выше. Сверка физики использует записанные действия и полную модель MuJoCo, сверка такта отдельно пересчитывает действия по RGB. Нужен тот же относительный путь к весам, что при запуске. Каждый запуск evaluate.py создаёт новую случайную серию. Если рядом есть и другие результаты, укажите нужные два каталога явно.

~~~bash
full=$(head -n1 experiments/library/results/k24.log | cut -d' ' -f1)
mixed=$(head -n1 experiments/library/results/k25.log | cut -d' ' -f1)
for folder in "$full" "$mixed"; do
  python -m training.kit_verify "$folder" --weights checkpoints/library/k22.pt
  python -m training.kit_video --series "$folder" "$folder/gallery.mp4"
done
python -m training.kit_audit "$full" checkpoints/library/k22.pt outputs/k22/audit.json
python -m training.kit_report "$full" "$mixed" outputs/k22/report.html --audit outputs/k22/audit.json
~~~

Для K26 нужна исходная пара json и npz в outputs/library/k22/00 из запуска `python -m library_trial 0 --model k22`. Изменение вносится только в диагностический симулятор на такте 940. Голове управления об этом не сообщают. Ролик для сравнения использует также первый эпизод K24. В K27 проверяется состав, количество и первичное решение с незнакомой помехой, без перемещения руки.

~~~bash
python -m training.kit_repair --model k22
python -m training.kit_repair --model k22 --separate
python -m training.kit_video --recovery "$full" outputs/k22/recovery.mp4
python -m training.kit_unseen k22 outputs/k22/unseen.json
~~~

## K28. Незнакомые рисунки на посторонних деталях

Вариант K28 обучается поверх K22. Первыми нужны K01, K21 и файл k22.pt. Все изменения ограничены весами головы оценки комплекта. Код управления тот же. Первая диагностическая серия соответствует K27, во второй другой тип помехи и другие начальные положения. Только первый кадр. Протоколы и критерии в журнале.

~~~bash
python -m training.kit_reject collect
python -m training.kit_reject fit
python -m training.kit_contrast k28
python -m training.kit_unseen k28 outputs/k22/k29-paired.json
python -m training.kit_unseen k28 outputs/k22/k29-new.json --holdout
~~~
