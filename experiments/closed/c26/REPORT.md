# SO-101 · C26 · 7 из 10 в MuJoCo

После 30 тактов покоя в допуске 31 из 40 деталей. Порог проекта 8/10 не пройден. В каждом эпизоде одна неизменная команда. Стол без разметки. Мозг указывает место сборки на первом кадре, оно фиксируется в журнале. Испытана одна случайная серия с этими весами. Выборка из десяти сцен не гарантирует такую частоту успеха на следующих десяти или на реальном столе.

[Версия кода](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/dac0d3563fb948f26aad6efed17d340ce988a0b7) · [план](plan.json) · [все оценки](results.json) · [проверка и вызовы](verification.json) · [контрольные суммы](versions.txt)

* Seed `246086559647760702026339149801629221287`
* Веса `compare.pt`, SHA-256 `996f88f2d25d396b7ba630a752a6665187277bace75713ea92954f3426d2f2a4`
* Всего 40652 пар RGB-наблюдений и столько же вызовов каждой сети. В приводы отправлено 40644 команд. В момент STOP обе сети опрашиваются, новая команда приводам не отправляется.

| № | Запрос | Центр от сети, мм | Команды | В допуске из 4 | STOP | Зачёт |
|---|---|---|---:|---:|---|---|
| 00 | Собери банан. | +188.0, +84.2 | 3771 | 4 | да | да |
| 01 | Собери виноград. | +188.0, +84.2 | 5000 | 0 | нет | нет |
| 02 | Собери вишню. | +208.9, -2.8 | 5000 | 0 | нет | нет |
| 03 | Собери виноград. | +217.9, +0.2 | 4931 | 4 | да | да |
| 04 | Собери грушу. | +195.6, -65.9 | 4351 | 4 | да | да |
| 05 | Собери яблоко. | +188.0, +85.9 | 3484 | 4 | да | да |
| 06 | Собери клубнику. | +197.4, -57.6 | 4047 | 4 | да | да |
| 07 | Собери банан. | +188.0, +32.9 | 3502 | 4 | да | да |
| 08 | Собери вишню. | +188.9, +43.0 | 3223 | 4 | да | да |
| 09 | Собери грушу. | +204.0, +68.5 | 3335 | 3 | да | нет |

Зачёт требует правильных деталей, граней и положения, отклонения центра до 2 мм, поворота до 5°, наклона до 3°, опоры, отвода руки и сигнала STOP. Лимит 5000 команд. Выполнен [повтор физики](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/dac0d3563fb948f26aad6efed17d340ce988a0b7/verify_neural.py) всех десяти эпизодов с проверкой положений после каждого шага. Отдельно заново вычислены оба изображения, решения и командные выходы первых 341 тактов эпизода 00.

## Один такт из журнала

Эпизод 00, такт 54. «Собери банан.» Решение мозга `continue`, цель `[0, 2, 0, 0]` в порядке «кубик, грань, целевой поворот, клетка». Индексы с нуля. Центр `[188.012, 84.235]` мм. Углы указаны в радианах с округлением, в JSON сохранена полная точность.

~~~text
Датчики  [+0.1998772, -0.9745439, -0.2592137, +1.6298355, -0.6979518, +0.3199983]
ACT      [+0.1978911, -0.9709488, -0.2587357, +1.6292002, -0.6907755, +0.4899979]
Приводы  [+0.1978911, -0.9709488, -0.2587357, +1.6292002, -0.6907755, +0.4899979]
~~~

1. `neural_trial.control_tick` вызывает `observe` и `Sim.frames`. Два RGB 320 × 240 и шесть углов преобразуются в тензоры.
2. `ClosedController.forward` вызывает `AssemblyBrain.forward`. Верхние кадры и текст определяют событие, цель и обновление памяти. Мозг не получает углов или телеметрии кубиков.
3. `SensorACT.forward` принимает RGB кисти, углы и цель. Внутри модели работают зрительные слои, внимание к признакам деталей и рекуррентное внимание к двигательным запросам. `ChunkReadout.forward` передаёт свидетельства с текущего кадра, выход внимания и углы в финальный слой `joints`. Нейросеть выдаёт сразу шесть абсолютных углов.
4. `numpy.clip` ограничивает выход по границам приводов. `Sim.step`, `Sim.advance` и MuJoCo применяют команду. `run_trial` сверяет входы и записывает их хеши, цели и выходы. Оценка по состоянию кубиков доступна только проверяющей стороне.

В отдельном расчёте заменили только кистевой кадр 54 на начальный. Верхний кадр, углы, память до вмешательства и команда совпадали. Сразу максимальная разница составила 0.011486 рад, на дальнейших 30 тактах с одинаковыми наблюдениями достигла 2.29631 рад на такте 84. Второй выход в симулятор не передавался.

<details>
<summary>Вызовы проекта и нейронных слоёв на такте 54 по порядку</summary>

~~~text
neural_trial.control_tick
neural_trial.observe
sim.Sim.frames
Renderer.update_scene
Renderer.render
Renderer.update_scene
Renderer.render
from_numpy
from_numpy
tensor
brain_act.closed.ClosedController.forward
brain_act.closed.AssemblyBrain.forward
brain.instruction (Sequential.forward)
brain.instruction.0 (Linear.forward)
brain.instruction.1 (GELU.forward)
brain.instruction.2 (Linear.forward)
brain_act.neural.hard
brain_act.closed.AssemblyBrain.observe
brain_act.closed.Camera.grid
brain_act.adapted.Appearance.encode
brain_act.adapted.Appearance.features
brain.adapt.contrast (Sequential.forward)
brain.adapt.contrast.0 (Conv2d.forward)
brain.adapt.contrast.1 (Sigmoid.forward)
brain.adapt.contrast.2 (AvgPool2d.forward)
brain.adapt.contrast.3 (Flatten.forward)
brain.adapt.pose (Linear.forward)
brain.adapt.white (Sequential.forward)
brain.adapt.white.0 (Linear.forward)
brain.adapt.white.1 (Tanh.forward)
brain.adapt.white.2 (Linear.forward)
brain.adapt.flow (Sequential.forward)
brain.adapt.flow.0 (Linear.forward)
brain.adapt.flow.1 (Tanh.forward)
brain.adapt.flow.2 (Linear.forward)
brain.adapt.resize (Upsample.forward)
brain.adapt.palette.ink (Sequential.forward)
brain.adapt.palette.ink.0 (Linear.forward)
brain.adapt.palette.ink.1 (GELU.forward)
brain.adapt.palette.ink.2 (Linear.forward)
brain.adapt.palette.ink (Sequential.forward)
brain.adapt.palette.ink.0 (Linear.forward)
brain.adapt.palette.ink.1 (GELU.forward)
brain.adapt.palette.ink.2 (Linear.forward)
brain_act.closed.Camera.sample
brain.adapt.palette.basis (Sequential.forward)
brain.adapt.palette.basis.0 (Linear.forward)
brain.adapt.palette.basis.1 (SiLU.forward)
brain_act.neural.SceneTokens.forward
brain_act.neural.SceneTokens.fuse
brain_act.neural.SceneTokens.candidates
brain.view.propose (Sequential.forward)
brain.view.propose.0 (Conv2d.forward)
brain.view.propose.1 (SiLU.forward)
brain.view.propose.2 (Conv2d.forward)
brain.view.propose.3 (SiLU.forward)
brain.view.propose.4 (Conv2d.forward)
brain.view.propose.5 (SiLU.forward)
brain.view.propose.6 (Conv2d.forward)
brain.view.propose.7 (SiLU.forward)
brain.view.propose.8 (Conv2d.forward)
brain.view.identify (Sequential.forward)
brain.view.identify.0 (Linear.forward)
brain.view.identify.1 (GELU.forward)
brain.view.identify.2 (Linear.forward)
brain.view.identify.3 (GELU.forward)
brain.view.identify.4 (Linear.forward)
brain_act.closed.SceneValue.forward
brain.site.support (Embedding.forward)
brain.site.score (Linear.forward)
brain_act.neural.hard
brain_act.neural.hard
brain.site.refine (Linear.forward)
brain.site.location (Linear.forward)
brain.board.window (Linear.forward)
brain_act.closed.Camera.sample
brain.adapt.palette.basis (Sequential.forward)
brain.adapt.palette.basis.0 (Linear.forward)
brain.adapt.palette.basis.1 (SiLU.forward)
brain_act.neural.LocalBoard.compare
brain.board.verify (Sequential.forward)
brain.board.verify.0 (Conv2d.forward)
brain.board.verify.1 (SiLU.forward)
brain.board.verify.2 (Conv2d.forward)
brain.board.verify.3 (SiLU.forward)
brain.board.verify.4 (Conv2d.forward)
brain.board.verify.5 (SiLU.forward)
brain.board.verify.6 (Flatten.forward)
brain.board.verify.7 (Sequential.forward)
brain.board.verify.7.0 (Linear.forward)
brain.board.verify.7.1 (GELU.forward)
brain.board.verify.7.2 (Linear.forward)
brain_act.closed.ComparisonBrain.rest
brain_act.closed.PairedRest.forward
brain.idle.classify (Sequential.forward)
brain.idle.classify.0 (Linear.forward)
brain.idle.classify.1 (GELU.forward)
brain.idle.classify.2 (Linear.forward)
brain_act.closed.SceneMemory.forward
brain.trace.gru (GRU.forward)
brain.trace.verdict (Linear.forward)
brain_act.neural.hard
brain.judge (Sequential.forward)
brain.judge.0 (Linear.forward)
brain.judge.1 (GELU.forward)
brain.judge.2 (Linear.forward)
brain_act.neural.hard
brain.recurrent (Linear.forward)
brain_act.neural.hard
brain.penalty (Sequential.forward)
brain.penalty.0 (Linear.forward)
brain.penalty.1 (GELU.forward)
brain.penalty.2 (Linear.forward)
brain.history (Sequential.forward)
brain.history.0 (Linear.forward)
brain.history.1 (GELU.forward)
brain.history.2 (Linear.forward)
brain_act.neural.hard
brain.value (Sequential.forward)
brain.value.0 (Linear.forward)
brain.value.1 (GELU.forward)
brain.value.2 (Linear.forward)
brain_act.neural.hard
brain.goal (Sequential.forward)
brain.goal.0 (Linear.forward)
brain.goal.1 (GELU.forward)
brain.goal.2 (Linear.forward)
brain_act.neural.hard
brain_act.neural.hard
brain_act.neural.hard
brain_act.neural.hard
brain_act.closed.EventReadout.forward
brain.event.output (Sequential.forward)
brain.event.output.0 (Linear.forward)
brain.event.output.1 (GELU.forward)
brain.event.output.2 (Linear.forward)
brain_act.closed.SensorACT.forward
brain_act.closed.Camera.grid
brain_act.adapted.Appearance.encode
brain_act.adapted.Appearance.features
act.adapt.contrast (Sequential.forward)
act.adapt.contrast.0 (Conv2d.forward)
act.adapt.contrast.1 (Sigmoid.forward)
act.adapt.contrast.2 (AvgPool2d.forward)
act.adapt.contrast.3 (Flatten.forward)
act.adapt.pose (Linear.forward)
act.adapt.white (Sequential.forward)
act.adapt.white.0 (Linear.forward)
act.adapt.white.1 (Tanh.forward)
act.adapt.white.2 (Linear.forward)
act.adapt.flow (Sequential.forward)
act.adapt.flow.0 (Linear.forward)
act.adapt.flow.1 (Tanh.forward)
act.adapt.flow.2 (Linear.forward)
act.adapt.resize (Upsample.forward)
act.adapt.palette.ink (Sequential.forward)
act.adapt.palette.ink.0 (Linear.forward)
act.adapt.palette.ink.1 (GELU.forward)
act.adapt.palette.ink.2 (Linear.forward)
act.adapt.palette.ink (Sequential.forward)
act.adapt.palette.ink.0 (Linear.forward)
act.adapt.palette.ink.1 (GELU.forward)
act.adapt.palette.ink.2 (Linear.forward)
brain_act.closed.Camera.sample
act.adapt.palette.basis (Sequential.forward)
act.adapt.palette.basis.0 (Linear.forward)
act.adapt.palette.basis.1 (SiLU.forward)
brain_act.neural.Wrist.forward
brain_act.neural.Wrist.encode
act.wrist.net (Sequential.forward)
act.wrist.net.0 (Flatten.forward)
act.wrist.net.1 (Linear.forward)
act.wrist.net.2 (GELU.forward)
act.wrist.net.3 (Linear.forward)
act.wrist.net.4 (GELU.forward)
act.wrist.net.5 (Linear.forward)
brain_act.closed.RecurrentAttention.forward
act.servo.summary (Sequential.forward)
act.servo.summary.0 (Linear.forward)
act.servo.summary.1 (GELU.forward)
act.servo.summary.2 (Linear.forward)
brain_act.neural.hard
brain_act.closed.RecurrentAttention.motion
act.servo.scales (Linear.forward)
act.servo.observe (Linear.forward)
act.servo.attend (TransformerEncoderLayer.forward)
act.servo.progress (Linear.forward)
brain_act.neural.hard
act.servo.report (Sequential.forward)
act.servo.report.0 (Linear.forward)
act.servo.report.1 (GELU.forward)
act.servo.report.2 (Linear.forward)
act.servo.gru (GRUCell.forward)
brain_act.neural.hard
brain_act.neural.hard
brain_act.closed.SensorACT.choose
act.select (Sequential.forward)
act.select.0 (Linear.forward)
act.select.1 (GELU.forward)
act.select.2 (Linear.forward)
brain_act.neural.hard
brain_act.neural.Contact.vision
act.contact.read (Sequential.forward)
act.contact.read.0 (Linear.forward)
act.contact.read.1 (GELU.forward)
act.contact.read.2 (Linear.forward)
act.contact.shift (Sequential.forward)
act.contact.shift.0 (Linear.forward)
act.contact.shift.1 (GELU.forward)
act.contact.shift.2 (Linear.forward)
brain_act.neural.hard
act.contact.intent (Sequential.forward)
act.contact.intent.0 (Linear.forward)
act.contact.intent.1 (GELU.forward)
act.contact.intent.2 (Linear.forward)
brain_act.neural.hard
brain_act.autonomous.InHandPolicy.forward
act.policy.values (Sequential.forward)
act.policy.values.0 (Linear.forward)
act.policy.values.1 (SiLU.forward)
act.policy.values.2 (Linear.forward)
act.policy.values.3 (SiLU.forward)
act.policy.values.4 (Linear.forward)
brain_act.neural.hard
brain_act.closed.MissedGrasp.forward
act.observer.confidence (Sequential.forward)
act.observer.confidence.0 (Linear.forward)
act.observer.confidence.1 (Tanh.forward)
act.observer.confidence.2 (Linear.forward)
act.observer.confidence.3 (SiLU.forward)
act.observer.confidence.4 (Linear.forward)
brain_act.neural.hard
act.observer.revision (Linear.forward)
brain_act.neural.hard
brain_act.neural.hard
brain_act.closed.RecurrentAttention.select
act.servo.init (Linear.forward)
act.servo.score (Linear.forward)
act.servo.values (Linear.forward)
brain_act.closed.Camera.sample
act.adapt.palette.basis (Sequential.forward)
act.adapt.palette.basis.0 (Linear.forward)
act.adapt.palette.basis.1 (SiLU.forward)
brain_act.closed.SensorACT.pickup
brain_act.neural.SceneTokens.forward
brain_act.neural.SceneTokens.fuse
brain_act.neural.SceneTokens.candidates
act.attention.propose (Sequential.forward)
act.attention.propose.0 (Conv2d.forward)
act.attention.propose.1 (SiLU.forward)
act.attention.propose.2 (Conv2d.forward)
act.attention.propose.3 (SiLU.forward)
act.attention.propose.4 (Conv2d.forward)
act.attention.propose.5 (SiLU.forward)
act.attention.propose.6 (Conv2d.forward)
act.attention.propose.7 (SiLU.forward)
act.attention.propose.8 (Conv2d.forward)
act.attention.identify (Sequential.forward)
act.attention.identify.0 (Linear.forward)
act.attention.identify.1 (GELU.forward)
act.attention.identify.2 (Linear.forward)
act.attention.identify.3 (GELU.forward)
act.attention.identify.4 (Linear.forward)
brain_act.neural.Readout.forward
act.readout.encode (Sequential.forward)
act.readout.encode.0 (Linear.forward)
act.readout.encode.1 (Tanh.forward)
act.readout.keys (Embedding.forward)
brain_act.neural.hard
act.readout.bank.0 (Linear.forward)
act.readout.bank.1 (Softmax.forward)
act.readout.bank.2 (Linear.forward)
brain_act.neural.Strategy.predict
brain_act.neural.hard
act.strategy.forecast (Sequential.forward)
act.strategy.forecast.0 (Linear.forward)
act.strategy.forecast.1 (GELU.forward)
act.strategy.forecast.2 (Linear.forward)
brain_act.neural.hard
act.contact.intent (Sequential.forward)
act.contact.intent.0 (Linear.forward)
act.contact.intent.1 (GELU.forward)
act.contact.intent.2 (Linear.forward)
brain_act.neural.hard
brain_act.neural.Strategy.forward
act.strategy.preference (Sequential.forward)
act.strategy.preference.0 (Linear.forward)
act.strategy.preference.1 (GELU.forward)
act.strategy.preference.2 (Linear.forward)
brain_act.neural.hard
act.strategy.direction (Linear.forward)
brain_act.neural.hard
act.strategy.effort (Sequential.forward)
act.strategy.effort.0 (Linear.forward)
act.strategy.effort.1 (GELU.forward)
act.strategy.effort.2 (Linear.forward)
brain_act.neural.hard
act.strategy.route (Sequential.forward)
act.strategy.route.0 (Linear.forward)
act.strategy.route.1 (GELU.forward)
act.strategy.route.2 (Linear.forward)
brain_act.neural.hard
act.strategy.variants (Linear.forward)
brain_act.closed.SensorACT.condition
act.encode (Sequential.forward)
act.encode.0 (Linear.forward)
act.encode.1 (Tanh.forward)
act.encode (Sequential.forward)
act.encode.0 (Linear.forward)
act.encode.1 (Tanh.forward)
act.location (Sequential.forward)
act.location.0 (Linear.forward)
act.location.1 (Tanh.forward)
brain_act.closed.outer
brain_act.closed.outer
brain_act.closed.outer
brain_act.closed.outer
brain_act.closed.outer
brain_act.closed.outer
act.decoder.factor (Linear.forward)
brain_act.closed.ChunkReadout.forward
act.decoder.queries (Linear.forward)
act.decoder.appearance (Linear.forward)
act.decoder.joints (Bilinear.forward)
numpy.clip
sim.Sim.step
sim.Sim.advance
mj_step
mj_step
mj_forward
~~~

</details>

## Границы проверки

В floating-v1 произвольны повороты и верхние грани на старте, позиции случайны в зоне генератора pixel_layout внутри радиусов 96–280 мм от оси руки. Ракурсы камер, яркость, оттенок и направление света меняются от сцены к сцене. Смещения креплений входят в обучение и отдельную отладку. Внутри одной сцены свет и крепления постоянны. Изменения основания, произвольные начальные углы руки и перенос на физическую SO-101 в этом счёте не проверены.

Поддерживаются шесть команд. Целевой поворот во всех образцах нулевой, поле поворота отдельно не влияет на движение. Зрительные признаки и двигательные демонстрации частично перенесены из F47. Типы движений заданы архитектурой. Их выбор, продолжение, переключение и выход в суставы выполняются моделью. В коде управления нет внешнего поиска центра или контура, геометрического решения суставных углов, таймера фаз и доступа к демонстрациям.
