# Один такт из серии U15

Серия с seed `272522991527231838312538396899656576985`, опыт 0, такт 54. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых 281 тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все 37646 команд серии. Итог по [повторной проверке](verified.json) равен 6/10.

## Данные

Команда «Собери грузовик.» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    081f304d6759d412a37317a2fbfb07bea3b1ffa6e692d8cca9043a27ed0f371a
SHA-256 wrist  573a801178cae6d6d073806b3c27bfb8c80a54fe6d103bc1e5693af96b793e80
q, рад         [0.19987725, -0.97454393, -0.25921372, 1.62983549, -0.69795179, 0.31999829]
```

Мозг получает текст, верхний кадр и собственную память. Решение `continue`, часть 1, грань 3, поворот 0, клетка 1. Место сборки [0.18800186, 0.08599999] м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        [0.19826820, -0.97088826, -0.25876307, 1.62852085, -0.69417125, 0.49000943]
В приводы, рад  [0.19826820, -0.97088826, -0.25876307, 1.62852085, -0.69417125, 0.49000943]
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило 0.00909621 рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

273 записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

```text
001  neural_trial.control_tick
002  neural_trial.observe
003  sim.Sim.frames
004  Renderer.update_scene
005  Renderer.render
006  Renderer.update_scene
007  Renderer.render
008  from_numpy
009  from_numpy
010  tensor
011  brain_act.closed.ClosedController.forward
012  brain_act.kit.KitBrain.forward
013  reference_policy.CommandMemory.forward
014  brain_act.neural.hard
015  brain_act.kit.KitBrain.observe
016  reference_policy.ReuseGrid.grid
017  brain.board.window (Linear.forward)
018  brain_act.closed.Camera.sample
019  brain.adapt.palette.basis (Sequential.forward)
020  brain.adapt.palette.basis.0 (Linear.forward)
021  brain.adapt.palette.basis.1 (SiLU.forward)
022  brain_act.neural.LocalBoard.compare
023  brain_act.placement.PatchVerifier.forward
024  brain_act.placement.PatchVerifier.features
025  brain_act.placement.PatchVerifier.attend
026  brain_act.placement.PatchVerifier.attend
027  brain_act.placement.PatchVerifier.features.<locals>.split
028  brain_act.placement.PatchVerifier.features.<locals>.split
029  brain_act.placement.PatchVerifier.attend
030  brain.board.verify.encoder (Sequential.forward)
031  brain.board.verify.encoder.0 (Conv2d.forward)
032  brain.board.verify.encoder.1 (SiLU.forward)
033  brain.board.verify.encoder.2 (Conv2d.forward)
034  brain.board.verify.encoder.3 (SiLU.forward)
035  brain.board.verify.encoder.4 (Conv2d.forward)
036  brain.board.verify.encoder.5 (SiLU.forward)
037  brain.board.verify.encoder.6 (Flatten.forward)
038  brain.board.verify.encoder.7 (Sequential.forward)
039  brain.board.verify.encoder.7.0 (Linear.forward)
040  brain.board.verify.encoder.7.1 (GELU.forward)
041  brain.board.verify.encoder.7.2 (Linear.forward)
042  brain_act.placement.PatchVerifier.classify
043  brain.board.verify.judge (Sequential.forward)
044  brain.board.verify.judge.0 (Linear.forward)
045  brain.board.verify.judge.1 (SiLU.forward)
046  brain.board.verify.judge.2 (Linear.forward)
047  brain.board.verify.judge.3 (SiLU.forward)
048  brain.board.verify.judge.4 (Linear.forward)
049  brain_act.closed.ComparisonBrain.rest
050  brain_act.closed.PairedRest.forward
051  brain.idle.classify (Sequential.forward)
052  brain.idle.classify.0 (Linear.forward)
053  brain.idle.classify.1 (GELU.forward)
054  brain.idle.classify.2 (Linear.forward)
055  brain_act.closed.Opportunity.forward
056  brain.opportunity.gru (GRU.forward)
057  brain.opportunity.head (Sequential.forward)
058  brain.opportunity.head.0 (Linear.forward)
059  brain.opportunity.head.1 (GELU.forward)
060  brain.opportunity.head.2 (Linear.forward)
061  brain_act.neural.hard
062  brain_act.closed.Outcome.forward
063  brain.outcome.cell (GRU.forward)
064  brain.outcome.gain (Sequential.forward)
065  brain.outcome.gain.0 (Linear.forward)
066  brain.outcome.gain.1 (GELU.forward)
067  brain.outcome.gain.2 (Linear.forward)
068  brain.outcome.finish (Sequential.forward)
069  brain.outcome.finish.0 (Linear.forward)
070  brain.outcome.finish.1 (GELU.forward)
071  brain.outcome.finish.2 (Linear.forward)
072  brain_act.neural.hard
073  brain.goal (Sequential.forward)
074  brain.goal.0 (Linear.forward)
075  brain.goal.1 (GELU.forward)
076  brain.goal.2 (Linear.forward)
077  brain_act.neural.hard
078  brain_act.neural.hard
079  brain_act.neural.hard
080  brain_act.closed.VisualBrain.audit
081  brain_act.closed.SensorACT.forward
082  reference_policy.ReuseGrid.grid
083  brain_act.closed.Camera.sample
084  act.adapt.palette.basis (Sequential.forward)
085  act.adapt.palette.basis.0 (Linear.forward)
086  act.adapt.palette.basis.1 (SiLU.forward)
087  brain_act.neural.Wrist.forward
088  brain_act.neural.Wrist.encode
089  act.wrist.net (Sequential.forward)
090  act.wrist.net.0 (Flatten.forward)
091  act.wrist.net.1 (Linear.forward)
092  act.wrist.net.2 (GELU.forward)
093  act.wrist.net.3 (Linear.forward)
094  act.wrist.net.4 (GELU.forward)
095  act.wrist.net.5 (Linear.forward)
096  brain_act.closed.RecurrentAttention.forward
097  act.servo.summary (Sequential.forward)
098  act.servo.summary.0 (Linear.forward)
099  act.servo.summary.1 (GELU.forward)
100  act.servo.summary.2 (Linear.forward)
101  brain_act.neural.hard
102  brain_act.closed.RecurrentAttention.motion
103  act.servo.scales (Linear.forward)
104  act.servo.observe (Linear.forward)
105  act.servo.attend (TransformerEncoderLayer.forward)
106  act.servo.progress (Linear.forward)
107  brain_act.neural.hard
108  act.servo.report (Sequential.forward)
109  act.servo.report.0 (Linear.forward)
110  act.servo.report.1 (GELU.forward)
111  act.servo.report.2 (Linear.forward)
112  act.servo.gru (GRUCell.forward)
113  brain_act.neural.hard
114  brain_act.neural.hard
115  brain_act.closed.SensorACT.choose
116  act.select (Sequential.forward)
117  act.select.0 (Linear.forward)
118  act.select.1 (GELU.forward)
119  act.select.2 (Linear.forward)
120  brain_act.neural.hard
121  reference_policy.MultiViewACT.contact_view
122  reference_policy.feature
123  reference_policy.MultiViewACT.depth
124  act.contact.shift (Sequential.forward)
125  act.contact.shift.0 (Linear.forward)
126  act.contact.shift.1 (GELU.forward)
127  act.contact.shift.2 (Linear.forward)
128  brain_act.neural.hard
129  act.contact.intent (Sequential.forward)
130  act.contact.intent.0 (Linear.forward)
131  act.contact.intent.1 (GELU.forward)
132  act.contact.intent.2 (Linear.forward)
133  brain_act.neural.hard
134  brain_act.autonomous.InHandPolicy.forward
135  act.policy.values (Sequential.forward)
136  act.policy.values.0 (Linear.forward)
137  act.policy.values.1 (SiLU.forward)
138  act.policy.values.2 (Linear.forward)
139  act.policy.values.3 (SiLU.forward)
140  act.policy.values.4 (Linear.forward)
141  brain_act.neural.hard
142  brain_act.closed.MissedGrasp.forward
143  act.observer.confidence (Sequential.forward)
144  act.observer.confidence.0 (Linear.forward)
145  act.observer.confidence.1 (Tanh.forward)
146  act.observer.confidence.2 (Linear.forward)
147  act.observer.confidence.3 (SiLU.forward)
148  act.observer.confidence.4 (Linear.forward)
149  brain_act.neural.hard
150  act.observer.revision (Linear.forward)
151  brain_act.neural.hard
152  brain_act.neural.hard
153  brain_act.closed.RecurrentAttention.select
154  act.servo.init (Linear.forward)
155  act.servo.score (Linear.forward)
156  act.servo.values (Linear.forward)
157  brain_act.closed.Camera.sample
158  act.adapt.palette.basis (Sequential.forward)
159  act.adapt.palette.basis.0 (Linear.forward)
160  act.adapt.palette.basis.1 (SiLU.forward)
161  reference_policy.FocusACT.pickup
162  brain_act.neural.SceneTokens.fuse
163  brain_act.catalogue.CatalogueView.retrieve
164  act.attention.propose (Sequential.forward)
165  act.attention.propose.0 (Conv2d.forward)
166  act.attention.propose.1 (SiLU.forward)
167  act.attention.propose.2 (Conv2d.forward)
168  act.attention.propose.3 (SiLU.forward)
169  act.attention.propose.4 (Conv2d.forward)
170  act.attention.propose.5 (SiLU.forward)
171  act.attention.propose.6 (Conv2d.forward)
172  act.attention.propose.7 (SiLU.forward)
173  act.attention.propose.8 (Conv2d.forward)
174  act.attention.local (MaxPool2d.forward)
175  brain_act.catalogue.PictureAttention.forward
176  brain_act.catalogue.PictureAttention.query
177  brain_act.catalogue.VisibleAttention.encode
178  act.attention.appearance.visible (Sequential.forward)
179  act.attention.appearance.visible.0 (Linear.forward)
180  act.attention.appearance.visible.1 (SiLU.forward)
181  act.attention.appearance.visible.2 (Linear.forward)
182  brain_act.catalogue.VisibleAttention.classify
183  brain_act.catalogue.Inventory.signals
184  brain_act.catalogue.Evidence.combine
185  brain_act.catalogue.Evidence.forward
186  act.attention.evidence (Sequential.forward)
187  act.attention.evidence.0 (Linear.forward)
188  act.attention.evidence.1 (SiLU.forward)
189  act.attention.evidence.2 (Linear.forward)
190  act.attention.evidence.3 (SiLU.forward)
191  act.attention.evidence.4 (Linear.forward)
192  reference_policy.Focus.forward
193  act.focus.read (Sequential.forward)
194  act.focus.read.0 (Conv2d.forward)
195  act.focus.read.1 (SiLU.forward)
196  act.focus.read.2 (Conv2d.forward)
197  act.focus.read.3 (SiLU.forward)
198  act.focus.read.4 (Conv2d.forward)
199  act.focus.read.5 (SiLU.forward)
200  act.focus.read.6 (Conv2d.forward)
201  act.focus.read.7 (SiLU.forward)
202  act.focus.read.8 (Flatten.forward)
203  act.focus.decode (Sequential.forward)
204  act.focus.decode.0 (Linear.forward)
205  act.focus.decode.1 (SiLU.forward)
206  act.focus.decode.2 (Linear.forward)
207  brain_act.neural.Readout.forward
208  act.readout.encode (Sequential.forward)
209  act.readout.encode.0 (Linear.forward)
210  act.readout.encode.1 (Tanh.forward)
211  act.readout.keys (Embedding.forward)
212  brain_act.neural.hard
213  act.readout.bank.0 (Linear.forward)
214  act.readout.bank.1 (Softmax.forward)
215  act.readout.bank.2 (Linear.forward)
216  brain_act.neural.Strategy.predict
217  brain_act.neural.hard
218  act.strategy.forecast (Sequential.forward)
219  act.strategy.forecast.0 (Linear.forward)
220  act.strategy.forecast.1 (GELU.forward)
221  act.strategy.forecast.2 (Linear.forward)
222  brain_act.neural.hard
223  act.contact.intent (Sequential.forward)
224  act.contact.intent.0 (Linear.forward)
225  act.contact.intent.1 (GELU.forward)
226  act.contact.intent.2 (Linear.forward)
227  brain_act.neural.hard
228  brain_act.neural.Strategy.forward
229  act.strategy.preference (Sequential.forward)
230  act.strategy.preference.0 (Linear.forward)
231  act.strategy.preference.1 (GELU.forward)
232  act.strategy.preference.2 (Linear.forward)
233  brain_act.neural.hard
234  act.strategy.direction (Linear.forward)
235  brain_act.neural.hard
236  act.strategy.effort (Sequential.forward)
237  act.strategy.effort.0 (Linear.forward)
238  act.strategy.effort.1 (GELU.forward)
239  act.strategy.effort.2 (Linear.forward)
240  brain_act.neural.hard
241  act.strategy.route (Sequential.forward)
242  act.strategy.route.0 (Linear.forward)
243  act.strategy.route.1 (GELU.forward)
244  act.strategy.route.2 (Linear.forward)
245  brain_act.neural.hard
246  act.strategy.variants (Linear.forward)
247  brain_act.closed.SensorACT.condition
248  act.encode (Sequential.forward)
249  act.encode.0 (Linear.forward)
250  act.encode.1 (Tanh.forward)
251  act.encode (Sequential.forward)
252  act.encode.0 (Linear.forward)
253  act.encode.1 (Tanh.forward)
254  act.location (Sequential.forward)
255  act.location.0 (Linear.forward)
256  act.location.1 (Tanh.forward)
257  brain_act.closed.outer
258  brain_act.closed.outer
259  brain_act.closed.outer
260  brain_act.closed.outer
261  brain_act.closed.outer
262  brain_act.closed.outer
263  act.decoder.factor (Linear.forward)
264  brain_act.closed.ChunkReadout.forward
265  act.decoder.queries (Linear.forward)
266  act.decoder.appearance (Linear.forward)
267  act.decoder.joints (Bilinear.forward)
268  numpy.clip
269  sim.Sim.step
270  sim.Sim.advance
271  mj_step
272  mj_step
273  mj_forward
```
