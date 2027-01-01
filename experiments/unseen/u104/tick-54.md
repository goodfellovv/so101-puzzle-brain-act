# Один такт из серии U104

Серия с seed `270088324549024044412616320659013090703`, опыт 0, такт 54. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых 281 тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все 41528 команд серии. Итог по [повторной проверке](verified.json) равен 3/10.

## Данные

Команда «Собери подсолнух.» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    5bba5172634ae91d993e7c7c44c32381484ba61bd5951866d71ccec10e72770d
SHA-256 wrist  269827c0c93245819ba229226771643b113bc90d379359a3da92eb057731ca62
q, рад         [0.19987725, -0.97454393, -0.25921372, 1.62983549, -0.69795179, 0.31999829]
```

Мозг получает текст, верхний кадр и собственную память. Решение `continue`, часть 2, грань 0, поворот 0, клетка 2. Место сборки [0.20774089, -0.01201924] м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        [0.19704725, -0.97389323, -0.25619197, 1.62957764, -0.70104903, 0.49001428]
В приводы, рад  [0.19704725, -0.97389323, -0.25619197, 1.62957764, -0.70104903, 0.49001428]
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило 0.00404081 рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

340 записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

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
043  brain.board.verify.judge.base (Sequential.forward)
044  brain.board.verify.judge.base.0 (Linear.forward)
045  brain.board.verify.judge.base.1 (SiLU.forward)
046  brain.board.verify.judge.base.2 (Linear.forward)
047  brain.board.verify.judge.base.3 (SiLU.forward)
048  brain.board.verify.judge.base.4 (Linear.forward)
049  brain.board.verify.judge.student.encode (Sequential.forward)
050  brain.board.verify.judge.student.encode.0 (LayerNorm.forward)
051  brain.board.verify.judge.student.encode.1 (Linear.forward)
052  brain.board.verify.judge.student.encode.2 (SiLU.forward)
053  brain.board.verify.judge.student.encode.3 (Linear.forward)
054  brain.board.verify.judge.student.mix (Sequential.forward)
055  brain.board.verify.judge.student.mix.0 (Linear.forward)
056  brain.board.verify.judge.student.mix.1 (SiLU.forward)
057  brain.board.verify.judge.student.mix.2 (Linear.forward)
058  brain.board.verify.judge.student.mix.3 (SiLU.forward)
059  brain.board.verify.judge.student.quality (Linear.forward)
060  brain.board.verify.judge.student.classify (Linear.forward)
061  brain.board.verify.judge.fuse.gate (Sequential.forward)
062  brain.board.verify.judge.fuse.gate.0 (Linear.forward)
063  brain.board.verify.judge.fuse.gate.1 (SiLU.forward)
064  brain.board.verify.judge.fuse.gate.2 (Linear.forward)
065  brain_act.closed.ComparisonBrain.rest
066  brain_act.closed.PairedRest.forward
067  brain.idle.classify (Sequential.forward)
068  brain.idle.classify.0 (Linear.forward)
069  brain.idle.classify.1 (GELU.forward)
070  brain.idle.classify.2 (Linear.forward)
071  brain_act.closed.Opportunity.forward
072  brain.opportunity.gru (GRU.forward)
073  brain.opportunity.head (Sequential.forward)
074  brain.opportunity.head.0 (Linear.forward)
075  brain.opportunity.head.1 (GELU.forward)
076  brain.opportunity.head.2 (Linear.forward)
077  brain_act.neural.hard
078  brain_act.closed.Outcome.forward
079  brain.outcome.cell (GRU.forward)
080  brain.outcome.gain (Sequential.forward)
081  brain.outcome.gain.0 (Linear.forward)
082  brain.outcome.gain.1 (GELU.forward)
083  brain.outcome.gain.2 (Linear.forward)
084  brain.outcome.finish (Sequential.forward)
085  brain.outcome.finish.0 (Linear.forward)
086  brain.outcome.finish.1 (GELU.forward)
087  brain.outcome.finish.2 (Linear.forward)
088  brain_act.neural.hard
089  brain.goal (Sequential.forward)
090  brain.goal.0 (Linear.forward)
091  brain.goal.1 (GELU.forward)
092  brain.goal.2 (Linear.forward)
093  brain_act.neural.hard
094  brain_act.neural.hard
095  brain_act.neural.hard
096  brain_act.closed.VisualBrain.audit
097  brain_act.closed.SensorACT.forward
098  reference_policy.ReuseGrid.grid
099  brain_act.closed.Camera.sample
100  act.adapt.palette.basis (Sequential.forward)
101  act.adapt.palette.basis.0 (Linear.forward)
102  act.adapt.palette.basis.1 (SiLU.forward)
103  brain_act.neural.Wrist.forward
104  brain_act.neural.Wrist.encode
105  act.wrist.net (Sequential.forward)
106  act.wrist.net.0 (Flatten.forward)
107  act.wrist.net.1 (Linear.forward)
108  act.wrist.net.2 (GELU.forward)
109  act.wrist.net.3 (Linear.forward)
110  act.wrist.net.4 (GELU.forward)
111  act.wrist.net.5 (Linear.forward)
112  brain_act.closed.RecurrentAttention.forward
113  act.servo.summary (Sequential.forward)
114  act.servo.summary.0 (Linear.forward)
115  act.servo.summary.1 (GELU.forward)
116  act.servo.summary.2 (Linear.forward)
117  brain_act.neural.hard
118  brain_act.closed.RecurrentAttention.motion
119  act.servo.scales (Linear.forward)
120  act.servo.observe (Linear.forward)
121  act.servo.attend (TransformerEncoderLayer.forward)
122  act.servo.progress (Linear.forward)
123  brain_act.neural.hard
124  act.servo.report (Sequential.forward)
125  act.servo.report.0 (Linear.forward)
126  act.servo.report.1 (GELU.forward)
127  act.servo.report.2 (Linear.forward)
128  act.servo.gru (GRUCell.forward)
129  brain_act.neural.hard
130  brain_act.neural.hard
131  brain_act.closed.SensorACT.choose
132  act.select (Sequential.forward)
133  act.select.0 (Linear.forward)
134  act.select.1 (GELU.forward)
135  act.select.2 (Linear.forward)
136  brain_act.neural.hard
137  reference_policy.MultiViewACT.contact_view
138  reference_policy.feature
139  reference_policy.MultiViewACT.depth
140  act.contact.shift (Sequential.forward)
141  act.contact.shift.0 (Linear.forward)
142  act.contact.shift.1 (GELU.forward)
143  act.contact.shift.2 (Linear.forward)
144  brain_act.neural.hard
145  act.contact.intent (Sequential.forward)
146  act.contact.intent.0 (Linear.forward)
147  act.contact.intent.1 (GELU.forward)
148  act.contact.intent.2 (Linear.forward)
149  brain_act.neural.hard
150  brain_act.autonomous.InHandPolicy.forward
151  act.policy.values (Sequential.forward)
152  act.policy.values.0 (Linear.forward)
153  act.policy.values.1 (SiLU.forward)
154  act.policy.values.2 (Linear.forward)
155  act.policy.values.3 (SiLU.forward)
156  act.policy.values.4 (Linear.forward)
157  brain_act.neural.hard
158  reference_policy.ResponsiveACT.feedback
159  brain_act.closed.MissedGrasp.forward
160  act.observer.confidence (Sequential.forward)
161  act.observer.confidence.0 (Linear.forward)
162  act.observer.confidence.1 (Tanh.forward)
163  act.observer.confidence.2 (Linear.forward)
164  act.observer.confidence.3 (SiLU.forward)
165  act.observer.confidence.4 (Linear.forward)
166  brain_act.neural.hard
167  act.observer.revision (Linear.forward)
168  brain_act.neural.hard
169  brain_act.neural.hard
170  act.history.encode (Sequential.forward)
171  act.history.encode.0 (Linear.forward)
172  act.history.encode.1 (SiLU.forward)
173  act.history.memory (GRU.forward)
174  act.history.score (Linear.forward)
175  brain_act.neural.hard
176  act.revision.vote (Sequential.forward)
177  act.revision.vote.0 (Linear.forward)
178  act.revision.vote.1 (SiLU.forward)
179  act.revision.vote.2 (Linear.forward)
180  brain_act.neural.hard
181  brain_act.neural.hard
182  brain_act.closed.RecurrentAttention.select
183  act.servo.init (Linear.forward)
184  act.servo.score (Linear.forward)
185  act.servo.values (Linear.forward)
186  brain_act.closed.Camera.sample
187  act.adapt.palette.basis (Sequential.forward)
188  act.adapt.palette.basis.0 (Linear.forward)
189  act.adapt.palette.basis.1 (SiLU.forward)
190  reference_policy.FocusACT.pickup
191  brain_act.neural.SceneTokens.fuse
192  brain_act.catalogue.CatalogueView.retrieve
193  act.attention.propose.encoder (Sequential.forward)
194  act.attention.propose.encoder.0 (Conv2d.forward)
195  act.attention.propose.encoder.1 (SiLU.forward)
196  act.attention.propose.encoder.2 (Conv2d.forward)
197  act.attention.propose.encoder.3 (SiLU.forward)
198  act.attention.propose.encoder.4 (Conv2d.forward)
199  act.attention.propose.encoder.5 (SiLU.forward)
200  act.attention.propose.encoder.6 (Conv2d.forward)
201  act.attention.propose.encoder.7 (SiLU.forward)
202  act.attention.propose.encoder.8 (Conv2d.forward)
203  act.attention.propose.head.vote (Sequential.forward)
204  act.attention.propose.head.vote.0 (Linear.forward)
205  act.attention.propose.head.vote.1 (SiLU.forward)
206  act.attention.propose.head.vote.2 (Linear.forward)
207  act.attention.propose.head.vote.3 (SiLU.forward)
208  act.attention.propose.head.vote.4 (Linear.forward)
209  act.attention.propose.head.residual (Linear.forward)
210  act.attention.local (MaxPool2d.forward)
211  brain_act.catalogue.PictureAttention.forward
212  brain_act.catalogue.PictureAttention.query
213  brain_act.catalogue.VisibleAttention.encode
214  act.attention.appearance.visible (Sequential.forward)
215  act.attention.appearance.visible.0 (Linear.forward)
216  act.attention.appearance.visible.1 (SiLU.forward)
217  act.attention.appearance.visible.2 (Linear.forward)
218  brain_act.catalogue.VisibleAttention.classify
219  brain_act.catalogue.Inventory.signals
220  brain_act.catalogue.Evidence.combine
221  brain_act.catalogue.Evidence.forward
222  act.attention.evidence (Sequential.forward)
223  act.attention.evidence.0 (Linear.forward)
224  act.attention.evidence.1 (SiLU.forward)
225  act.attention.evidence.2 (Linear.forward)
226  act.attention.evidence.3 (SiLU.forward)
227  act.attention.evidence.4 (Linear.forward)
228  act.focus.read (Sequential.forward)
229  act.focus.read.0 (Conv2d.forward)
230  act.focus.read.1 (SiLU.forward)
231  act.focus.read.2 (Conv2d.forward)
232  act.focus.read.3 (SiLU.forward)
233  act.focus.read.4 (Conv2d.forward)
234  act.focus.read.5 (SiLU.forward)
235  act.focus.read.6 (Conv2d.forward)
236  act.focus.read.7 (SiLU.forward)
237  act.focus.read.8 (Flatten.forward)
238  act.focus.decode (Sequential.forward)
239  act.focus.decode.0 (Linear.forward)
240  act.focus.decode.1 (SiLU.forward)
241  act.focus.decode.2 (Linear.forward)
242  act.focus.branches.0.appearance (Sequential.forward)
243  act.focus.branches.0.appearance.0 (LayerNorm.forward)
244  act.focus.branches.0.appearance.1 (Linear.forward)
245  act.focus.branches.0.appearance.2 (SiLU.forward)
246  act.focus.branches.0.mix (Sequential.forward)
247  act.focus.branches.0.mix.0 (Linear.forward)
248  act.focus.branches.0.mix.1 (SiLU.forward)
249  act.focus.branches.0.mix.2 (Linear.forward)
250  act.focus.branches.1.appearance (Sequential.forward)
251  act.focus.branches.1.appearance.0 (LayerNorm.forward)
252  act.focus.branches.1.appearance.1 (Linear.forward)
253  act.focus.branches.1.appearance.2 (SiLU.forward)
254  act.focus.branches.1.mix (Sequential.forward)
255  act.focus.branches.1.mix.0 (Linear.forward)
256  act.focus.branches.1.mix.1 (SiLU.forward)
257  act.focus.branches.1.mix.2 (Linear.forward)
258  act.focus.branches.2.appearance (Sequential.forward)
259  act.focus.branches.2.appearance.0 (LayerNorm.forward)
260  act.focus.branches.2.appearance.1 (Linear.forward)
261  act.focus.branches.2.appearance.2 (SiLU.forward)
262  act.focus.branches.2.mix (Sequential.forward)
263  act.focus.branches.2.mix.0 (Linear.forward)
264  act.focus.branches.2.mix.1 (SiLU.forward)
265  act.focus.branches.2.mix.2 (Linear.forward)
266  act.focus.branches.3.appearance (Sequential.forward)
267  act.focus.branches.3.appearance.0 (LayerNorm.forward)
268  act.focus.branches.3.appearance.1 (Linear.forward)
269  act.focus.branches.3.appearance.2 (SiLU.forward)
270  act.focus.branches.3.mix (Sequential.forward)
271  act.focus.branches.3.mix.0 (Linear.forward)
272  act.focus.branches.3.mix.1 (SiLU.forward)
273  act.focus.branches.3.mix.2 (Linear.forward)
274  brain_act.neural.Readout.forward
275  act.readout.encode (Sequential.forward)
276  act.readout.encode.0 (Linear.forward)
277  act.readout.encode.1 (Tanh.forward)
278  act.readout.keys (Embedding.forward)
279  brain_act.neural.hard
280  act.readout.bank.0 (Linear.forward)
281  act.readout.bank.1 (Softmax.forward)
282  act.readout.bank.2 (Linear.forward)
283  brain_act.neural.Strategy.predict
284  brain_act.neural.hard
285  act.strategy.forecast (Sequential.forward)
286  act.strategy.forecast.0 (Linear.forward)
287  act.strategy.forecast.1 (GELU.forward)
288  act.strategy.forecast.2 (Linear.forward)
289  brain_act.neural.hard
290  act.contact.intent (Sequential.forward)
291  act.contact.intent.0 (Linear.forward)
292  act.contact.intent.1 (GELU.forward)
293  act.contact.intent.2 (Linear.forward)
294  brain_act.neural.hard
295  brain_act.neural.Strategy.forward
296  act.strategy.preference (Sequential.forward)
297  act.strategy.preference.0 (Linear.forward)
298  act.strategy.preference.1 (GELU.forward)
299  act.strategy.preference.2 (Linear.forward)
300  brain_act.neural.hard
301  act.strategy.direction (Linear.forward)
302  brain_act.neural.hard
303  act.strategy.effort (Sequential.forward)
304  act.strategy.effort.0 (Linear.forward)
305  act.strategy.effort.1 (GELU.forward)
306  act.strategy.effort.2 (Linear.forward)
307  brain_act.neural.hard
308  act.strategy.route (Sequential.forward)
309  act.strategy.route.0 (Linear.forward)
310  act.strategy.route.1 (GELU.forward)
311  act.strategy.route.2 (Linear.forward)
312  brain_act.neural.hard
313  act.strategy.variants (Linear.forward)
314  brain_act.closed.SensorACT.condition
315  act.encode (Sequential.forward)
316  act.encode.0 (Linear.forward)
317  act.encode.1 (Tanh.forward)
318  act.encode (Sequential.forward)
319  act.encode.0 (Linear.forward)
320  act.encode.1 (Tanh.forward)
321  act.location (Sequential.forward)
322  act.location.0 (Linear.forward)
323  act.location.1 (Tanh.forward)
324  brain_act.closed.outer
325  brain_act.closed.outer
326  brain_act.closed.outer
327  brain_act.closed.outer
328  brain_act.closed.outer
329  brain_act.closed.outer
330  act.decoder.factor (Linear.forward)
331  brain_act.closed.ChunkReadout.forward
332  act.decoder.queries (Linear.forward)
333  act.decoder.appearance (Linear.forward)
334  act.decoder.joints (Bilinear.forward)
335  numpy.clip
336  sim.Sim.step
337  sim.Sim.advance
338  mj_step
339  mj_step
340  mj_forward
```
