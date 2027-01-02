# Один такт из серии U285

Серия с seed `214870354497304575922921206524881385567`, опыт 0, такт 54. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых 281 тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все 41381 команд серии. Итог по [повторной проверке](verified.json) равен 8/10.

## Данные

Команда «Собери чайник.» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    672a4904ded61d4041af1eaadab9b73f6efd9f49c0a3ebd6ffd6430e62a88959
SHA-256 wrist  5231bd0557b3693112deab401b87ffe5a2d123f7f3e6c4251e21d0efaa8bc3de
q, рад         [0.19987725, -0.97454393, -0.25921372, 1.62983549, -0.69795179, 0.31999829]
```

Мозг получает текст, верхний кадр и собственную память. Решение `continue`, часть 0, грань 0, поворот 0, клетка 0. Место сборки [0.19762567, -0.00641058] м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        [0.20109612, -0.97206885, -0.25746387, 1.62905455, -0.69450784, 0.49000016]
В приводы, рад  [0.20109612, -0.97206885, -0.25746387, 1.62905455, -0.69450784, 0.49000016]
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило 0.00860184 рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

460 записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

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
013  brain_act.phrase_policy.LocalPhrases.forward
014  brain_act.phrase_policy.ByteAttention.forward
015  brain_act.phrase_policy.ByteAttention.encode
016  brain.instruction.encoder.byte (Embedding.forward)
017  brain.instruction.encoder.filters (Sequential.forward)
018  brain.instruction.encoder.filters.0 (Conv1d.forward)
019  brain.instruction.encoder.filters.1 (SiLU.forward)
020  brain.instruction.encoder.filters.2 (Conv1d.forward)
021  brain.instruction.encoder.filters.3 (SiLU.forward)
022  brain.instruction.encoder.key (Linear.forward)
023  brain_act.neural.hard
024  brain_act.kit.KitBrain.observe
025  reference_policy.ReuseGrid.grid
026  brain.board.window (Linear.forward)
027  brain_act.closed.Camera.sample
028  brain.adapt.palette.basis (Sequential.forward)
029  brain.adapt.palette.basis.0 (Linear.forward)
030  brain.adapt.palette.basis.1 (SiLU.forward)
031  brain_act.neural.LocalBoard.compare
032  brain_act.placement.PatchVerifier.forward
033  brain_act.placement.PatchVerifier.features
034  brain_act.placement.PatchVerifier.attend
035  brain_act.placement.PatchVerifier.attend
036  brain_act.placement.PatchVerifier.features.<locals>.split
037  brain_act.placement.PatchVerifier.features.<locals>.split
038  brain_act.placement.PatchVerifier.attend
039  brain.board.verify.encoder (Sequential.forward)
040  brain.board.verify.encoder.0 (Conv2d.forward)
041  brain.board.verify.encoder.1 (SiLU.forward)
042  brain.board.verify.encoder.2 (Conv2d.forward)
043  brain.board.verify.encoder.3 (SiLU.forward)
044  brain.board.verify.encoder.4 (Conv2d.forward)
045  brain.board.verify.encoder.5 (SiLU.forward)
046  brain.board.verify.encoder.6 (Flatten.forward)
047  brain.board.verify.encoder.7 (Sequential.forward)
048  brain.board.verify.encoder.7.0 (Linear.forward)
049  brain.board.verify.encoder.7.1 (GELU.forward)
050  brain.board.verify.encoder.7.2 (Linear.forward)
051  brain_act.placement.PatchVerifier.classify
052  brain_act.reliability.Mixture.forward
053  brain_act.reliability.Mixture.evidence
054  brain.board.verify.judge.base (Sequential.forward)
055  brain.board.verify.judge.base.0 (Linear.forward)
056  brain.board.verify.judge.base.1 (SiLU.forward)
057  brain.board.verify.judge.base.2 (Linear.forward)
058  brain.board.verify.judge.base.3 (SiLU.forward)
059  brain.board.verify.judge.base.4 (Linear.forward)
060  brain_act.reliability.Relations.forward
061  brain.board.verify.judge.student.encode (Sequential.forward)
062  brain.board.verify.judge.student.encode.0 (LayerNorm.forward)
063  brain.board.verify.judge.student.encode.1 (Linear.forward)
064  brain.board.verify.judge.student.encode.2 (SiLU.forward)
065  brain.board.verify.judge.student.encode.3 (Linear.forward)
066  brain.board.verify.judge.student.mix (Sequential.forward)
067  brain.board.verify.judge.student.mix.0 (Linear.forward)
068  brain.board.verify.judge.student.mix.1 (SiLU.forward)
069  brain.board.verify.judge.student.mix.2 (Linear.forward)
070  brain.board.verify.judge.student.mix.3 (SiLU.forward)
071  brain.board.verify.judge.student.quality (Linear.forward)
072  brain.board.verify.judge.student.classify (Linear.forward)
073  brain_act.reliability.Reliability.forward
074  brain.board.verify.judge.fuse.gate (Sequential.forward)
075  brain.board.verify.judge.fuse.gate.0 (Linear.forward)
076  brain.board.verify.judge.fuse.gate.1 (SiLU.forward)
077  brain.board.verify.judge.fuse.gate.2 (Linear.forward)
078  brain_act.closed.ComparisonBrain.rest
079  brain_act.closed.PairedRest.forward
080  brain.idle.classify (Sequential.forward)
081  brain.idle.classify.0 (Linear.forward)
082  brain.idle.classify.1 (GELU.forward)
083  brain.idle.classify.2 (Linear.forward)
084  brain_act.closed.Opportunity.forward
085  brain.opportunity.gru (GRU.forward)
086  brain.opportunity.head (Sequential.forward)
087  brain.opportunity.head.0 (Linear.forward)
088  brain.opportunity.head.1 (GELU.forward)
089  brain.opportunity.head.2 (Linear.forward)
090  brain_act.neural.hard
091  brain_act.closed.Outcome.forward
092  brain.outcome.cell (GRU.forward)
093  brain.outcome.gain (Sequential.forward)
094  brain.outcome.gain.0 (Linear.forward)
095  brain.outcome.gain.1 (GELU.forward)
096  brain.outcome.gain.2 (Linear.forward)
097  brain.outcome.finish (Sequential.forward)
098  brain.outcome.finish.0 (Linear.forward)
099  brain.outcome.finish.1 (GELU.forward)
100  brain.outcome.finish.2 (Linear.forward)
101  brain_act.neural.hard
102  brain.goal (Sequential.forward)
103  brain.goal.0 (Linear.forward)
104  brain.goal.1 (GELU.forward)
105  brain.goal.2 (Linear.forward)
106  brain_act.neural.hard
107  brain_act.neural.hard
108  brain_act.neural.hard
109  brain_act.closed.VisualBrain.audit
110  brain_act.corrective_policy.CorrectiveACT.forward
111  brain_act.closed.SensorACT.forward
112  brain_act.corrective_policy.CorrectiveACT.adapt
113  reference_policy.ReuseGrid.grid
114  brain_act.corrective_policy.CorrectiveACT.adapt
115  brain_act.closed.Camera.sample
116  act.core.adapt.palette.basis (Sequential.forward)
117  act.core.adapt.palette.basis.0 (Linear.forward)
118  act.core.adapt.palette.basis.1 (SiLU.forward)
119  brain_act.corrective_policy.CorrectiveACT.wrist
120  brain_act.neural.Wrist.forward
121  brain_act.neural.Wrist.encode
122  act.core.wrist.net (Sequential.forward)
123  act.core.wrist.net.0 (Flatten.forward)
124  act.core.wrist.net.1 (Linear.forward)
125  act.core.wrist.net.2 (GELU.forward)
126  act.core.wrist.net.3 (Linear.forward)
127  act.core.wrist.net.4 (GELU.forward)
128  act.core.wrist.net.5 (Linear.forward)
129  brain_act.corrective_policy.CorrectiveACT.servo
130  brain_act.closed.RecurrentAttention.forward
131  act.core.servo.summary (Sequential.forward)
132  act.core.servo.summary.0 (Linear.forward)
133  act.core.servo.summary.1 (GELU.forward)
134  act.core.servo.summary.2 (Linear.forward)
135  brain_act.neural.hard
136  brain_act.closed.RecurrentAttention.motion
137  act.core.servo.scales (Linear.forward)
138  act.core.servo.observe (Linear.forward)
139  act.core.servo.attend (TransformerEncoderLayer.forward)
140  act.core.servo.progress (Linear.forward)
141  brain_act.neural.hard
142  act.core.servo.report (Sequential.forward)
143  act.core.servo.report.0 (Linear.forward)
144  act.core.servo.report.1 (GELU.forward)
145  act.core.servo.report.2 (Linear.forward)
146  act.core.servo.gru (GRUCell.forward)
147  brain_act.neural.hard
148  brain_act.neural.hard
149  brain_act.corrective_policy.CorrectiveACT.choose
150  brain_act.closed.SensorACT.choose
151  act.core.select (Sequential.forward)
152  act.core.select.0 (Linear.forward)
153  act.core.select.1 (GELU.forward)
154  act.core.select.2 (Linear.forward)
155  brain_act.neural.hard
156  reference_policy.MultiViewACT.contact_view
157  reference_policy.feature
158  reference_policy.MultiViewACT.depth
159  act.core.contact.shift (Sequential.forward)
160  act.core.contact.shift.0 (Linear.forward)
161  act.core.contact.shift.1 (GELU.forward)
162  act.core.contact.shift.2 (Linear.forward)
163  brain_act.neural.hard
164  act.core.contact.intent (Sequential.forward)
165  act.core.contact.intent.0 (Linear.forward)
166  act.core.contact.intent.1 (GELU.forward)
167  act.core.contact.intent.2 (Linear.forward)
168  brain_act.neural.hard
169  brain_act.autonomous.InHandPolicy.forward
170  act.core.policy.values (Sequential.forward)
171  act.core.policy.values.0 (Linear.forward)
172  act.core.policy.values.1 (SiLU.forward)
173  act.core.policy.values.2 (Linear.forward)
174  act.core.policy.values.3 (SiLU.forward)
175  act.core.policy.values.4 (Linear.forward)
176  brain_act.neural.hard
177  brain_act.corrective_policy.CorrectiveACT.feedback
178  reference_policy.ResponsiveACT.feedback
179  brain_act.closed.MissedGrasp.forward
180  act.core.observer.confidence (Sequential.forward)
181  act.core.observer.confidence.0 (Linear.forward)
182  act.core.observer.confidence.1 (Tanh.forward)
183  act.core.observer.confidence.2 (Linear.forward)
184  act.core.observer.confidence.3 (SiLU.forward)
185  act.core.observer.confidence.4 (Linear.forward)
186  brain_act.neural.hard
187  act.core.observer.revision (Linear.forward)
188  brain_act.neural.hard
189  brain_act.neural.hard
190  brain_act.resistance.History.forward
191  act.core.history.encode (Sequential.forward)
192  act.core.history.encode.0 (Linear.forward)
193  act.core.history.encode.1 (SiLU.forward)
194  act.core.history.memory (GRU.forward)
195  act.core.history.score (Linear.forward)
196  brain_act.neural.hard
197  brain_act.resistance.Revision.forward
198  act.core.revision.vote (Sequential.forward)
199  act.core.revision.vote.0 (Linear.forward)
200  act.core.revision.vote.1 (SiLU.forward)
201  act.core.revision.vote.2 (Linear.forward)
202  brain_act.neural.hard
203  brain_act.neural.hard
204  brain_act.corrective_policy.CorrectiveACT.adapt
205  brain_act.closed.Camera.sample
206  act.core.adapt.palette.basis (Sequential.forward)
207  act.core.adapt.palette.basis.0 (Linear.forward)
208  act.core.adapt.palette.basis.1 (SiLU.forward)
209  brain_act.corrective_policy.CorrectiveACT.pickup
210  reference_policy.FocusACT.pickup
211  brain_act.comparison.ComparativeView.fuse
212  brain_act.neural.SceneTokens.fuse
213  brain_act.comparison.ComparativeView.retrieve
214  brain_act.catalogue.CatalogueView.retrieve
215  brain_act.boundary.Margin.forward
216  act.core.attention.encoder.propose.encoder (Sequential.forward)
217  act.core.attention.encoder.propose.encoder.0 (Conv2d.forward)
218  act.core.attention.encoder.propose.encoder.1 (SiLU.forward)
219  act.core.attention.encoder.propose.encoder.2 (Conv2d.forward)
220  act.core.attention.encoder.propose.encoder.3 (SiLU.forward)
221  act.core.attention.encoder.propose.encoder.4 (Conv2d.forward)
222  act.core.attention.encoder.propose.encoder.5 (SiLU.forward)
223  act.core.attention.encoder.propose.encoder.6 (Conv2d.forward)
224  act.core.attention.encoder.propose.encoder.7 (SiLU.forward)
225  act.core.attention.encoder.propose.encoder.8 (Conv2d.forward)
226  brain_act.boundary.Boundary.forward
227  act.core.attention.encoder.propose.head.vote (Sequential.forward)
228  act.core.attention.encoder.propose.head.vote.0 (Linear.forward)
229  act.core.attention.encoder.propose.head.vote.1 (SiLU.forward)
230  act.core.attention.encoder.propose.head.vote.2 (Linear.forward)
231  act.core.attention.encoder.propose.head.vote.3 (SiLU.forward)
232  act.core.attention.encoder.propose.head.vote.4 (Linear.forward)
233  act.core.attention.encoder.propose.head.residual (Linear.forward)
234  act.core.attention.encoder.local (MaxPool2d.forward)
235  brain_act.catalogue.PictureAttention.forward
236  brain_act.catalogue.PictureAttention.query
237  brain_act.catalogue.VisibleAttention.encode
238  act.core.attention.encoder.appearance.visible (Sequential.forward)
239  act.core.attention.encoder.appearance.visible.0 (Linear.forward)
240  act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
241  act.core.attention.encoder.appearance.visible.2 (Linear.forward)
242  brain_act.catalogue.VisibleAttention.classify
243  brain_act.catalogue.Inventory.signals
244  brain_act.catalogue.Evidence.combine
245  brain_act.catalogue.Evidence.forward
246  act.core.attention.encoder.evidence (Sequential.forward)
247  act.core.attention.encoder.evidence.0 (Linear.forward)
248  act.core.attention.encoder.evidence.1 (SiLU.forward)
249  act.core.attention.encoder.evidence.2 (Linear.forward)
250  act.core.attention.encoder.evidence.3 (SiLU.forward)
251  act.core.attention.encoder.evidence.4 (Linear.forward)
252  brain_act.comparison.ComparativeView.positions
253  brain_act.detail.DetailView.refine
254  brain_act.comparison.ComparativeView.appearance
255  brain_act.catalogue.VisibleAttention.encode
256  act.core.attention.encoder.appearance.visible (Sequential.forward)
257  act.core.attention.encoder.appearance.visible.0 (Linear.forward)
258  act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
259  act.core.attention.encoder.appearance.visible.2 (Linear.forward)
260  brain_act.catalogue.VisibleAttention.classify
261  brain_act.detail.ContrastView.unit
262  brain_act.detail.ContrastView.unit
263  brain_act.comparison.ComparativeView.readings
264  brain_act.comparison.ComparativeView.split_kits
265  brain_act.comparison.ComparativeView.split_kits
266  brain_act.comparison.Comparison.signals
267  brain_act.comparison.ComparativeView.attend
268  brain_act.comparison.Comparison.forward
269  act.core.attention.vote.encode (Sequential.forward)
270  act.core.attention.vote.encode.0 (Linear.forward)
271  act.core.attention.vote.encode.1 (SiLU.forward)
272  act.core.attention.vote.encode.2 (Linear.forward)
273  act.core.attention.vote.encode.3 (SiLU.forward)
274  act.core.attention.vote.vote (Sequential.forward)
275  act.core.attention.vote.vote.0 (Linear.forward)
276  act.core.attention.vote.vote.1 (SiLU.forward)
277  act.core.attention.vote.vote.2 (Linear.forward)
278  brain_act.neural.hard
279  brain_act.comparison.ComparativeView.positions
280  brain_act.pointing.ContextFocus.forward
281  act.core.focus.read (Sequential.forward)
282  act.core.focus.read.0 (Conv2d.forward)
283  act.core.focus.read.1 (SiLU.forward)
284  act.core.focus.read.2 (Conv2d.forward)
285  act.core.focus.read.3 (SiLU.forward)
286  act.core.focus.read.4 (Conv2d.forward)
287  act.core.focus.read.5 (SiLU.forward)
288  act.core.focus.read.6 (Conv2d.forward)
289  act.core.focus.read.7 (SiLU.forward)
290  act.core.focus.read.8 (Flatten.forward)
291  act.core.focus.decode (Sequential.forward)
292  act.core.focus.decode.0 (Linear.forward)
293  act.core.focus.decode.1 (SiLU.forward)
294  act.core.focus.decode.2 (Linear.forward)
295  brain_act.pointing.Multiple.forward
296  brain_act.pointing.Spatial.forward
297  act.core.focus.branches.0.appearance (Sequential.forward)
298  act.core.focus.branches.0.appearance.0 (LayerNorm.forward)
299  act.core.focus.branches.0.appearance.1 (Linear.forward)
300  act.core.focus.branches.0.appearance.2 (SiLU.forward)
301  act.core.focus.branches.0.mix (Sequential.forward)
302  act.core.focus.branches.0.mix.0 (Linear.forward)
303  act.core.focus.branches.0.mix.1 (SiLU.forward)
304  act.core.focus.branches.0.mix.2 (Linear.forward)
305  brain_act.pointing.Spatial.forward
306  act.core.focus.branches.1.appearance (Sequential.forward)
307  act.core.focus.branches.1.appearance.0 (LayerNorm.forward)
308  act.core.focus.branches.1.appearance.1 (Linear.forward)
309  act.core.focus.branches.1.appearance.2 (SiLU.forward)
310  act.core.focus.branches.1.mix (Sequential.forward)
311  act.core.focus.branches.1.mix.0 (Linear.forward)
312  act.core.focus.branches.1.mix.1 (SiLU.forward)
313  act.core.focus.branches.1.mix.2 (Linear.forward)
314  brain_act.pointing.Spatial.forward
315  act.core.focus.branches.2.appearance (Sequential.forward)
316  act.core.focus.branches.2.appearance.0 (LayerNorm.forward)
317  act.core.focus.branches.2.appearance.1 (Linear.forward)
318  act.core.focus.branches.2.appearance.2 (SiLU.forward)
319  act.core.focus.branches.2.mix (Sequential.forward)
320  act.core.focus.branches.2.mix.0 (Linear.forward)
321  act.core.focus.branches.2.mix.1 (SiLU.forward)
322  act.core.focus.branches.2.mix.2 (Linear.forward)
323  brain_act.pointing.Spatial.forward
324  act.core.focus.branches.3.appearance (Sequential.forward)
325  act.core.focus.branches.3.appearance.0 (LayerNorm.forward)
326  act.core.focus.branches.3.appearance.1 (Linear.forward)
327  act.core.focus.branches.3.appearance.2 (SiLU.forward)
328  act.core.focus.branches.3.mix (Sequential.forward)
329  act.core.focus.branches.3.mix.0 (Linear.forward)
330  act.core.focus.branches.3.mix.1 (SiLU.forward)
331  act.core.focus.branches.3.mix.2 (Linear.forward)
332  brain_act.neural.Readout.forward
333  act.core.readout.encode (Sequential.forward)
334  act.core.readout.encode.0 (Linear.forward)
335  act.core.readout.encode.1 (Tanh.forward)
336  act.core.readout.keys (Embedding.forward)
337  brain_act.neural.hard
338  act.core.readout.bank.0 (Linear.forward)
339  act.core.readout.bank.1 (Softmax.forward)
340  act.core.readout.bank.2 (Linear.forward)
341  brain_act.neural.Strategy.predict
342  brain_act.neural.hard
343  act.core.strategy.forecast (Sequential.forward)
344  act.core.strategy.forecast.0 (Linear.forward)
345  act.core.strategy.forecast.1 (GELU.forward)
346  act.core.strategy.forecast.2 (Linear.forward)
347  brain_act.neural.hard
348  act.core.contact.intent (Sequential.forward)
349  act.core.contact.intent.0 (Linear.forward)
350  act.core.contact.intent.1 (GELU.forward)
351  act.core.contact.intent.2 (Linear.forward)
352  brain_act.neural.hard
353  brain_act.neural.Strategy.forward
354  act.core.strategy.preference (Sequential.forward)
355  act.core.strategy.preference.0 (Linear.forward)
356  act.core.strategy.preference.1 (GELU.forward)
357  act.core.strategy.preference.2 (Linear.forward)
358  brain_act.neural.hard
359  act.core.strategy.direction (Linear.forward)
360  brain_act.neural.hard
361  act.core.strategy.effort (Sequential.forward)
362  act.core.strategy.effort.0 (Linear.forward)
363  act.core.strategy.effort.1 (GELU.forward)
364  act.core.strategy.effort.2 (Linear.forward)
365  brain_act.neural.hard
366  act.core.strategy.route (Sequential.forward)
367  act.core.strategy.route.0 (Linear.forward)
368  act.core.strategy.route.1 (GELU.forward)
369  act.core.strategy.route.2 (Linear.forward)
370  brain_act.neural.hard
371  act.core.strategy.variants (Linear.forward)
372  reference_policy.FocusACT.confirmation
373  brain_act.comparison.ComparativeView.fuse
374  brain_act.neural.SceneTokens.fuse
375  brain_act.corrective_policy.CorrectiveACT.reference
376  brain_act.corrective_policy.ObservedSquare.forward
377  brain_act.corrective_policy.SquareEvidence.patches
378  act.visual.window (Linear.forward)
379  brain_act.corrective_policy.SquareEvidence.signals
380  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
381  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
382  brain_act.corrective_policy.SquareEvidence.decide
383  act.visual.token (Sequential.forward)
384  act.visual.token.0 (Linear.forward)
385  act.visual.token.1 (SiLU.forward)
386  act.visual.token.2 (Linear.forward)
387  act.visual.token.3 (SiLU.forward)
388  act.visual.output (Sequential.forward)
389  act.visual.output.0 (Linear.forward)
390  act.visual.output.1 (SiLU.forward)
391  act.visual.output.2 (Linear.forward)
392  brain_act.corrective_policy.Presence.forward
393  act.visual.presence.encoder (Sequential.forward)
394  act.visual.presence.encoder.0 (Conv2d.forward)
395  act.visual.presence.encoder.1 (_BatchNorm.forward)
396  act.visual.presence.encoder.2 (SiLU.forward)
397  act.visual.presence.encoder.3 (Conv2d.forward)
398  act.visual.presence.encoder.4 (_BatchNorm.forward)
399  act.visual.presence.encoder.5 (SiLU.forward)
400  act.visual.presence.encoder.6 (Conv2d.forward)
401  act.visual.presence.encoder.7 (_BatchNorm.forward)
402  act.visual.presence.encoder.8 (SiLU.forward)
403  act.visual.presence.encoder.9 (Conv2d.forward)
404  act.visual.presence.encoder.10 (_BatchNorm.forward)
405  act.visual.presence.encoder.11 (SiLU.forward)
406  act.visual.presence.encoder.12 (Flatten.forward)
407  act.visual.presence.encoder.13 (Linear.forward)
408  brain_act.corrective_policy.ObservedSquare.joint
409  brain_act.neural.hard
410  brain_act.corrective_policy.CorrectiveACT.review
411  brain_act.closed.SensorACT.review
412  brain_act.corrective_policy.CorrectiveACT.servo
413  brain_act.closed.RecurrentAttention.select
414  act.core.servo.init (Linear.forward)
415  act.core.servo.score (Linear.forward)
416  act.core.servo.values (Linear.forward)
417  brain_act.corrective_policy.CorrectiveACT.condition
418  brain_act.closed.SensorACT.condition
419  act.core.encode (Sequential.forward)
420  act.core.encode.0 (Linear.forward)
421  act.core.encode.1 (Tanh.forward)
422  act.core.encode (Sequential.forward)
423  act.core.encode.0 (Linear.forward)
424  act.core.encode.1 (Tanh.forward)
425  act.core.location (Sequential.forward)
426  act.core.location.0 (Linear.forward)
427  act.core.location.1 (Tanh.forward)
428  brain_act.closed.outer
429  brain_act.closed.outer
430  brain_act.closed.outer
431  brain_act.closed.outer
432  brain_act.closed.outer
433  brain_act.closed.outer
434  act.core.decoder.factor (Linear.forward)
435  brain_act.corrective_policy.CorrectiveACT.decoder
436  brain_act.closed.ChunkReadout.forward
437  act.core.decoder.queries (Linear.forward)
438  act.core.decoder.appearance (Linear.forward)
439  act.core.decoder.joints (Bilinear.forward)
440  brain_act.corrective_policy.CorrectiveReadout.forward
441  brain_act.corrective_policy.CorrectiveReadout.chunk
442  act.correction.propose (Sequential.forward)
443  act.correction.propose.0 (Linear.forward)
444  act.correction.propose.1 (Tanh.forward)
445  act.correction.decode (Linear.forward)
446  brain_act.corrective_policy.MotionQuery.forward
447  brain_act.corrective_policy.MotionQuery.scores
448  act.correction.reader.sensor (Sequential.forward)
449  act.correction.reader.sensor.0 (Linear.forward)
450  act.correction.reader.sensor.1 (SiLU.forward)
451  act.correction.reader.sensor.2 (Linear.forward)
452  act.correction.reader.project (Linear.forward)
453  brain_act.neural.hard
454  act.correction.reader.embedding (Linear.forward)
455  numpy.clip
456  sim.Sim.step
457  sim.Sim.advance
458  mj_step
459  mj_step
460  mj_forward
```
