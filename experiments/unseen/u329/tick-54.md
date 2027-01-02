# Один такт из серии U329

Серия с seed `195199843654121710011662956667280329461`, опыт 0, такт 54. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых 281 тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все 41129 команд серии. Итог по [повторной проверке](verified.json) равен 9/10.

## Данные

Команда «Собери терьера.» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    1a1c58ab0c33beb7097607813a83ceee66e698a79ac557840ee9ca4f9d2f0d8a
SHA-256 wrist  98fc6942a273bcfbccfe6bd7e78d43ba3f7ce84461e7a9fa6510569df45911a0
q, рад         [0.19987725, -0.97454393, -0.25921372, 1.62983549, -0.69795179, 0.31999829]
```

Мозг получает текст, верхний кадр и собственную память. Решение `continue`, часть 1, грань 2, поворот 0, клетка 1. Место сборки [0.18802465, 0.08597580] м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        [0.19895644, -0.97078526, -0.25893101, 1.62923765, -0.69968975, 0.48999679]
В приводы, рад  [0.19895644, -0.97078526, -0.25893101, 1.62923765, -0.69968975, 0.48999679]
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило 0.00403194 рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

487 записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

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
013  brain_act.ranked_request.GroupRequest.forward
014  brain_act.phrase_policy.LocalPhrases.forward
015  brain_act.phrase_policy.ByteAttention.forward
016  brain_act.phrase_policy.ByteAttention.encode
017  brain.instruction.encoder.byte (Embedding.forward)
018  brain.instruction.encoder.filters (Sequential.forward)
019  brain.instruction.encoder.filters.0 (Conv1d.forward)
020  brain.instruction.encoder.filters.1 (SiLU.forward)
021  brain.instruction.encoder.filters.2 (Conv1d.forward)
022  brain.instruction.encoder.filters.3 (SiLU.forward)
023  brain.instruction.encoder.key (Linear.forward)
024  brain_act.ranked_request.RequestAlignment.forward
025  brain_act.ranked_request.RequestAlignment.importance
026  brain.instruction.classifier.salience (Embedding.forward)
027  brain_act.ranked_request.RequestAlignment.encode
028  brain.instruction.classifier.byte (Embedding.forward)
029  brain_act.ranked_request.RequestAlignment.encode
030  brain.instruction.classifier.byte (Embedding.forward)
031  brain.instruction.classifier.recognize (Sequential.forward)
032  brain.instruction.classifier.recognize.0 (Linear.forward)
033  brain.instruction.classifier.recognize.1 (SiLU.forward)
034  brain.instruction.classifier.recognize.2 (Linear.forward)
035  brain_act.neural.hard
036  brain_act.kit.KitBrain.observe
037  reference_policy.ReuseGrid.grid
038  brain_act.name_evidence.PictureBinding.forward
039  brain_act.name_evidence.NameEvidence.forward
040  brain.binding.vote.encode (Sequential.forward)
041  brain.binding.vote.encode.0 (Linear.forward)
042  brain.binding.vote.encode.1 (SiLU.forward)
043  brain.binding.vote.encode.2 (Linear.forward)
044  brain.binding.vote.select (Sequential.forward)
045  brain.binding.vote.select.0 (Linear.forward)
046  brain.binding.vote.select.1 (SiLU.forward)
047  brain.binding.vote.select.2 (Linear.forward)
048  brain.binding.vote.abstain (Sequential.forward)
049  brain.binding.vote.abstain.0 (Linear.forward)
050  brain.binding.vote.abstain.1 (SiLU.forward)
051  brain.binding.vote.abstain.2 (Linear.forward)
052  brain_act.neural.hard
053  brain.board.window (Linear.forward)
054  brain_act.closed.Camera.sample
055  brain.adapt.palette.basis (Sequential.forward)
056  brain.adapt.palette.basis.0 (Linear.forward)
057  brain.adapt.palette.basis.1 (SiLU.forward)
058  brain_act.neural.LocalBoard.compare
059  brain_act.placement.PatchVerifier.forward
060  brain_act.placement.PatchVerifier.features
061  brain_act.placement.PatchVerifier.attend
062  brain_act.placement.PatchVerifier.attend
063  brain_act.placement.PatchVerifier.features.<locals>.split
064  brain_act.placement.PatchVerifier.features.<locals>.split
065  brain_act.placement.PatchVerifier.attend
066  brain.board.verify.encoder (Sequential.forward)
067  brain.board.verify.encoder.0 (Conv2d.forward)
068  brain.board.verify.encoder.1 (SiLU.forward)
069  brain.board.verify.encoder.2 (Conv2d.forward)
070  brain.board.verify.encoder.3 (SiLU.forward)
071  brain.board.verify.encoder.4 (Conv2d.forward)
072  brain.board.verify.encoder.5 (SiLU.forward)
073  brain.board.verify.encoder.6 (Flatten.forward)
074  brain.board.verify.encoder.7 (Sequential.forward)
075  brain.board.verify.encoder.7.0 (Linear.forward)
076  brain.board.verify.encoder.7.1 (GELU.forward)
077  brain.board.verify.encoder.7.2 (Linear.forward)
078  brain_act.placement.PatchVerifier.classify
079  brain_act.reliability.Mixture.forward
080  brain_act.reliability.Mixture.evidence
081  brain.board.verify.judge.base (Sequential.forward)
082  brain.board.verify.judge.base.0 (Linear.forward)
083  brain.board.verify.judge.base.1 (SiLU.forward)
084  brain.board.verify.judge.base.2 (Linear.forward)
085  brain.board.verify.judge.base.3 (SiLU.forward)
086  brain.board.verify.judge.base.4 (Linear.forward)
087  brain_act.reliability.Relations.forward
088  brain.board.verify.judge.student.encode (Sequential.forward)
089  brain.board.verify.judge.student.encode.0 (LayerNorm.forward)
090  brain.board.verify.judge.student.encode.1 (Linear.forward)
091  brain.board.verify.judge.student.encode.2 (SiLU.forward)
092  brain.board.verify.judge.student.encode.3 (Linear.forward)
093  brain.board.verify.judge.student.mix (Sequential.forward)
094  brain.board.verify.judge.student.mix.0 (Linear.forward)
095  brain.board.verify.judge.student.mix.1 (SiLU.forward)
096  brain.board.verify.judge.student.mix.2 (Linear.forward)
097  brain.board.verify.judge.student.mix.3 (SiLU.forward)
098  brain.board.verify.judge.student.quality (Linear.forward)
099  brain.board.verify.judge.student.classify (Linear.forward)
100  brain_act.reliability.Reliability.forward
101  brain.board.verify.judge.fuse.gate (Sequential.forward)
102  brain.board.verify.judge.fuse.gate.0 (Linear.forward)
103  brain.board.verify.judge.fuse.gate.1 (SiLU.forward)
104  brain.board.verify.judge.fuse.gate.2 (Linear.forward)
105  brain_act.closed.ComparisonBrain.rest
106  brain_act.closed.PairedRest.forward
107  brain.idle.classify (Sequential.forward)
108  brain.idle.classify.0 (Linear.forward)
109  brain.idle.classify.1 (GELU.forward)
110  brain.idle.classify.2 (Linear.forward)
111  brain_act.closed.Opportunity.forward
112  brain.opportunity.gru (GRU.forward)
113  brain.opportunity.head (Sequential.forward)
114  brain.opportunity.head.0 (Linear.forward)
115  brain.opportunity.head.1 (GELU.forward)
116  brain.opportunity.head.2 (Linear.forward)
117  brain_act.neural.hard
118  brain_act.closed.Outcome.forward
119  brain.outcome.cell (GRU.forward)
120  brain.outcome.gain (Sequential.forward)
121  brain.outcome.gain.0 (Linear.forward)
122  brain.outcome.gain.1 (GELU.forward)
123  brain.outcome.gain.2 (Linear.forward)
124  brain.outcome.finish (Sequential.forward)
125  brain.outcome.finish.0 (Linear.forward)
126  brain.outcome.finish.1 (GELU.forward)
127  brain.outcome.finish.2 (Linear.forward)
128  brain_act.neural.hard
129  brain.goal (Sequential.forward)
130  brain.goal.0 (Linear.forward)
131  brain.goal.1 (GELU.forward)
132  brain.goal.2 (Linear.forward)
133  brain_act.neural.hard
134  brain_act.neural.hard
135  brain_act.neural.hard
136  brain_act.closed.VisualBrain.audit
137  brain_act.corrective_policy.CorrectiveACT.forward
138  brain_act.closed.SensorACT.forward
139  brain_act.corrective_policy.CorrectiveACT.adapt
140  reference_policy.ReuseGrid.grid
141  brain_act.corrective_policy.CorrectiveACT.adapt
142  brain_act.closed.Camera.sample
143  act.core.adapt.palette.basis (Sequential.forward)
144  act.core.adapt.palette.basis.0 (Linear.forward)
145  act.core.adapt.palette.basis.1 (SiLU.forward)
146  brain_act.corrective_policy.CorrectiveACT.wrist
147  brain_act.neural.Wrist.forward
148  brain_act.neural.Wrist.encode
149  act.core.wrist.net (Sequential.forward)
150  act.core.wrist.net.0 (Flatten.forward)
151  act.core.wrist.net.1 (Linear.forward)
152  act.core.wrist.net.2 (GELU.forward)
153  act.core.wrist.net.3 (Linear.forward)
154  act.core.wrist.net.4 (GELU.forward)
155  act.core.wrist.net.5 (Linear.forward)
156  brain_act.corrective_policy.CorrectiveACT.servo
157  brain_act.closed.RecurrentAttention.forward
158  act.core.servo.summary (Sequential.forward)
159  act.core.servo.summary.0 (Linear.forward)
160  act.core.servo.summary.1 (GELU.forward)
161  act.core.servo.summary.2 (Linear.forward)
162  brain_act.neural.hard
163  brain_act.closed.RecurrentAttention.motion
164  act.core.servo.scales (Linear.forward)
165  act.core.servo.observe (Linear.forward)
166  act.core.servo.attend (TransformerEncoderLayer.forward)
167  act.core.servo.progress (Linear.forward)
168  brain_act.neural.hard
169  act.core.servo.report (Sequential.forward)
170  act.core.servo.report.0 (Linear.forward)
171  act.core.servo.report.1 (GELU.forward)
172  act.core.servo.report.2 (Linear.forward)
173  act.core.servo.gru (GRUCell.forward)
174  brain_act.neural.hard
175  brain_act.neural.hard
176  brain_act.corrective_policy.CorrectiveACT.choose
177  brain_act.closed.SensorACT.choose
178  act.core.select (Sequential.forward)
179  act.core.select.0 (Linear.forward)
180  act.core.select.1 (GELU.forward)
181  act.core.select.2 (Linear.forward)
182  brain_act.neural.hard
183  reference_policy.MultiViewACT.contact_view
184  reference_policy.feature
185  reference_policy.MultiViewACT.depth
186  act.core.contact.shift (Sequential.forward)
187  act.core.contact.shift.0 (Linear.forward)
188  act.core.contact.shift.1 (GELU.forward)
189  act.core.contact.shift.2 (Linear.forward)
190  brain_act.neural.hard
191  act.core.contact.intent (Sequential.forward)
192  act.core.contact.intent.0 (Linear.forward)
193  act.core.contact.intent.1 (GELU.forward)
194  act.core.contact.intent.2 (Linear.forward)
195  brain_act.neural.hard
196  brain_act.autonomous.InHandPolicy.forward
197  act.core.policy.values (Sequential.forward)
198  act.core.policy.values.0 (Linear.forward)
199  act.core.policy.values.1 (SiLU.forward)
200  act.core.policy.values.2 (Linear.forward)
201  act.core.policy.values.3 (SiLU.forward)
202  act.core.policy.values.4 (Linear.forward)
203  brain_act.neural.hard
204  brain_act.corrective_policy.CorrectiveACT.feedback
205  reference_policy.ResponsiveACT.feedback
206  brain_act.closed.MissedGrasp.forward
207  act.core.observer.confidence (Sequential.forward)
208  act.core.observer.confidence.0 (Linear.forward)
209  act.core.observer.confidence.1 (Tanh.forward)
210  act.core.observer.confidence.2 (Linear.forward)
211  act.core.observer.confidence.3 (SiLU.forward)
212  act.core.observer.confidence.4 (Linear.forward)
213  brain_act.neural.hard
214  act.core.observer.revision (Linear.forward)
215  brain_act.neural.hard
216  brain_act.neural.hard
217  brain_act.resistance.History.forward
218  act.core.history.encode (Sequential.forward)
219  act.core.history.encode.0 (Linear.forward)
220  act.core.history.encode.1 (SiLU.forward)
221  act.core.history.memory (GRU.forward)
222  act.core.history.score (Linear.forward)
223  brain_act.neural.hard
224  brain_act.resistance.Revision.forward
225  act.core.revision.vote (Sequential.forward)
226  act.core.revision.vote.0 (Linear.forward)
227  act.core.revision.vote.1 (SiLU.forward)
228  act.core.revision.vote.2 (Linear.forward)
229  brain_act.neural.hard
230  brain_act.neural.hard
231  brain_act.corrective_policy.CorrectiveACT.adapt
232  brain_act.closed.Camera.sample
233  act.core.adapt.palette.basis (Sequential.forward)
234  act.core.adapt.palette.basis.0 (Linear.forward)
235  act.core.adapt.palette.basis.1 (SiLU.forward)
236  brain_act.corrective_policy.CorrectiveACT.pickup
237  reference_policy.FocusACT.pickup
238  brain_act.comparison.ComparativeView.fuse
239  brain_act.neural.SceneTokens.fuse
240  brain_act.comparison.ComparativeView.retrieve
241  brain_act.catalogue.CatalogueView.retrieve
242  brain_act.boundary.Margin.forward
243  act.core.attention.encoder.propose.encoder (Sequential.forward)
244  act.core.attention.encoder.propose.encoder.0 (Conv2d.forward)
245  act.core.attention.encoder.propose.encoder.1 (SiLU.forward)
246  act.core.attention.encoder.propose.encoder.2 (Conv2d.forward)
247  act.core.attention.encoder.propose.encoder.3 (SiLU.forward)
248  act.core.attention.encoder.propose.encoder.4 (Conv2d.forward)
249  act.core.attention.encoder.propose.encoder.5 (SiLU.forward)
250  act.core.attention.encoder.propose.encoder.6 (Conv2d.forward)
251  act.core.attention.encoder.propose.encoder.7 (SiLU.forward)
252  act.core.attention.encoder.propose.encoder.8 (Conv2d.forward)
253  brain_act.boundary.Boundary.forward
254  act.core.attention.encoder.propose.head.vote (Sequential.forward)
255  act.core.attention.encoder.propose.head.vote.0 (Linear.forward)
256  act.core.attention.encoder.propose.head.vote.1 (SiLU.forward)
257  act.core.attention.encoder.propose.head.vote.2 (Linear.forward)
258  act.core.attention.encoder.propose.head.vote.3 (SiLU.forward)
259  act.core.attention.encoder.propose.head.vote.4 (Linear.forward)
260  act.core.attention.encoder.propose.head.residual (Linear.forward)
261  act.core.attention.encoder.local (MaxPool2d.forward)
262  brain_act.catalogue.PictureAttention.forward
263  brain_act.catalogue.PictureAttention.query
264  brain_act.catalogue.VisibleAttention.encode
265  act.core.attention.encoder.appearance.visible (Sequential.forward)
266  act.core.attention.encoder.appearance.visible.0 (Linear.forward)
267  act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
268  act.core.attention.encoder.appearance.visible.2 (Linear.forward)
269  brain_act.catalogue.VisibleAttention.classify
270  brain_act.catalogue.Inventory.signals
271  brain_act.catalogue.Evidence.combine
272  brain_act.catalogue.Evidence.forward
273  act.core.attention.encoder.evidence (Sequential.forward)
274  act.core.attention.encoder.evidence.0 (Linear.forward)
275  act.core.attention.encoder.evidence.1 (SiLU.forward)
276  act.core.attention.encoder.evidence.2 (Linear.forward)
277  act.core.attention.encoder.evidence.3 (SiLU.forward)
278  act.core.attention.encoder.evidence.4 (Linear.forward)
279  brain_act.comparison.ComparativeView.positions
280  brain_act.detail.DetailView.refine
281  brain_act.comparison.ComparativeView.appearance
282  brain_act.catalogue.VisibleAttention.encode
283  act.core.attention.encoder.appearance.visible (Sequential.forward)
284  act.core.attention.encoder.appearance.visible.0 (Linear.forward)
285  act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
286  act.core.attention.encoder.appearance.visible.2 (Linear.forward)
287  brain_act.catalogue.VisibleAttention.classify
288  brain_act.detail.ContrastView.unit
289  brain_act.detail.ContrastView.unit
290  brain_act.comparison.ComparativeView.readings
291  brain_act.comparison.ComparativeView.split_kits
292  brain_act.comparison.ComparativeView.split_kits
293  brain_act.comparison.Comparison.signals
294  brain_act.comparison.ComparativeView.attend
295  brain_act.comparison.Comparison.forward
296  act.core.attention.vote.encode (Sequential.forward)
297  act.core.attention.vote.encode.0 (Linear.forward)
298  act.core.attention.vote.encode.1 (SiLU.forward)
299  act.core.attention.vote.encode.2 (Linear.forward)
300  act.core.attention.vote.encode.3 (SiLU.forward)
301  act.core.attention.vote.vote (Sequential.forward)
302  act.core.attention.vote.vote.0 (Linear.forward)
303  act.core.attention.vote.vote.1 (SiLU.forward)
304  act.core.attention.vote.vote.2 (Linear.forward)
305  brain_act.neural.hard
306  brain_act.comparison.ComparativeView.positions
307  brain_act.pointing.ContextFocus.forward
308  act.core.focus.read (Sequential.forward)
309  act.core.focus.read.0 (Conv2d.forward)
310  act.core.focus.read.1 (SiLU.forward)
311  act.core.focus.read.2 (Conv2d.forward)
312  act.core.focus.read.3 (SiLU.forward)
313  act.core.focus.read.4 (Conv2d.forward)
314  act.core.focus.read.5 (SiLU.forward)
315  act.core.focus.read.6 (Conv2d.forward)
316  act.core.focus.read.7 (SiLU.forward)
317  act.core.focus.read.8 (Flatten.forward)
318  act.core.focus.decode (Sequential.forward)
319  act.core.focus.decode.0 (Linear.forward)
320  act.core.focus.decode.1 (SiLU.forward)
321  act.core.focus.decode.2 (Linear.forward)
322  brain_act.pointing.Multiple.forward
323  brain_act.pointing.Spatial.forward
324  act.core.focus.branches.0.appearance (Sequential.forward)
325  act.core.focus.branches.0.appearance.0 (LayerNorm.forward)
326  act.core.focus.branches.0.appearance.1 (Linear.forward)
327  act.core.focus.branches.0.appearance.2 (SiLU.forward)
328  act.core.focus.branches.0.mix (Sequential.forward)
329  act.core.focus.branches.0.mix.0 (Linear.forward)
330  act.core.focus.branches.0.mix.1 (SiLU.forward)
331  act.core.focus.branches.0.mix.2 (Linear.forward)
332  brain_act.pointing.Spatial.forward
333  act.core.focus.branches.1.appearance (Sequential.forward)
334  act.core.focus.branches.1.appearance.0 (LayerNorm.forward)
335  act.core.focus.branches.1.appearance.1 (Linear.forward)
336  act.core.focus.branches.1.appearance.2 (SiLU.forward)
337  act.core.focus.branches.1.mix (Sequential.forward)
338  act.core.focus.branches.1.mix.0 (Linear.forward)
339  act.core.focus.branches.1.mix.1 (SiLU.forward)
340  act.core.focus.branches.1.mix.2 (Linear.forward)
341  brain_act.pointing.Spatial.forward
342  act.core.focus.branches.2.appearance (Sequential.forward)
343  act.core.focus.branches.2.appearance.0 (LayerNorm.forward)
344  act.core.focus.branches.2.appearance.1 (Linear.forward)
345  act.core.focus.branches.2.appearance.2 (SiLU.forward)
346  act.core.focus.branches.2.mix (Sequential.forward)
347  act.core.focus.branches.2.mix.0 (Linear.forward)
348  act.core.focus.branches.2.mix.1 (SiLU.forward)
349  act.core.focus.branches.2.mix.2 (Linear.forward)
350  brain_act.pointing.Spatial.forward
351  act.core.focus.branches.3.appearance (Sequential.forward)
352  act.core.focus.branches.3.appearance.0 (LayerNorm.forward)
353  act.core.focus.branches.3.appearance.1 (Linear.forward)
354  act.core.focus.branches.3.appearance.2 (SiLU.forward)
355  act.core.focus.branches.3.mix (Sequential.forward)
356  act.core.focus.branches.3.mix.0 (Linear.forward)
357  act.core.focus.branches.3.mix.1 (SiLU.forward)
358  act.core.focus.branches.3.mix.2 (Linear.forward)
359  brain_act.neural.Readout.forward
360  act.core.readout.encode (Sequential.forward)
361  act.core.readout.encode.0 (Linear.forward)
362  act.core.readout.encode.1 (Tanh.forward)
363  act.core.readout.keys (Embedding.forward)
364  brain_act.neural.hard
365  act.core.readout.bank.0 (Linear.forward)
366  act.core.readout.bank.1 (Softmax.forward)
367  act.core.readout.bank.2 (Linear.forward)
368  brain_act.neural.Strategy.predict
369  brain_act.neural.hard
370  act.core.strategy.forecast (Sequential.forward)
371  act.core.strategy.forecast.0 (Linear.forward)
372  act.core.strategy.forecast.1 (GELU.forward)
373  act.core.strategy.forecast.2 (Linear.forward)
374  brain_act.neural.hard
375  act.core.contact.intent (Sequential.forward)
376  act.core.contact.intent.0 (Linear.forward)
377  act.core.contact.intent.1 (GELU.forward)
378  act.core.contact.intent.2 (Linear.forward)
379  brain_act.neural.hard
380  brain_act.neural.Strategy.forward
381  act.core.strategy.preference (Sequential.forward)
382  act.core.strategy.preference.0 (Linear.forward)
383  act.core.strategy.preference.1 (GELU.forward)
384  act.core.strategy.preference.2 (Linear.forward)
385  brain_act.neural.hard
386  act.core.strategy.direction (Linear.forward)
387  brain_act.neural.hard
388  act.core.strategy.effort (Sequential.forward)
389  act.core.strategy.effort.0 (Linear.forward)
390  act.core.strategy.effort.1 (GELU.forward)
391  act.core.strategy.effort.2 (Linear.forward)
392  brain_act.neural.hard
393  act.core.strategy.route (Sequential.forward)
394  act.core.strategy.route.0 (Linear.forward)
395  act.core.strategy.route.1 (GELU.forward)
396  act.core.strategy.route.2 (Linear.forward)
397  brain_act.neural.hard
398  act.core.strategy.variants (Linear.forward)
399  reference_policy.FocusACT.confirmation
400  brain_act.comparison.ComparativeView.fuse
401  brain_act.neural.SceneTokens.fuse
402  brain_act.corrective_policy.CorrectiveACT.reference
403  brain_act.corrective_policy.ObservedSquare.forward
404  brain_act.corrective_policy.SquareEvidence.patches
405  act.visual.window (Linear.forward)
406  brain_act.corrective_policy.SquareEvidence.signals
407  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
408  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
409  brain_act.corrective_policy.SquareEvidence.decide
410  act.visual.token (Sequential.forward)
411  act.visual.token.0 (Linear.forward)
412  act.visual.token.1 (SiLU.forward)
413  act.visual.token.2 (Linear.forward)
414  act.visual.token.3 (SiLU.forward)
415  act.visual.output (Sequential.forward)
416  act.visual.output.0 (Linear.forward)
417  act.visual.output.1 (SiLU.forward)
418  act.visual.output.2 (Linear.forward)
419  brain_act.corrective_policy.Presence.forward
420  act.visual.presence.encoder (Sequential.forward)
421  act.visual.presence.encoder.0 (Conv2d.forward)
422  act.visual.presence.encoder.1 (_BatchNorm.forward)
423  act.visual.presence.encoder.2 (SiLU.forward)
424  act.visual.presence.encoder.3 (Conv2d.forward)
425  act.visual.presence.encoder.4 (_BatchNorm.forward)
426  act.visual.presence.encoder.5 (SiLU.forward)
427  act.visual.presence.encoder.6 (Conv2d.forward)
428  act.visual.presence.encoder.7 (_BatchNorm.forward)
429  act.visual.presence.encoder.8 (SiLU.forward)
430  act.visual.presence.encoder.9 (Conv2d.forward)
431  act.visual.presence.encoder.10 (_BatchNorm.forward)
432  act.visual.presence.encoder.11 (SiLU.forward)
433  act.visual.presence.encoder.12 (Flatten.forward)
434  act.visual.presence.encoder.13 (Linear.forward)
435  brain_act.corrective_policy.ObservedSquare.joint
436  brain_act.neural.hard
437  brain_act.corrective_policy.CorrectiveACT.review
438  brain_act.closed.SensorACT.review
439  brain_act.corrective_policy.CorrectiveACT.servo
440  brain_act.closed.RecurrentAttention.select
441  act.core.servo.init (Linear.forward)
442  act.core.servo.score (Linear.forward)
443  act.core.servo.values (Linear.forward)
444  brain_act.corrective_policy.CorrectiveACT.condition
445  brain_act.closed.SensorACT.condition
446  act.core.encode (Sequential.forward)
447  act.core.encode.0 (Linear.forward)
448  act.core.encode.1 (Tanh.forward)
449  act.core.encode (Sequential.forward)
450  act.core.encode.0 (Linear.forward)
451  act.core.encode.1 (Tanh.forward)
452  act.core.location (Sequential.forward)
453  act.core.location.0 (Linear.forward)
454  act.core.location.1 (Tanh.forward)
455  brain_act.closed.outer
456  brain_act.closed.outer
457  brain_act.closed.outer
458  brain_act.closed.outer
459  brain_act.closed.outer
460  brain_act.closed.outer
461  act.core.decoder.factor (Linear.forward)
462  brain_act.corrective_policy.CorrectiveACT.decoder
463  brain_act.closed.ChunkReadout.forward
464  act.core.decoder.queries (Linear.forward)
465  act.core.decoder.appearance (Linear.forward)
466  act.core.decoder.joints (Bilinear.forward)
467  brain_act.corrective_policy.CorrectiveReadout.forward
468  brain_act.corrective_policy.CorrectiveReadout.chunk
469  act.correction.propose (Sequential.forward)
470  act.correction.propose.0 (Linear.forward)
471  act.correction.propose.1 (Tanh.forward)
472  act.correction.decode (Linear.forward)
473  brain_act.corrective_policy.MotionQuery.forward
474  brain_act.corrective_policy.MotionQuery.scores
475  act.correction.reader.sensor (Sequential.forward)
476  act.correction.reader.sensor.0 (Linear.forward)
477  act.correction.reader.sensor.1 (SiLU.forward)
478  act.correction.reader.sensor.2 (Linear.forward)
479  act.correction.reader.project (Linear.forward)
480  brain_act.neural.hard
481  act.correction.reader.embedding (Linear.forward)
482  numpy.clip
483  sim.Sim.step
484  sim.Sim.advance
485  mj_step
486  mj_step
487  mj_forward
```
