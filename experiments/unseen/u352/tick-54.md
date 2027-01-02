# Один такт из серии U352

Серия с seed `175124998785236699825143154749383254596`, опыт 0, такт 54. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых 281 тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все 40830 команд серии. Итог по [повторной проверке](verified.json) равен 9/10.

## Данные

Команда «Собери сковороду.» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    1caef62fa98e7aac42dc277618693bf0c94780e6c9e6e744c889110e5597d2b9
SHA-256 wrist  b263885c3152261a60a6f7c9edc2e7883125dffce3014c117eb7f84f76e0e8c1
q, рад         [0.19987725, -0.97454393, -0.25921372, 1.62983549, -0.69795179, 0.31999829]
```

Мозг получает текст, верхний кадр и собственную память. Решение `continue`, часть 0, грань 3, поворот 0, клетка 0. Место сборки [0.19296464, 0.03223095] м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        [0.19804367, -0.97202188, -0.25751823, 1.62905908, -0.69087279, 0.49000132]
В приводы, рад  [0.19804367, -0.97202188, -0.25751823, 1.62905908, -0.69087279, 0.49000132]
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило 0.01181471 рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

492 записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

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
105  brain_act.kit.KitBrain.rest
106  brain_act.closed.ComparisonBrain.rest
107  brain_act.closed.PairedRest.forward
108  brain.idle.classify (Sequential.forward)
109  brain.idle.classify.0 (Linear.forward)
110  brain.idle.classify.1 (GELU.forward)
111  brain.idle.classify.2 (Linear.forward)
112  brain_act.closed.Opportunity.forward
113  brain.opportunity.gru (GRU.forward)
114  brain.opportunity.head (Sequential.forward)
115  brain.opportunity.head.0 (Linear.forward)
116  brain.opportunity.head.1 (GELU.forward)
117  brain.opportunity.head.2 (Linear.forward)
118  brain_act.neural.hard
119  brain_act.closed.Outcome.forward
120  brain.outcome.cell (GRU.forward)
121  brain.outcome.gain (Sequential.forward)
122  brain.outcome.gain.0 (Linear.forward)
123  brain.outcome.gain.1 (GELU.forward)
124  brain.outcome.gain.2 (Linear.forward)
125  brain.outcome.finish (Sequential.forward)
126  brain.outcome.finish.0 (Linear.forward)
127  brain.outcome.finish.1 (GELU.forward)
128  brain.outcome.finish.2 (Linear.forward)
129  brain_act.neural.hard
130  brain.goal (Sequential.forward)
131  brain.goal.0 (Linear.forward)
132  brain.goal.1 (GELU.forward)
133  brain.goal.2 (Linear.forward)
134  brain_act.neural.hard
135  brain_act.neural.hard
136  brain_act.neural.hard
137  brain_act.closed.VisualBrain.audit
138  brain_act.layout_memory.CatalogueACT.forward
139  brain_act.comparison.ComparativeView.appearance
140  brain_act.layout_memory.LayoutMemory.forward
141  brain_act.layout_memory.LayoutMemory.forward
142  brain_act.corrective_policy.CorrectiveACT.forward
143  brain_act.closed.SensorACT.forward
144  brain_act.corrective_policy.CorrectiveACT.adapt
145  reference_policy.ReuseGrid.grid
146  brain_act.corrective_policy.CorrectiveACT.adapt
147  brain_act.closed.Camera.sample
148  act.act.core.adapt.palette.basis (Sequential.forward)
149  act.act.core.adapt.palette.basis.0 (Linear.forward)
150  act.act.core.adapt.palette.basis.1 (SiLU.forward)
151  brain_act.corrective_policy.CorrectiveACT.wrist
152  brain_act.neural.Wrist.forward
153  brain_act.neural.Wrist.encode
154  act.act.core.wrist.net (Sequential.forward)
155  act.act.core.wrist.net.0 (Flatten.forward)
156  act.act.core.wrist.net.1 (Linear.forward)
157  act.act.core.wrist.net.2 (GELU.forward)
158  act.act.core.wrist.net.3 (Linear.forward)
159  act.act.core.wrist.net.4 (GELU.forward)
160  act.act.core.wrist.net.5 (Linear.forward)
161  brain_act.corrective_policy.CorrectiveACT.servo
162  brain_act.closed.RecurrentAttention.forward
163  act.act.core.servo.summary (Sequential.forward)
164  act.act.core.servo.summary.0 (Linear.forward)
165  act.act.core.servo.summary.1 (GELU.forward)
166  act.act.core.servo.summary.2 (Linear.forward)
167  brain_act.neural.hard
168  brain_act.closed.RecurrentAttention.motion
169  act.act.core.servo.scales (Linear.forward)
170  act.act.core.servo.observe (Linear.forward)
171  act.act.core.servo.attend (TransformerEncoderLayer.forward)
172  act.act.core.servo.progress (Linear.forward)
173  brain_act.neural.hard
174  act.act.core.servo.report (Sequential.forward)
175  act.act.core.servo.report.0 (Linear.forward)
176  act.act.core.servo.report.1 (GELU.forward)
177  act.act.core.servo.report.2 (Linear.forward)
178  act.act.core.servo.gru (GRUCell.forward)
179  brain_act.neural.hard
180  brain_act.neural.hard
181  brain_act.corrective_policy.CorrectiveACT.choose
182  brain_act.closed.SensorACT.choose
183  act.act.core.select (Sequential.forward)
184  act.act.core.select.0 (Linear.forward)
185  act.act.core.select.1 (GELU.forward)
186  act.act.core.select.2 (Linear.forward)
187  brain_act.neural.hard
188  reference_policy.MultiViewACT.contact_view
189  reference_policy.feature
190  reference_policy.MultiViewACT.depth
191  act.act.core.contact.shift (Sequential.forward)
192  act.act.core.contact.shift.0 (Linear.forward)
193  act.act.core.contact.shift.1 (GELU.forward)
194  act.act.core.contact.shift.2 (Linear.forward)
195  brain_act.neural.hard
196  act.act.core.contact.intent (Sequential.forward)
197  act.act.core.contact.intent.0 (Linear.forward)
198  act.act.core.contact.intent.1 (GELU.forward)
199  act.act.core.contact.intent.2 (Linear.forward)
200  brain_act.neural.hard
201  brain_act.autonomous.InHandPolicy.forward
202  act.act.core.policy.values (Sequential.forward)
203  act.act.core.policy.values.0 (Linear.forward)
204  act.act.core.policy.values.1 (SiLU.forward)
205  act.act.core.policy.values.2 (Linear.forward)
206  act.act.core.policy.values.3 (SiLU.forward)
207  act.act.core.policy.values.4 (Linear.forward)
208  brain_act.neural.hard
209  brain_act.corrective_policy.CorrectiveACT.feedback
210  reference_policy.ResponsiveACT.feedback
211  brain_act.closed.MissedGrasp.forward
212  act.act.core.observer.confidence (Sequential.forward)
213  act.act.core.observer.confidence.0 (Linear.forward)
214  act.act.core.observer.confidence.1 (Tanh.forward)
215  act.act.core.observer.confidence.2 (Linear.forward)
216  act.act.core.observer.confidence.3 (SiLU.forward)
217  act.act.core.observer.confidence.4 (Linear.forward)
218  brain_act.neural.hard
219  act.act.core.observer.revision (Linear.forward)
220  brain_act.neural.hard
221  brain_act.neural.hard
222  brain_act.resistance.History.forward
223  act.act.core.history.encode (Sequential.forward)
224  act.act.core.history.encode.0 (Linear.forward)
225  act.act.core.history.encode.1 (SiLU.forward)
226  act.act.core.history.memory (GRU.forward)
227  act.act.core.history.score (Linear.forward)
228  brain_act.neural.hard
229  brain_act.resistance.Revision.forward
230  act.act.core.revision.vote (Sequential.forward)
231  act.act.core.revision.vote.0 (Linear.forward)
232  act.act.core.revision.vote.1 (SiLU.forward)
233  act.act.core.revision.vote.2 (Linear.forward)
234  brain_act.neural.hard
235  brain_act.neural.hard
236  brain_act.corrective_policy.CorrectiveACT.adapt
237  brain_act.closed.Camera.sample
238  act.act.core.adapt.palette.basis (Sequential.forward)
239  act.act.core.adapt.palette.basis.0 (Linear.forward)
240  act.act.core.adapt.palette.basis.1 (SiLU.forward)
241  brain_act.corrective_policy.CorrectiveACT.pickup
242  reference_policy.FocusACT.pickup
243  brain_act.comparison.ComparativeView.fuse
244  brain_act.neural.SceneTokens.fuse
245  brain_act.comparison.ComparativeView.retrieve
246  brain_act.catalogue.CatalogueView.retrieve
247  brain_act.boundary.Margin.forward
248  act.act.core.attention.encoder.propose.encoder (Sequential.forward)
249  act.act.core.attention.encoder.propose.encoder.0 (Conv2d.forward)
250  act.act.core.attention.encoder.propose.encoder.1 (SiLU.forward)
251  act.act.core.attention.encoder.propose.encoder.2 (Conv2d.forward)
252  act.act.core.attention.encoder.propose.encoder.3 (SiLU.forward)
253  act.act.core.attention.encoder.propose.encoder.4 (Conv2d.forward)
254  act.act.core.attention.encoder.propose.encoder.5 (SiLU.forward)
255  act.act.core.attention.encoder.propose.encoder.6 (Conv2d.forward)
256  act.act.core.attention.encoder.propose.encoder.7 (SiLU.forward)
257  act.act.core.attention.encoder.propose.encoder.8 (Conv2d.forward)
258  brain_act.boundary.Boundary.forward
259  act.act.core.attention.encoder.propose.head.vote (Sequential.forward)
260  act.act.core.attention.encoder.propose.head.vote.0 (Linear.forward)
261  act.act.core.attention.encoder.propose.head.vote.1 (SiLU.forward)
262  act.act.core.attention.encoder.propose.head.vote.2 (Linear.forward)
263  act.act.core.attention.encoder.propose.head.vote.3 (SiLU.forward)
264  act.act.core.attention.encoder.propose.head.vote.4 (Linear.forward)
265  act.act.core.attention.encoder.propose.head.residual (Linear.forward)
266  act.act.core.attention.encoder.local (MaxPool2d.forward)
267  brain_act.catalogue.PictureAttention.forward
268  brain_act.catalogue.PictureAttention.query
269  brain_act.catalogue.VisibleAttention.encode
270  act.act.core.attention.encoder.appearance.visible (Sequential.forward)
271  act.act.core.attention.encoder.appearance.visible.0 (Linear.forward)
272  act.act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
273  act.act.core.attention.encoder.appearance.visible.2 (Linear.forward)
274  brain_act.catalogue.VisibleAttention.classify
275  brain_act.catalogue.Inventory.signals
276  brain_act.catalogue.Evidence.combine
277  brain_act.catalogue.Evidence.forward
278  act.act.core.attention.encoder.evidence (Sequential.forward)
279  act.act.core.attention.encoder.evidence.0 (Linear.forward)
280  act.act.core.attention.encoder.evidence.1 (SiLU.forward)
281  act.act.core.attention.encoder.evidence.2 (Linear.forward)
282  act.act.core.attention.encoder.evidence.3 (SiLU.forward)
283  act.act.core.attention.encoder.evidence.4 (Linear.forward)
284  brain_act.comparison.ComparativeView.positions
285  brain_act.detail.DetailView.refine
286  brain_act.comparison.ComparativeView.appearance
287  brain_act.catalogue.VisibleAttention.encode
288  act.act.core.attention.encoder.appearance.visible (Sequential.forward)
289  act.act.core.attention.encoder.appearance.visible.0 (Linear.forward)
290  act.act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
291  act.act.core.attention.encoder.appearance.visible.2 (Linear.forward)
292  brain_act.catalogue.VisibleAttention.classify
293  brain_act.detail.ContrastView.unit
294  brain_act.detail.ContrastView.unit
295  brain_act.comparison.ComparativeView.readings
296  brain_act.comparison.ComparativeView.split_kits
297  brain_act.comparison.ComparativeView.split_kits
298  brain_act.comparison.Comparison.signals
299  brain_act.comparison.ComparativeView.attend
300  brain_act.comparison.Comparison.forward
301  act.act.core.attention.vote.encode (Sequential.forward)
302  act.act.core.attention.vote.encode.0 (Linear.forward)
303  act.act.core.attention.vote.encode.1 (SiLU.forward)
304  act.act.core.attention.vote.encode.2 (Linear.forward)
305  act.act.core.attention.vote.encode.3 (SiLU.forward)
306  act.act.core.attention.vote.vote (Sequential.forward)
307  act.act.core.attention.vote.vote.0 (Linear.forward)
308  act.act.core.attention.vote.vote.1 (SiLU.forward)
309  act.act.core.attention.vote.vote.2 (Linear.forward)
310  brain_act.neural.hard
311  brain_act.comparison.ComparativeView.positions
312  brain_act.pointing.ContextFocus.forward
313  act.act.core.focus.read (Sequential.forward)
314  act.act.core.focus.read.0 (Conv2d.forward)
315  act.act.core.focus.read.1 (SiLU.forward)
316  act.act.core.focus.read.2 (Conv2d.forward)
317  act.act.core.focus.read.3 (SiLU.forward)
318  act.act.core.focus.read.4 (Conv2d.forward)
319  act.act.core.focus.read.5 (SiLU.forward)
320  act.act.core.focus.read.6 (Conv2d.forward)
321  act.act.core.focus.read.7 (SiLU.forward)
322  act.act.core.focus.read.8 (Flatten.forward)
323  act.act.core.focus.decode (Sequential.forward)
324  act.act.core.focus.decode.0 (Linear.forward)
325  act.act.core.focus.decode.1 (SiLU.forward)
326  act.act.core.focus.decode.2 (Linear.forward)
327  brain_act.pointing.Multiple.forward
328  brain_act.pointing.Spatial.forward
329  act.act.core.focus.branches.0.appearance (Sequential.forward)
330  act.act.core.focus.branches.0.appearance.0 (LayerNorm.forward)
331  act.act.core.focus.branches.0.appearance.1 (Linear.forward)
332  act.act.core.focus.branches.0.appearance.2 (SiLU.forward)
333  act.act.core.focus.branches.0.mix (Sequential.forward)
334  act.act.core.focus.branches.0.mix.0 (Linear.forward)
335  act.act.core.focus.branches.0.mix.1 (SiLU.forward)
336  act.act.core.focus.branches.0.mix.2 (Linear.forward)
337  brain_act.pointing.Spatial.forward
338  act.act.core.focus.branches.1.appearance (Sequential.forward)
339  act.act.core.focus.branches.1.appearance.0 (LayerNorm.forward)
340  act.act.core.focus.branches.1.appearance.1 (Linear.forward)
341  act.act.core.focus.branches.1.appearance.2 (SiLU.forward)
342  act.act.core.focus.branches.1.mix (Sequential.forward)
343  act.act.core.focus.branches.1.mix.0 (Linear.forward)
344  act.act.core.focus.branches.1.mix.1 (SiLU.forward)
345  act.act.core.focus.branches.1.mix.2 (Linear.forward)
346  brain_act.pointing.Spatial.forward
347  act.act.core.focus.branches.2.appearance (Sequential.forward)
348  act.act.core.focus.branches.2.appearance.0 (LayerNorm.forward)
349  act.act.core.focus.branches.2.appearance.1 (Linear.forward)
350  act.act.core.focus.branches.2.appearance.2 (SiLU.forward)
351  act.act.core.focus.branches.2.mix (Sequential.forward)
352  act.act.core.focus.branches.2.mix.0 (Linear.forward)
353  act.act.core.focus.branches.2.mix.1 (SiLU.forward)
354  act.act.core.focus.branches.2.mix.2 (Linear.forward)
355  brain_act.pointing.Spatial.forward
356  act.act.core.focus.branches.3.appearance (Sequential.forward)
357  act.act.core.focus.branches.3.appearance.0 (LayerNorm.forward)
358  act.act.core.focus.branches.3.appearance.1 (Linear.forward)
359  act.act.core.focus.branches.3.appearance.2 (SiLU.forward)
360  act.act.core.focus.branches.3.mix (Sequential.forward)
361  act.act.core.focus.branches.3.mix.0 (Linear.forward)
362  act.act.core.focus.branches.3.mix.1 (SiLU.forward)
363  act.act.core.focus.branches.3.mix.2 (Linear.forward)
364  brain_act.neural.Readout.forward
365  act.act.core.readout.encode (Sequential.forward)
366  act.act.core.readout.encode.0 (Linear.forward)
367  act.act.core.readout.encode.1 (Tanh.forward)
368  act.act.core.readout.keys (Embedding.forward)
369  brain_act.neural.hard
370  act.act.core.readout.bank.0 (Linear.forward)
371  act.act.core.readout.bank.1 (Softmax.forward)
372  act.act.core.readout.bank.2 (Linear.forward)
373  brain_act.neural.Strategy.predict
374  brain_act.neural.hard
375  act.act.core.strategy.forecast (Sequential.forward)
376  act.act.core.strategy.forecast.0 (Linear.forward)
377  act.act.core.strategy.forecast.1 (GELU.forward)
378  act.act.core.strategy.forecast.2 (Linear.forward)
379  brain_act.neural.hard
380  act.act.core.contact.intent (Sequential.forward)
381  act.act.core.contact.intent.0 (Linear.forward)
382  act.act.core.contact.intent.1 (GELU.forward)
383  act.act.core.contact.intent.2 (Linear.forward)
384  brain_act.neural.hard
385  brain_act.neural.Strategy.forward
386  act.act.core.strategy.preference (Sequential.forward)
387  act.act.core.strategy.preference.0 (Linear.forward)
388  act.act.core.strategy.preference.1 (GELU.forward)
389  act.act.core.strategy.preference.2 (Linear.forward)
390  brain_act.neural.hard
391  act.act.core.strategy.direction (Linear.forward)
392  brain_act.neural.hard
393  act.act.core.strategy.effort (Sequential.forward)
394  act.act.core.strategy.effort.0 (Linear.forward)
395  act.act.core.strategy.effort.1 (GELU.forward)
396  act.act.core.strategy.effort.2 (Linear.forward)
397  brain_act.neural.hard
398  act.act.core.strategy.route (Sequential.forward)
399  act.act.core.strategy.route.0 (Linear.forward)
400  act.act.core.strategy.route.1 (GELU.forward)
401  act.act.core.strategy.route.2 (Linear.forward)
402  brain_act.neural.hard
403  act.act.core.strategy.variants (Linear.forward)
404  reference_policy.FocusACT.confirmation
405  brain_act.comparison.ComparativeView.fuse
406  brain_act.neural.SceneTokens.fuse
407  brain_act.corrective_policy.CorrectiveACT.reference
408  brain_act.corrective_policy.ObservedSquare.forward
409  brain_act.corrective_policy.SquareEvidence.patches
410  act.act.visual.window (Linear.forward)
411  brain_act.corrective_policy.SquareEvidence.signals
412  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
413  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
414  brain_act.corrective_policy.SquareEvidence.decide
415  act.act.visual.token (Sequential.forward)
416  act.act.visual.token.0 (Linear.forward)
417  act.act.visual.token.1 (SiLU.forward)
418  act.act.visual.token.2 (Linear.forward)
419  act.act.visual.token.3 (SiLU.forward)
420  act.act.visual.output (Sequential.forward)
421  act.act.visual.output.0 (Linear.forward)
422  act.act.visual.output.1 (SiLU.forward)
423  act.act.visual.output.2 (Linear.forward)
424  brain_act.corrective_policy.Presence.forward
425  act.act.visual.presence.encoder (Sequential.forward)
426  act.act.visual.presence.encoder.0 (Conv2d.forward)
427  act.act.visual.presence.encoder.1 (_BatchNorm.forward)
428  act.act.visual.presence.encoder.2 (SiLU.forward)
429  act.act.visual.presence.encoder.3 (Conv2d.forward)
430  act.act.visual.presence.encoder.4 (_BatchNorm.forward)
431  act.act.visual.presence.encoder.5 (SiLU.forward)
432  act.act.visual.presence.encoder.6 (Conv2d.forward)
433  act.act.visual.presence.encoder.7 (_BatchNorm.forward)
434  act.act.visual.presence.encoder.8 (SiLU.forward)
435  act.act.visual.presence.encoder.9 (Conv2d.forward)
436  act.act.visual.presence.encoder.10 (_BatchNorm.forward)
437  act.act.visual.presence.encoder.11 (SiLU.forward)
438  act.act.visual.presence.encoder.12 (Flatten.forward)
439  act.act.visual.presence.encoder.13 (Linear.forward)
440  brain_act.corrective_policy.ObservedSquare.joint
441  brain_act.neural.hard
442  brain_act.corrective_policy.CorrectiveACT.review
443  brain_act.closed.SensorACT.review
444  brain_act.corrective_policy.CorrectiveACT.servo
445  brain_act.closed.RecurrentAttention.select
446  act.act.core.servo.init (Linear.forward)
447  act.act.core.servo.score (Linear.forward)
448  act.act.core.servo.values (Linear.forward)
449  brain_act.corrective_policy.CorrectiveACT.condition
450  brain_act.closed.SensorACT.condition
451  act.act.core.encode (Sequential.forward)
452  act.act.core.encode.0 (Linear.forward)
453  act.act.core.encode.1 (Tanh.forward)
454  act.act.core.encode (Sequential.forward)
455  act.act.core.encode.0 (Linear.forward)
456  act.act.core.encode.1 (Tanh.forward)
457  act.act.core.location (Sequential.forward)
458  act.act.core.location.0 (Linear.forward)
459  act.act.core.location.1 (Tanh.forward)
460  brain_act.closed.outer
461  brain_act.closed.outer
462  brain_act.closed.outer
463  brain_act.closed.outer
464  brain_act.closed.outer
465  brain_act.closed.outer
466  act.act.core.decoder.factor (Linear.forward)
467  brain_act.corrective_policy.CorrectiveACT.decoder
468  brain_act.closed.ChunkReadout.forward
469  act.act.core.decoder.queries (Linear.forward)
470  act.act.core.decoder.appearance (Linear.forward)
471  act.act.core.decoder.joints (Bilinear.forward)
472  brain_act.corrective_policy.CorrectiveReadout.forward
473  brain_act.corrective_policy.CorrectiveReadout.chunk
474  act.act.correction.propose (Sequential.forward)
475  act.act.correction.propose.0 (Linear.forward)
476  act.act.correction.propose.1 (Tanh.forward)
477  act.act.correction.decode (Linear.forward)
478  brain_act.corrective_policy.MotionQuery.forward
479  brain_act.corrective_policy.MotionQuery.scores
480  act.act.correction.reader.sensor (Sequential.forward)
481  act.act.correction.reader.sensor.0 (Linear.forward)
482  act.act.correction.reader.sensor.1 (SiLU.forward)
483  act.act.correction.reader.sensor.2 (Linear.forward)
484  act.act.correction.reader.project (Linear.forward)
485  brain_act.neural.hard
486  act.act.correction.reader.embedding (Linear.forward)
487  numpy.clip
488  sim.Sim.step
489  sim.Sim.advance
490  mj_step
491  mj_step
492  mj_forward
```
