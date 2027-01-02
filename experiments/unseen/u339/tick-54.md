# Один такт из серии U339

Серия с seed `293975326663219631262219834460719321199`, опыт 0, такт 54. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых 281 тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все 41327 команд серии. Итог по [повторной проверке](verified.json) равен 9/10.

## Данные

Команда «Собери кувшин.» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    fbfc2b5d582e041563ba0b2d937dfa9a0f57edb39406cd5cc420c1fbeb4cab11
SHA-256 wrist  743b4c140934261adf39f55ea0eaf58eb0e12b89e9e6dc463721cf923565718f
q, рад         [0.19987725, -0.97454393, -0.25921372, 1.62983549, -0.69795179, 0.31999829]
```

Мозг получает текст, верхний кадр и собственную память. Решение `continue`, часть 1, грань 5, поворот 0, клетка 1. Место сборки [0.22000000, 0.05107381] м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        [0.19895945, -0.97146773, -0.25810477, 1.62909663, -0.69806349, 0.49000126]
В приводы, рад  [0.19895945, -0.97146773, -0.25810477, 1.62909663, -0.69806349, 0.49000126]
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило 0.00498945 рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

474 записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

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
038  brain.board.window (Linear.forward)
039  brain_act.closed.Camera.sample
040  brain.adapt.palette.basis (Sequential.forward)
041  brain.adapt.palette.basis.0 (Linear.forward)
042  brain.adapt.palette.basis.1 (SiLU.forward)
043  brain_act.neural.LocalBoard.compare
044  brain_act.placement.PatchVerifier.forward
045  brain_act.placement.PatchVerifier.features
046  brain_act.placement.PatchVerifier.attend
047  brain_act.placement.PatchVerifier.attend
048  brain_act.placement.PatchVerifier.features.<locals>.split
049  brain_act.placement.PatchVerifier.features.<locals>.split
050  brain_act.placement.PatchVerifier.attend
051  brain.board.verify.encoder (Sequential.forward)
052  brain.board.verify.encoder.0 (Conv2d.forward)
053  brain.board.verify.encoder.1 (SiLU.forward)
054  brain.board.verify.encoder.2 (Conv2d.forward)
055  brain.board.verify.encoder.3 (SiLU.forward)
056  brain.board.verify.encoder.4 (Conv2d.forward)
057  brain.board.verify.encoder.5 (SiLU.forward)
058  brain.board.verify.encoder.6 (Flatten.forward)
059  brain.board.verify.encoder.7 (Sequential.forward)
060  brain.board.verify.encoder.7.0 (Linear.forward)
061  brain.board.verify.encoder.7.1 (GELU.forward)
062  brain.board.verify.encoder.7.2 (Linear.forward)
063  brain_act.placement.PatchVerifier.classify
064  brain_act.reliability.Mixture.forward
065  brain_act.reliability.Mixture.evidence
066  brain.board.verify.judge.base (Sequential.forward)
067  brain.board.verify.judge.base.0 (Linear.forward)
068  brain.board.verify.judge.base.1 (SiLU.forward)
069  brain.board.verify.judge.base.2 (Linear.forward)
070  brain.board.verify.judge.base.3 (SiLU.forward)
071  brain.board.verify.judge.base.4 (Linear.forward)
072  brain_act.reliability.Relations.forward
073  brain.board.verify.judge.student.encode (Sequential.forward)
074  brain.board.verify.judge.student.encode.0 (LayerNorm.forward)
075  brain.board.verify.judge.student.encode.1 (Linear.forward)
076  brain.board.verify.judge.student.encode.2 (SiLU.forward)
077  brain.board.verify.judge.student.encode.3 (Linear.forward)
078  brain.board.verify.judge.student.mix (Sequential.forward)
079  brain.board.verify.judge.student.mix.0 (Linear.forward)
080  brain.board.verify.judge.student.mix.1 (SiLU.forward)
081  brain.board.verify.judge.student.mix.2 (Linear.forward)
082  brain.board.verify.judge.student.mix.3 (SiLU.forward)
083  brain.board.verify.judge.student.quality (Linear.forward)
084  brain.board.verify.judge.student.classify (Linear.forward)
085  brain_act.reliability.Reliability.forward
086  brain.board.verify.judge.fuse.gate (Sequential.forward)
087  brain.board.verify.judge.fuse.gate.0 (Linear.forward)
088  brain.board.verify.judge.fuse.gate.1 (SiLU.forward)
089  brain.board.verify.judge.fuse.gate.2 (Linear.forward)
090  brain_act.kit.KitBrain.rest
091  brain_act.closed.ComparisonBrain.rest
092  brain_act.closed.PairedRest.forward
093  brain.idle.classify (Sequential.forward)
094  brain.idle.classify.0 (Linear.forward)
095  brain.idle.classify.1 (GELU.forward)
096  brain.idle.classify.2 (Linear.forward)
097  brain_act.closed.Opportunity.forward
098  brain.opportunity.gru (GRU.forward)
099  brain.opportunity.head (Sequential.forward)
100  brain.opportunity.head.0 (Linear.forward)
101  brain.opportunity.head.1 (GELU.forward)
102  brain.opportunity.head.2 (Linear.forward)
103  brain_act.neural.hard
104  brain_act.closed.Outcome.forward
105  brain.outcome.cell (GRU.forward)
106  brain.outcome.gain (Sequential.forward)
107  brain.outcome.gain.0 (Linear.forward)
108  brain.outcome.gain.1 (GELU.forward)
109  brain.outcome.gain.2 (Linear.forward)
110  brain.outcome.finish (Sequential.forward)
111  brain.outcome.finish.0 (Linear.forward)
112  brain.outcome.finish.1 (GELU.forward)
113  brain.outcome.finish.2 (Linear.forward)
114  brain_act.neural.hard
115  brain.goal (Sequential.forward)
116  brain.goal.0 (Linear.forward)
117  brain.goal.1 (GELU.forward)
118  brain.goal.2 (Linear.forward)
119  brain_act.neural.hard
120  brain_act.neural.hard
121  brain_act.neural.hard
122  brain_act.closed.VisualBrain.audit
123  brain_act.stickers.StickerACT.forward
124  brain_act.corrective_policy.CorrectiveACT.forward
125  brain_act.closed.SensorACT.forward
126  brain_act.corrective_policy.CorrectiveACT.adapt
127  reference_policy.ReuseGrid.grid
128  brain_act.corrective_policy.CorrectiveACT.adapt
129  brain_act.closed.Camera.sample
130  act.act.core.adapt.palette.basis (Sequential.forward)
131  act.act.core.adapt.palette.basis.0 (Linear.forward)
132  act.act.core.adapt.palette.basis.1 (SiLU.forward)
133  brain_act.corrective_policy.CorrectiveACT.wrist
134  brain_act.neural.Wrist.forward
135  brain_act.neural.Wrist.encode
136  act.act.core.wrist.net (Sequential.forward)
137  act.act.core.wrist.net.0 (Flatten.forward)
138  act.act.core.wrist.net.1 (Linear.forward)
139  act.act.core.wrist.net.2 (GELU.forward)
140  act.act.core.wrist.net.3 (Linear.forward)
141  act.act.core.wrist.net.4 (GELU.forward)
142  act.act.core.wrist.net.5 (Linear.forward)
143  brain_act.corrective_policy.CorrectiveACT.servo
144  brain_act.closed.RecurrentAttention.forward
145  act.act.core.servo.summary (Sequential.forward)
146  act.act.core.servo.summary.0 (Linear.forward)
147  act.act.core.servo.summary.1 (GELU.forward)
148  act.act.core.servo.summary.2 (Linear.forward)
149  brain_act.neural.hard
150  brain_act.closed.RecurrentAttention.motion
151  act.act.core.servo.scales (Linear.forward)
152  act.act.core.servo.observe (Linear.forward)
153  act.act.core.servo.attend (TransformerEncoderLayer.forward)
154  act.act.core.servo.progress (Linear.forward)
155  brain_act.neural.hard
156  act.act.core.servo.report (Sequential.forward)
157  act.act.core.servo.report.0 (Linear.forward)
158  act.act.core.servo.report.1 (GELU.forward)
159  act.act.core.servo.report.2 (Linear.forward)
160  act.act.core.servo.gru (GRUCell.forward)
161  brain_act.neural.hard
162  brain_act.neural.hard
163  brain_act.corrective_policy.CorrectiveACT.choose
164  brain_act.closed.SensorACT.choose
165  act.act.core.select (Sequential.forward)
166  act.act.core.select.0 (Linear.forward)
167  act.act.core.select.1 (GELU.forward)
168  act.act.core.select.2 (Linear.forward)
169  brain_act.neural.hard
170  reference_policy.MultiViewACT.contact_view
171  reference_policy.feature
172  reference_policy.MultiViewACT.depth
173  act.act.core.contact.shift (Sequential.forward)
174  act.act.core.contact.shift.0 (Linear.forward)
175  act.act.core.contact.shift.1 (GELU.forward)
176  act.act.core.contact.shift.2 (Linear.forward)
177  brain_act.neural.hard
178  act.act.core.contact.intent (Sequential.forward)
179  act.act.core.contact.intent.0 (Linear.forward)
180  act.act.core.contact.intent.1 (GELU.forward)
181  act.act.core.contact.intent.2 (Linear.forward)
182  brain_act.neural.hard
183  brain_act.autonomous.InHandPolicy.forward
184  act.act.core.policy.values (Sequential.forward)
185  act.act.core.policy.values.0 (Linear.forward)
186  act.act.core.policy.values.1 (SiLU.forward)
187  act.act.core.policy.values.2 (Linear.forward)
188  act.act.core.policy.values.3 (SiLU.forward)
189  act.act.core.policy.values.4 (Linear.forward)
190  brain_act.neural.hard
191  brain_act.corrective_policy.CorrectiveACT.feedback
192  reference_policy.ResponsiveACT.feedback
193  brain_act.closed.MissedGrasp.forward
194  act.act.core.observer.confidence (Sequential.forward)
195  act.act.core.observer.confidence.0 (Linear.forward)
196  act.act.core.observer.confidence.1 (Tanh.forward)
197  act.act.core.observer.confidence.2 (Linear.forward)
198  act.act.core.observer.confidence.3 (SiLU.forward)
199  act.act.core.observer.confidence.4 (Linear.forward)
200  brain_act.neural.hard
201  act.act.core.observer.revision (Linear.forward)
202  brain_act.neural.hard
203  brain_act.neural.hard
204  brain_act.resistance.History.forward
205  act.act.core.history.encode (Sequential.forward)
206  act.act.core.history.encode.0 (Linear.forward)
207  act.act.core.history.encode.1 (SiLU.forward)
208  act.act.core.history.memory (GRU.forward)
209  act.act.core.history.score (Linear.forward)
210  brain_act.neural.hard
211  brain_act.resistance.Revision.forward
212  act.act.core.revision.vote (Sequential.forward)
213  act.act.core.revision.vote.0 (Linear.forward)
214  act.act.core.revision.vote.1 (SiLU.forward)
215  act.act.core.revision.vote.2 (Linear.forward)
216  brain_act.neural.hard
217  brain_act.neural.hard
218  brain_act.corrective_policy.CorrectiveACT.adapt
219  brain_act.closed.Camera.sample
220  act.act.core.adapt.palette.basis (Sequential.forward)
221  act.act.core.adapt.palette.basis.0 (Linear.forward)
222  act.act.core.adapt.palette.basis.1 (SiLU.forward)
223  brain_act.corrective_policy.CorrectiveACT.pickup
224  reference_policy.FocusACT.pickup
225  brain_act.comparison.ComparativeView.fuse
226  brain_act.neural.SceneTokens.fuse
227  brain_act.comparison.ComparativeView.retrieve
228  brain_act.catalogue.CatalogueView.retrieve
229  brain_act.boundary.Margin.forward
230  act.act.core.attention.encoder.propose.encoder (Sequential.forward)
231  act.act.core.attention.encoder.propose.encoder.0 (Conv2d.forward)
232  act.act.core.attention.encoder.propose.encoder.1 (SiLU.forward)
233  act.act.core.attention.encoder.propose.encoder.2 (Conv2d.forward)
234  act.act.core.attention.encoder.propose.encoder.3 (SiLU.forward)
235  act.act.core.attention.encoder.propose.encoder.4 (Conv2d.forward)
236  act.act.core.attention.encoder.propose.encoder.5 (SiLU.forward)
237  act.act.core.attention.encoder.propose.encoder.6 (Conv2d.forward)
238  act.act.core.attention.encoder.propose.encoder.7 (SiLU.forward)
239  act.act.core.attention.encoder.propose.encoder.8 (Conv2d.forward)
240  brain_act.boundary.Boundary.forward
241  act.act.core.attention.encoder.propose.head.vote (Sequential.forward)
242  act.act.core.attention.encoder.propose.head.vote.0 (Linear.forward)
243  act.act.core.attention.encoder.propose.head.vote.1 (SiLU.forward)
244  act.act.core.attention.encoder.propose.head.vote.2 (Linear.forward)
245  act.act.core.attention.encoder.propose.head.vote.3 (SiLU.forward)
246  act.act.core.attention.encoder.propose.head.vote.4 (Linear.forward)
247  act.act.core.attention.encoder.propose.head.residual (Linear.forward)
248  act.act.core.attention.encoder.local (MaxPool2d.forward)
249  brain_act.catalogue.PictureAttention.forward
250  brain_act.catalogue.PictureAttention.query
251  brain_act.catalogue.VisibleAttention.encode
252  act.act.core.attention.encoder.appearance.visible (Sequential.forward)
253  act.act.core.attention.encoder.appearance.visible.0 (Linear.forward)
254  act.act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
255  act.act.core.attention.encoder.appearance.visible.2 (Linear.forward)
256  brain_act.catalogue.VisibleAttention.classify
257  brain_act.catalogue.Inventory.signals
258  brain_act.catalogue.Evidence.combine
259  brain_act.catalogue.Evidence.forward
260  act.act.core.attention.encoder.evidence (Sequential.forward)
261  act.act.core.attention.encoder.evidence.0 (Linear.forward)
262  act.act.core.attention.encoder.evidence.1 (SiLU.forward)
263  act.act.core.attention.encoder.evidence.2 (Linear.forward)
264  act.act.core.attention.encoder.evidence.3 (SiLU.forward)
265  act.act.core.attention.encoder.evidence.4 (Linear.forward)
266  brain_act.comparison.ComparativeView.positions
267  brain_act.detail.DetailView.refine
268  brain_act.comparison.ComparativeView.appearance
269  brain_act.catalogue.VisibleAttention.encode
270  act.act.core.attention.encoder.appearance.visible (Sequential.forward)
271  act.act.core.attention.encoder.appearance.visible.0 (Linear.forward)
272  act.act.core.attention.encoder.appearance.visible.1 (SiLU.forward)
273  act.act.core.attention.encoder.appearance.visible.2 (Linear.forward)
274  brain_act.catalogue.VisibleAttention.classify
275  brain_act.detail.ContrastView.unit
276  brain_act.detail.ContrastView.unit
277  brain_act.comparison.ComparativeView.readings
278  brain_act.comparison.ComparativeView.split_kits
279  brain_act.comparison.ComparativeView.split_kits
280  brain_act.comparison.Comparison.signals
281  brain_act.comparison.ComparativeView.attend
282  brain_act.comparison.Comparison.forward
283  act.act.core.attention.vote.encode (Sequential.forward)
284  act.act.core.attention.vote.encode.0 (Linear.forward)
285  act.act.core.attention.vote.encode.1 (SiLU.forward)
286  act.act.core.attention.vote.encode.2 (Linear.forward)
287  act.act.core.attention.vote.encode.3 (SiLU.forward)
288  act.act.core.attention.vote.vote (Sequential.forward)
289  act.act.core.attention.vote.vote.0 (Linear.forward)
290  act.act.core.attention.vote.vote.1 (SiLU.forward)
291  act.act.core.attention.vote.vote.2 (Linear.forward)
292  brain_act.neural.hard
293  brain_act.comparison.ComparativeView.positions
294  brain_act.pointing.ContextFocus.forward
295  act.act.core.focus.read (Sequential.forward)
296  act.act.core.focus.read.0 (Conv2d.forward)
297  act.act.core.focus.read.1 (SiLU.forward)
298  act.act.core.focus.read.2 (Conv2d.forward)
299  act.act.core.focus.read.3 (SiLU.forward)
300  act.act.core.focus.read.4 (Conv2d.forward)
301  act.act.core.focus.read.5 (SiLU.forward)
302  act.act.core.focus.read.6 (Conv2d.forward)
303  act.act.core.focus.read.7 (SiLU.forward)
304  act.act.core.focus.read.8 (Flatten.forward)
305  act.act.core.focus.decode (Sequential.forward)
306  act.act.core.focus.decode.0 (Linear.forward)
307  act.act.core.focus.decode.1 (SiLU.forward)
308  act.act.core.focus.decode.2 (Linear.forward)
309  brain_act.pointing.Multiple.forward
310  brain_act.pointing.Spatial.forward
311  act.act.core.focus.branches.0.appearance (Sequential.forward)
312  act.act.core.focus.branches.0.appearance.0 (LayerNorm.forward)
313  act.act.core.focus.branches.0.appearance.1 (Linear.forward)
314  act.act.core.focus.branches.0.appearance.2 (SiLU.forward)
315  act.act.core.focus.branches.0.mix (Sequential.forward)
316  act.act.core.focus.branches.0.mix.0 (Linear.forward)
317  act.act.core.focus.branches.0.mix.1 (SiLU.forward)
318  act.act.core.focus.branches.0.mix.2 (Linear.forward)
319  brain_act.pointing.Spatial.forward
320  act.act.core.focus.branches.1.appearance (Sequential.forward)
321  act.act.core.focus.branches.1.appearance.0 (LayerNorm.forward)
322  act.act.core.focus.branches.1.appearance.1 (Linear.forward)
323  act.act.core.focus.branches.1.appearance.2 (SiLU.forward)
324  act.act.core.focus.branches.1.mix (Sequential.forward)
325  act.act.core.focus.branches.1.mix.0 (Linear.forward)
326  act.act.core.focus.branches.1.mix.1 (SiLU.forward)
327  act.act.core.focus.branches.1.mix.2 (Linear.forward)
328  brain_act.pointing.Spatial.forward
329  act.act.core.focus.branches.2.appearance (Sequential.forward)
330  act.act.core.focus.branches.2.appearance.0 (LayerNorm.forward)
331  act.act.core.focus.branches.2.appearance.1 (Linear.forward)
332  act.act.core.focus.branches.2.appearance.2 (SiLU.forward)
333  act.act.core.focus.branches.2.mix (Sequential.forward)
334  act.act.core.focus.branches.2.mix.0 (Linear.forward)
335  act.act.core.focus.branches.2.mix.1 (SiLU.forward)
336  act.act.core.focus.branches.2.mix.2 (Linear.forward)
337  brain_act.pointing.Spatial.forward
338  act.act.core.focus.branches.3.appearance (Sequential.forward)
339  act.act.core.focus.branches.3.appearance.0 (LayerNorm.forward)
340  act.act.core.focus.branches.3.appearance.1 (Linear.forward)
341  act.act.core.focus.branches.3.appearance.2 (SiLU.forward)
342  act.act.core.focus.branches.3.mix (Sequential.forward)
343  act.act.core.focus.branches.3.mix.0 (Linear.forward)
344  act.act.core.focus.branches.3.mix.1 (SiLU.forward)
345  act.act.core.focus.branches.3.mix.2 (Linear.forward)
346  brain_act.neural.Readout.forward
347  act.act.core.readout.encode (Sequential.forward)
348  act.act.core.readout.encode.0 (Linear.forward)
349  act.act.core.readout.encode.1 (Tanh.forward)
350  act.act.core.readout.keys (Embedding.forward)
351  brain_act.neural.hard
352  act.act.core.readout.bank.0 (Linear.forward)
353  act.act.core.readout.bank.1 (Softmax.forward)
354  act.act.core.readout.bank.2 (Linear.forward)
355  brain_act.neural.Strategy.predict
356  brain_act.neural.hard
357  act.act.core.strategy.forecast (Sequential.forward)
358  act.act.core.strategy.forecast.0 (Linear.forward)
359  act.act.core.strategy.forecast.1 (GELU.forward)
360  act.act.core.strategy.forecast.2 (Linear.forward)
361  brain_act.neural.hard
362  act.act.core.contact.intent (Sequential.forward)
363  act.act.core.contact.intent.0 (Linear.forward)
364  act.act.core.contact.intent.1 (GELU.forward)
365  act.act.core.contact.intent.2 (Linear.forward)
366  brain_act.neural.hard
367  brain_act.neural.Strategy.forward
368  act.act.core.strategy.preference (Sequential.forward)
369  act.act.core.strategy.preference.0 (Linear.forward)
370  act.act.core.strategy.preference.1 (GELU.forward)
371  act.act.core.strategy.preference.2 (Linear.forward)
372  brain_act.neural.hard
373  act.act.core.strategy.direction (Linear.forward)
374  brain_act.neural.hard
375  act.act.core.strategy.effort (Sequential.forward)
376  act.act.core.strategy.effort.0 (Linear.forward)
377  act.act.core.strategy.effort.1 (GELU.forward)
378  act.act.core.strategy.effort.2 (Linear.forward)
379  brain_act.neural.hard
380  act.act.core.strategy.route (Sequential.forward)
381  act.act.core.strategy.route.0 (Linear.forward)
382  act.act.core.strategy.route.1 (GELU.forward)
383  act.act.core.strategy.route.2 (Linear.forward)
384  brain_act.neural.hard
385  act.act.core.strategy.variants (Linear.forward)
386  reference_policy.FocusACT.confirmation
387  brain_act.comparison.ComparativeView.fuse
388  brain_act.neural.SceneTokens.fuse
389  brain_act.corrective_policy.CorrectiveACT.reference
390  brain_act.corrective_policy.ObservedSquare.forward
391  brain_act.corrective_policy.SquareEvidence.patches
392  act.act.visual.window (Linear.forward)
393  brain_act.corrective_policy.SquareEvidence.signals
394  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
395  brain_act.corrective_policy.SquareEvidence.signals.<locals>.affinity
396  brain_act.corrective_policy.SquareEvidence.decide
397  act.act.visual.token (Sequential.forward)
398  act.act.visual.token.0 (Linear.forward)
399  act.act.visual.token.1 (SiLU.forward)
400  act.act.visual.token.2 (Linear.forward)
401  act.act.visual.token.3 (SiLU.forward)
402  act.act.visual.output (Sequential.forward)
403  act.act.visual.output.0 (Linear.forward)
404  act.act.visual.output.1 (SiLU.forward)
405  act.act.visual.output.2 (Linear.forward)
406  brain_act.corrective_policy.Presence.forward
407  act.act.visual.presence.encoder (Sequential.forward)
408  act.act.visual.presence.encoder.0 (Conv2d.forward)
409  act.act.visual.presence.encoder.1 (_BatchNorm.forward)
410  act.act.visual.presence.encoder.2 (SiLU.forward)
411  act.act.visual.presence.encoder.3 (Conv2d.forward)
412  act.act.visual.presence.encoder.4 (_BatchNorm.forward)
413  act.act.visual.presence.encoder.5 (SiLU.forward)
414  act.act.visual.presence.encoder.6 (Conv2d.forward)
415  act.act.visual.presence.encoder.7 (_BatchNorm.forward)
416  act.act.visual.presence.encoder.8 (SiLU.forward)
417  act.act.visual.presence.encoder.9 (Conv2d.forward)
418  act.act.visual.presence.encoder.10 (_BatchNorm.forward)
419  act.act.visual.presence.encoder.11 (SiLU.forward)
420  act.act.visual.presence.encoder.12 (Flatten.forward)
421  act.act.visual.presence.encoder.13 (Linear.forward)
422  brain_act.corrective_policy.ObservedSquare.joint
423  brain_act.neural.hard
424  brain_act.corrective_policy.CorrectiveACT.review
425  brain_act.closed.SensorACT.review
426  brain_act.corrective_policy.CorrectiveACT.servo
427  brain_act.closed.RecurrentAttention.select
428  act.act.core.servo.init (Linear.forward)
429  act.act.core.servo.score (Linear.forward)
430  act.act.core.servo.values (Linear.forward)
431  brain_act.corrective_policy.CorrectiveACT.condition
432  brain_act.closed.SensorACT.condition
433  act.act.core.encode (Sequential.forward)
434  act.act.core.encode.0 (Linear.forward)
435  act.act.core.encode.1 (Tanh.forward)
436  act.act.core.encode (Sequential.forward)
437  act.act.core.encode.0 (Linear.forward)
438  act.act.core.encode.1 (Tanh.forward)
439  act.act.core.location (Sequential.forward)
440  act.act.core.location.0 (Linear.forward)
441  act.act.core.location.1 (Tanh.forward)
442  brain_act.closed.outer
443  brain_act.closed.outer
444  brain_act.closed.outer
445  brain_act.closed.outer
446  brain_act.closed.outer
447  brain_act.closed.outer
448  act.act.core.decoder.factor (Linear.forward)
449  brain_act.corrective_policy.CorrectiveACT.decoder
450  brain_act.closed.ChunkReadout.forward
451  act.act.core.decoder.queries (Linear.forward)
452  act.act.core.decoder.appearance (Linear.forward)
453  act.act.core.decoder.joints (Bilinear.forward)
454  brain_act.corrective_policy.CorrectiveReadout.forward
455  brain_act.corrective_policy.CorrectiveReadout.chunk
456  act.act.correction.propose (Sequential.forward)
457  act.act.correction.propose.0 (Linear.forward)
458  act.act.correction.propose.1 (Tanh.forward)
459  act.act.correction.decode (Linear.forward)
460  brain_act.corrective_policy.MotionQuery.forward
461  brain_act.corrective_policy.MotionQuery.scores
462  act.act.correction.reader.sensor (Sequential.forward)
463  act.act.correction.reader.sensor.0 (Linear.forward)
464  act.act.correction.reader.sensor.1 (SiLU.forward)
465  act.act.correction.reader.sensor.2 (Linear.forward)
466  act.act.correction.reader.project (Linear.forward)
467  brain_act.neural.hard
468  act.act.correction.reader.embedding (Linear.forward)
469  numpy.clip
470  sim.Sim.step
471  sim.Sim.advance
472  mj_step
473  mj_step
474  mj_forward
```
