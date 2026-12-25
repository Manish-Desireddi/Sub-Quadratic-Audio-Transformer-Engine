# H5 / H6 protocol (written before any result was produced)

Fixed in advance so the outcome cannot be tuned to the bound.

## Setup

- Teacher: `facebook/wav2vec2-base-960h` (CTC, 12-layer bidirectional encoder, ~95M parameters).
- Student: the same network with every encoder self-attention replaced by `SubQLinearAttention`
  (bidirectional) through `subq_audio.surgery`, then distilled.
- Distillation data: LibriSpeech `dev-clean` only. Evaluation data: LibriSpeech `test-clean`
  (2620 utterances), never used for training or model selection.
- Distillation recipe, fixed: stage 1 layer-wise hidden-state matching, stage 2 logit KD plus CTC
  loss against the reference transcript; AdamW; at most 3 GPU-hours on one RTX 4050 (6 GB) in
  total; the final checkpoint is evaluated, not the best on test.
- Metric: word error rate (WER) with `jiwer`, upper-case transcripts, no language model.

## H5 (quality)

PASS if `WER_student - WER_teacher <= 2.0` absolute percentage points on the full test-clean set.
FAIL otherwise. Both numbers are measured by the same script on the same audio.

## H6 (long context)

Concatenate consecutive test-clean utterances into inputs of about 10 s (reference), 30 s,
60 s and 120 s (transcripts concatenated). For each length compute
`gap(L) = WER_student(L) - WER_teacher(L)` on at least 20 inputs per length.

PASS if `gap(120 s) - gap(10 s) <= 1.0` absolute points, i.e. the student does not fall behind
the teacher as context grows. FAIL otherwise. The teacher itself may degrade with length; only
the gap counts.

## Reporting

Both outcomes are published. A FAIL is a result: it says where the fixed-size state or the short
distillation budget is not enough, and it is recorded in `docs/research/README.md` and the
release notes. No synthetic audio, no mocked numbers.

## Amendments (recorded before the run they describe)

Pass criteria for H5 and H6, data splits, metric and the teacher/student pair are unchanged.

### Attempt 1 (3 GPU-hours): invalid
A training-loop bug (`student.train()` enabled Wav2Vec2 layerdrop, so layer-wise targets were
misaligned) left the student emitting only blanks: H5 WER 99.9 %. Its H6 "pass" is vacuous and is not
claimed. Results: `benchmarks/results/h5_h6_20261215.json`.

### Attempt 2 (3 GPU-hours): H5 FAIL, H6 PASS
Fixes: student in `eval()`; stage 1 teacher-forced per layer with variance-normalised MSE; the
recurrent scan runs in fp32 under autocast (fp16 overflowed on utterance-length inputs).
H5: student 9.08 % vs teacher 3.38 %, gap 5.70 > 2.0 (FAIL). H6: gap growth -0.34 <= 1.0 (PASS).
Stage-2 loss was still falling at the end of the budget.
Results: `benchmarks/results/h5_h6_attempt2_20261215.json`.

### Attempt 3 (decided 2026-12-15, before it runs)
Continuation of the attempt-2 checkpoint on the same training data (dev-clean only), stage 2 only,
300 more minutes, learning rate 5e-5 decayed to zero by cosine schedule over the stage.
Cumulative distillation budget is therefore about 8 GPU-hours, up from the 3 pre-registered, and
the result is reported as such. The final checkpoint is evaluated once on full test-clean; no
further attempts are made with the same recipe and budget. Pass criteria are the ones above.

#### Attempt 3 result: H5 FAIL, H6 PASS
Final checkpoint, evaluated once on full test-clean (2620 utterances), same teacher, same script.
H5: student 8.23 % vs teacher 3.38 %, gap 4.85 > 2.0 (FAIL).
H6 gaps: 2.45 (10 s), 2.70 (30 s), 2.92 (60 s), 1.90 (120 s); growth -0.55 <= 1.0 (PASS).
Stage-2 training loss fell from about 0.13 to about 0.04 while WER improved by 0.85 points, so the
extra budget did not carry over to unseen speakers; overfitting to dev-clean is the leading
explanation and is untested. Per the amendment above, no further run with this recipe and budget.
Results: `benchmarks/results/h5_h6_attempt3_20261215.json`. Hardware: RTX 4050 Laptop GPU, torch 2.11.0+cu128.

### Attempt 4 (decided 2026-12-17, before it runs)
Reason: attempt 3 cut training loss from about 0.13 to 0.04 but test WER only from 9.08 % to 8.23 %,
after about 15 passes over the 2557 dev-clean utterances. The hypothesis is that the student
overfits the small training set. Attempt 4 tests it by changing only the training data.

- Training data: LibriSpeech `train-clean-100` (28,539 utterances, utterances up to 16 s used).
  `test-clean` is never read during training; `distill.py` refuses a split named `test*`.
- Initialisation: the attempt-3 weights (themselves trained on dev-clean only).
- Recipe otherwise unchanged: stage 2 only (logit KD plus 0.5 x CTC), AdamW, learning rate 1e-4
  decayed to zero by a cosine schedule, one utterance per micro-batch, 8 accumulation steps.
- Budget: 600 minutes of stage 2 on one RTX 4050, about 18 cumulative GPU-hours over all attempts.
- Selection: the final checkpoint, evaluated once on full `test-clean` and the H6 set. No
  intermediate test evaluation, no checkpoint picking, no further attempt after this one with
  this recipe whatever the outcome. A partial checkpoint is saved every 30 minutes for crash recovery only.
- Pass criteria unchanged: H5 gap <= 2.0 points; H6 gap growth <= 1.0 point.

#### Attempt 4 status: stopped, not evaluated
The run ended at 292 of 600 minutes (step 2540) when its session closed. The optimizer state was not
saved, so it cannot continue as registered. It was then abandoned because of the finding below; its
partial checkpoint was never evaluated on test-clean.

### Operator defect found 2026-12-23
Attempts 1 to 4 used a bidirectional operator, `fwd + bwd - v`, that gave each frame a negative weight
on itself (layer means -0.68 to -0.94 for the attempt-3 student, one dev-clean utterance). It is
replaced by a single joint normalisation (ADR-0007 item 7). The results above stand as measurements
of the old operator at commit `2c00c4e` and say nothing about the new one. Whether the defect
contributed to the H5 gap is untested. A run with the new operator needs its own pre-registration.

### Attempt 5 (registered 2026-12-24, before it runs)
First run with the joint-normalised operator, on a hosted GPU (Kaggle, two T4s).

- Initialisation: the teacher's weights. No earlier student is reused: those were fitted to the old
  operator, and all of them saw dev-clean.
- Training data: `train-clean-100`, utterances up to 16 s. Validation: `dev-clean`, now unseen by the student.
- Recipe: stage 1 layer-wise matching, 4,000 steps at 5e-4; stage 2 logit KD plus 0.5 x CTC, 24,000
  steps at 5e-5 (about 7.2 epochs); each stage decays to zero by cosine; AdamW, 8 utterances per step, seed 0.
- Budget in optimizer steps, not minutes, so that session limits and GPU speed do not change the recipe.
  Sessions are chained through checkpoints holding the optimizer, loss-scaler and data-order state.
- Before registration the recipe ran for 60 + 60 steps on dev-clean to measure speed. Those weights were
  discarded. Expected cost: about 18 hours on two T4s.
- Code: the sources packed into the hosted notebook, archive sha256
  `7dfdd20ca4617d919db4662711b19797dbe8a1adda9f28f9dbc5a6ead044fdd6`.
- Selection: the final checkpoint only. It is scored on dev-clean first, then once on test-clean and the
  H6 set, whatever dev-clean shows.
- Limitation: test-clean has already been scored for attempts 1 to 3, so it is not a fresh test set.
- Pass criteria unchanged: H5 gap <= 2.0 points; H6 gap growth <= 1.0 point.

#### Attempt 5 result: H5 PASS, H6 PASS
Final checkpoint (4,000 + 24,000 steps), two chained sessions, 665 training minutes (about 11 hours) on
two T4s. No utterance was dropped for a non-finite loss. The step count includes updates the fp16 loss
scaler skipped on overflow; the scale fell at least once, and those updates were not counted. Scored on dev-clean, then once on test-clean, same script, teacher and metric.

| Split | Teacher WER | Student WER | Gap (bound 2.0) | H6 gaps at 10 / 30 / 60 / 120 s | Growth (bound 1.0) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| dev-clean (2,703) | 3.17 % | 3.76 % | 0.59 | 0.57 / 0.45 / 0.11 / -1.13 | -1.70 |
| test-clean (2,620) | 3.38 % | 4.02 % | 0.64 | 0.14 / -0.05 / -0.14 / -1.04 | -1.18 |

What this does and does not show:
- One seed and one teacher. There is no confidence interval on the gap.
- H6 uses 20 inputs per length, so the negative gaps are not evidence that the student beats the teacher.
- Operator, training data, initialisation and schedule all changed since attempt 3. The improvement cannot
  be attributed to any one of them without an ablation.
- The student is the bidirectional operator. This says nothing about the quality of the causal, streaming one.
- test-clean had already been scored for attempts 1 to 3.

The numbers in the result files were copied from the notebook log at full precision.
Results: `benchmarks/results/h5_h6_attempt5_20261224.json` (test-clean),
`benchmarks/results/h5_h6_attempt5_dev_clean_20261224.json`.

### Follow-up analysis of attempt 5 (method fixed 2026-12-25, before it runs)
Not a new test: the same checkpoint is scored again to put intervals on the numbers above. The H5 and H6
verdicts stay those of the registered run.

- `benchmarks/h5/confidence.py` stores word errors per input for teacher and student on test-clean.
- 95 % percentile bootstrap, 10,000 resamples, seed 0. Whole speakers are resampled (utterances of one
  speaker are not independent), with the same draw for teacher, student and all lengths.
- H6 uses every group that can be formed, not 20 per length. Groups stay inside one speaker so that
  speakers can be resampled, so they differ from those of the registered run.
- Reported whatever it shows. The interval covers the choice of speakers, not the training seed.

#### Result of the follow-up (2026-12-25)
Same checkpoint (sha256 `496d2032e200a97aad0073a1694bcc57fcc643a4bae02710b746517eff433af9`), 40 speakers. The utterance-level gap
reproduces the registered run (0.641).

| Quantity | Inputs | Estimate | 95 % interval | Bound |
| :--- | :--- | :--- | :--- | :--- |
| H5 gap, single utterances | 2,620 | 0.64 | 0.46 to 0.85 | 2.0 |
| Gap at 10 s | 1,267 | 0.62 | 0.43 to 0.82 | |
| Gap at 30 s | 535 | 0.52 | 0.33 to 0.71 | |
| Gap at 60 s | 277 | 0.18 | -0.01 to 0.36 | |
| Gap at 120 s | 128 | -0.79 | -0.98 to -0.60 | |
| H6 growth, 10 s to 120 s | | -1.41 | -1.61 to -1.21 | 1.0 |

- The student is worse than the teacher on ordinary utterances; that interval excludes zero.
- At 120 s the student makes fewer errors than the teacher. These inputs are utterances joined together and
  both models were trained on short clips, so this shows that the student tolerates such inputs better. It
  is not evidence for natural long recordings.
- The interval covers the choice of speakers only. Variation between training seeds is still unmeasured.

Results: `benchmarks/results/h5_h6_attempt5_confidence_20261225.json` holds the word errors of every input.
`python benchmarks/h5/confidence.py --analyse <file>` recomputes the table from it.
