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
