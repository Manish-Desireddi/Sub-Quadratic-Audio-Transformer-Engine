# Research programme

The engine's central claim is narrow and testable: **causal linear attention with a decayed
recurrent state gives audio models time linear in sequence length and memory independent of it,
at a quality cost that distillation can make small enough to matter.** The first half is
mathematics plus measurement. The second half is an empirical question this repository has not
yet answered, and it is stated here as a hypothesis, not a result.

## Claims, status and the evidence that would falsify each

| ID | Claim | Status | Evidence | Falsified if |
| :--- | :--- | :--- | :--- | :--- |
| H1 | The chunked scan equals the token-by-token recurrence | proven by test | `tests/test_attention.cpp` (float64 reference, several head sizes and chunk boundaries) | any shape differs beyond float32 rounding |
| H2 | Streaming in pieces with carried state equals one pass | proven by test | `tests/test_cpp_stream_state.py`, `tests/test_model_boundaries.py` | outputs differ beyond rounding |
| H3 | Time is linear in sequence length | measured | `benchmarks/scaling_study.py`, log-log slope of latency vs length | slope clearly above 1 at large lengths |
| H4 | Peak memory of the streamed path does not grow with length | measured | same script | peak memory grows with length |
| H5 | A softmax transformer can be distilled into this operator with small quality loss on speech | **open** | none | word error rate gap above a pre-registered bound |
| H6 | The state size is enough for the long-range dependencies speech needs | **open** | none | accuracy on long-context probes falls with length |

## Mathematics

For one head with decay $\gamma \in [0,1]$ and feature map $\phi(x)=\mathrm{ELU}(x)+1 > 0$:

$$S_t=\gamma S_{t-1}+\phi(k_t)^\top v_t,\qquad o_t=\phi(q_t)S_t .$$

1. **Exactness of chunking.** Splitting a sequence at any index $c$ and carrying $S_c$ is exact
   because the recurrence is a linear time-invariant system in $S$: the output after the split
   is $\gamma^{t-c}\phi(q_t)S_c$ plus the contribution of the new tokens. This is what H1 and H2
   verify numerically.
2. **Cost.** One step costs $O(d_h d)$ and holds $d_h^2$ state per head, independent of $t$.
3. **What is lost.** The state has $d_h^2$ numbers per head. A softmax layer can in principle
   retrieve any of $t$ distinct keys exactly; a state of fixed size cannot (it is a rank-limited
   compression). Decay $\gamma<1$ additionally bounds the effective memory horizon to about
   $1/(1-\gamma)$ tokens. Whether that suffices for speech is H5 and H6, and no argument here
   replaces the experiment.

Prior art the work builds on and must be compared against: Katharopoulos et al. 2020
(linear attention as an RNN), and the later gated and decayed linear-attention line of work
(RetNet, GLA, Mamba-style state-space models).

## Experiments still needed (each needs data or compute that is not in this repository)

1. **Distillation quality (H5).** Distil a small pretrained speech model (for example a
   wav2vec2 or Whisper-tiny class encoder) with `subq_audio.surgery`, then report word error
   rate on LibriSpeech test-clean against the teacher, with the bound fixed before the run.
   Needs: dataset download, model weights, GPU hours.
2. **Long-context probe (H6).** Synthetic-free test on real long recordings: accuracy of
   keyword retrieval as the distance to the keyword grows.
3. **Baselines.** Same model with softmax attention, with a sliding window, and with a Mamba-style
   layer, at equal parameter count.
4. **Ablations.** Decay $\gamma$ (fixed vs learned per head), head count, feature map.

Nothing is reported as a result until its raw numbers, command and hardware are in
`benchmarks/results/` and a pull request links them.

## Reproduce what exists

```bash
python benchmarks/scaling_study.py            # H3 and H4, writes benchmarks/results/scaling_<host>.json
python -m pytest tests/test_cpp_stream_state.py tests/test_model_boundaries.py   # H2
ctest --test-dir build -C Release                                          # H1, see CONTRIBUTING
```
