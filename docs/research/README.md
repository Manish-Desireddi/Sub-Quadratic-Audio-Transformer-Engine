# Research programme

The engine's central claim is narrow and testable: **causal linear attention with a decayed
recurrent state gives audio models time linear in sequence length and memory independent of it,
at a quality cost that distillation can make small enough to matter.** The first half is
mathematics plus measurement. The second half is empirical: it is met for the bidirectional
operator on one speech model with one seed (H5, H6 below) and still open for the causal, streaming one.

## Claims, status and the evidence that would falsify each

| ID | Claim | Status | Evidence | Falsified if |
| :--- | :--- | :--- | :--- | :--- |
| H1 | The chunked scan equals the token-by-token recurrence | proven by test | `tests/test_attention.cpp` (float64 reference, several head sizes and chunk boundaries) | any shape differs beyond float32 rounding |
| H2 | Streaming in pieces with carried state equals one pass | proven by test | `tests/test_cpp_stream_state.py`, `tests/test_model_boundaries.py` | outputs differ beyond rounding |
| H3 | Time is linear in sequence length | measured | `benchmarks/scaling_study.py`, log-log slope of latency vs length | slope clearly above 1 at large lengths |
| H4 | Peak memory of the streamed path does not grow with length | measured | same script | peak memory grows with length |
| H5 | A softmax transformer can be distilled into this operator with small quality loss on speech | measured (PASS, one seed) | `benchmarks/h5/`, `benchmarks/results/h5_h6_attempt5_20261224.json`: student 4.02 % vs teacher 3.38 % WER, gap 0.64 (95 % interval over speakers 0.46 to 0.85) <= 2.0, wav2vec2-base-960h, test-clean, bidirectional operator. Attempts 1 to 3 with an earlier, defective operator did not pass and attempt 4 was never evaluated; all are in `h5_h6_protocol.md` | word error rate gap above a pre-registered bound |
| H6 | The state size is enough for the long-range dependencies speech needs | measured (PASS) | same file: gap 0.14 points at 10 s and -1.04 at 120 s, growth -1.18 (bound 1.0), 20 inputs per length. Follow-up on all of test-clean: growth -1.41 (95 % interval -1.61 to -1.21). Inputs are joined utterances, not natural long recordings | accuracy gap widening with length |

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

1. **Robustness of H5.** Attempt 5 passes with one seed and one teacher. Needed: more seeds
   (the interval covers speakers only), the causal operator, and an ablation separating the operator fix
   from the larger training set, since attempt 5 changed both.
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
