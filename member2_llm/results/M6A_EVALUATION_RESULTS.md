# M6-A Held-Out Evaluation

**Status — PASS.** The real CPU experiment completed in both Flower transports.

## Setup

The CPU experiment used the cached TinyLlama 1.1B model and the existing M2 LoRA adapter. Each transport mode ran two clients and one Flower round. Client partitions used zero-based Alpaca rows 0–4 and 5–9. Each client ran one local optimizer step. Validation used rows 100–103, outside both client partitions and the first 100 rows used in M2. The loader also checks for duplicate formatted validation examples in the training data.

Flower evaluates the global adapter before training and after each round that produces an aggregate. Evaluation scores the full formatted causal-LM sequence, truncated to 128 tokens, with batches of two. Loss is summed next-token negative log-likelihood divided by the number of valid targets. Padding and masked labels are excluded, and perplexity is the exponential of that loss. The evaluator restores the shared model's adapter and training modes after scoring or generation.

## Measured CPU results

| Transport | Round | Validation loss | Perplexity | Examples | Target tokens | Evaluation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0 | 2.091906319 | 8.100342293 | 4 | 284 | 104.493 |
| FP32 | 1 | 2.074469983 | 7.960326230 | 4 | 284 | 5.753 |
| Adaptive | 0 | 2.091906319 | 8.100342293 | 4 | 284 | 12.050 |
| Adaptive | 1 | 2.078839369 | 7.995184071 | 4 | 284 | 3.595 |

Both modes aggregated both clients. Adaptive compression reduced serialized uplink payloads from **9,034,240 to 1,994,100 bytes (4.5305×)**. The regression suite ran concurrently with the initial FP32 evaluation, so the measured times describe this run. The four-example holdout demonstrates the evaluation path and is too small for a general quality claim.

The two prompts produced the same greedy continuations before and after training in both transports. For example, the largest-planet prompt generated “The largest planet in our solar system is Jupiter. It” at the 12-token cap. The [raw JSON](../outputs/metrics/m6a_cpu_evaluation.json) records both prompts, continuations, run IDs, and exact metrics.

## Tests

`61 passed, 9 warnings in 248.47s` with the cached assets offline. All 56 checkpoint tests and five new cases passed. The new cases cover split isolation, token-weighted scoring, padding and masked labels, adapter and mode restoration, and both Flower transports. The warnings came from existing PEFT and Transformers dependency behavior, including PEFT's offline vocabulary check on the new test fixtures.

## Reproduce

Run from `member2_llm` with the existing virtual environment and cached assets.

```powershell
.\venv\Scripts\python.exe -B -m experiments.capture_m6a_metrics
```

The command writes a new JSON file under `outputs/metrics`. The simulator also returns the evaluation history when `validation_examples` is nonzero. Evaluation is disabled by default.
